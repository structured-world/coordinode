//! Whole-store snapshots: the Raft snapshot a leader streams to a follower,
//! and the logical dump an operator takes and restores.
//!
//! A Raft snapshot is the store pinned at the applies' position and streamed
//! as its files (see [`coordinode_storage::engine::store_transfer`]); the
//! follower rebuilds the trees beside its store and installs them from there.
//!
//! ## Dump Format
//!
//! A dump captures all KV data across all storage partitions at a
//! consistent point in time. The binary format is:
//!
//! ```text
//! [magic: 4 bytes "CNSN"]
//! [version: 1 byte (currently 3; 1 and 2 are still read)]
//! [partition_count: 1 byte]
//! [partition_block]*
//! [table_section]          (version 2 and later)
//! [index_inventory]        (version 3 and later)
//! [checksum: 8 bytes (FNV-1a 64 of all preceding bytes, little-endian)]
//! ```
//!
//! The `index_inventory` is `[present: 1 byte][len: u32][bytes]`: what the
//! sender proved about each index copy it carries, opaque to this format
//! (see [`coordinode_storage::engine::index_copies`]). A snapshot without one
//! leaves every index copy unknown to the receiver, which checks them before
//! it uses them.
//!
//! The `table_section` carries every `STORAGE COLUMNAR` table, whole:
//! ```text
//! [table_count: 4 bytes (u32 big-endian)]
//! ([name_len: u32][name: UTF-8][entry_count: u32][kv_entry]*)*
//! ```
//! A version 1 snapshot has no table section and leaves the receiver's
//! tables as they are.
//!
//! Each `partition_block`:
//! ```text
//! [partition_tag: 1 byte (Partition enum ordinal)]
//! [entry_count: 4 bytes (u32 big-endian)]
//! [kv_entry]*
//! ```
//!
//! Each `kv_entry`:
//! ```text
//! [key_len: 4 bytes (u32 big-endian)]
//! [key: key_len bytes]
//! [value_len: 4 bytes (u32 big-endian)]
//! [value: value_len bytes]
//! ```

use std::io::{self, BufRead, Read as IoRead, Seek, SeekFrom, Write};

use serde::{Deserialize, Serialize};

use std::path::PathBuf;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_storage::engine::batch::WriteBatch;
use coordinode_storage::engine::core::{
    AppliedRecord, ColumnarTable, Deployment, RaftPosition, StorageEngine,
};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::store_transfer::ReceivedStore;
use coordinode_storage::format::implications::DeclaredImplications;

use crate::storage::{SnapshotMeta, Vote};

#[cfg(test)]
#[allow(clippy::expect_used)]
mod chunk_reader_tests;
mod data;
mod receiving;
mod room;

pub(crate) use data::ChunkReader;
pub use data::SnapshotData;
pub(crate) use receiving::{GivenUp, Receiving, Staged, Transfer};
#[cfg(any(test, feature = "test-faults"))]
pub use room::ROOM_WAITS;
pub(crate) use room::{InstallWait, install_error};

/// The directory under `engine`'s data directory where snapshots received
/// from a leader are rebuilt before they install. Nothing in it outlives the
/// install; the state machine clears what a crash left when it opens.
pub fn snapshot_dir(engine: &StorageEngine) -> PathBuf {
    engine.data_dir().join("raft-snapshot")
}

/// A directory name under [`snapshot_dir`] no other received snapshot of
/// this process or an earlier one has.
pub(crate) fn receive_target(dir: &std::path::Path) -> PathBuf {
    static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    dir.join(format!("{nanos:032x}-{seq:016x}.recv"))
}

/// Remove everything under `engine`'s [`snapshot_dir`]: a snapshot a crash
/// left half received, or a file an earlier build kept there.
///
/// # Errors
///
/// The directory exists and cannot be removed.
pub(crate) fn clear_snapshot_dir(engine: &StorageEngine) -> io::Result<()> {
    match std::fs::remove_dir_all(snapshot_dir(engine)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// A list of KV entries for a single partition.
type PartitionEntries = Vec<(Vec<u8>, Vec<u8>)>;

/// Snapshot magic bytes: "CNSN" (CoordiNode SNapshot).
const MAGIC: &[u8; 4] = b"CNSN";

/// Snapshot format version written. Version 2 added the columnar table
/// section; version 1 files, as released builds wrote them, still install,
/// since a dump taken with a released build is how a store moves to this one.
const FORMAT_VERSION: u8 = 3;

/// The version that introduced the columnar table section.
const TABLES_SINCE: u8 = 2;

/// The version that introduced the index inventory section.
const INVENTORY_SINCE: u8 = 3;

/// Partition tag values. Must be stable across versions.
///
/// `Raft` partition is excluded from snapshots (it contains Raft log entries
/// that are serialized separately by the Raft snapshot mechanism itself).
fn partition_tag(p: Partition) -> u8 {
    match p {
        Partition::Node => 0,
        Partition::Adj => 1,
        Partition::EdgeProp => 2,
        Partition::Blob => 3,
        Partition::BlobRef => 4,
        Partition::Schema => 5,
        Partition::Idx => 6,
        Partition::Raft => 7,
        Partition::Counter => 8,
        Partition::VectorF32 => 9,
        Partition::Registry => 10,
        Partition::NodeHistory => 11,
        Partition::Deployment => 12,
    }
}

fn tag_to_partition(tag: u8) -> Option<Partition> {
    match tag {
        0 => Some(Partition::Node),
        1 => Some(Partition::Adj),
        2 => Some(Partition::EdgeProp),
        3 => Some(Partition::Blob),
        4 => Some(Partition::BlobRef),
        5 => Some(Partition::Schema),
        6 => Some(Partition::Idx),
        // Raft partition (7) is handled below — see snapshot_partitions()
        7 => Some(Partition::Raft),
        8 => Some(Partition::Counter),
        9 => Some(Partition::VectorF32),
        10 => Some(Partition::Registry),
        11 => Some(Partition::NodeHistory),
        12 => Some(Partition::Deployment),
        _ => None,
    }
}

/// Partitions included in data snapshots.
///
/// `Partition::Raft` is excluded: its contents (log entries, votes) are
/// managed by openraft's own snapshot mechanism, not as user data.
fn snapshot_partitions() -> impl Iterator<Item = Partition> {
    Partition::all()
        .iter()
        .copied()
        .filter(|&p| p != Partition::Raft)
}

/// Write a full snapshot of every user-data partition (all but
/// `Partition::Raft`, which openraft manages), every `STORAGE COLUMNAR`
/// table and `index_inventory`, the sender's inventory of the index copies
/// the snapshot carries (`None`: the receiver takes them all as unknown), to
/// `out`, from its current position, and return the bytes written. Every
/// section is read at one pinned cut, the latest complete snapshot.
///
/// Entries stream to `out` as they are scanned, so memory does not grow with
/// the store: each partition's entry count is written as a placeholder and
/// patched once the partition is done, and the checksum is computed by
/// reading the written bytes back.
///
/// # Errors
///
/// A storage scan or an I/O operation on `out` fails, or a field exceeds the
/// format's u32 lengths.
pub fn write_full_snapshot<F>(
    engine: &StorageEngine,
    index_inventory: Option<&[u8]>,
    out: &mut F,
) -> io::Result<u64>
where
    F: IoRead + Write + Seek,
{
    let (at, _pin) = engine.pin_latest_snapshot();
    write_full_snapshot_at(engine, at, index_inventory, out)
}

/// [`write_full_snapshot`] of the store as it stood at `at`, a seqno the
/// caller pinned, so whatever else it reads at `at` describes the same cut.
///
/// # Errors
///
/// As [`write_full_snapshot`]; `at` is no longer retained.
pub fn write_full_snapshot_at<F>(
    engine: &StorageEngine,
    at: u64,
    index_inventory: Option<&[u8]>,
    out: &mut F,
) -> io::Result<u64>
where
    F: IoRead + Write + Seek,
{
    write_snapshot(engine, at, index_inventory, out, |_| Ok(()))
}

/// [`write_full_snapshot_at`], calling `written` once each partition is out.
fn write_snapshot<F>(
    engine: &StorageEngine,
    at: u64,
    index_inventory: Option<&[u8]>,
    out: &mut F,
    mut written: impl FnMut(Partition) -> io::Result<()>,
) -> io::Result<u64>
where
    F: IoRead + Write + Seek,
{
    let start = out.stream_position()?;
    let partitions: Vec<Partition> = snapshot_partitions().collect();
    let partition_count = u8::try_from(partitions.len())
        .map_err(|_| io::Error::other("more partitions than the format's u8 count"))?;
    let mut counts: Vec<(u64, usize)> = Vec::with_capacity(partitions.len());

    let mut w = io::BufWriter::new(&mut *out);
    w.write_all(MAGIC)?;
    w.write_all(&[FORMAT_VERSION, partition_count])?;
    for &part in &partitions {
        w.write_all(&[partition_tag(part)])?;
        let count_at = w.stream_position()?;
        w.write_all(&[0; 4])?;
        let iter = engine
            .snapshot_prefix_iter(&at, part, &[])
            .map_err(|e| io::Error::other(format!("snapshot scan {}: {e}", part.name())))?;
        let mut entries = 0usize;
        for guard in iter {
            let (key, value) = guard
                .into_inner()
                .map_err(|e| io::Error::other(format!("snapshot iter {}: {e}", part.name())))?;
            // `meta:*` keys of the Schema trees are this node's own records
            // (routing computed against its endpoint set, its records about
            // indexes) and never replicate. `raft:*` keys travel and receivers
            // drop them, so the checksum covers exactly what was built.
            if matches!(part, Partition::Schema | Partition::Deployment)
                && key.starts_with(b"meta:")
            {
                continue;
            }
            put_bytes(&mut w, &key)?;
            put_bytes(&mut w, &value)?;
            entries += 1;
        }
        tracing::debug!(
            partition = part.name(),
            entries,
            "snapshot: serialized partition"
        );
        counts.push((count_at, entries));
        written(part)?;
    }

    let tables = engine
        .columnar_tables_at(at)
        .map_err(|e| io::Error::other(format!("snapshot columnar tables: {e}")))?;
    put_tables(&mut w, &tables)?;
    match index_inventory {
        Some(inventory) => {
            w.write_all(&[1])?;
            put_bytes(&mut w, inventory)?;
        }
        None => w.write_all(&[0])?,
    }
    // The domain the history above belongs to, at the same cut: a store
    // binds its domain before any of its history is visible, so a history
    // the cut holds has its domain bound in it too.
    let domain = coordinode_storage::engine::metadata::bound_deployment_at(engine, at)
        .map_err(|e| io::Error::other(format!("snapshot history domain: {e}")))?;
    match domain {
        Some(domain) => {
            w.write_all(&[1])?;
            w.write_all(domain.as_bytes())?;
        }
        None => w.write_all(&[0])?,
    }
    w.flush()?;
    drop(w);
    let end = out.stream_position()?;

    for (at, entries) in counts {
        out.seek(SeekFrom::Start(at))?;
        put_u32(out, entries)?;
    }

    out.seek(SeekFrom::Start(start))?;
    let body_len = end - start;
    let mut reader = io::BufReader::with_capacity(64 * 1024, (&mut *out).take(body_len));
    let mut hash = FNV_OFFSET;
    let mut hashed = 0u64;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            break;
        }
        hash = fnv1a_fold(hash, chunk);
        let n = chunk.len();
        hashed += n as u64;
        reader.consume(n);
    }
    drop(reader);
    if hashed != body_len {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
    }
    out.seek(SeekFrom::Start(end))?;
    out.write_all(&hash.to_le_bytes())?;
    out.flush()?;

    let total = body_len + 8;
    tracing::info!(
        total_bytes = total,
        partitions = partitions.len(),
        columnar_tables = tables.len(),
        "snapshot: build complete"
    );
    Ok(total)
}

/// Install a full snapshot: deserialize and write all KV pairs to CoordiNode storage.
///
/// Uses a **two-step crash-safe** approach:
///
/// **Step 1 (atomic via WriteBatch):** Write ALL snapshot entries in a
/// single atomic batch. If crash occurs during step 1, no writes are
/// visible — old data remains intact. WriteBatch uses the storage
/// write transaction internally (all-or-nothing commit).
///
/// **Step 2 (idempotent cleanup):** Delete stale keys that exist in
/// the current engine but are absent in the snapshot. A crash during step 2
/// leaves some of them, but the caller records the snapshot's position only
/// after this returns: on restart the node still stands at its old position
/// and catches up either through another install (whose step 2 finishes the
/// cleanup) or through the log, whose deletes remove the same keys.
///
/// **Important:** Raft keys (`raft:*`) among the deployment's records are
/// always preserved: they're managed by openraft, not application data.
pub fn install_full_snapshot(engine: &StorageEngine, data: &[u8]) -> io::Result<()> {
    apply_full(engine, parse_verified_slice(data)?, Install::SameDomain)
}

/// A parsed snapshot, checksum already verified, with the entries a
/// receiver must never overwrite (the Raft partition, the `raft:` and
/// `meta:` keys of the deployment's records, the `meta:` keys of a Schema
/// tree) left out.
struct ParsedSnapshot {
    partitions: Vec<(Partition, PartitionEntries)>,
    /// `None` for a version 1 snapshot, which says nothing about tables.
    tables: Option<Vec<ColumnarTable>>,
    /// The sender's inventory of the index copies; `None` when it sent
    /// none, which leaves every copy unknown.
    index_inventory: Option<Vec<u8>>,
    /// The deployment the sender's history belongs to; `None` when the
    /// sender had none bound, which a snapshot carrying history never has.
    domain: Option<coordinode_core::group::DeploymentId>,
}

/// Whether a receiver installs `key` of `partition` from a snapshot: none of
/// this node's own records
/// ([`is_node_local`](coordinode_storage::engine::core::is_node_local)), and
/// none of the deployment's own: the namespace catalog and the records of
/// its group. Raft state is openraft's, routing and index records (`meta:`)
/// are per node. The image carries the trees of the one namespace its
/// engine is bound to, while the catalog names every namespace of the
/// deployment: installing it from one namespace's image would make the
/// receiver serve namespaces whose trees never came. The group records
/// (version pairs, retired identities) describe the group the image was
/// taken in, not the database it holds.
fn installable(partition: Partition, key: &[u8]) -> bool {
    !coordinode_storage::engine::core::is_node_local(partition, key)
        && !(partition == Partition::Deployment
            && (coordinode_core::namespace::is_namespace_catalog_key(key)
                || coordinode_core::group::is_group_record(key)))
}

/// Verify `data`'s trailing checksum, then parse the body. The whole buffer
/// is in hand, so a corrupt header is reported as the checksum failure it is
/// rather than as whatever the parser tripped on first.
fn parse_verified_slice(data: &[u8]) -> io::Result<ParsedSnapshot> {
    // Something that is not a snapshot at all says so before any checksum.
    if !data.starts_with(MAGIC) {
        return Err(io::Error::other("invalid snapshot magic"));
    }
    let (payload, checksum) = data
        .split_last_chunk::<8>()
        .ok_or_else(|| io::Error::other("snapshot too small for checksum"))?;
    let expected = u64::from_le_bytes(*checksum);
    let actual = fnv1a_64(payload);
    if expected != actual {
        return Err(io::Error::other(format!(
            "snapshot checksum mismatch: expected {expected:#x}, got {actual:#x}"
        )));
    }
    let mut cursor = io::Cursor::new(payload);
    let parsed = parse_body(&mut cursor)?;
    if cursor.position() != payload.len() as u64 {
        return Err(io::Error::other("snapshot has bytes past its last section"));
    }
    Ok(parsed)
}

/// Parse a snapshot from a stream, hashing it as it goes, and verify the
/// checksum that follows before returning: nothing is applied from a stream
/// whose checksum fails.
fn parse_verified_stream(reader: &mut impl IoRead) -> io::Result<(ParsedSnapshot, u64)> {
    let mut hashing = HashingReader {
        inner: &mut *reader,
        hash: FNV_OFFSET,
    };
    let parsed = parse_body(&mut hashing)?;
    let actual = hashing.hash;
    let mut checksum = [0u8; 8];
    reader.read_exact(&mut checksum)?;
    let expected = u64::from_le_bytes(checksum);
    if expected != actual {
        return Err(io::Error::other(format!(
            "snapshot checksum mismatch: expected {expected:#x}, got {actual:#x}"
        )));
    }
    Ok((parsed, actual))
}

fn parse_body(reader: &mut impl IoRead) -> io::Result<ParsedSnapshot> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::other("invalid snapshot magic"));
    }
    let mut version = [0u8; 1];
    reader.read_exact(&mut version)?;
    let version = version[0];
    if version == 0 || version > FORMAT_VERSION {
        return Err(io::Error::other(format!(
            "unsupported snapshot version: {version}"
        )));
    }
    let mut part_count = [0u8; 1];
    reader.read_exact(&mut part_count)?;

    let mut partitions = Vec::with_capacity(usize::from(part_count[0]));
    for _ in 0..part_count[0] {
        let mut tag = [0u8; 1];
        reader.read_exact(&mut tag)?;
        let partition = tag_to_partition(tag[0])
            .ok_or_else(|| io::Error::other(format!("unknown partition tag: {}", tag[0])))?;
        let mut entries = read_entries(reader)?;
        entries.retain(|(key, _)| installable(partition, key));
        refuse_unreadable_section(partition, &entries)?;
        if partition != Partition::Raft {
            partitions.push((partition, entries));
        }
    }

    let tables = if version >= TABLES_SINCE {
        let count = read_u32(reader)?;
        let mut tables = Vec::new();
        for _ in 0..count {
            let name = String::from_utf8(read_bytes(reader)?)
                .map_err(|_| io::Error::other("snapshot table name is not UTF-8"))?;
            tables.push((name, read_entries(reader)?));
        }
        Some(tables)
    } else {
        None
    };
    let index_inventory = if version >= INVENTORY_SINCE {
        let mut present = [0u8; 1];
        reader.read_exact(&mut present)?;
        match present[0] {
            0 => None,
            1 => Some(read_bytes(reader)?),
            other => {
                return Err(io::Error::other(format!(
                    "snapshot index inventory flag {other}"
                )));
            }
        }
    } else {
        None
    };
    // The history domain, the last section of the current version; earlier
    // versions carried no history.
    let domain = if version >= INVENTORY_SINCE {
        let mut present = [0u8; 1];
        reader.read_exact(&mut present)?;
        match present[0] {
            0 => None,
            1 => {
                let mut id = [0u8; 16];
                reader.read_exact(&mut id)?;
                Some(coordinode_core::group::DeploymentId(id))
            }
            other => {
                return Err(io::Error::other(format!(
                    "snapshot history domain flag {other}"
                )));
            }
        }
    } else {
        None
    };
    Ok(ParsedSnapshot {
        partitions,
        tables,
        index_inventory,
        domain,
    })
}

/// Refuse a snapshot whose section of `partition` holds `entries` this
/// release cannot serve, as the section is read, before the receiver changes:
/// temporal nodes in the earlier layout, which no install reads and whose
/// records carry their values without a revision, or an implication without
/// its record ([`refuse_unrecorded`]).
fn refuse_unreadable_section(
    partition: Partition,
    entries: &[(Vec<u8>, Vec<u8>)],
) -> io::Result<()> {
    match partition {
        Partition::Node | Partition::NodeHistory => {
            for (key, value) in entries {
                if let Some(row) =
                    coordinode_storage::format::timeline::record_row(partition, key, value)
                {
                    return Err(io::Error::other(format!(
                        "the snapshot holds {row}: this release reads temporal nodes only \
                         from their timeline and does not convert the earlier layout"
                    )));
                }
            }
            Ok(())
        }
        Partition::Schema => {
            let mut declared = DeclaredImplications::default();
            for (key, value) in entries {
                declared.put(key, value).map_err(io::Error::other)?;
            }
            refuse_unrecorded("snapshot", &declared)
        }
        _ => Ok(()),
    }
}

/// Refuse the `source` (a snapshot, an image) whose schema declares an
/// implication it has no record of under the implied label, before anything
/// of it is installed: the receiver would take that label for one nothing
/// implies.
fn refuse_unrecorded(source: &str, declared: &DeclaredImplications) -> io::Result<()> {
    match declared.unrecorded() {
        None => Ok(()),
        Some(found) => Err(io::Error::other(format!(
            "the {source} declares :{} IMPLIES :{} without recording it under :{}: this \
             release judges changes of a label by those records and does not derive them",
            found.label, found.implied, found.implied
        ))),
    }
}

fn read_u32(reader: &mut impl IoRead) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_be_bytes(buf))
}

/// A length-prefixed byte string. The length comes from the stream, so the
/// buffer grows with the bytes actually read instead of trusting it up front:
/// a corrupt length ends in an EOF error, not in a huge allocation.
fn read_bytes(reader: &mut impl IoRead) -> io::Result<Vec<u8>> {
    let len = read_u32(reader)?;
    let mut bytes = Vec::new();
    reader.take(u64::from(len)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != u64::from(len) {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
    }
    Ok(bytes)
}

fn read_entries(reader: &mut impl IoRead) -> io::Result<PartitionEntries> {
    let count = read_u32(reader)?;
    let mut entries = Vec::new();
    for _ in 0..count {
        let key = read_bytes(reader)?;
        let value = read_bytes(reader)?;
        entries.push((key, value));
    }
    Ok(entries)
}

/// Replace the receiver's state with a full snapshot.
///
/// **Step 1 (atomic via WriteBatch):** every snapshot entry in one batch;
/// a crash before it commits leaves the old data intact.
///
/// **Step 2 (idempotent cleanup):** delete keys the engine holds and the
/// snapshot does not. A crash midway leaves stale keys, but the position is
/// recorded only after this returns, so the node catches up again from its
/// old position and the reinstall or the log's deletes remove them.
///
/// **Columnar tables** are then made exactly the snapshot's, when it lists
/// them.
/// Check the field dictionary a snapshot carries in its Schema rows before
/// any of it is installed: every id record has the name record that points
/// back at it and the reverse, so the data installed with it can be read.
fn verify_field_dictionary<'a>(
    schema: impl IntoIterator<Item = (&'a [u8], &'a [u8])>,
) -> io::Result<()> {
    use coordinode_core::graph::intern::{
        FIELD_ID_KEY_PREFIX, FIELD_NAME_KEY_PREFIX, FieldInterner, decode_field_id,
        decode_field_id_key,
    };
    let invalid = |what: String| io::Error::other(format!("snapshot field dictionary: {what}"));
    let mut by_id = Vec::new();
    let mut by_name = std::collections::HashMap::new();
    for (key, value) in schema {
        if key.starts_with(FIELD_ID_KEY_PREFIX) {
            let id = decode_field_id_key(key)
                .ok_or_else(|| invalid("an id record key names no id".into()))?;
            let name = core::str::from_utf8(value)
                .map_err(|_| invalid(format!("the name of id {id} is not UTF-8")))?
                .to_owned();
            by_id.push((name, id));
        } else if let Some(name) = key.strip_prefix(FIELD_NAME_KEY_PREFIX) {
            let id = decode_field_id(value)
                .ok_or_else(|| invalid("a name record holds no id".into()))?;
            by_name.insert(name.to_vec(), id);
        }
    }
    if by_id.len() != by_name.len() {
        return Err(invalid(format!(
            "{} id records but {} name records",
            by_id.len(),
            by_name.len()
        )));
    }
    for (name, id) in &by_id {
        if by_name.get(name.as_bytes()) != Some(id) {
            return Err(invalid(format!(
                "id {id} and {name:?} do not point at each other"
            )));
        }
    }
    FieldInterner::from_bindings(by_id).map_err(|e| invalid(e.to_string()))?;
    Ok(())
}

/// Check, before anything is installed, that the history a snapshot carries
/// belongs to the receiver's domain: the snapshot names the domain its
/// history was bound to, and the receiver's binding (its record, or the
/// deployment it was enrolled in) must be that one. History a snapshot names
/// no domain for is refused, as is history of another domain; the receiver
/// is left as it was. A receiver bound to nothing yet adopts the snapshot's
/// domain with its history.
fn verify_history_domain(
    engine: &StorageEngine,
    parsed: &ParsedSnapshot,
    install: Install,
) -> io::Result<()> {
    let carries_history = parsed
        .partitions
        .iter()
        .any(|(partition, entries)| *partition == Partition::NodeHistory && !entries.is_empty());
    match install {
        Install::SameDomain => {
            check_history_domain(engine, parsed.domain, carries_history).map(drop)
        }
        // The whole database is replaced, its binding with it; only history
        // with no domain to bind it to is refused.
        Install::ReplaceDatabase if parsed.domain.is_none() && carries_history => Err(
            io::Error::other("the snapshot carries history but names no domain for it"),
        ),
        Install::ReplaceDatabase => Ok(()),
    }
}

/// How an install treats the receiver's history domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Install {
    /// The receiver keeps its domain: a snapshot of another is refused, and
    /// a receiver bound to none takes the snapshot's. A member catching up
    /// with its group installs this way.
    SameDomain,
    /// The receiver is replaced by the snapshot's database as a whole, the
    /// snapshot's domain included, bound in the same batch as its data. An
    /// explicit offline restore installs this way.
    ReplaceDatabase,
}

/// The check of [`verify_history_domain`] for a source naming `source` as
/// its history's domain and carrying history or not: `Ok(Some(domain))` when
/// the receiver holds no deployment record yet and is to record `domain`
/// before any of the history lands: bound to nothing, or enrolled in that
/// very deployment (the record is node-local, so a member caught up by a
/// snapshot receives it only this way). `Ok(None)` when its record already
/// is the source's, or the source brings no domain and no history.
fn check_history_domain(
    engine: &StorageEngine,
    source: Option<coordinode_core::group::DeploymentId>,
    carries_history: bool,
) -> io::Result<Option<coordinode_core::group::DeploymentId>> {
    let domain = |e| io::Error::other(format!("the receiver's history domain: {e}"));
    let bound = coordinode_storage::engine::metadata::bound_deployment(engine).map_err(domain)?;
    let recorded =
        coordinode_storage::engine::metadata::recorded_deployment(engine).map_err(domain)?;
    match (source, bound) {
        (None, _) if carries_history => Err(io::Error::other(
            "the snapshot carries history but names no domain for it",
        )),
        (Some(source), Some(bound)) if source != bound => Err(io::Error::other(format!(
            "the snapshot's history belongs to deployment {source}, \
             and this store to deployment {bound}"
        ))),
        (Some(source), _) if recorded.is_none() => Ok(Some(source)),
        _ => Ok(None),
    }
}

fn apply_full(engine: &StorageEngine, parsed: ParsedSnapshot, install: Install) -> io::Result<()> {
    verify_history_domain(engine, &parsed, install)?;
    verify_field_dictionary(
        parsed
            .partitions
            .iter()
            .filter(|(partition, _)| *partition == Partition::Schema)
            .flat_map(|(_, entries)| entries)
            .map(|(key, value)| (key.as_slice(), value.as_slice())),
    )?;
    // The install replaces dictionary records in two steps; a dictionary read
    // between them would see the old and the new mixed.
    engine.with_metadata_exclusive(|| install_verified(engine, parsed, install))
}

fn install_verified(
    engine: &StorageEngine,
    parsed: ParsedSnapshot,
    install: Install,
) -> io::Result<()> {
    let transfer = |e| io::Error::other(format!("snapshot index copies: {e}"));
    // The index copies the snapshot brings are qualified only by its
    // inventory, taken once they are in place.
    let replaces_index = parsed
        .partitions
        .iter()
        .any(|(partition, _)| *partition == Partition::Idx);
    if replaces_index {
        engine.begin_index_transfer().map_err(transfer)?;
    }
    let mut batch = WriteBatch::new(engine);
    // A receiver holding no deployment record yet takes the snapshot's with
    // its history (the domain was checked against an enrollment above), and
    // a replaced database takes it whatever it was bound to, in the same
    // batch: the history never lands unbound or under another.
    if let Some(domain) = parsed.domain
        && (install == Install::ReplaceDatabase
            || coordinode_storage::engine::metadata::recorded_deployment(engine)
                .map_err(|e| io::Error::other(format!("the receiver's history domain: {e}")))?
                .is_none())
    {
        batch.put(
            Partition::Deployment,
            coordinode_core::group::DEPLOYMENT_KEY.to_vec(),
            domain.as_bytes().to_vec(),
        );
    }
    let mut total_written = 0usize;
    // Values move into the batch; only the keys are kept, for the cleanup.
    let mut snapshot_keys = Vec::with_capacity(parsed.partitions.len());
    for (partition, entries) in parsed.partitions {
        let mut keys = std::collections::HashSet::with_capacity(entries.len());
        for (key, value) in entries {
            keys.insert(key.clone());
            batch.put(partition, key, value);
            total_written += 1;
        }
        snapshot_keys.push((partition, keys));
    }
    batch
        .commit()
        .map_err(|e| io::Error::other(format!("snapshot phase 1 (atomic write) failed: {e}")))?;

    let mut stale_deleted = 0usize;
    for (partition, snap_keys) in &snapshot_keys {
        let iter = engine
            .prefix_scan(*partition, &[])
            .map_err(|e| io::Error::other(format!("cleanup scan {}: {e}", partition.name())))?;
        let mut keys_to_delete = Vec::new();
        for guard in iter {
            let key = guard
                .key()
                .map_err(|e| io::Error::other(format!("cleanup iter {}: {e}", partition.name())))?;
            if installable(*partition, &key) && !snap_keys.contains(key.as_ref()) {
                keys_to_delete.push(key.to_vec());
            }
        }
        for key in &keys_to_delete {
            engine.delete(*partition, key).map_err(|e| {
                io::Error::other(format!("cleanup delete {}: {e}", partition.name()))
            })?;
        }
        stale_deleted += keys_to_delete.len();
    }

    let tables = install_tables(engine, parsed.tables, |_| None)?;
    if replaces_index {
        engine
            .index_transfer_installed(parsed.index_inventory.as_deref())
            .map_err(transfer)?;
    }
    // Views of the dictionary taken before the install reread it.
    engine.note_field_dictionary_change();
    tracing::info!(
        total_written,
        stale_deleted,
        tables,
        "snapshot install complete (two-phase)"
    );
    Ok(())
}

/// Make the receiver's columnar tables the snapshot's; a version 1 snapshot
/// leaves them alone. `position_of` tells where in the log a table's rows
/// stand, if anywhere. Returns how many tables were installed.
fn install_tables<'p>(
    engine: &StorageEngine,
    tables: Option<Vec<ColumnarTable>>,
    position_of: impl Fn(&str) -> Option<(u64, &'p [u8])>,
) -> io::Result<usize> {
    let Some(tables) = tables else {
        return Ok(0);
    };
    let count = tables.len();
    engine
        .replace_columnar_tables(tables, position_of)
        .map_err(|e| install_error("snapshot columnar tables", &e))?;
    Ok(count)
}

/// Write `entries` as `[count: u32][kv_entry]*`.
fn put_entries(w: &mut impl Write, entries: &[(Vec<u8>, Vec<u8>)]) -> io::Result<()> {
    put_u32(w, entries.len())?;
    for (key, value) in entries {
        put_bytes(w, key)?;
        put_bytes(w, value)?;
    }
    Ok(())
}

/// Write the columnar table section.
fn put_tables(w: &mut impl Write, tables: &[ColumnarTable]) -> io::Result<()> {
    put_u32(w, tables.len())?;
    for (name, rows) in tables {
        put_bytes(w, name.as_bytes())?;
        put_entries(w, rows)?;
    }
    Ok(())
}

fn put_bytes(w: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    put_u32(w, bytes.len())?;
    w.write_all(bytes)
}

/// A length or count as the format's u32; anything larger is refused rather
/// than written truncated.
fn put_u32(w: &mut impl Write, n: usize) -> io::Result<()> {
    let n = u32::try_from(n)
        .map_err(|_| io::Error::other(format!("snapshot field of {n} exceeds the u32 format")))?;
    w.write_all(&n.to_be_bytes())
}

// ── Chunked Snapshot Transfer Protocol ──────────────────────────────
//
// A snapshot travels as a header message (vote, meta, data size) followed
// by chunks of the store transfer stream of up to SNAPSHOT_CHUNK_SIZE. The
// sender reads them from the pinned files as the stream is consumed, and the
// receiver rebuilds the trees from them in its snapshot directory as they
// arrive: neither side holds the snapshot in memory or copies it whole.

/// Maximum size of a single snapshot data chunk in bytes (2 MB).
///
/// Kept below tonic's default 4MB max message size to leave room for
/// the msgpack envelope overhead of `SnapshotChunkMessage::DataChunk`.
pub const SNAPSHOT_CHUNK_SIZE: usize = 2 * 1024 * 1024;

/// Header message for chunked snapshot transfer.
///
/// Sent as the first gRPC message. Contains all metadata needed to
/// prepare for receiving the snapshot data chunks that follow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotTransferHeader {
    /// Leader's current vote (follower validates leadership).
    pub vote: Vote,
    /// Snapshot metadata: last_log_id and membership.
    pub meta: SnapshotMeta,
    /// Total size of the store transfer stream that follows in chunks.
    pub data_size: u64,
}

/// A single message in the chunked snapshot transfer stream.
///
/// The first message is always a Header. Subsequent messages are DataChunks
/// carrying the store transfer stream. The receiver consumes data chunks
/// until `data_size` bytes have been received.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SnapshotChunkMessage {
    /// First message: metadata about the snapshot transfer.
    Header(SnapshotTransferHeader),
    /// Subsequent messages: stream bytes (up to SNAPSHOT_CHUNK_SIZE), one
    /// binary blob on the wire rather than an array of integers.
    DataChunk(#[serde(with = "serde_bytes")] Vec<u8>),
}

/// Install a full snapshot from a reader (file or buffer).
///
/// Like `install_full_snapshot`, but the serialized snapshot is read as it
/// is parsed instead of being held whole. The checksum is verified after the
/// parse and before any write, and the reader must end right after it.
pub fn install_full_snapshot_from_reader(
    engine: &StorageEngine,
    reader: &mut impl IoRead,
) -> io::Result<()> {
    install_from_reader(engine, reader, Install::SameDomain)
}

fn install_from_reader(
    engine: &StorageEngine,
    reader: &mut impl IoRead,
    install: Install,
) -> io::Result<()> {
    let (parsed, _) = read_whole(reader)?;
    apply_full(engine, parsed, install)
}

/// The snapshot `reader` holds, checksum verified, and that checksum; the
/// reader must end right after it.
fn read_whole(reader: &mut impl IoRead) -> io::Result<(ParsedSnapshot, u64)> {
    let parsed = parse_verified_stream(reader)?;
    if reader.read(&mut [0u8; 1])? != 0 {
        return Err(io::Error::other("snapshot has bytes past its checksum"));
    }
    Ok(parsed)
}

/// What one pass over a serialized image hands its consumer, in stream
/// order. Each record is read into memory only once its bytes are reserved
/// from the pass's budget, and its charge goes with it.
trait ImageVisit<'b> {
    /// An entry of `partition` a receiver installs.
    fn entry(
        &mut self,
        partition: Partition,
        key: Vec<u8>,
        value: Vec<u8>,
        charge: MemoryCharge<'b>,
    ) -> io::Result<()>;
    /// The columnar table `name` starts; its rows follow.
    fn table(&mut self, name: &str) -> io::Result<()>;
    /// A row of the table last started.
    fn row(&mut self, key: Vec<u8>, value: Vec<u8>, charge: MemoryCharge<'b>) -> io::Result<()>;
    /// The sender's index inventory.
    fn inventory(&mut self, bytes: Vec<u8>, charge: MemoryCharge<'b>) -> io::Result<()>;
}

/// What the end of a pass establishes.
struct Walked {
    checksum: u64,
    domain: Option<coordinode_core::group::DeploymentId>,
}

/// A budget refusal, as the error of a pass.
fn memory_refused(stop: coordinode_core::budget::BudgetStop) -> io::Error {
    io::Error::other(format!("the image does not fit the memory limit: {stop}"))
}

/// A length-prefixed byte string, its bytes reserved under `charge` before
/// they are read.
fn read_charged(reader: &mut impl IoRead, charge: &mut MemoryCharge<'_>) -> io::Result<Vec<u8>> {
    let len = read_u32(reader)?;
    charge.grow(u64::from(len)).map_err(memory_refused)?;
    let mut bytes = vec![0u8; len as usize];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Bytes a held entry costs beyond its key and value: the two vectors, the
/// slot of the container holding them, which may double as it grows, and
/// the allocator's rounding of two small allocations.
const ENTRY_OVERHEAD: u64 = 4 * core::mem::size_of::<Vec<u8>>() as u64 + 32;

/// Copies of a columnar row's bytes an install holds at once: the rows, the
/// table write's entries, its column batch, the block it encodes and the
/// block writer's buffers (measured at 4.8 copies for a batch of two).
const ROW_COPIES: u64 = 6;

/// Bytes verifying a field dictionary holds per binding beyond its names:
/// a name-to-id entry, an id-to-name entry and the interner built from
/// them, each a container slot, a hash table slot and a small allocation.
const DICTIONARY_BINDING_OVERHEAD: u64 = 320;

/// Grow `charge` to cover `copies` copies of the `data` bytes it holds one of.
fn reserve_copies(charge: &mut MemoryCharge<'_>, data: u64, copies: u64) -> io::Result<()> {
    charge.grow(data * (copies - 1)).map_err(memory_refused)
}

/// Grow `charge` to at least `bytes`.
fn reserve_up_to(charge: &mut MemoryCharge<'_>, bytes: u64) -> io::Result<()> {
    match bytes.checked_sub(charge.bytes()) {
        Some(more) if more > 0 => charge.grow(more).map_err(memory_refused),
        _ => Ok(()),
    }
}

/// What staging a put of `key` and `value` into a store's write batch holds
/// at once until the commit hands it to the memtables, the batch's own
/// buffers for a key this long included: what the store's write path says
/// it copies.
fn staged_put(key: &[u8], value: &[u8]) -> u64 {
    coordinode_storage::engine::batch::staged_put_bytes(key.len() as u64, value.len() as u64)
        + coordinode_storage::engine::batch::staged_batch_bytes(key.len() as u64)
}

/// A key and its value, both reserved from `budget` before they are read.
fn read_entry<'b>(
    reader: &mut impl IoRead,
    budget: &'b QueryBudget,
) -> io::Result<(Vec<u8>, Vec<u8>, MemoryCharge<'b>)> {
    let mut charge = budget.reserve(ENTRY_OVERHEAD).map_err(memory_refused)?;
    let key = read_charged(reader, &mut charge)?;
    let value = read_charged(reader, &mut charge)?;
    Ok((key, value, charge))
}

/// One pass over the image `reader` holds, handing every record to `visit`
/// and checking the trailing checksum, past which the reader must end.
fn walk<'b>(
    reader: &mut impl IoRead,
    budget: &'b QueryBudget,
    visit: &mut impl ImageVisit<'b>,
) -> io::Result<Walked> {
    let mut hashing = HashingReader {
        inner: &mut *reader,
        hash: FNV_OFFSET,
    };
    let r = &mut hashing;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::other("invalid snapshot magic"));
    }
    let mut head = [0u8; 2];
    r.read_exact(&mut head)?;
    let [version, partitions] = head;
    if version == 0 || version > FORMAT_VERSION {
        return Err(io::Error::other(format!(
            "unsupported snapshot version: {version}"
        )));
    }
    for _ in 0..partitions {
        let mut tag = [0u8; 1];
        r.read_exact(&mut tag)?;
        let partition = tag_to_partition(tag[0])
            .ok_or_else(|| io::Error::other(format!("unknown partition tag: {}", tag[0])))?;
        for _ in 0..read_u32(r)? {
            let (key, value, charge) = read_entry(r, budget)?;
            if installable(partition, &key) {
                visit.entry(partition, key, value, charge)?;
            }
        }
    }
    if version >= TABLES_SINCE {
        for _ in 0..read_u32(r)? {
            let mut charge = budget.empty_charge();
            let name = String::from_utf8(read_charged(r, &mut charge)?)
                .map_err(|_| io::Error::other("snapshot table name is not UTF-8"))?;
            visit.table(&name)?;
            for _ in 0..read_u32(r)? {
                let (key, value, charge) = read_entry(r, budget)?;
                visit.row(key, value, charge)?;
            }
        }
    }
    let mut domain = None;
    if version >= INVENTORY_SINCE {
        let mut present = [0u8; 1];
        r.read_exact(&mut present)?;
        match present[0] {
            0 => {}
            1 => {
                let mut charge = budget.empty_charge();
                let bytes = read_charged(r, &mut charge)?;
                visit.inventory(bytes, charge)?;
            }
            other => {
                return Err(io::Error::other(format!(
                    "snapshot index inventory flag {other}"
                )));
            }
        }
        r.read_exact(&mut present)?;
        match present[0] {
            0 => {}
            1 => {
                let mut id = [0u8; 16];
                r.read_exact(&mut id)?;
                domain = Some(coordinode_core::group::DeploymentId(id));
            }
            other => {
                return Err(io::Error::other(format!(
                    "snapshot history domain flag {other}"
                )));
            }
        }
    }
    let checksum = hashing.hash;
    let mut trailer = [0u8; 8];
    reader.read_exact(&mut trailer)?;
    let expected = u64::from_le_bytes(trailer);
    if expected != checksum {
        return Err(io::Error::other(format!(
            "snapshot checksum mismatch: expected {expected:#x}, got {checksum:#x}"
        )));
    }
    if reader.read(&mut [0u8; 1])? != 0 {
        return Err(io::Error::other("snapshot has bytes past its checksum"));
    }
    Ok(Walked { checksum, domain })
}

/// A whole-database image as its first pass over the input found it:
/// checksum, version, field dictionary and a domain for any history all
/// checked, nothing of it held but its dictionary, charged for as long as
/// this lives. An explicit offline restore checks its input this way before
/// it touches the target, then installs the same input with
/// [`install_image`].
#[derive(Debug)]
pub struct ImageCheck<'b> {
    checksum: u64,
    /// The key and value bytes of the image's longest record.
    longest_record: u64,
    domain: Option<coordinode_core::group::DeploymentId>,
    bindings: Vec<(String, u32)>,
    _held: MemoryCharge<'b>,
}

impl ImageCheck<'_> {
    /// The image's checksum: what tells this image from another one.
    #[must_use]
    pub fn checksum(&self) -> u64 {
        self.checksum
    }

    /// The deployment the image's history and operations belong to.
    #[must_use]
    pub fn domain(&self) -> Option<coordinode_core::group::DeploymentId> {
        self.domain
    }

    /// The field bindings the image's Schema records hold, in id order.
    #[must_use]
    pub fn field_bindings(&self) -> &[(String, u32)] {
        &self.bindings
    }
}

/// Read the image `reader` holds through and check it, holding at once no
/// more than `budget` allows: the reader must end with it.
///
/// # Errors
///
/// The input is truncated, corrupt or of an unsupported version; a record
/// or the dictionary does not fit `budget`; the field dictionary is
/// inconsistent; history names no domain.
pub fn check_image<'b>(
    reader: &mut impl IoRead,
    budget: &'b QueryBudget,
) -> io::Result<ImageCheck<'b>> {
    use coordinode_core::graph::intern::{FIELD_ID_KEY_PREFIX, FIELD_NAME_KEY_PREFIX};

    struct Checking<'b> {
        dictionary: Vec<(Vec<u8>, Vec<u8>)>,
        held: MemoryCharge<'b>,
        /// Bytes of the dictionary records' keys and values.
        names: u64,
        history: bool,
        longest_record: u64,
        /// The implications of the image and their records.
        declared: DeclaredImplications,
        /// What `declared` keeps, for as long as it does.
        declared_held: MemoryCharge<'b>,
    }
    impl<'b> ImageVisit<'b> for Checking<'b> {
        fn entry(
            &mut self,
            partition: Partition,
            key: Vec<u8>,
            value: Vec<u8>,
            mut charge: MemoryCharge<'b>,
        ) -> io::Result<()> {
            self.history |= partition == Partition::NodeHistory;
            // An image of a store in the earlier temporal layout is refused
            // before any target is touched: no install reads that layout.
            // Image records carry their values without a revision.
            if let Some(row) =
                coordinode_storage::format::timeline::record_row(partition, &key, &value)
            {
                return Err(io::Error::other(format!(
                    "the image holds {row}: this release reads temporal nodes only from their \
                     timeline and does not convert the earlier layout"
                )));
            }
            // What its install will hold of it must fit too: refused here,
            // before any target is touched.
            let data = (key.len() + value.len()) as u64;
            self.longest_record = self.longest_record.max(data);
            let read = charge.bytes();
            reserve_up_to(&mut charge, staged_put(&key, &value))?;
            let staged = charge.bytes();
            charge.shrink(staged - read);
            if partition == Partition::Schema
                && (key.starts_with(FIELD_ID_KEY_PREFIX) || key.starts_with(FIELD_NAME_KEY_PREFIX))
            {
                self.names += data;
                let bytes = charge.bytes();
                charge
                    .transfer(bytes, &mut self.held)
                    .map_err(|e| io::Error::other(format!("dictionary charge: {e:?}")))?;
                self.dictionary.push((key, value));
            } else if partition == Partition::Schema
                && let Some(most) =
                    DeclaredImplications::bytes_to_put(&key, &value).map_err(io::Error::other)?
            {
                // The record itself goes with this call; only what is kept
                // of it stays paid for.
                charge.grow(most).map_err(memory_refused)?;
                let kept = self.declared.put(&key, &value).map_err(io::Error::other)?;
                charge
                    .transfer(kept, &mut self.declared_held)
                    .map_err(|e| io::Error::other(format!("implication charge: {e:?}")))?;
            }
            Ok(())
        }
        fn table(&mut self, _: &str) -> io::Result<()> {
            Ok(())
        }
        fn row(
            &mut self,
            key: Vec<u8>,
            value: Vec<u8>,
            mut charge: MemoryCharge<'b>,
        ) -> io::Result<()> {
            reserve_copies(&mut charge, (key.len() + value.len()) as u64, ROW_COPIES)
        }
        fn inventory(&mut self, _: Vec<u8>, _: MemoryCharge<'b>) -> io::Result<()> {
            Ok(())
        }
    }

    let mut checking = Checking {
        dictionary: Vec::new(),
        held: budget.empty_charge(),
        names: 0,
        history: false,
        longest_record: 0,
        declared: DeclaredImplications::default(),
        declared_held: budget.empty_charge(),
    };
    let walked = walk(reader, budget, &mut checking)?;
    refuse_unrecorded("image", &checking.declared)?;
    drop(checking.declared);
    drop(checking.declared_held);
    let records = checking.dictionary.len() as u64;
    {
        // What verifying builds: a copy of every name thrice over, with
        // its table slots, held only while it checks.
        let _verifying = budget
            .reserve(records * DICTIONARY_BINDING_OVERHEAD + 3 * checking.names)
            .map_err(memory_refused)?;
        verify_field_dictionary(
            checking
                .dictionary
                .iter()
                .map(|(key, value)| (key.as_slice(), value.as_slice())),
        )?;
    }
    if walked.domain.is_none() && checking.history {
        return Err(io::Error::other(
            "the snapshot carries history but names no domain for it",
        ));
    }
    // Half the records are id records, one binding each, named once.
    let bound = records / 2;
    let held = budget
        .reserve(bound * core::mem::size_of::<(String, u32)>() as u64 + checking.names)
        .map_err(memory_refused)?;
    let mut bindings = Vec::with_capacity(bound as usize);
    for (key, value) in &checking.dictionary {
        if key.starts_with(FIELD_ID_KEY_PREFIX)
            && let (Ok(name), Some(id)) = (
                std::str::from_utf8(value),
                coordinode_core::graph::intern::decode_field_id_key(key),
            )
        {
            bindings.push((name.to_owned(), id));
        }
    }
    bindings.sort_unstable_by_key(|(_, id)| *id);
    // The records go; the bindings stay, charged as long as the check.
    drop(checking.dictionary);
    drop(checking.held);
    // The domain record the install writes is one of the records it holds.
    let longest_record = walked.domain.map_or(checking.longest_record, |domain| {
        checking
            .longest_record
            .max((coordinode_core::group::DEPLOYMENT_KEY.len() + domain.as_bytes().len()) as u64)
    });
    Ok(ImageCheck {
        checksum: walked.checksum,
        longest_record,
        domain: walked.domain,
        bindings,
        _held: held,
    })
}

/// Install the image `reader` holds, which [`check_image`] checked as
/// `check`, as the whole of `engine`'s data: what an earlier attempt left
/// is removed first, the image's domain is bound, and its records stream in
/// as batches of at most a quarter of `budget`. Ends with the input read
/// again being the image checked; when it is not, what was installed is
/// unpublished staging, removed by the next attempt.
///
/// For an explicit offline restore into a store it owns and does not serve
/// until the restore is finished; a member catching up with its group
/// installs with [`install_full_snapshot_from_reader`].
///
/// # Errors
///
/// The input differs from the image checked, a record does not fit
/// `budget`, or a storage write fails.
pub fn install_image(
    engine: &StorageEngine,
    reader: &mut impl IoRead,
    check: &ImageCheck<'_>,
    budget: &QueryBudget,
) -> io::Result<()> {
    let storage = |what: &str, e: coordinode_storage::error::StorageError| {
        io::Error::other(format!("{what}: {e}"))
    };
    let chunk = (budget.memory_limit() / 4).max(1);
    engine.with_metadata_exclusive(|| {
        // An earlier attempt was of this image (the claim binds its checksum)
        // and wrote none of its records longer than the checked ones (see
        // `Installing::entry`): what it left reads no longer records.
        clear_installable(engine, budget, chunk, check.longest_record)?;
        engine
            .clear_columnar_tables()
            .map_err(|e| storage("remove the columnar tables", e))?;
        {
            let _record = budget
                .reserve(StorageEngine::begin_index_transfer_bytes())
                .map_err(memory_refused)?;
            engine
                .begin_index_transfer()
                .map_err(|e| storage("snapshot index copies", e))?;
        }
        let mut installing = Installing {
            engine,
            batch: WriteBatch::new(engine),
            batch_charge: budget.empty_charge(),
            rows: Vec::new(),
            table: None,
            inventory: None,
            chunk,
            longest_record: check.longest_record,
        };
        if let Some(domain) = check.domain {
            installing.batch.put(
                Partition::Deployment,
                coordinode_core::group::DEPLOYMENT_KEY.to_vec(),
                domain.as_bytes().to_vec(),
            );
        }
        let walked = walk(reader, budget, &mut installing)?;
        installing.flush_batch()?;
        installing.flush_rows()?;
        if walked.checksum != check.checksum {
            return Err(io::Error::other(format!(
                "the input changed between its check and its install (checksum {:#x}, then \
                 {:#x}); nothing installed is served, and the next attempt starts over",
                check.checksum, walked.checksum
            )));
        }
        // A table read as empty would hide that its rows did not come.
        let missing = {
            // The walk over the catalog, and the definition it reads for the
            // name it stands at.
            let scan = engine
                .scan_hold_bytes(Partition::Schema, check.longest_record)
                .map_err(|e| storage("read the installed catalog", e))?;
            // Both are of a record that is in memory here: no overflow.
            let _walk = budget
                .reserve(scan + check.longest_record)
                .map_err(memory_refused)?;
            engine
                .first_table_without_tree()
                .map_err(|e| storage("read the installed catalog", e))?
        };
        if let Some((name, tree)) = missing {
            return Err(io::Error::other(format!(
                "the image declares the columnar table {name} and does not hold it as {tree}; \
                 nothing installed is served"
            )));
        }
        engine
            .index_transfer_installed(
                installing
                    .inventory
                    .as_ref()
                    .map(|(bytes, _)| bytes.as_slice()),
            )
            .map_err(|e| storage("snapshot index copies", e))?;
        engine.note_field_dictionary_change();
        Ok(())
    })
}

/// Remove every installable entry of every snapshot partition, in batches
/// of at most `chunk` reserved bytes of keys. No record left in them is
/// longer than `longest_record` key and value bytes.
fn clear_installable(
    engine: &StorageEngine,
    budget: &QueryBudget,
    chunk: u64,
    longest_record: u64,
) -> io::Result<()> {
    let storage = |what: &str, e: coordinode_storage::error::StorageError| {
        io::Error::other(format!("{what}: {e}"))
    };
    for partition in snapshot_partitions() {
        loop {
            // What the scan holds while it is open, besides the keys taken.
            let _scan = budget
                .reserve(
                    engine
                        .scan_hold_bytes(partition, longest_record)
                        .map_err(|e| storage("scan the target", e))?,
                )
                .map_err(memory_refused)?;
            let mut charge = budget.empty_charge();
            let mut keys = Vec::new();
            for guard in engine
                .prefix_scan(partition, &[])
                .map_err(|e| storage("scan the target", e))?
            {
                let key = guard
                    .key()
                    .map_err(|e| io::Error::other(format!("scan the target: {e}")))?;
                if !installable(partition, &key) {
                    continue;
                }
                charge
                    .grow(
                        coordinode_storage::engine::batch::staged_delete_bytes(key.len() as u64)
                            + coordinode_storage::engine::batch::staged_batch_bytes(
                                key.len() as u64
                            ),
                    )
                    .map_err(memory_refused)?;
                keys.push(key.to_vec());
                if charge.bytes() >= chunk {
                    break;
                }
            }
            if keys.is_empty() {
                break;
            }
            let mut batch = WriteBatch::new(engine);
            for key in keys {
                batch.delete(partition, key);
            }
            batch.commit().map_err(|e| storage("clear the target", e))?;
        }
    }
    Ok(())
}

/// The second pass: records gathered into bounded batches and written.
struct Installing<'e, 'b> {
    engine: &'e StorageEngine,
    batch: WriteBatch<'e>,
    batch_charge: MemoryCharge<'b>,
    rows: Vec<(Vec<u8>, Vec<u8>)>,
    /// The table the rows belong to, its name charged while held.
    table: Option<(String, MemoryCharge<'b>)>,
    inventory: Option<(Vec<u8>, MemoryCharge<'b>)>,
    chunk: u64,
    /// The key and value bytes of the checked image's longest record.
    longest_record: u64,
}

impl Installing<'_, '_> {
    fn flush_batch(&mut self) -> io::Result<()> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let batch = std::mem::replace(&mut self.batch, WriteBatch::new(self.engine));
        batch
            .commit()
            .map_err(|e| io::Error::other(format!("install the image: {e}")))?;
        let held = self.batch_charge.bytes();
        self.batch_charge.shrink(held);
        Ok(())
    }

    fn flush_rows(&mut self) -> io::Result<()> {
        let Some(table) = &self.table else {
            return Ok(());
        };
        if self.rows.is_empty() {
            return Ok(());
        }
        self.engine
            .append_columnar_rows(&table.0, &self.rows)
            .map_err(|e| io::Error::other(format!("install columnar table {}: {e}", table.0)))?;
        // Its capacity goes too, not only its rows: what the charge stops
        // paying for is no longer held.
        self.rows = Vec::new();
        let held = self.batch_charge.bytes();
        self.batch_charge.shrink(held);
        Ok(())
    }
}

impl<'b> ImageVisit<'b> for Installing<'_, 'b> {
    fn entry(
        &mut self,
        partition: Partition,
        key: Vec<u8>,
        value: Vec<u8>,
        mut charge: MemoryCharge<'b>,
    ) -> io::Result<()> {
        // A record longer than any checked one is not of the checked image;
        // refused before it is written, so the staging a later attempt
        // clears holds no record longer than its image's.
        if (key.len() + value.len()) as u64 > self.longest_record {
            return Err(io::Error::other(
                "the input changed between its check and its install (a record longer than \
                 any checked); nothing installed is served, and the next attempt starts over",
            ));
        }
        // What the store's write path holds of it until its commit hands it
        // to the memtables; the batch buffers for its key are reserved with
        // each record, an upper bound of the one the batch holds.
        reserve_up_to(&mut charge, staged_put(&key, &value))?;
        let bytes = charge.bytes();
        charge
            .transfer(bytes, &mut self.batch_charge)
            .map_err(|e| io::Error::other(format!("batch charge: {e:?}")))?;
        self.batch.put(partition, key, value);
        if self.batch_charge.bytes() >= self.chunk {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn table(&mut self, name: &str) -> io::Result<()> {
        self.flush_batch()?;
        self.flush_rows()?;
        self.engine
            .reset_columnar_table(name)
            .map_err(|e| io::Error::other(format!("install columnar table {name}: {e}")))?;
        let mut charge = self.batch_charge.empty_like();
        charge.grow(name.len() as u64).map_err(memory_refused)?;
        self.table = Some((name.to_owned(), charge));
        Ok(())
    }

    fn row(
        &mut self,
        key: Vec<u8>,
        value: Vec<u8>,
        mut charge: MemoryCharge<'b>,
    ) -> io::Result<()> {
        reserve_copies(&mut charge, (key.len() + value.len()) as u64, ROW_COPIES)?;
        let bytes = charge.bytes();
        charge
            .transfer(bytes, &mut self.batch_charge)
            .map_err(|e| io::Error::other(format!("batch charge: {e:?}")))?;
        self.rows.push((key, value));
        if self.batch_charge.bytes() >= self.chunk {
            self.flush_rows()?;
        }
        Ok(())
    }

    fn inventory(&mut self, bytes: Vec<u8>, charge: MemoryCharge<'b>) -> io::Result<()> {
        self.flush_rows()?;
        // Kept, and charged, to the end of the pass.
        self.inventory = Some((bytes, charge));
        Ok(())
    }
}

/// What [`BEFORE_NAMESPACE`] runs.
#[cfg(test)]
type NamespaceHook =
    Box<dyn FnMut(coordinode_core::namespace::NamespaceId) -> io::Result<()> + Send>;

/// Run before an install comes to each namespace's trees; an error ends it
/// there, as a crash would.
#[cfg(test)]
pub(crate) static BEFORE_NAMESPACE: parking_lot::Mutex<Option<NamespaceHook>> =
    parking_lot::Mutex::new(None);

/// Install `received`, a Raft snapshot standing at log position `next`
/// (`payload` is the log id of entry `next - 1`), as the store's complete
/// data generation: the deployment's records and every namespace the
/// snapshot's catalog holds are replaced, not written over, one partition
/// at a time, and every tree is bound to `next`, or to its own position for
/// a tree the snapshot holds further along. The entries after it then apply
/// at their own commit timestamps over the installed rows, which a write
/// over the old contents at this node's next seqno would hide. This node's
/// own records (its Raft state, its routing) stay. A namespace this store
/// held that the snapshot's catalog does not name is retired.
///
/// Everything the install reads is checked before anything is replaced:
/// every namespace's field dictionary, the history domain, and, for an
/// `engine` bound to a namespace, that the snapshot holds it. A member's
/// engine bound to none yet ([`Deployment::member_engine`]) receives its
/// namespace with the catalog.
///
/// # Errors
///
/// The received store cannot be opened or read, a check fails, or the
/// install fails. [`io::ErrorKind::StorageFull`] is a lack of room: trees
/// replaced before it stay replaced, and installing the same snapshot again
/// once there is room completes it. Until then every new view stands below
/// the install, so none shows a part of it.
pub fn install_received(
    engine: &StorageEngine,
    received: &ReceivedStore,
    next: u64,
    payload: &[u8],
) -> io::Result<()> {
    let finish = Deployment::finish_install;
    replace_with_received(engine, received, next, payload, None, None, finish)
}

/// [`install_received`] with new views still held below the install when it
/// succeeds: for a caller with more to publish before a view may show the
/// snapshot, who then calls [`Deployment::publish_install`]. `stood` is where
/// that caller holds the applies, `None` before the first; `membership` is
/// its record of the snapshot's membership, written with the deployment's
/// records.
///
/// # Errors
///
/// As [`install_received`].
pub(crate) fn install_received_unpublished(
    engine: &StorageEngine,
    received: &ReceivedStore,
    next: u64,
    payload: &[u8],
    stood: Option<&RaftPosition>,
    membership: &[u8],
) -> io::Result<()> {
    let finish = Deployment::finish_install_unpublished;
    let membership = Some(membership);
    replace_with_received(engine, received, next, payload, stood, membership, finish)
}

/// Replace the store's contents with `received` and, once every tree holds
/// it, `finish` the install before another one can begin. The applies stand
/// at `stood`, if anything says where; `membership` goes in with the
/// deployment's records (`RowsCopy::recording_membership`).
///
/// The groups are bound one after another, the consensus log's tree last, so
/// a crash between two leaves the later ones at their own records, below the
/// snapshot: the member starts there, shows no view until the applies reach
/// the snapshot, and takes the log's entries or the snapshot again.
pub(crate) fn replace_with_received(
    engine: &StorageEngine,
    received: &ReceivedStore,
    next: u64,
    payload: &[u8],
    stood: Option<&RaftPosition>,
    membership: Option<&[u8]>,
    finish: impl FnOnce(&Deployment),
) -> io::Result<()> {
    let storage = |what: &str, e: coordinode_storage::error::StorageError| install_error(what, &e);
    let started = std::time::Instant::now();
    let source = received
        .read()
        .map_err(|e| storage("open the received snapshot", e))?;
    let opened = started.elapsed();
    let namespaces = source
        .live_namespaces()
        .map_err(|e| storage("read the snapshot's catalog", e))?;
    // The namespace this member serves: the one its engine is bound to, or,
    // for a member bound to none, the catalog's one namespace when it holds
    // exactly one.
    let serves = if engine.is_bound() {
        let own = engine.namespace();
        if !namespaces.iter().any(|(id, _)| *id == own) {
            return Err(io::Error::other(format!(
                "the snapshot's catalog does not hold {own}, the namespace this member serves"
            )));
        }
        Some(own)
    } else {
        match namespaces.as_slice() {
            [(id, _)] => Some(*id),
            _ => None,
        }
    };
    let mut sources = Vec::with_capacity(namespaces.len());
    for (id, name) in &namespaces {
        let namespace = source
            .namespace(*id)
            .map_err(|e| storage("open a namespace of the snapshot", e))?;
        let dictionary = namespace
            .field_dictionary()
            .map_err(|e| storage(&format!("read the field names of namespace {name}"), e))?;
        verify_field_dictionary(
            dictionary
                .iter()
                .map(|(key, value)| (key.as_slice(), value.as_ref())),
        )?;
        sources.push(namespace);
    }
    // The received store is the source's whole copy, its own binding
    // included: its history's domain is that binding.
    let source_domain = source
        .history_domain()
        .map_err(|e| storage("read the snapshot's history domain", e))?;
    let mut carries_history = false;
    for namespace in &sources {
        carries_history |= namespace
            .holds_history()
            .map_err(|e| storage("read the snapshot's history", e))?;
    }
    let adopt = check_history_domain(engine, source_domain, carries_history)?;
    let deployment = engine.deployment();
    engine.with_metadata_exclusive(|| {
        // Before the first write: a view sees all of the install or none.
        deployment.begin_install();
        // Bound before the history lands, so it never stands unbound.
        if let Some(domain) = adopt {
            engine
                .record_applied(AppliedRecord::HistoryDomain(domain))
                .map_err(|e| storage("bind the snapshot's history domain", e))?;
        }
        let mut total_written = 0u64;
        let mut tables = 0usize;
        let ahead_of = |target: &StorageEngine, partitions: &[Partition]| -> Vec<_> {
            received
                .positions()
                .iter()
                .filter(|(tree, _)| partitions.iter().any(|&part| target.tree_id(part) == *tree))
                .cloned()
                .collect()
        };
        // The deployment's records first: the catalog they carry is the one
        // every namespace after them is bound by. They live in the system
        // set, which the member's engine reaches bound or not.
        let records: Vec<Partition> = snapshot_partitions()
            .filter(|part| part.is_deployment())
            .collect();
        // Rows of trees on this disk: no sum of them overflows.
        total_written += engine
            .install_raft_image(
                &records,
                source.records().recording_membership(membership),
                next,
                payload,
                &ahead_of(engine, &records),
                None,
            )
            .map_err(|e| storage("install the snapshot's records", e))?;
        // The catalog now is the snapshot's: a namespace it does not hold
        // goes, and every one it holds can be opened.
        deployment
            .adopt_catalog()
            .map_err(|e| storage("adopt the snapshot's catalog", e))?;
        let partitions: Vec<Partition> = snapshot_partitions()
            .filter(|part| !part.is_deployment())
            .collect();
        for source in &sources {
            let target = deployment
                .engine(source.id())
                .map_err(|e| storage("open a namespace of the install", e))?;
            #[cfg(test)]
            if let Some(hook) = BEFORE_NAMESPACE.lock().as_mut() {
                hook(source.id())?;
            }
            if let Some(stood) = stood {
                target
                    .bind_idle_trees(stood)
                    .map_err(|e| storage("bind a closed namespace's trees", e))?;
            }
            // The sender's inventory names the copies of the index of the
            // namespace this member serves; another namespace's copies stay
            // unknown here, so each is checked before it serves.
            let inventory = if Some(source.id()) == serves {
                received.index_inventory()
            } else {
                None
            };
            total_written += target
                .install_raft_image(
                    &partitions,
                    source.rows(),
                    next,
                    payload,
                    &ahead_of(&target, &partitions),
                    inventory,
                )
                .map_err(|e| storage("install the snapshot's partitions", e))?;
            let source_tables = source
                .columnar_tables()
                .map_err(|e| storage("read the snapshot's columnar tables", e))?;
            tables += install_tables(&target, Some(source_tables), |table| {
                let ahead = received.table_position(source.id(), table);
                Some(ahead.map_or((next, payload), |at| (at.next, at.payload.as_slice())))
            })?;
        }
        // Each install above bound the trees it replaced: every table, and
        // every partition but the consensus log's, which the snapshot carries
        // no rows of. That tree is bound last: a crash before leaves it at
        // its own record, below the snapshot, and the install is taken again.
        deployment
            .bind_raft_log_tree(next, payload)
            .map_err(|e| storage("bind the consensus log's tree to the snapshot", e))?;
        engine.note_field_dictionary_change();
        deployment
            .serve_replaced_trees(next)
            .map_err(|e| storage("serve the snapshot's views", e))?;
        finish(deployment);
        tracing::info!(
            total_written,
            tables,
            namespaces = sources.len(),
            next,
            open_ms = opened.as_secs_f64() * 1e3,
            install_ms = (started.elapsed() - opened).as_secs_f64() * 1e3,
            "snapshot installed"
        );
        Ok(())
    })
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The snapshot checksum: FNV-1a 64. Fixed by the format, which released
/// builds already wrote; a stronger hash would be a new format version.
fn fnv1a_64(data: &[u8]) -> u64 {
    fnv1a_fold(FNV_OFFSET, data)
}

fn fnv1a_fold(mut hash: u64, data: &[u8]) -> u64 {
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Hands `inner`'s bytes through, folding each into the snapshot checksum.
struct HashingReader<'a, R> {
    inner: &'a mut R,
    hash: u64,
}

impl<R: IoRead> IoRead for HashingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hash = fnv1a_fold(self.hash, &buf[..n]);
        Ok(n)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

//! Property type system: Value enum covering all 12 property types.
//!
//! Every property stored on nodes or edges uses this unified type system.
//! Types are declared in schema and enforced at write time.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::budget::{Meter, Unmetered, in_batches};

/// Distance metric for vector properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorMetric {
    Cosine,
    L2,
    DotProduct,
    L1,
}

impl VectorMetric {
    /// The name an index's options give the metric.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2 => "l2",
            Self::DotProduct => "dot",
            Self::L1 => "l1",
        }
    }
}

/// Vector MVCC consistency mode.
///
/// Controls how vector search interacts with snapshot isolation.
/// HNSW indexes are in-memory structures representing the current state
/// (not versioned). These modes control visibility filtering of results.
///
/// Configurable per session (`SET vector_consistency = '...'`) or per query
/// via hint syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorConsistencyMode {
    /// No visibility filter. HNSW returns latest state regardless of
    /// transaction `start_ts`. Fastest, best recall. Use for real-time
    /// recommendations and search where strict transactional consistency
    /// is not required.
    #[default]
    Current,

    /// HNSW search + post-filter: discard candidates invisible at `start_ts`.
    /// Overfetch by `overfetch_factor` (default 1.2), then filter. If
    /// remaining < K, expand ef_search and retry (max 3 rounds).
    /// ~99.9% recall, +5-10% latency. Use for transactional consistency.
    Snapshot,

    /// Brute-force scan with MVCC filter (no HNSW). 100% recall,
    /// 10-100x slower. Use for audit, correctness-critical queries,
    /// or small datasets where recall must be perfect.
    Exact,
}

impl VectorConsistencyMode {
    /// Parse from string (case-insensitive).
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "current" => Some(Self::Current),
            "snapshot" => Some(Self::Snapshot),
            "exact" => Some(Self::Exact),
            _ => None,
        }
    }

    /// String representation for EXPLAIN output.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Snapshot => "snapshot",
            Self::Exact => "exact",
        }
    }
}

/// Statistics from snapshot-mode vector search for EXPLAIN output.
#[derive(Debug, Clone, Default)]
pub struct VectorMvccStats {
    /// Total candidates fetched from HNSW (including overfetch).
    pub candidates_fetched: usize,
    /// Candidates that passed MVCC visibility check.
    pub candidates_visible: usize,
    /// Candidates filtered out (invisible at snapshot_ts).
    pub candidates_filtered: usize,
    /// Number of expansion rounds needed to fill K results.
    pub expansion_rounds: usize,
    /// Overfetch factor used (default 1.2).
    pub overfetch_factor: f64,
}

/// Geographic value (S2-based geometry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GeoValue {
    /// A point with latitude and longitude (WGS84).
    Point { lat: f64, lon: f64 },
    // Polygon, LineString, etc. will be added as needed.
}

/// A property value that can be stored on nodes or edges.
///
/// Covers all 12 types from the architecture:
/// STRING, INT, FLOAT, BOOL, TIMESTAMP, VECTOR, BLOB,
/// ARRAY, MAP, GEO, BINARY, NULL.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Value {
    /// Explicit null.
    Null,

    /// Boolean value.
    Bool(bool),

    /// 64-bit signed integer.
    Int(i64),

    /// 64-bit IEEE 754 float.
    Float(f64),

    /// UTF-8 string.
    String(String),

    /// Unix timestamp in microseconds (i64).
    Timestamp(i64),

    /// Vector of f32 values (dimensions declared in schema).
    Vector(Vec<f32>),

    /// Reference to BlobStore chunks (SHA-256 content-addressed).
    /// Stored as the serialized `BlobRef` bytes.
    Blob(Vec<u8>),

    /// Homogeneous typed array.
    Array(Vec<Value>),

    /// String-keyed map.
    Map(BTreeMap<String, Value>),

    /// Geographic value (S2-based).
    Geo(GeoValue),

    /// Opaque binary data.
    Binary(Vec<u8>),

    /// Arbitrary nested document (recursive map/array, any depth).
    /// No schema type validation — accepts any MessagePack structure.
    /// Used for semi-structured data that doesn't fit a flat property model.
    /// Serialized size is capped at [`Value::DOCUMENT_MAX_SIZE`] (4 MiB).
    Document(rmpv::Value),

    /// Multi-vector value: ordered list of per-token f32 vectors with
    /// identical dimensionality. Backs late-interaction retrieval models
    /// (ColBERT v2, MaxSim) where a document is represented by several
    /// token-level embeddings instead of a single pooled vector.
    ///
    /// Construction-time invariant: every row must have the same length.
    /// Use [`Value::try_multi_vector`] to enforce this.
    MultiVector(Vec<Vec<f32>>),

    /// A graph path: the alternating node/relationship sequence produced by
    /// `shortestPath(...)` and variable-length `MATCH p = (a)-[*]->(b)`.
    /// `length(p)` is the relationship count; `nodes(p)` / `relationships(p)`
    /// project the two sequences. Maps to the Bolt Path structure on the wire.
    Path(PathValue),
}

/// One relationship hop inside a [`PathValue`]: which stored relationship it
/// crossed, by type, endpoint node ids (raw
/// [`NodeId`](crate::graph::node::NodeId) values) and, for a type that keeps
/// several of them between one pair, the discriminator. Its properties are
/// not carried.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PathRel {
    /// Relationship type (edge label).
    pub edge_type: String,
    /// Source node id (raw).
    pub source: u64,
    /// Target node id (raw).
    pub target: u64,
    /// The value that tells this relationship from the others of its type
    /// between the same pair. `None` when the type is not identified by one;
    /// an empty value is a value, not its absence.
    pub discriminator: Option<Value>,
}

impl PathRel {
    /// [`Value::equals_metered`] for one hop.
    fn equals_metered<M: Meter>(&self, other: &Self, meter: &mut M) -> Result<bool, M::Stop> {
        meter.work(1)?;
        // Every field is named, so that a new one is compared too.
        let Self {
            edge_type,
            source,
            target,
            discriminator,
        } = self;
        if *source != other.source || *target != other.target || *edge_type != other.edge_type {
            return Ok(false);
        }
        match (discriminator, &other.discriminator) {
            (Some(one), Some(other)) => one.equals_metered(other, meter),
            (one, other) => Ok(one.is_none() && other.is_none()),
        }
    }
}

/// A graph path as an alternating node/relationship sequence.
///
/// Invariant: `nodes.len() == rels.len() + 1` for a non-empty path; a
/// zero-length path is a single node with no relationships. The `i`-th
/// relationship connects `nodes[i]` to `nodes[i + 1]` (following the traversal
/// direction). `length(p)` is `rels.len()`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PathValue {
    /// Ordered node ids along the path (raw [`NodeId`](crate::graph::node::NodeId)
    /// values), start to end.
    pub nodes: Vec<u64>,
    /// Ordered relationship hops, one fewer than `nodes` on a non-empty path.
    pub rels: Vec<PathRel>,
}

/// What the nodes of a [`Value::Map`] or a row of `len` entries take at most,
/// the places of its keys and values among them
/// ([`tree_bytes`](crate::budget::tree_bytes)).
pub const fn map_nodes_bytes(len: usize) -> u64 {
    crate::budget::tree_bytes::<String, Value>(len)
}

/// How many values of a list are counted at once: as many as a query checks
/// whether it is stopped after.
const WORK_BATCH: usize = crate::budget::CHECK_EVERY as usize;

/// What an allocation holds: all the room it has, or, in a copy of it, only
/// what is in use.
fn room<const SPARE: bool>(capacity: usize, len: usize) -> u64 {
    (if SPARE { capacity } else { len }) as u64
}

/// [`Value::held_bytes`] for a nested document value, or what a copy of it
/// takes (see [`room`]). Each value in it is a unit of work of `meter`.
fn document_bytes<const SPARE: bool, M: Meter>(
    doc: &rmpv::Value,
    meter: &mut M,
) -> Result<u64, M::Stop> {
    let inline = core::mem::size_of::<rmpv::Value>() as u64;
    meter.work(1)?;
    Ok(inline
        + match doc {
            rmpv::Value::String(s) => s.as_bytes().len() as u64,
            rmpv::Value::Binary(b) | rmpv::Value::Ext(_, b) => room::<SPARE>(b.capacity(), b.len()),
            // Each entry counts its own slot; the slots without one are here.
            rmpv::Value::Array(items) => {
                let mut bytes =
                    (room::<SPARE>(items.capacity(), items.len()) - items.len() as u64) * inline;
                for item in items {
                    bytes += document_bytes::<SPARE, M>(item, meter)?;
                }
                bytes
            }
            rmpv::Value::Map(entries) => {
                let mut bytes = (room::<SPARE>(entries.capacity(), entries.len())
                    - entries.len() as u64)
                    * (2 * inline);
                for (k, v) in entries {
                    bytes += document_bytes::<SPARE, M>(k, meter)?;
                    bytes += document_bytes::<SPARE, M>(v, meter)?;
                }
                bytes
            }
            rmpv::Value::Nil
            | rmpv::Value::Boolean(_)
            | rmpv::Value::Integer(_)
            | rmpv::Value::F32(_)
            | rmpv::Value::F64(_) => 0,
        })
}

/// [`Value::copied_bytes`] of a document made of `doc`, before it is copied.
pub fn document_copied_bytes(doc: &rmpv::Value) -> u64 {
    let Ok(bytes) = document_copied_bytes_metered(doc, &mut Unmetered);
    bytes
}

/// [`document_copied_bytes`] for a query, each value in `doc` a unit of work
/// of `meter`: measuring a large one ends where the query is stopped, before
/// any of it is copied.
///
/// # Errors
///
/// What `meter` stopped with.
pub fn document_copied_bytes_metered<M: Meter>(
    doc: &rmpv::Value,
    meter: &mut M,
) -> Result<u64, M::Stop> {
    document_bytes::<false, M>(doc, meter)
}

/// A copy of `doc` for a query, which takes what
/// [`document_copied_bytes_metered`] measured. Each value copied is a unit of
/// work of `meter`: copying a large one ends where the query is stopped, and
/// what was copied by then is given back.
///
/// # Errors
///
/// What `meter` stopped with.
pub fn document_copied<M: Meter>(doc: &rmpv::Value, meter: &mut M) -> Result<rmpv::Value, M::Stop> {
    meter.work(1)?;
    Ok(match doc {
        rmpv::Value::Array(items) => {
            let mut copied = Vec::with_capacity(items.len());
            for item in items {
                copied.push(document_copied(item, meter)?);
            }
            rmpv::Value::Array(copied)
        }
        rmpv::Value::Map(entries) => {
            let mut copied = Vec::with_capacity(entries.len());
            for (key, value) in entries {
                copied.push((document_copied(key, meter)?, document_copied(value, meter)?));
            }
            rmpv::Value::Map(copied)
        }
        plain => plain.clone(),
    })
}

/// Memory the document `doc` holds, its own size and its room to spare
/// included. For a query each value in it is a unit of work of `meter`.
///
/// # Errors
///
/// What `meter` stopped with.
pub fn document_held_bytes<M: Meter>(doc: &rmpv::Value, meter: &mut M) -> Result<u64, M::Stop> {
    document_bytes::<true, M>(doc, meter)
}

/// Extract an owned f32 vector from a [`Value`], accepting both the native
/// [`Value::Vector`] and a numeric [`Value::Array`] of `Float`/`Int` elements
/// (the shape a Cypher array literal like `[1.0, 0.0]` parses to). Returns
/// `None` for any other variant or an empty array. Canonical vector coercion
/// shared by index build/backfill, the write path, and extension handlers.
pub fn try_extract_vector(val: &Value) -> Option<Vec<f32>> {
    match val {
        Value::Vector(v) => Some(v.clone()),
        Value::Array(arr) => {
            let mut vec = Vec::with_capacity(arr.len());
            for item in arr {
                match item {
                    Value::Float(f) => vec.push(*f as f32),
                    Value::Int(i) => vec.push(*i as f32),
                    _ => return None,
                }
            }
            if vec.is_empty() { None } else { Some(vec) }
        }
        _ => None,
    }
}

/// The bits equal floats share: `0.0 == -0.0`, and every other equal pair
/// already has equal bits.
fn f64_bits(x: f64) -> u64 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

fn f32_bits(x: f32) -> u32 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

/// Whether two lists are equal, their items compared in order by `same` until
/// a pair differs or `same` is stopped.
fn same_items<T, E>(
    one: &[T],
    other: &[T],
    mut same: impl FnMut(&T, &T) -> Result<bool, E>,
) -> Result<bool, E> {
    if one.len() != other.len() {
        return Ok(false);
    }
    for (one, other) in one.iter().zip(other) {
        if !same(one, other)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// [`Value::equals_metered`] for a list of plain numbers, each a unit of work,
/// compared and counted a batch at a time.
fn same_numbers<T: PartialEq, M: Meter>(
    one: &[T],
    other: &[T],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    if one.len() != other.len() {
        return Ok(false);
    }
    for (one, other) in one.chunks(WORK_BATCH).zip(other.chunks(WORK_BATCH)) {
        meter.work(one.len() as u64)?;
        if one != other {
            return Ok(false);
        }
    }
    Ok(true)
}

/// [`Value::equals_metered`] for a nested document.
fn document_equals<M: Meter>(
    one: &rmpv::Value,
    other: &rmpv::Value,
    meter: &mut M,
) -> Result<bool, M::Stop> {
    meter.work(1)?;
    match (one, other) {
        (rmpv::Value::Array(one), rmpv::Value::Array(other)) => {
            same_items(one, other, |one, other| document_equals(one, other, meter))
        }
        (rmpv::Value::Map(one), rmpv::Value::Map(other)) => {
            same_items(one, other, |(key, one), (named, other)| {
                Ok(document_equals(key, named, meter)? && document_equals(one, other, meter)?)
            })
        }
        _ => Ok(one == other),
    }
}

/// [`Value::hash_equal`] for a nested document: documents equal under `==`
/// feed the same bytes.
fn hash_document<H: core::hash::Hasher, M: Meter>(
    doc: &rmpv::Value,
    state: &mut H,
    meter: &mut M,
) -> Result<(), M::Stop> {
    use core::hash::Hash as _;
    meter.work(1)?;
    core::mem::discriminant(doc).hash(state);
    match doc {
        rmpv::Value::Nil => {}
        rmpv::Value::Boolean(b) => state.write_u8(u8::from(*b)),
        // Equal integers have equal values, whichever form holds them.
        rmpv::Value::Integer(i) => match (i.as_u64(), i.as_i64()) {
            (Some(u), _) => state.write_u64(u),
            (None, Some(n)) => state.write_i64(n),
            (None, None) => {}
        },
        rmpv::Value::F32(x) => state.write_u32(f32_bits(*x)),
        rmpv::Value::F64(x) => state.write_u64(f64_bits(*x)),
        rmpv::Value::String(s) => s.as_bytes().hash(state),
        rmpv::Value::Binary(b) => b.hash(state),
        rmpv::Value::Array(items) => {
            state.write_usize(items.len());
            for item in items {
                hash_document(item, state, meter)?;
            }
        }
        rmpv::Value::Map(entries) => {
            state.write_usize(entries.len());
            for (key, value) in entries {
                hash_document(key, state, meter)?;
                hash_document(value, state, meter)?;
            }
        }
        rmpv::Value::Ext(kind, bytes) => {
            state.write_i8(*kind);
            bytes.hash(state);
        }
    }
    Ok(())
}

impl Value {
    /// Whether the two are equal, exactly as `==` finds them, for a query:
    /// each value in them compared, each row and number of vectors, and each
    /// node of a path, is a unit of work of `meter`, so comparing two large
    /// ones ends where the query is stopped.
    ///
    /// # Errors
    ///
    /// What `meter` stops the comparison with.
    pub fn equals_metered<M: Meter>(&self, other: &Self, meter: &mut M) -> Result<bool, M::Stop> {
        meter.work(1)?;
        match (self, other) {
            (Self::Array(one), Self::Array(other)) => {
                same_items(one, other, |one, other| one.equals_metered(other, meter))
            }
            (Self::Map(one), Self::Map(other)) => {
                if one.len() != other.len() {
                    return Ok(false);
                }
                for ((key, one), (named, other)) in one.iter().zip(other) {
                    if key != named || !one.equals_metered(other, meter)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::Document(one), Self::Document(other)) => document_equals(one, other, meter),
            (Self::Vector(one), Self::Vector(other)) => same_numbers(one, other, meter),
            (Self::MultiVector(one), Self::MultiVector(other)) => {
                same_items(one, other, |one, other| {
                    // A row is counted beside its numbers: it may have none.
                    meter.work(1)?;
                    same_numbers(one, other, meter)
                })
            }
            (Self::Path(one), Self::Path(other)) => {
                Ok(same_numbers(&one.nodes, &other.nodes, meter)?
                    && same_items(&one.rels, &other.rels, |one, other| {
                        one.equals_metered(other, meter)
                    })?)
            }
            _ => Ok(self == other),
        }
    }

    /// Feeds `state` so that values equal under `==` feed it the same bytes:
    /// the hash an exact deduplication buckets by before comparing. Zero
    /// floats of either sign feed one value. Work is counted by `meter` as
    /// [`Self::equals_metered`] counts it.
    ///
    /// # Errors
    ///
    /// What `meter` stops the hashing with: `state` is then of no use.
    pub fn hash_equal<H: core::hash::Hasher, M: Meter>(
        &self,
        state: &mut H,
        meter: &mut M,
    ) -> Result<(), M::Stop> {
        use core::hash::Hash as _;
        meter.work(1)?;
        core::mem::discriminant(self).hash(state);
        match self {
            Self::Null => {}
            Self::Geo(GeoValue::Point { lat, lon }) => {
                state.write_u64(f64_bits(*lat));
                state.write_u64(f64_bits(*lon));
            }
            Self::Document(doc) => hash_document(doc, state, meter)?,
            Self::Path(path) => {
                state.write_usize(path.nodes.len());
                in_batches(&path.nodes, meter, |nodes| {
                    nodes.iter().for_each(|&node| state.write_u64(node));
                })?;
                state.write_usize(path.rels.len());
                for rel in &path.rels {
                    meter.work(1)?;
                    rel.edge_type.hash(state);
                    state.write_u64(rel.source);
                    state.write_u64(rel.target);
                    state.write_u8(u8::from(rel.discriminator.is_some()));
                    if let Some(discriminator) = &rel.discriminator {
                        discriminator.hash_equal(state, meter)?;
                    }
                }
            }
            Self::Bool(b) => state.write_u8(u8::from(*b)),
            Self::Int(i) | Self::Timestamp(i) => state.write_i64(*i),
            Self::Float(f) => state.write_u64(f64_bits(*f)),
            Self::String(s) => s.hash(state),
            Self::Vector(v) => {
                state.write_usize(v.len());
                in_batches(v, meter, |numbers| {
                    numbers.iter().for_each(|x| state.write_u32(f32_bits(*x)));
                })?;
            }
            Self::Blob(b) | Self::Binary(b) => b.hash(state),
            Self::Array(items) => {
                state.write_usize(items.len());
                for item in items {
                    item.hash_equal(state, meter)?;
                }
            }
            Self::Map(entries) => {
                state.write_usize(entries.len());
                for (key, value) in entries {
                    key.hash(state);
                    value.hash_equal(state, meter)?;
                }
            }
            Self::MultiVector(rows) => {
                state.write_usize(rows.len());
                for row in rows {
                    // Counted beside its numbers: it may have none.
                    meter.work(1)?;
                    state.write_usize(row.len());
                    in_batches(row, meter, |numbers| {
                        numbers.iter().for_each(|x| state.write_u32(f32_bits(*x)));
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Memory this value holds: its own size plus the capacity it allocated,
    /// counted through nested lists, maps and documents. What a query budget
    /// charges for keeping it. A map counts the nodes of its tree whole,
    /// as [`map_nodes_bytes`] bounds them.
    pub fn held_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64 + self.allocated::<true>()
    }

    /// Memory this value holds beside itself: [`Self::held_bytes`] without the
    /// place it is in.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated::<true>()
    }

    /// Memory a copy of this value allocates beside the copy itself: a copy
    /// has no room to spare. What a query budget charges before making one.
    pub fn copied_bytes(&self) -> u64 {
        self.allocated::<false>()
    }

    /// [`Self::allocated_bytes`] for a query, what is in a list, a map or a
    /// document counted as work of `meter`: measuring a large one ends where
    /// the query is stopped.
    ///
    /// # Errors
    ///
    /// What `meter` stopped with.
    pub fn allocated_bytes_metered<M: Meter>(&self, meter: &mut M) -> Result<u64, M::Stop> {
        self.measured::<true, M>(meter)
    }

    /// [`Self::copied_bytes`] for a query, counted as
    /// [`Self::allocated_bytes_metered`] counts.
    ///
    /// # Errors
    ///
    /// What `meter` stopped with.
    pub fn copied_bytes_metered<M: Meter>(&self, meter: &mut M) -> Result<u64, M::Stop> {
        self.measured::<false, M>(meter)
    }

    /// A copy of this value for a query, which takes what
    /// [`Self::copied_bytes_metered`] measured and is counted alike: copying a
    /// large one ends where the query is stopped, and what was copied by then
    /// is given back.
    ///
    /// # Errors
    ///
    /// What `meter` stopped with.
    pub fn copied_metered<M: Meter>(&self, meter: &mut M) -> Result<Self, M::Stop> {
        Ok(match self {
            Self::Array(items) => {
                let mut copied = Vec::with_capacity(items.len());
                for items in items.chunks(WORK_BATCH) {
                    meter.work(items.len() as u64)?;
                    for item in items {
                        copied.push(item.copied_metered(meter)?);
                    }
                }
                Self::Array(copied)
            }
            Self::Map(entries) => {
                let mut copied = BTreeMap::new();
                for (key, value) in entries {
                    meter.work(1)?;
                    copied.insert(key.clone(), value.copied_metered(meter)?);
                }
                Self::Map(copied)
            }
            Self::Document(doc) => Self::Document(document_copied(doc, meter)?),
            plain => plain.clone(),
        })
    }

    /// What this value allocates, or a copy of it would (see [`room`]).
    fn allocated<const SPARE: bool>(&self) -> u64 {
        let Ok(bytes) = self.measured::<SPARE, _>(&mut Unmetered);
        bytes
    }

    /// [`Self::allocated`], each value in a list, a map or a document a unit
    /// of work of `meter`; a value of its own is none.
    fn measured<const SPARE: bool, M: Meter>(&self, meter: &mut M) -> Result<u64, M::Stop> {
        const FLOAT: u64 = core::mem::size_of::<f32>() as u64;
        const SLOT: u64 = core::mem::size_of::<Value>() as u64;
        const ROW: u64 = core::mem::size_of::<Vec<f32>>() as u64;
        // Each term is a size or capacity of memory that exists, so the sums
        // stay far below u64::MAX.
        Ok(match self {
            Self::Null
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Float(_)
            | Self::Timestamp(_)
            | Self::Geo(_) => 0,
            Self::String(s) => room::<SPARE>(s.capacity(), s.len()),
            Self::Vector(v) => room::<SPARE>(v.capacity(), v.len()) * FLOAT,
            Self::Blob(b) | Self::Binary(b) => room::<SPARE>(b.capacity(), b.len()),
            Self::Array(items) => {
                let mut bytes = room::<SPARE>(items.capacity(), items.len()) * SLOT;
                for items in items.chunks(WORK_BATCH) {
                    meter.work(items.len() as u64)?;
                    for item in items {
                        bytes += item.measured::<SPARE, M>(meter)?;
                    }
                }
                bytes
            }
            // A copy takes no more nodes than are counted for its original.
            Self::Map(entries) => {
                let mut bytes = map_nodes_bytes(entries.len());
                for (k, v) in entries {
                    meter.work(1)?;
                    bytes += room::<SPARE>(k.capacity(), k.len());
                    bytes += v.measured::<SPARE, M>(meter)?;
                }
                bytes
            }
            Self::Document(doc) => document_bytes::<SPARE, M>(doc, meter)?,
            Self::MultiVector(rows) => {
                room::<SPARE>(rows.capacity(), rows.len()) * ROW
                    + rows
                        .iter()
                        .map(|r| room::<SPARE>(r.capacity(), r.len()) * FLOAT)
                        .sum::<u64>()
            }
            Self::Path(path) => {
                room::<SPARE>(path.nodes.capacity(), path.nodes.len())
                    * core::mem::size_of::<u64>() as u64
                    + room::<SPARE>(path.rels.capacity(), path.rels.len())
                        * core::mem::size_of::<PathRel>() as u64
                    + path
                        .rels
                        .iter()
                        .map(|r| {
                            // The discriminator itself is in the slot.
                            room::<SPARE>(r.edge_type.capacity(), r.edge_type.len())
                                + r.discriminator.as_ref().map_or(0, Self::allocated::<SPARE>)
                        })
                        .sum::<u64>()
            }
        })
    }

    /// Returns the type name as a static string.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "NULL",
            Self::Bool(_) => "BOOL",
            Self::Int(_) => "INT",
            Self::Float(_) => "FLOAT",
            Self::String(_) => "STRING",
            Self::Timestamp(_) => "TIMESTAMP",
            Self::Vector(_) => "VECTOR",
            Self::Blob(_) => "BLOB",
            Self::Array(_) => "ARRAY",
            Self::Map(_) => "MAP",
            Self::Geo(_) => "GEO",
            Self::Binary(_) => "BINARY",
            Self::Document(_) => "DOCUMENT",
            Self::MultiVector(_) => "MULTIVECTOR",
            Self::Path(_) => "PATH",
        }
    }

    /// Convert to `rmpv::Value` for use in DocDelta merge operands.
    pub fn to_rmpv(&self) -> rmpv::Value {
        match self {
            Self::Null => rmpv::Value::Nil,
            Self::Bool(b) => rmpv::Value::Boolean(*b),
            Self::Int(i) => rmpv::Value::Integer((*i).into()),
            Self::Float(f) => rmpv::Value::F64(*f),
            Self::String(s) => rmpv::Value::String(s.clone().into()),
            Self::Timestamp(t) => rmpv::Value::Integer((*t).into()),
            Self::Vector(v) => {
                rmpv::Value::Array(v.iter().map(|f| rmpv::Value::F64(*f as f64)).collect())
            }
            Self::Blob(b) => rmpv::Value::Binary(b.clone()),
            Self::Binary(b) => rmpv::Value::Binary(b.clone()),
            Self::Array(arr) => rmpv::Value::Array(arr.iter().map(Self::to_rmpv).collect()),
            Self::Map(map) => {
                // Collected, a short map would take room for more entries.
                let mut entries = Vec::with_capacity(map.len());
                entries.extend(
                    map.iter()
                        .map(|(k, v)| (rmpv::Value::String(k.clone().into()), v.to_rmpv())),
                );
                rmpv::Value::Map(entries)
            }
            Self::Geo(g) => match g {
                GeoValue::Point { lat, lon } => rmpv::Value::Map(vec![
                    (
                        rmpv::Value::String("latitude".into()),
                        rmpv::Value::F64(*lat),
                    ),
                    (
                        rmpv::Value::String("longitude".into()),
                        rmpv::Value::F64(*lon),
                    ),
                ]),
            },
            Self::Document(v) => v.clone(),
            Self::MultiVector(rows) => rmpv::Value::Array(
                rows.iter()
                    .map(|row| {
                        rmpv::Value::Array(
                            row.iter().map(|f| rmpv::Value::F64(*f as f64)).collect(),
                        )
                    })
                    .collect(),
            ),
            Self::Path(p) => {
                let nodes = rmpv::Value::Array(
                    p.nodes
                        .iter()
                        .map(|n| rmpv::Value::Integer((*n).into()))
                        .collect(),
                );
                let rels = rmpv::Value::Array(
                    p.rels
                        .iter()
                        .map(|r| {
                            let mut rel =
                                Vec::with_capacity(3 + usize::from(r.discriminator.is_some()));
                            rel.extend([
                                (
                                    rmpv::Value::String("type".into()),
                                    rmpv::Value::String(r.edge_type.clone().into()),
                                ),
                                (
                                    rmpv::Value::String("source".into()),
                                    rmpv::Value::Integer(r.source.into()),
                                ),
                                (
                                    rmpv::Value::String("target".into()),
                                    rmpv::Value::Integer(r.target.into()),
                                ),
                            ]);
                            if let Some(discriminator) = &r.discriminator {
                                rel.push((
                                    rmpv::Value::String("discriminator".into()),
                                    discriminator.to_rmpv(),
                                ));
                            }
                            rmpv::Value::Map(rel)
                        })
                        .collect(),
                );
                rmpv::Value::Map(vec![
                    (rmpv::Value::String("nodes".into()), nodes),
                    (rmpv::Value::String("rels".into()), rels),
                ])
            }
        }
    }

    /// Whether two values are the same value. A document compares with a
    /// document, a map or a list by content: the fields of a map by name,
    /// in whatever order either side holds them, a list by position. Two lists
    /// compare by position and two maps by name, the values in them by these
    /// same rules. Every other pair compares as `==` does.
    pub fn same_value(&self, other: &Self) -> bool {
        self.same_value_under::<&str>(other, &[])
    }

    /// [`Self::same_value`] for a document whose lists at `sets`, each a
    /// path of fields below it, hold unordered members: such a list is the
    /// same as another holding the same members in any order.
    pub fn same_value_under<S: AsRef<str>>(&self, other: &Self, sets: &[&[S]]) -> bool {
        let Ok(same) = self.same_value_metered(other, sets, &mut Unmetered);
        same
    }

    /// [`Self::same_value_under`] for a query: `meter` counts what is compared
    /// and pays for what that allocates before it does, a map or a list as a
    /// document included. A document is compared where it is. None of it is
    /// held when this returns.
    ///
    /// # Errors
    ///
    /// What `meter` stopped the comparison with.
    pub fn same_value_metered<S: AsRef<str>, M: Meter>(
        &self,
        other: &Self,
        sets: &[&[S]],
        meter: &mut M,
    ) -> Result<bool, M::Stop> {
        if !self.compares_as_document(other, sets) {
            return self.same_members_metered(other, meter);
        }
        let before = meter.held();
        let content = self.document_content_metered(meter)?;
        let same = match (content, other.document_content_metered(meter)?) {
            (Some(a), Some(b)) => crate::schema::members::same_document(&a, &b, sets, meter)?,
            _ => self == other,
        };
        meter.settle(before, 0)?;
        Ok(same)
    }

    /// Whether comparing this with `other` under `sets` goes by the content of
    /// documents: two lists or two maps nothing is declared in are compared
    /// where they are, member by member.
    pub fn compares_as_document<S: AsRef<str>>(&self, other: &Self, sets: &[&[S]]) -> bool {
        let document = |v: &Self| matches!(v, Self::Document(_));
        let structured = |v: &Self| matches!(v, Self::Document(_) | Self::Map(_) | Self::Array(_));
        structured(self)
            && structured(other)
            && (document(self) || document(other) || !sets.is_empty())
    }

    /// Whether two lists or two maps hold the same values
    /// ([`Self::same_value`]) in the same places, each pair of them a unit of
    /// work of `meter`. What is declared of a property reaches none of them:
    /// a list or a map made of its value is another value. Any other pair is
    /// compared as it is, with nothing counted.
    fn same_members_metered<M: Meter>(&self, other: &Self, meter: &mut M) -> Result<bool, M::Stop> {
        const NOTHING_DECLARED: &[&[&str]] = &[];
        match (self, other) {
            (Self::Array(left), Self::Array(right)) => {
                if left.len() != right.len() {
                    return Ok(false);
                }
                for (l, r) in left.iter().zip(right) {
                    meter.work(1)?;
                    if !l.same_value_metered(r, NOTHING_DECLARED, meter)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::Map(left), Self::Map(right)) => {
                if left.len() != right.len() {
                    return Ok(false);
                }
                for ((l_key, l), (r_key, r)) in left.iter().zip(right) {
                    meter.work(1)?;
                    if l_key != r_key || !l.same_value_metered(r, NOTHING_DECLARED, meter)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(self == other),
        }
    }

    /// [`Self::document_content`] for a query: `meter` counts the values of a
    /// map or a list and pays for the document made of it, before it is made.
    ///
    /// # Errors
    ///
    /// What `meter` stopped with.
    pub fn document_content_metered<M: Meter>(
        &self,
        meter: &mut M,
    ) -> Result<Option<std::borrow::Cow<'_, rmpv::Value>>, M::Stop> {
        if let Self::Map(_) | Self::Array(_) = self {
            let bytes = self.rmpv_bytes_metered(meter)?;
            meter.scratch(bytes)?;
        }
        Ok(self.document_content())
    }

    /// What a document compares with by content: the document itself, or
    /// the one a map or a list is stored as. `None` for any other value.
    pub fn document_content(&self) -> Option<std::borrow::Cow<'_, rmpv::Value>> {
        use std::borrow::Cow;
        match self {
            Self::Document(inner) => Some(Cow::Borrowed(inner)),
            Self::Map(_) | Self::Array(_) => Some(Cow::Owned(self.to_rmpv())),
            _ => None,
        }
    }

    /// Whether this is a document holding a map whose keys are all strings:
    /// the stored form of a map.
    pub fn is_map_document(&self) -> bool {
        matches!(
            self,
            Self::Document(rmpv::Value::Map(fields)) if fields.iter().all(|(key, _)| key.is_str())
        )
    }

    /// Convert `Value::Map` to `Value::Document` for storage as nested document.
    ///
    /// Map literals in Cypher (`{key: 'value'}`) evaluate to `Value::Map`,
    /// but when stored as node properties they should be `Value::Document`
    /// to support full dot-notation traversal and merge operators.
    ///
    /// Non-Map values are returned unchanged.
    pub fn map_to_document(self) -> Self {
        if matches!(self, Self::Map(_)) {
            let rmpv = self.to_rmpv();
            Self::Document(rmpv)
        } else {
            self
        }
    }

    /// A copy of this value as a property stores it, a map as the document
    /// [`Self::map_to_document`] makes of it: read from the map itself, which
    /// is not copied beside it.
    pub fn stored_copy(&self) -> Self {
        match self {
            Self::Map(_) => Self::Document(self.to_rmpv()),
            value => value.clone(),
        }
    }

    /// Memory [`Self::stored_copy`] allocates beside the copy itself. What a
    /// query budget charges before making one.
    pub fn stored_copy_bytes(&self) -> u64 {
        match self {
            Self::Map(_) => self.rmpv_bytes(),
            value => value.copied_bytes(),
        }
    }

    /// [`Self::to_rmpv`] of a value that is not needed after: a text, a
    /// binary or a document is moved, not copied.
    pub fn into_rmpv(self) -> rmpv::Value {
        match self {
            Self::String(text) => rmpv::Value::String(text.into()),
            Self::Blob(bytes) | Self::Binary(bytes) => rmpv::Value::Binary(bytes),
            Self::Document(document) => document,
            value => value.to_rmpv(),
        }
    }

    /// Memory [`Self::into_rmpv`] allocates beside the slot of its result.
    pub fn into_rmpv_bytes(&self) -> u64 {
        match self {
            Self::String(_) | Self::Blob(_) | Self::Binary(_) | Self::Document(_) => 0,
            // The slot is part of what every form takes.
            value => value.rmpv_bytes() - core::mem::size_of::<rmpv::Value>() as u64,
        }
    }

    /// Memory [`Self::to_rmpv`] makes, the value's own size included: every
    /// number of a vector takes a whole [`rmpv::Value`] there.
    pub fn rmpv_bytes(&self) -> u64 {
        let Ok(bytes) = self.rmpv_bytes_metered(&mut Unmetered);
        bytes
    }

    /// [`Self::rmpv_bytes`] for a query, each value of the document a unit of
    /// work of `meter`: measuring a large one ends where the query is
    /// stopped, before any of it is made.
    ///
    /// # Errors
    ///
    /// What `meter` stopped with.
    pub fn rmpv_bytes_metered<M: Meter>(&self, meter: &mut M) -> Result<u64, M::Stop> {
        const SLOT: usize = core::mem::size_of::<rmpv::Value>();
        // A key or a text beside its slot.
        let named = |name: &str| (SLOT + name.len()) as u64;
        // Numbers of a list, the list's own slot beside them.
        let numbers = |count: usize| (SLOT * (1 + count)) as u64;
        meter.work(1)?;
        Ok(match self {
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::Timestamp(_) => {
                SLOT as u64
            }
            Self::String(s) => named(s),
            Self::Vector(v) => {
                meter.work(v.len() as u64)?;
                numbers(v.len())
            }
            Self::Blob(b) | Self::Binary(b) => (SLOT + b.len()) as u64,
            Self::Array(items) => {
                let mut bytes = SLOT as u64;
                for item in items {
                    bytes += item.rmpv_bytes_metered(meter)?;
                }
                bytes
            }
            Self::Map(entries) => {
                let mut bytes = SLOT as u64;
                for (key, value) in entries {
                    bytes += named(key) + value.rmpv_bytes_metered(meter)?;
                }
                bytes
            }
            Self::Geo(GeoValue::Point { .. }) => {
                named("latitude") + named("longitude") + numbers(2)
            }
            Self::Document(doc) => document_copied_bytes_metered(doc, meter)?,
            Self::MultiVector(rows) => {
                let mut bytes = SLOT as u64;
                for row in rows {
                    // Counted beside its numbers: it may have none.
                    meter.work(1 + row.len() as u64)?;
                    bytes += numbers(row.len());
                }
                bytes
            }
            Self::Path(path) => {
                meter.work(path.nodes.len() as u64)?;
                // The map and its two lists.
                let mut bytes =
                    numbers(path.nodes.len()) + numbers(1) + named("nodes") + named("rels");
                for rel in &path.rels {
                    meter.work(1)?;
                    // The map, and the numbers of both ends.
                    bytes += numbers(2)
                        + named("type")
                        + named(&rel.edge_type)
                        + named("source")
                        + named("target");
                    if let Some(discriminator) = &rel.discriminator {
                        bytes +=
                            named("discriminator") + discriminator.rmpv_bytes_metered(meter)?;
                    }
                }
                bytes
            }
        })
    }

    /// Check if this is a null value.
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Try to get as i64.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// Try to get as f64.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Try to get as string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Try to get as bool.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Try to get as vector slice.
    pub fn as_vector(&self) -> Option<&[f32]> {
        match self {
            Self::Vector(v) => Some(v),
            _ => None,
        }
    }

    /// Try to get as timestamp (Unix micros).
    pub fn as_timestamp(&self) -> Option<i64> {
        match self {
            Self::Timestamp(t) => Some(*t),
            _ => None,
        }
    }

    /// Try to get as document (rmpv::Value reference).
    pub fn as_document(&self) -> Option<&rmpv::Value> {
        match self {
            Self::Document(v) => Some(v),
            _ => None,
        }
    }

    /// Try to get as multi-vector slice (per-token f32 rows).
    pub fn as_multi_vector(&self) -> Option<&[Vec<f32>]> {
        match self {
            Self::MultiVector(rows) => Some(rows),
            _ => None,
        }
    }

    /// Build a `Value::MultiVector` enforcing equal row width. Returns
    /// `None` if `rows` is empty or if any row's length differs from the
    /// first row's. A zero-row or zero-dim multi-vector has no recoverable
    /// dimensionality and scoring against it is undefined.
    pub fn try_multi_vector(rows: Vec<Vec<f32>>) -> Option<Self> {
        let dim = rows.first()?.len();
        if dim == 0 {
            return None;
        }
        if rows.iter().any(|row| row.len() != dim) {
            return None;
        }
        Some(Self::MultiVector(rows))
    }

    /// Default maximum DOCUMENT property size in bytes (4MB).
    pub const DOCUMENT_MAX_SIZE: usize = 4 * 1024 * 1024;

    /// Returns the approximate serialized size of a DOCUMENT value.
    /// Used for write-path validation against size limits.
    pub fn document_serialized_size(&self) -> Option<usize> {
        match self {
            Self::Document(v) => {
                // Counted as it is encoded, nothing of it kept.
                let mut encoded = crate::graph::doc_delta::EncodedLen(0);
                rmpv::encode::write_value(&mut encoded, v).ok()?;
                Some(encoded.0)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

//! Export graph data from CoordiNode storage to portable formats.
//!
//! Scans all partitions (Node, Adj, EdgeProp, Schema) and writes
//! each entity to the output writer in the selected format.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Write;

use coordinode_core::graph::edge::{AdjDirection, PostingList, split_adj_key};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{self, NodeId, NodeRecord};
use coordinode_core::graph::types::Value;
use coordinode_modality::edge::{EdgeStore, LocalEdgeStore};
use coordinode_storage::engine::StorageSnapshot;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

/// Build node key prefix for a shard: `node:<shard_id_be_bytes>`
fn node_shard_prefix(shard_id: u16) -> Vec<u8> {
    let mut prefix = Vec::with_capacity(7);
    prefix.extend_from_slice(b"node:");
    prefix.extend_from_slice(&shard_id.to_be_bytes());
    prefix
}

/// A stored row: its key and value.
type Row = (Vec<u8>, Vec<u8>);

/// The node rows of a shard at `snapshot`, in key order: nodes' own records
/// and the versions of temporal nodes, which their timeline holds.
fn node_rows(
    engine: &StorageEngine,
    snapshot: &StorageSnapshot,
    shard_id: u16,
) -> Result<Vec<Row>, ExportError> {
    let prefix = node_shard_prefix(shard_id);
    let mut rows: Vec<Row> = Vec::new();
    for part in [Partition::Node, Partition::NodeHistory] {
        rows.extend(
            engine
                .snapshot_prefix_scan(snapshot, part, &prefix)
                .map_err(|e| ExportError::Storage(e.to_string()))?
                .into_iter()
                // A copy of a temporal node's state is no node row.
                .filter(|(k, v)| {
                    Partition::of_node_row(k) == part
                        && !coordinode_core::graph::node_history::is_node_copy(v)
                })
                .map(|(k, v)| (k, v.to_vec())),
        );
    }
    // Node keys and version keys never coincide: a stable sort orders them.
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(rows)
}

/// Wire-format version of the binary backup dump. Bump on any
/// incompatible change to [`BackupEntry`] layout or to the value
/// encodings stored inside it. Restore refuses dumps of any other version
/// (see `restore_binary`): an older one is never converted.
pub const BINARY_FORMAT_VERSION: u32 = 1;

/// Human-readable producer string embedded in the binary dump manifest:
/// `coordinode-embed/<crate-version>`. Used only for diagnostics in
/// restore errors; never gates compatibility on its own.
pub fn producer_tag() -> String {
    concat!("coordinode-embed/", env!("CARGO_PKG_VERSION")).to_string()
}

/// Deterministic FNV-1a 64-bit fingerprint of the schema partition.
///
/// Hashes the schema `(key, value)` pairs in key-sorted order so the
/// result is stable across runs and independent of scan order. A dump's
/// fingerprint identifies the label / property-type contract it was
/// produced under; restoring into a non-empty database whose schema
/// fingerprint differs risks merging incompatible type definitions, so
/// `restore_binary` rejects that mismatch unless forced.
pub fn schema_fingerprint(engine: &StorageEngine) -> Result<u64, ExportError> {
    use coordinode_modality::{
        DuplicateRepairRecord, IndexBuildRecord, IndexDefinition, IndexIntegrityRecord,
    };
    let iter = engine
        .prefix_scan(Partition::Schema, b"schema:")
        .map_err(|e| ExportError::Storage(e.to_string()))?;

    let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for guard in iter {
        let (k, v) = guard
            .into_inner()
            .map_err(|e| ExportError::Storage(e.to_string()))?;
        pairs.push((k.to_vec(), v.to_vec()));
    }
    // The contract, not the catalog's bookkeeping: identity allocation,
    // builds, checks and repairs, and the built-in label lookup every store
    // provisions for itself, differ between two stores holding one schema,
    // and so do the names of relationship types used without a definition.
    let lookup = pairs
        .iter()
        .find(|(k, _)| k.as_slice() == IndexDefinition::LABEL_LOOKUP_KEY)
        .and_then(|(_, v)| <[u8; 8]>::try_from(v.as_slice()).ok())
        .map(|raw| {
            IndexDefinition::schema_key_of(coordinode_modality::IndexId::from_raw(
                u64::from_be_bytes(raw),
            ))
        });
    pairs.retain(|(k, _)| {
        k.as_slice() != IndexDefinition::ALLOCATOR_KEY
            && k.as_slice() != IndexDefinition::LABEL_LOOKUP_KEY
            && !k.starts_with(IndexBuildRecord::PREFIX)
            && !k.starts_with(IndexIntegrityRecord::PREFIX)
            && !k.starts_with(DuplicateRepairRecord::PREFIX)
            && !k.starts_with(coordinode_core::schema::definition::EDGE_TYPE_NAME_KEY_PREFIX)
            && lookup.as_deref() != Some(k.as_slice())
    });
    pairs.sort_by(|a, b| a.0.cmp(&b.0));

    // FNV-1a 64-bit: deterministic, no random seed, dependency-free.
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        // Length-delimit each field so (k=ab, v=c) and (k=a, v=bc) differ.
        hash ^= 0xff;
        hash = hash.wrapping_mul(FNV_PRIME);
    };
    for (k, v) in &pairs {
        mix(k);
        mix(v);
    }
    Ok(hash)
}

/// Errors during backup export.
#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("storage error: {0}")]
    Storage(String),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Export all graph data as JSON Lines to a writer.
///
/// Output format (one JSON object per line):
/// ```json
/// {"type":"node","id":1,"labels":["User"],"properties":{"name":"Alice","age":30}}
/// {"type":"edge","source":1,"target":2,"edge_type":"FOLLOWS","properties":{}}
/// ```
///
/// Properties use resolved field names (not interned IDs). A version of a
/// temporal node adds `"valid_from"`, the instant it is stored under; an
/// instance of a discriminated or temporal edge type adds `"discriminator"`.
pub fn export_json<W: Write>(
    engine: &StorageEngine,
    interner: &FieldInterner,
    shard_id: u16,
    snapshot: &StorageSnapshot,
    writer: &mut W,
) -> Result<ExportStats, ExportError> {
    let mut stats = ExportStats::default();

    // The schema first, so a restore declares it before the data it shapes.
    for line in json_schema_lines(engine)? {
        writeln!(writer, "{line}")?;
    }
    let label_names = label_names(engine)?;

    // Export nodes (snapshot prefix_scan returns point-in-time consistent keys)
    let entries = node_rows(engine, snapshot, shard_id)?;

    for (key_bytes, value_bytes) in &entries {
        let Some((node_id, valid_from)) = decode_node_version(key_bytes) else {
            continue;
        };

        let record = NodeRecord::from_msgpack(value_bytes)
            .map_err(|e| ExportError::Serialization(e.to_string()))?;

        let props = resolve_properties(&record.props, interner)?;
        let labels = name_labels(&label_names, node_id, &record.labels)?;

        let mut json = serde_json::json!({
            "type": "node",
            "id": node_id.as_raw(),
            "labels": labels,
            "properties": props,
        });
        if let Some(valid_from) = valid_from {
            json["valid_from"] = serde_json::Value::from(valid_from);
        }

        writeln!(writer, "{json}")?;
        stats.nodes += 1;
    }

    // Export edges: one line per edge, or per instance of a discriminated or
    // temporal edge type, which carries its encoded discriminator in hex.
    for_each_edge(engine, snapshot, interner, |edge| {
        let mut json = serde_json::json!({
            "type": "edge",
            "source": edge.source,
            "target": edge.target,
            "edge_type": edge.edge_type,
            "properties": edge.properties,
        });
        if let Some(discriminator) = &edge.discriminator {
            json["discriminator"] = serde_json::Value::String(hex::encode(discriminator));
        }
        writeln!(writer, "{json}")?;
        stats.edges += 1;
        Ok(())
    })?;

    Ok(stats)
}

/// The schema of a `json` dump, one line per declaration in name order: node
/// labels, edge types and indexes, in logical names. The schema is not
/// versioned by snapshot, so it is read as it stands, as the binary dump does.
fn json_schema_lines(engine: &StorageEngine) -> Result<Vec<serde_json::Value>, ExportError> {
    use coordinode_modality::{
        IndexStore as _, LocalIndexStore, LocalSchemaStore, SchemaStore as _,
    };

    let storage = |e: coordinode_modality::StoreError| ExportError::Storage(e.to_string());
    let encode = |kind: &str, field: &str, body: serde_json::Result<serde_json::Value>| {
        body.map(|body| serde_json::json!({ "type": kind, field: body }))
            .map_err(|e| ExportError::Serialization(format!("{kind}: {e}")))
    };
    let schemas = LocalSchemaStore::new(engine);
    let mut labels = schemas.list_labels().map_err(storage)?;
    labels.sort_by(|a, b| a.name.cmp(&b.name));
    let mut edge_types = schemas.list_edge_types().map_err(storage)?;
    edge_types.sort_by(|a, b| a.name.cmp(&b.name));
    // The built-in label lookup is not declared: every store provisions its
    // own, and a restore rebuilds it over the nodes it loads.
    let mut indexes: Vec<_> = LocalIndexStore::new(engine)
        .list_definitions()
        .map_err(storage)?
        .into_iter()
        .filter(|def| def.index_type != coordinode_modality::IndexType::Labels)
        .collect();
    indexes.sort_by(|a, b| a.name.cmp(&b.name));

    let mut lines = Vec::with_capacity(labels.len() + edge_types.len() + indexes.len());
    for label in &labels {
        lines.push(encode(
            "label_schema",
            "schema",
            serde_json::to_value(label),
        )?);
    }
    for edge_type in &edge_types {
        lines.push(encode(
            "edge_type_schema",
            "schema",
            serde_json::to_value(edge_type),
        )?);
    }
    // The descriptor, not the identities: a restore recreates the index in
    // its target catalog, which allocates its own.
    for index in &indexes {
        lines.push(encode(
            "index",
            "definition",
            serde_json::to_value(&index.descriptor),
        )?);
    }
    Ok(lines)
}

/// The node a Node key stores, and the valid_from of the version when the
/// key holds one version of a temporal node.
fn decode_node_version(key: &[u8]) -> Option<(NodeId, Option<i64>)> {
    node::decode_node_key(key)
        .map(|(_, id)| (id, None))
        .or_else(|| {
            node::decode_temporal_node_key(key).map(|(_, id, valid_from)| (id, Some(valid_from)))
        })
}

/// One edge, or one instance of a discriminated or temporal edge type, as a
/// text export writes it.
struct ExportedEdge<'a> {
    edge_type: &'a str,
    source: u64,
    target: u64,
    /// The encoded discriminator of an instance.
    discriminator: Option<Vec<u8>>,
    properties: serde_json::Map<String, serde_json::Value>,
}

/// Visit every edge visible at `snapshot` through its forward adjacency (the
/// reverse is derived), once per property instance, or once without
/// properties for an edge that has none.
fn for_each_edge(
    engine: &StorageEngine,
    snapshot: &StorageSnapshot,
    interner: &FieldInterner,
    mut visit: impl FnMut(ExportedEdge<'_>) -> Result<(), ExportError>,
) -> Result<(), ExportError> {
    let entries = engine
        .snapshot_prefix_scan(snapshot, Partition::Adj, b"adj:")
        .map_err(|e| ExportError::Storage(e.to_string()))?;
    for (key_bytes, value_bytes) in &entries {
        let Some((edge_type, source)) = forward_adjacency(key_bytes)? else {
            continue;
        };
        let source = source.as_raw();
        let posting_list = PostingList::from_bytes(value_bytes)
            .map_err(|e| ExportError::Serialization(e.to_string()))?;
        for target in posting_list.iter() {
            let instances = LocalEdgeStore
                .scan_props_snapshot(
                    engine,
                    snapshot,
                    &edge_type,
                    NodeId::from_raw(source),
                    NodeId::from_raw(target),
                )
                .map_err(|e| ExportError::Storage(e.to_string()))?;
            if instances.is_empty() {
                visit(ExportedEdge {
                    edge_type: &edge_type,
                    source,
                    target,
                    discriminator: None,
                    properties: serde_json::Map::new(),
                })?;
            }
            for (discriminator, props) in instances {
                visit(ExportedEdge {
                    edge_type: &edge_type,
                    source,
                    target,
                    discriminator,
                    properties: resolve_properties(&props.props, interner)?,
                })?;
            }
        }
    }
    Ok(())
}

/// Export all graph data as OpenCypher CREATE statements.
///
/// Output:
/// ```cypher
/// CREATE (n1:User {name: "Alice", age: 30});
/// CREATE (n1)-[:FOLLOWS]->(n2);
/// ```
pub fn export_cypher<W: Write>(
    engine: &StorageEngine,
    interner: &FieldInterner,
    shard_id: u16,
    snapshot: &StorageSnapshot,
    writer: &mut W,
) -> Result<ExportStats, ExportError> {
    let mut stats = ExportStats::default();
    let label_names = label_names(engine)?;

    // Export nodes
    let entries = node_rows(engine, snapshot, shard_id)?;

    for (key_bytes, value_bytes) in &entries {
        let Some((node_id, valid_from)) = decode_node_version(key_bytes) else {
            continue;
        };

        let record = NodeRecord::from_msgpack(value_bytes)
            .map_err(|e| ExportError::Serialization(e.to_string()))?;

        let props = resolve_properties(&record.props, interner)?;
        let labels = name_labels(&label_names, node_id, &record.labels)?
            .into_iter()
            .map(cypher_name)
            .collect::<Result<Vec<_>, _>>()?
            .join(":");
        let props_str = format_cypher_props(&props);

        let id = node_id.as_raw();
        let node = if props_str.is_empty() {
            format!("CREATE (n{id}:{labels})")
        } else {
            format!("CREATE (n{id}:{labels} {{{props_str}}})")
        };
        // A version of a temporal node ends its line with a comment carrying
        // the valid_from it is stored under, as an edge instance carries its
        // discriminator.
        match valid_from {
            None => writeln!(writer, "{node};")?,
            Some(valid_from) => writeln!(
                writer,
                "{node}{} {valid_from}",
                super::restore::CYPHER_VALID_FROM
            )?,
        }
        stats.nodes += 1;
    }

    // Export edges. An instance of a discriminated or temporal edge type ends
    // its line with a comment carrying the encoded discriminator; a CoordiNode
    // restore reads it, any other OpenCypher reader skips it.
    for_each_edge(engine, snapshot, interner, |edge| {
        let ExportedEdge {
            edge_type,
            source,
            target,
            discriminator,
            properties,
        } = edge;
        let edge_type = cypher_name(edge_type)?;
        let rel = if properties.is_empty() {
            format!(":{edge_type}")
        } else {
            format!(":{edge_type} {{{}}}", format_cypher_props(&properties))
        };
        match discriminator {
            None => writeln!(writer, "CREATE (n{source})-[{rel}]->(n{target});")?,
            Some(d) if d.is_empty() => writeln!(
                writer,
                "CREATE (n{source})-[{rel}]->(n{target}){}",
                super::restore::CYPHER_DISCRIMINATOR
            )?,
            Some(d) => writeln!(
                writer,
                "CREATE (n{source})-[{rel}]->(n{target}){} {}",
                super::restore::CYPHER_DISCRIMINATOR,
                hex::encode(&d)
            )?,
        }
        stats.edges += 1;
        Ok(())
    })?;

    Ok(stats)
}

/// Export all graph data as binary (MessagePack) dump.
///
/// Format: sequence of MessagePack-encoded `BackupEntry` values.
/// Not human-readable but fastest for backup/restore.
pub fn export_binary<W: Write>(
    engine: &StorageEngine,
    interner: &FieldInterner,
    shard_id: u16,
    snapshot: &StorageSnapshot,
    writer: &mut W,
) -> Result<ExportStats, ExportError> {
    let mut stats = ExportStats::default();

    // Manifest first so restore can validate compatibility before any write.
    let manifest = BackupEntry::Manifest {
        format_version: BINARY_FORMAT_VERSION,
        producer: producer_tag(),
        schema_fingerprint: schema_fingerprint(engine)?,
    };
    let encoded =
        rmp_serde::to_vec(&manifest).map_err(|e| ExportError::Serialization(e.to_string()))?;
    writer.write_all(&(encoded.len() as u32).to_le_bytes())?;
    writer.write_all(&encoded)?;

    // The dictionary second: restore publishes these exact bindings before
    // it installs any record encoded with them.
    let interner_bytes = interner
        .to_bytes()
        .map_err(|e| ExportError::Serialization(e.to_string()))?;
    let header = BackupEntry::Interner(interner_bytes);
    let encoded =
        rmp_serde::to_vec(&header).map_err(|e| ExportError::Serialization(e.to_string()))?;
    writer.write_all(&(encoded.len() as u32).to_le_bytes())?;
    writer.write_all(&encoded)?;

    // Export nodes (snapshot-consistent user keys)
    let entries = node_rows(engine, snapshot, shard_id)?;

    for (key_bytes, value_bytes) in &entries {
        let entry = BackupEntry::Node {
            key: key_bytes.clone(),
            value: value_bytes.clone(),
        };
        let encoded =
            rmp_serde::to_vec(&entry).map_err(|e| ExportError::Serialization(e.to_string()))?;
        writer.write_all(&(encoded.len() as u32).to_le_bytes())?;
        writer.write_all(&encoded)?;
        stats.nodes += 1;
    }

    // Export adjacency at the same snapshot as the nodes and edge bodies: an
    // edge written during the export is in all three or in none.
    let entries: Vec<(Vec<u8>, Vec<u8>)> = engine
        .snapshot_prefix_scan(snapshot, Partition::Adj, b"adj:")
        .map_err(|e| ExportError::Storage(e.to_string()))?
        .into_iter()
        .map(|(k, v)| (k, v.to_vec()))
        .collect();

    for (key_bytes, value_bytes) in &entries {
        let entry = BackupEntry::Adj {
            key: key_bytes.clone(),
            value: value_bytes.clone(),
        };
        let encoded =
            rmp_serde::to_vec(&entry).map_err(|e| ExportError::Serialization(e.to_string()))?;
        writer.write_all(&(encoded.len() as u32).to_le_bytes())?;
        writer.write_all(&encoded)?;

        if forward_adjacency(key_bytes)?.is_some() {
            let targets = PostingList::from_bytes(value_bytes)
                .map_err(|e| ExportError::Serialization(e.to_string()))?;
            stats.edges += targets.len() as u64;
        }
    }

    // Export edge properties
    let ep_prefix = b"edgeprop:";
    let entries: Vec<(Vec<u8>, Vec<u8>)> = engine
        .snapshot_prefix_scan(snapshot, Partition::EdgeProp, ep_prefix)
        .map_err(|e| ExportError::Storage(e.to_string()))?
        .into_iter()
        .map(|(k, v)| (k, v.to_vec()))
        .collect();

    for (key_bytes, value_bytes) in &entries {
        let entry = BackupEntry::EdgeProp {
            key: key_bytes.clone(),
            value: value_bytes.clone(),
        };
        let encoded =
            rmp_serde::to_vec(&entry).map_err(|e| ExportError::Serialization(e.to_string()))?;
        writer.write_all(&(encoded.len() as u32).to_le_bytes())?;
        writer.write_all(&encoded)?;
    }

    // Export schema (schema is not MVCC-versioned — read directly)
    let schema_prefix = b"schema:";
    let iter = engine
        .prefix_scan(Partition::Schema, schema_prefix)
        .map_err(|e| ExportError::Storage(e.to_string()))?;

    for guard in iter {
        let (key_bytes, value_bytes) = guard
            .into_inner()
            .map_err(|e| ExportError::Storage(e.to_string()))?;

        let entry = BackupEntry::Schema {
            key: key_bytes.to_vec(),
            value: value_bytes.to_vec(),
        };
        let encoded =
            rmp_serde::to_vec(&entry).map_err(|e| ExportError::Serialization(e.to_string()))?;
        writer.write_all(&(encoded.len() as u32).to_le_bytes())?;
        writer.write_all(&encoded)?;
    }

    Ok(stats)
}

/// A single entry in a binary backup dump.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub enum BackupEntry {
    /// Dump manifest. Written as the very first entry so restore can
    /// validate compatibility before touching storage.
    Manifest {
        /// Wire-format version; see [`BINARY_FORMAT_VERSION`].
        format_version: u32,
        /// Producing build, e.g. `coordinode-embed/0.4.3` (diagnostics only).
        producer: String,
        /// FNV-1a fingerprint of the source schema partition; see
        /// [`schema_fingerprint`].
        schema_fingerprint: u64,
    },
    /// Field interner state (follows the manifest).
    Interner(Vec<u8>),
    /// Node: raw key + MessagePack value.
    Node { key: Vec<u8>, value: Vec<u8> },
    /// Adjacency list: raw key + MessagePack posting list.
    Adj { key: Vec<u8>, value: Vec<u8> },
    /// Edge properties: raw key + MessagePack value.
    EdgeProp { key: Vec<u8>, value: Vec<u8> },
    /// Schema metadata: raw key + MessagePack value.
    Schema { key: Vec<u8>, value: Vec<u8> },
}

/// Statistics from a backup export operation.
#[derive(Debug, Default, Clone)]
pub struct ExportStats {
    pub nodes: u64,
    pub edges: u64,
}

// -- Internal helpers --

/// Every label identity with its name. Records store identities and the
/// logical dumps name them; an identity record is written once, so the
/// latest catalog names every identity a snapshot's records hold.
fn label_names(
    engine: &StorageEngine,
) -> Result<HashMap<coordinode_core::schema::label_id::LabelId, String>, ExportError> {
    Ok(coordinode_modality::LocalSchemaStore::new(engine)
        .label_names()
        .map_err(|e| ExportError::Storage(e.to_string()))?
        .into_iter()
        .collect())
}

/// The names of the labels `node` stores, in stored order (its type first).
///
/// # Errors
///
/// An identity the catalog cannot name: a dump that guessed a name would
/// restore the node under a different label.
fn name_labels<'a>(
    names: &'a HashMap<coordinode_core::schema::label_id::LabelId, String>,
    node: NodeId,
    labels: &[coordinode_core::schema::label_id::LabelId],
) -> Result<Vec<&'a str>, ExportError> {
    labels
        .iter()
        .map(|id| {
            names.get(id).map(String::as_str).ok_or_else(|| {
                ExportError::Serialization(format!(
                    "node {} stores label {id}, which has no identity record",
                    node.as_raw()
                ))
            })
        })
        .collect()
}

/// Resolve interned property IDs to human-readable names.
///
/// # Errors
///
/// A stored id the dictionary cannot name: exporting it under a made-up
/// name would write a dump that restores as different data.
fn resolve_properties(
    props: &HashMap<u32, Value>,
    interner: &FieldInterner,
) -> Result<serde_json::Map<String, serde_json::Value>, ExportError> {
    let mut map = serde_json::Map::new();
    for (&field_id, value) in props {
        let name = interner.resolve(field_id).ok_or_else(|| {
            ExportError::Serialization(format!("stored field id {field_id} has no binding"))
        })?;
        map.insert(name.to_string(), value_to_json(value));
    }
    Ok(map)
}

/// Convert a CoordiNode Value to serde_json::Value.
pub(crate) fn value_to_json(value: &Value) -> serde_json::Value {
    match value {
        Value::Null => serde_json::Value::Null,
        Value::Bool(b) => serde_json::Value::Bool(*b),
        Value::Int(i) => serde_json::json!(i),
        Value::Float(f) => serde_json::json!(f),
        Value::String(s) => serde_json::Value::String(s.clone()),
        Value::Timestamp(ts) => serde_json::json!({"_timestamp": ts}),
        Value::Vector(v) => serde_json::json!(v),
        Value::Blob(b) => serde_json::json!({"_blob_ref": hex::encode(b)}),
        Value::Array(arr) => {
            let items: Vec<serde_json::Value> = arr.iter().map(value_to_json).collect();
            serde_json::Value::Array(items)
        }
        Value::Map(m) => {
            let obj: serde_json::Map<String, serde_json::Value> = m
                .iter()
                .map(|(k, v)| (k.clone(), value_to_json(v)))
                .collect();
            serde_json::Value::Object(obj)
        }
        Value::Geo(g) => serde_json::json!({"_geo": g}),
        Value::Binary(b) => serde_json::json!({"_binary": hex::encode(b)}),
        Value::Document(v) => serde_json::json!({"_document": rmpv_to_json(v)}),
        Value::MultiVector(rows) => serde_json::json!({"_multi_vector": rows}),
        Value::Path(p) => serde_json::json!({"_path": {
            "nodes": p.nodes,
            "rels": p.rels.iter().map(|r| {
                let mut rel = serde_json::json!({
                    "type": r.edge_type,
                    "source": r.source,
                    "target": r.target,
                });
                if let Some(discriminator) = &r.discriminator {
                    rel["discriminator"] = value_to_json(discriminator);
                }
                rel
            }).collect::<Vec<_>>(),
        }}),
    }
}

/// Convert an rmpv::Value to serde_json::Value for export.
fn rmpv_to_json(v: &rmpv::Value) -> serde_json::Value {
    match v {
        rmpv::Value::Nil => serde_json::Value::Null,
        rmpv::Value::Boolean(b) => serde_json::Value::Bool(*b),
        rmpv::Value::Integer(i) => {
            if let Some(n) = i.as_i64() {
                serde_json::json!(n)
            } else if let Some(n) = i.as_u64() {
                serde_json::json!(n)
            } else {
                serde_json::Value::Null
            }
        }
        rmpv::Value::F32(f) => serde_json::json!(f),
        rmpv::Value::F64(f) => serde_json::json!(f),
        rmpv::Value::String(s) => {
            serde_json::Value::String(s.as_str().unwrap_or_default().to_string())
        }
        rmpv::Value::Binary(b) => serde_json::json!({"_binary": hex::encode(b)}),
        rmpv::Value::Array(arr) => serde_json::Value::Array(arr.iter().map(rmpv_to_json).collect()),
        rmpv::Value::Map(entries) => {
            let obj: serde_json::Map<String, serde_json::Value> = entries
                .iter()
                .filter_map(|(k, v)| {
                    let key = match k {
                        rmpv::Value::String(s) => s.as_str().map(|s| s.to_string()),
                        _ => Some(format!("{k}")),
                    };
                    key.map(|k| (k, rmpv_to_json(v)))
                })
                .collect();
            serde_json::Value::Object(obj)
        }
        rmpv::Value::Ext(type_id, data) => {
            serde_json::json!({"_ext": {"type": type_id, "data": hex::encode(data)}})
        }
    }
}

/// `name` as a label or type of a statement: as it is when it is a plain
/// identifier, else in backticks, one within it written twice. A statement
/// takes one line of the dump, so a name with a line break has no form there.
fn cypher_name(name: &str) -> Result<Cow<'_, str>, ExportError> {
    let plain = !name.starts_with(|c: char| c.is_numeric())
        && !name.is_empty()
        && name.chars().all(|c| c.is_alphanumeric() || c == '_');
    if plain {
        return Ok(Cow::Borrowed(name));
    }
    if name.contains('\n') {
        return Err(ExportError::Serialization(format!(
            "the name {name:?} has a line break, which a cypher dump cannot hold; export json or \
             binary"
        )));
    }
    Ok(Cow::Owned(format!("`{}`", name.replace('`', "``"))))
}

/// Format properties as Cypher property string: `name: "Alice", age: 30`
fn format_cypher_props(props: &serde_json::Map<String, serde_json::Value>) -> String {
    props
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The edge type and source a forward adjacency `key` names; `None` for the
/// reverse of one. A key that is neither fails the export, which would leave
/// its edges out otherwise.
fn forward_adjacency(key: &[u8]) -> Result<Option<(Cow<'_, str>, NodeId)>, ExportError> {
    let (edge_type, direction, source) = split_adj_key(key).ok_or_else(|| {
        ExportError::Serialization(format!(
            "adjacency key {} names no edge type and node",
            coordinode_storage::error::printable_key(key)
        ))
    })?;
    Ok((direction == AdjDirection::Out).then_some((edge_type, source)))
}

/// Lowercase hex for blobs, binaries and discriminators in the text formats.
pub(super) mod hex {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";

    pub fn encode(bytes: &[u8]) -> String {
        let mut text = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            text.push(char::from(DIGITS[usize::from(b >> 4)]));
            text.push(char::from(DIGITS[usize::from(b & 0x0f)]));
        }
        text
    }

    /// The bytes of a lowercase or uppercase hex string, or `None` when it
    /// has an odd length or a non-hex character.
    pub fn decode(text: &str) -> Option<Vec<u8>> {
        let digit = |c: u8| char::from(c).to_digit(16);
        let (pairs, odd) = text.as_bytes().as_chunks::<2>();
        if !odd.is_empty() {
            return None;
        }
        pairs
            .iter()
            .map(|&[high, low]| Some((digit(high)? << 4 | digit(low)?) as u8))
            .collect()
    }
}

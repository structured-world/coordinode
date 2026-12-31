//! What a store's node records hold now: per label, how many records and how
//! big, and which properties make them big. For comparing the data a store
//! keeps with the bytes it spends on it.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context as _;
use coordinode_core::graph::node::{NodeRecord, decode_node_key};
use coordinode_core::graph::node_history::is_node_copy;
use coordinode_storage::engine::partition::Partition;

/// What the node partition of a store holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeSizes {
    /// The nodes' own records per primary label, the largest labels first.
    pub labels: Vec<(String, LabelSizes)>,
    /// Copies kept there of temporal nodes' states, whose own records are in
    /// the history.
    pub copies: u64,
    /// Bytes of those copies as stored.
    pub copy_bytes: u64,
}

/// Totals of one label's current records.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LabelSizes {
    /// Records whose primary label it is.
    pub records: u64,
    /// Bytes of those records as stored.
    pub bytes: u64,
    /// Bytes of the largest one.
    pub max_bytes: u64,
    /// Per property (field id, or the name of an overflow property): records
    /// holding it and the bytes of its encoded values.
    pub properties: Vec<(String, u64, u64)>,
}

/// Per property: records holding it and the bytes of its values.
type PropertyTotals = HashMap<String, (u64, u64)>;

/// What the node partition of the store at `dir` holds. The history of
/// temporal nodes is not read.
///
/// # Errors
///
/// The store cannot be opened, or a row cannot be read or is no record of a
/// node, which names it.
pub fn node_sizes(dir: &Path) -> anyhow::Result<NodeSizes> {
    let engine = crate::open_store(dir)?;
    // Records store label identities; they are reported by name.
    let names: HashMap<_, String> = coordinode_modality::LocalSchemaStore::new(&engine)
        .label_names()
        .context("read the label identities")?
        .into_iter()
        .collect();
    let mut labels: HashMap<String, (LabelSizes, PropertyTotals)> = HashMap::new();
    let (mut copies, mut copy_bytes) = (0, 0);
    for row in engine
        .prefix_scan(Partition::Node, b"node:")
        .context("scan the node records")?
    {
        let (key, value) = row.into_inner().context("read a node record")?;
        anyhow::ensure!(
            decode_node_key(&key).is_some(),
            "the key {} of the node partition names no node",
            key.escape_ascii()
        );
        if is_node_copy(&value) {
            copies += 1;
            copy_bytes += value.len() as u64;
            continue;
        }
        let record = NodeRecord::from_msgpack(&value)
            .with_context(|| format!("decode the node record {}", key.escape_ascii()))?;
        // A record without labels counts under no name; an id without an
        // identity record under its number.
        let label = match record.primary_label() {
            None => String::new(),
            Some(id) => names.get(&id).cloned().unwrap_or_else(|| format!("#{id}")),
        };
        let (sizes, properties) = labels.entry(label).or_default();
        let bytes = value.len() as u64;
        sizes.records += 1;
        sizes.bytes += bytes;
        sizes.max_bytes = sizes.max_bytes.max(bytes);
        let mut count = |name: String, value: &coordinode_core::graph::types::Value| {
            let size = rmp_serde::to_vec(value).map_or(0, |v| v.len() as u64);
            let entry = properties.entry(name).or_default();
            entry.0 += 1;
            entry.1 += size;
        };
        for (field, value) in &record.props {
            count(format!("#{field}"), value);
        }
        for (name, value) in record.extra.iter().flatten() {
            count(name.clone(), value);
        }
    }
    let mut out: Vec<(String, LabelSizes)> = labels
        .into_iter()
        .map(|(label, (mut sizes, properties))| {
            let mut properties: Vec<(String, u64, u64)> = properties
                .into_iter()
                .map(|(name, (records, bytes))| (name, records, bytes))
                .collect();
            properties.sort_by_key(|p| core::cmp::Reverse(p.2));
            sizes.properties = properties;
            (label, sizes)
        })
        .collect();
    out.sort_by_key(|(_, sizes)| core::cmp::Reverse(sizes.bytes));
    Ok(NodeSizes {
        labels: out,
        copies,
        copy_bytes,
    })
}

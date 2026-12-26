//! Whether the edges of a binary dump fit the definitions their types already
//! have in the target.
//!
//! A dump holds the postings of its edges and the records of their properties
//! apart, and a restore writes both as they are: the commit that writes a
//! posting cannot tell which of its edges have a record. The dump as a whole
//! can, so it is read here before anything of it is written.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use coordinode_core::graph::edge::{AdjDirection, edgeprop_key_type, encode_edgeprop_key};
use coordinode_core::graph::intern::{FieldInterner, decode_field_id, field_name_key};
use coordinode_core::graph::node::NodeId;
use coordinode_core::schema::definition::EdgeTypeSchema;
use coordinode_storage::engine::claims::evaluate::IncomingRules;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::error::StorageResult;

use super::export::BackupEntry;
use super::restore::{Posting, RestoreError, RestoreSource, read_binary_entry, storage_error};

/// The first edge of the dump in `source` that breaks the definition its type
/// has among `defined`, those of the target, and what it breaks; `None` when
/// all of them fit. Without a definition the dump is not read.
///
/// The records are read once. When a definition does not admit an edge
/// without one, the postings are read beside them: a dump lists both by type,
/// source and target, so neither is held in memory.
pub(super) fn contradiction(
    engine: &StorageEngine,
    source: &dyn RestoreSource,
    defined: &[EdgeTypeSchema],
) -> Result<Option<String>, RestoreError> {
    if defined.is_empty() {
        return Ok(None);
    }
    // A dump's records are encoded with its own dictionary, which leads them.
    let mut entries = Entries::open(source)?;
    let dictionary = entries.dictionary()?;
    let field_id = |name: &str| -> StorageResult<Option<u32>> {
        if let Some(id) = dictionary.lookup(name) {
            return Ok(Some(id));
        }
        Ok(engine
            .get(Partition::Schema, &field_name_key(name))?
            .and_then(|bytes| decode_field_id(&bytes)))
    };
    let rules = defined
        .iter()
        .map(|schema| Ok((schema.name.as_str(), IncomingRules::of(schema, field_id)?)))
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(storage_error)?;

    let mut records = Records {
        entries,
        rules: &rules,
        last: Vec::new(),
        next: None,
    };
    if let Some(broken) = records.advance()? {
        return Ok(Some(broken));
    }
    // What an edge without a record breaks, for the types that need one.
    let needing: BTreeMap<&str, String> = rules
        .iter()
        .filter_map(|(name, rules)| Some((*name, rules.broken_without_record()?)))
        .collect();
    if !needing.is_empty() {
        let mut postings = Entries::open(source)?;
        let mut last = Vec::new();
        while let Some(entry) = postings.next()? {
            let BackupEntry::Adj { key, value } = entry else {
                continue;
            };
            in_order(&last, &key)?;
            let posting = Posting::decode(&key, &value)?;
            if posting.direction == AdjDirection::Out
                && let Some(why) = needing.get(&*posting.edge_type)
                && let Some(broken) = records.broken_beside(&posting, why)?
            {
                return Ok(Some(broken));
            }
            last = key;
        }
    }
    while records.next.is_some() {
        if let Some(broken) = records.advance()? {
            return Ok(Some(broken));
        }
    }
    Ok(None)
}

/// The entries of a dump, in its order.
struct Entries<'s> {
    reader: Box<dyn std::io::BufRead + 's>,
}

impl<'s> Entries<'s> {
    fn open(source: &'s dyn RestoreSource) -> Result<Self, RestoreError> {
        Ok(Self {
            reader: source.open()?,
        })
    }

    fn next(&mut self) -> Result<Option<BackupEntry>, RestoreError> {
        read_binary_entry(&mut self.reader)
    }

    /// The dictionary the dump carries ahead of its records; an empty one
    /// when it has none, and then no record either.
    fn dictionary(&mut self) -> Result<FieldInterner, RestoreError> {
        while let Some(entry) = self.next()? {
            if let BackupEntry::Interner(data) = entry {
                return FieldInterner::from_bytes(&data)
                    .map_err(|e| RestoreError::Deserialization(e.to_string()));
            }
        }
        Ok(FieldInterner::new())
    }
}

/// The records of a dump whose type the target defines, each judged as it is
/// read.
struct Records<'r, 's> {
    entries: Entries<'r>,
    rules: &'r BTreeMap<&'s str, IncomingRules<'s>>,
    /// Key of the record read last.
    last: Vec<u8>,
    /// Key of the record judged last, `None` past the end.
    next: Option<Vec<u8>>,
}

impl Records<'_, '_> {
    /// What the edges of `posting` and the records up to theirs break, first
    /// in key order. Each of the edges needs a record: `why` is what one
    /// without it breaks.
    fn broken_beside(
        &mut self,
        posting: &Posting<'_>,
        why: &str,
    ) -> Result<Option<String>, RestoreError> {
        let Posting {
            edge_type, node, ..
        } = posting;
        for target in posting.neighbours.iter().map(NodeId::from_raw) {
            let wanted = encode_edgeprop_key(edge_type, *node, target);
            while self.next.as_ref().is_some_and(|key| *key < wanted) {
                if let Some(broken) = self.advance()? {
                    return Ok(Some(broken));
                }
            }
            // What identifies one of several follows the pair.
            if !matches!(&self.next, Some(key) if key.starts_with(&wanted)) {
                return Ok(Some(format!(
                    "edge type '{edge_type}': {node} -> {target}: {why}"
                )));
            }
        }
        Ok(None)
    }

    /// Read up to the next record of a defined type: what it breaks, or
    /// `None` when it fits or there is no more.
    fn advance(&mut self) -> Result<Option<String>, RestoreError> {
        self.next = None;
        while let Some(entry) = self.entries.next()? {
            let BackupEntry::EdgeProp { key, value } = entry else {
                continue;
            };
            in_order(&self.last, &key)?;
            self.last.clone_from(&key);
            let Some(edge_type) = edgeprop_key_type(&key) else {
                return Err(RestoreError::InvalidFormat(format!(
                    "the dump's edge key {} names no edge type",
                    coordinode_storage::error::printable_key(&key)
                )));
            };
            let Some(rules) = self.rules.get(&*edge_type) else {
                continue;
            };
            let broken = rules
                .broken_by_record(&key, &value)
                .map_err(storage_error)?
                .map(|why| format!("edge type '{edge_type}': {why}"));
            self.next = Some(key);
            return Ok(broken);
        }
        Ok(None)
    }
}

/// Refuse a dump whose entries of one kind are not in the order of their
/// keys, each once, as an export writes them.
fn in_order(last: &[u8], key: &[u8]) -> Result<(), RestoreError> {
    if last.cmp(key) == Ordering::Less {
        return Ok(());
    }
    Err(RestoreError::InvalidFormat(format!(
        "the dump's entry {} does not follow the one before it in key order",
        coordinode_storage::error::printable_key(key)
    )))
}

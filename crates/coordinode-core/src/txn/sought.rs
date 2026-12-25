//! The node a find-or-create looked for and did not find.
//!
//! A statement that creates a node because none matched its pattern rests on
//! that absence, and nothing it writes tells: the node it creates has an
//! identity of its own, so another one of the same pattern overlaps no key of
//! it. What was sought is kept here and decided at the commit against what
//! was published since the statement's view.

use alloc::string::String;
use alloc::vec::Vec;

use crate::graph::types::Value;
use crate::index::identity::GenerationId;

/// One property a sought node had to hold.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtProperty {
    /// The property's name.
    pub name: String,
    /// The id it is stored under, when the statement knew one: a node can
    /// also keep it by name.
    pub field: Option<u32>,
    /// The value it had to equal.
    pub value: Value,
}

/// The index entries a sought node would be found by: every node holding the
/// value of one property has an entry under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoughtEntries {
    /// The shard whose nodes the index covers.
    pub shard_id: u16,
    /// The generations the statement read the index's entries in.
    pub generations: Vec<GenerationId>,
    /// The encoded value.
    pub tuple: Vec<u8>,
    /// The storage key of the index's definition: while nothing wrote it, no
    /// entry of these generations was taken away but with its node.
    pub definition: Vec<u8>,
}

/// A node pattern no node matched: every label carried and every property
/// equal.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtNode {
    labels: Vec<String>,
    properties: Vec<SoughtProperty>,
    /// The properties' values as [`Self::append_value_key`] encodes them, in
    /// their order.
    values_key: Vec<u8>,
    entries: Option<SoughtEntries>,
    end_of_path: bool,
}

impl SoughtNode {
    /// The pattern of `labels` and `properties`, in whatever order they were
    /// written. `None` when no node can match it: nothing equals NULL or NaN.
    pub fn new(mut labels: Vec<String>, properties: Vec<SoughtProperty>) -> Option<Self> {
        let unequal = |value: &Value| match value {
            Value::Null => true,
            Value::Float(f) => f.is_nan(),
            _ => false,
        };
        if properties.iter().any(|p| unequal(&p.value)) {
            return None;
        }
        labels.sort_unstable();
        labels.dedup();
        let mut keyed: Vec<(Vec<u8>, SoughtProperty)> = properties
            .into_iter()
            .map(|p| {
                let mut key = Vec::new();
                Self::append_value_key(&p.value, &mut key);
                (key, p)
            })
            .collect();
        keyed.sort_by(|(ka, a), (kb, b)| a.name.cmp(&b.name).then_with(|| ka.cmp(kb)));
        let mut values_key = Vec::with_capacity(keyed.iter().map(|(key, _)| key.len()).sum());
        for (key, _) in &keyed {
            values_key.extend_from_slice(key);
        }
        Some(Self {
            labels,
            properties: keyed.into_iter().map(|(_, p)| p).collect(),
            values_key,
            entries: None,
            end_of_path: false,
        })
    }

    /// The same pattern, found by the `entries` of an index.
    #[must_use]
    pub fn found_by(mut self, entries: SoughtEntries) -> Self {
        self.entries = Some(entries);
        self
    }

    /// The same pattern for an end of a path that was not found: nodes of it
    /// may be there without the path, so only one that was none of the
    /// pattern in the statement's view tells of a path it missed.
    #[must_use]
    pub fn at_end_of_path(mut self) -> Self {
        self.end_of_path = true;
        self
    }

    /// Whether nodes of the pattern may have been in the statement's view.
    pub fn is_end_of_path(&self) -> bool {
        self.end_of_path
    }

    /// The bytes [`Self::new`] takes beside its arguments while it builds
    /// the pattern of `values`, at most. A value's key is no longer than the
    /// value held; it is there once by itself and once joined to the others,
    /// and a document's also as its content and its members' keys.
    pub fn building_bytes<'v>(values: impl Iterator<Item = &'v Value>) -> u64 {
        values.map(|value| 5 * value.held_bytes()).sum()
    }

    /// The labels, sorted, each once.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The properties, by name.
    pub fn properties(&self) -> &[SoughtProperty] {
        &self.properties
    }

    /// The index entries it is found by, when an index answered.
    pub fn entries(&self) -> Option<&SoughtEntries> {
        self.entries.as_ref()
    }

    /// The key of the values sought, for a node's own to be looked up by.
    pub fn values_key(&self) -> &[u8] {
        &self.values_key
    }

    /// The length of [`Self::pattern_key`].
    pub fn pattern_key_len(&self) -> usize {
        let names = self.properties.iter().map(|p| p.name.as_str());
        let named = self.labels.iter().map(String::as_str).chain(names);
        LEN_BYTES + named.map(|name| LEN_BYTES + name.len()).sum::<usize>() + self.values_key.len()
    }

    /// The bytes naming the whole pattern: the same for two patterns of the
    /// same labels, property names and equal values, whatever order either
    /// was written in.
    pub fn pattern_key(&self) -> Vec<u8> {
        let names = self.properties.iter().map(|p| p.name.as_str());
        let mut key = Vec::with_capacity(self.pattern_key_len());
        append_len(self.labels.len(), &mut key);
        for name in self.labels.iter().map(String::as_str).chain(names) {
            append_bytes(name.as_bytes(), &mut key);
        }
        key.extend_from_slice(&self.values_key);
        key
    }

    /// The bytes it holds on the heap, at most.
    pub fn held_bytes(&self) -> u64 {
        let names = self.labels.iter().map(|l| l.len() + size_of::<String>());
        let properties = self
            .properties
            .iter()
            .map(|p| size_of::<SoughtProperty>() + p.name.len());
        let entries = self.entries.iter().map(|e| {
            e.tuple.len() + e.definition.len() + e.generations.len() * size_of::<GenerationId>()
        });
        let own: usize = names.chain(properties).chain(entries).sum();
        let values: u64 = self.properties.iter().map(|p| p.value.held_bytes()).sum();
        (own + self.values_key.len()) as u64 + values
    }

    /// Append the key of `value`: equal values have one key, whatever form
    /// they are held in. The converse does not hold: a list is keyed without
    /// its order, since a definition may declare it unordered, and a few
    /// kinds by their kind alone. A key tells where to look; the values
    /// decide.
    pub fn append_value_key(value: &Value, out: &mut Vec<u8>) {
        // Zeros of either sign are equal.
        let zeroed = |f: f64| if f == 0.0 { 0 } else { f.to_bits() };
        match value {
            Value::Null => out.push(0),
            Value::Bool(b) => out.extend_from_slice(&[1, u8::from(*b)]),
            Value::Int(n) => {
                out.push(2);
                out.extend_from_slice(&n.to_be_bytes());
            }
            Value::Float(f) => {
                out.push(3);
                out.extend_from_slice(&zeroed(*f).to_be_bytes());
            }
            Value::String(s) => {
                out.push(4);
                append_bytes(s.as_bytes(), out);
            }
            Value::Timestamp(t) => {
                out.push(5);
                out.extend_from_slice(&t.to_be_bytes());
            }
            Value::Blob(b) => {
                out.push(6);
                append_bytes(b, out);
            }
            Value::Binary(b) => {
                out.push(7);
                append_bytes(b, out);
            }
            Value::Vector(_) => out.push(8),
            Value::MultiVector(_) => out.push(9),
            Value::Geo(_) => out.push(10),
            Value::Path(_) => out.push(11),
            Value::Map(_) | Value::Array(_) | Value::Document(_) => {
                out.push(12);
                if let Some(document) = value.document_content() {
                    append_document_key(&document, out);
                }
            }
        }
    }
}

/// [`SoughtNode::append_value_key`] of a document, by the rules documents
/// compare under ([`crate::schema::members::same_document`]): a number is the
/// value it represents, a map its fields by name.
fn append_document_key(value: &rmpv::Value, out: &mut Vec<u8>) {
    use rmpv::Value as Doc;
    let encoded = |value: &Doc| {
        let mut key = Vec::new();
        append_document_key(value, &mut key);
        key
    };
    match value {
        Doc::Nil => out.push(0),
        Doc::Boolean(b) => out.extend_from_slice(&[1, u8::from(*b)]),
        Doc::Integer(n) => {
            let whole = n
                .as_i64()
                .map(i128::from)
                .or_else(|| n.as_u64().map(i128::from));
            append_whole(whole.unwrap_or_default(), out);
        }
        Doc::F32(f) => append_float(f64::from(*f), out),
        Doc::F64(f) => append_float(*f, out),
        Doc::String(s) => {
            out.push(5);
            append_bytes(s.as_bytes(), out);
        }
        Doc::Binary(b) => {
            out.push(6);
            append_bytes(b, out);
        }
        Doc::Array(items) => {
            let mut items: Vec<Vec<u8>> = items.iter().map(encoded).collect();
            items.sort_unstable();
            out.push(7);
            append_len(items.len(), out);
            items.iter().for_each(|item| append_bytes(item, out));
        }
        Doc::Map(fields) => {
            let mut fields: Vec<(Vec<u8>, Vec<u8>)> = fields
                .iter()
                .map(|(name, value)| (encoded(name), encoded(value)))
                .collect();
            fields.sort_unstable();
            out.push(8);
            append_len(fields.len(), out);
            for (name, value) in &fields {
                append_bytes(name, out);
                append_bytes(value, out);
            }
        }
        Doc::Ext(kind, body) => {
            out.push(9);
            out.push(*kind as u8);
            append_bytes(body, out);
        }
    }
}

/// A number of a document that is whole.
fn append_whole(whole: i128, out: &mut Vec<u8>) {
    out.push(2);
    out.extend_from_slice(&whole.to_be_bytes());
}

/// A float of a document: the integer it equals, when it equals one a
/// document can hold; every NaN alike.
fn append_float(f: f64, out: &mut Vec<u8>) {
    // The integers a document holds, exact as floats; the upper end is one
    // past the last.
    const WHOLE: core::ops::Range<f64> = -9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0;
    if f.is_nan() {
        out.push(3);
    } else if WHOLE.contains(&f) && f % 1.0 == 0.0 {
        append_whole(f as i128, out);
    } else {
        out.push(4);
        out.extend_from_slice(&f.to_bits().to_be_bytes());
    }
}

/// What [`append_len`] writes.
const LEN_BYTES: usize = size_of::<u64>();

fn append_len(len: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(&(len as u64).to_be_bytes());
}

fn append_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    append_len(bytes.len(), out);
    out.extend_from_slice(bytes);
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

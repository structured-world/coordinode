//! Edge storage: posting list key encoding and adjacency list management.
//!
//! Edges are stored as posting lists per edge type and direction:
//!
//! ```text
//! Forward:  adj:<EDGE_TYPE>:out:<source_id u64 BE>  → sorted [target_id, ...]
//! Reverse:  adj:<EDGE_TYPE>:in:<target_id u64 BE>   → sorted [source_id, ...]
//! ```
//!
//! Both forward and reverse posting lists are maintained on every write/delete
//! to enable efficient traversal in both directions.
//!
//! A type may have any name. In a key it stands as [`push_edge_type`] writes
//! it, without a ':', so the first ':' after it ends it and no type's keys
//! begin as another's do.

use alloc::borrow::Cow;
use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::node::{NodeId, PropertyValue, skip_property_value};
use crate::schema::definition::PropertyType;

// -- Key encoding --

/// Begins an escape in a type's name within a key. Its own escape and that of
/// ':' follow it as one byte more, neither of them a ':'.
const NAME_ESCAPE: u8 = 0x01;
const ESCAPED_ESCAPE: u8 = 0x01;
const ESCAPED_COLON: u8 = 0x02;

fn is_escaped(byte: u8) -> bool {
    byte == b':' || byte == NAME_ESCAPE
}

/// Append `edge_type` to `key` as keys hold it: the name itself, a ':' or a
/// U+0001 in it escaped.
pub fn push_edge_type(key: &mut Vec<u8>, edge_type: &str) {
    let mut rest = edge_type.as_bytes();
    while let Some(at) = rest.iter().position(|&b| is_escaped(b)) {
        key.extend_from_slice(&rest[..at]);
        let escaped = if rest[at] == b':' {
            ESCAPED_COLON
        } else {
            ESCAPED_ESCAPE
        };
        key.extend_from_slice(&[NAME_ESCAPE, escaped]);
        rest = &rest[at + 1..];
    }
    key.extend_from_slice(rest);
}

/// The bytes [`push_edge_type`] appends for `edge_type`.
pub fn edge_type_key_len(edge_type: &str) -> usize {
    edge_type.len() + edge_type.bytes().filter(|&b| is_escaped(b)).count()
}

/// The name [`push_edge_type`] wrote as `in_key`; `None` for bytes it writes
/// for no name. Borrowed unless the name has something escaped.
pub fn decode_edge_type_name(in_key: &[u8]) -> Option<Cow<'_, str>> {
    if !in_key.iter().any(|&b| is_escaped(b)) {
        return core::str::from_utf8(in_key).ok().map(Cow::Borrowed);
    }
    let mut name = Vec::with_capacity(in_key.len());
    let mut bytes = in_key.iter().copied();
    while let Some(byte) = bytes.next() {
        name.push(match byte {
            b':' => return None,
            NAME_ESCAPE => match bytes.next()? {
                ESCAPED_ESCAPE => NAME_ESCAPE,
                ESCAPED_COLON => b':',
                _ => return None,
            },
            byte => byte,
        });
    }
    String::from_utf8(name).ok().map(Cow::Owned)
}

/// The type a key of an adjacency list or of a relationship's record names, as
/// the key holds it: two keys name one type when these bytes are the same.
/// [`decode_edge_type_name`] reads the name.
pub fn edge_type_in_key(key: &[u8]) -> Option<&[u8]> {
    let rest = key
        .strip_prefix(b"adj:")
        .or_else(|| key.strip_prefix(b"edgeprop:"))?;
    let end = rest.iter().position(|&b| b == b':')?;
    Some(&rest[..end])
}

/// What stands between the type and the node in an adjacency key.
fn adj_side(direction: AdjDirection) -> &'static [u8] {
    match direction {
        AdjDirection::Out => b":out:",
        AdjDirection::In => b":in:",
    }
}

/// Append the key of the adjacency list of `node` on one side of `edge_type`
/// to `out`, for a caller that makes many in one buffer: `adj:<edge_type>`,
/// `:out:` or `:in:`, and the node's id, big-endian.
pub fn push_adj_key(out: &mut Vec<u8>, edge_type: &str, node: NodeId, direction: AdjDirection) {
    out.extend_from_slice(b"adj:");
    push_edge_type(out, edge_type);
    out.extend_from_slice(adj_side(direction));
    out.extend_from_slice(&node.as_raw().to_be_bytes());
}

/// The length of every key [`push_adj_key`] makes for one side of
/// `edge_type`.
pub fn adj_key_len(edge_type: &str, direction: AdjDirection) -> usize {
    4 + edge_type_key_len(edge_type) + adj_side(direction).len() + 8
}

fn encode_adj_key(edge_type: &str, node: NodeId, direction: AdjDirection) -> Vec<u8> {
    let mut key = Vec::with_capacity(adj_key_len(edge_type, direction));
    push_adj_key(&mut key, edge_type, node, direction);
    key
}

/// Encode a forward adjacency key: `adj:<edge_type>:out:<source_id BE>`, in a
/// buffer of its own ([`push_adj_key`] makes one in the caller's).
pub fn encode_adj_key_forward(edge_type: &str, source_id: NodeId) -> Vec<u8> {
    encode_adj_key(edge_type, source_id, AdjDirection::Out)
}

/// Encode a reverse adjacency key: `adj:<edge_type>:in:<target_id BE>`, as
/// [`encode_adj_key_forward`] does.
pub fn encode_adj_key_reverse(edge_type: &str, target_id: NodeId) -> Vec<u8> {
    encode_adj_key(edge_type, target_id, AdjDirection::In)
}

/// What the adjacency keys of every node on one side of `edge_type` begin
/// with: `adj:<edge_type>:out:` or `adj:<edge_type>:in:`. The node's id
/// follows it.
pub fn adj_key_prefix(edge_type: &str, direction: AdjDirection) -> Vec<u8> {
    let mut prefix = encode_adj_key(edge_type, NodeId::from_raw(0), direction);
    prefix.truncate(prefix.len() - size_of::<u64>());
    prefix
}

/// Encode a split adjacency key: `adj_split:<edge_type>:<dir>:<node_id BE>:<start_uid BE>`.
///
/// Split keys reference a specific part of a super-node's posting list.
/// The `start_uid` identifies which split fragment this key points to.
pub fn encode_adj_split_key(
    edge_type: &str,
    direction: AdjDirection,
    node_id: NodeId,
    start_uid: u64,
) -> Vec<u8> {
    let side = adj_side(direction);
    let mut key = Vec::with_capacity(10 + edge_type_key_len(edge_type) + side.len() + 8 + 1 + 8);
    key.extend_from_slice(b"adj_split:");
    push_edge_type(&mut key, edge_type);
    key.extend_from_slice(side);
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&start_uid.to_be_bytes());
    key
}

// -- Edge property key encoding --

/// The edge type a record's key names, whatever shape of record it is: the
/// one of its pair, or one of several.
pub fn edgeprop_key_type(key: &[u8]) -> Option<Cow<'_, str>> {
    let rest = key.strip_prefix(b"edgeprop:")?;
    let end = rest.iter().position(|&b| b == b':')?;
    decode_edge_type_name(&rest[..end])
}

/// Encode an edge property key: `edgeprop:<edge_type>:<source_id BE>:<target_id BE>`.
///
/// Edge properties (facets) are stored separately from the posting list,
/// keyed by the specific edge `(type, source, target)`. This allows updating
/// edge properties without rewriting the entire posting list.
pub fn encode_edgeprop_key(edge_type: &str, source_id: NodeId, target_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(edgeprop_key_len(edge_type));
    push_edgeprop_key(&mut key, edge_type, source_id, target_id);
    key
}

/// The length of every key [`encode_edgeprop_key`] makes for `edge_type`.
pub fn edgeprop_key_len(edge_type: &str) -> usize {
    9 + edge_type_key_len(edge_type) + 1 + 8 + 1 + 8
}

/// Append the key [`encode_edgeprop_key`] gives to `out`, for a caller that
/// makes many in one buffer.
pub fn push_edgeprop_key(out: &mut Vec<u8>, edge_type: &str, source_id: NodeId, target_id: NodeId) {
    push_edgeprop_type(out, edge_type);
    push_edgeprop_ends(out, source_id, target_id);
}

/// Append what the keys of every edge property record of `edge_type` start
/// with. [`push_edgeprop_ends`] goes after it.
pub fn push_edgeprop_type(out: &mut Vec<u8>, edge_type: &str) {
    out.extend_from_slice(b"edgeprop:");
    push_edge_type(out, edge_type);
    out.push(b':');
}

/// Append the pair of nodes to a key that names its type already.
pub fn push_edgeprop_ends(out: &mut Vec<u8>, source_id: NodeId, target_id: NodeId) {
    out.extend_from_slice(&source_id.as_raw().to_be_bytes());
    out.push(b':');
    out.extend_from_slice(&target_id.as_raw().to_be_bytes());
}

/// Append what `discriminator` tells the edge apart by to a key that names its
/// pair already: nothing for a value [`discriminated_edgeprop_key_len`] gives
/// no length for.
pub fn push_edgeprop_discriminator(out: &mut Vec<u8>, discriminator: &PropertyValue) {
    if let Some(suffix) = discriminator_suffix(discriminator) {
        out.push(b':');
        out.extend_from_slice(suffix.as_bytes());
    }
}

/// Append the version starting at `valid_from_ms` to a key that names its pair
/// already.
pub fn push_edgeprop_version(out: &mut Vec<u8>, valid_from_ms: i64) {
    out.push(b':');
    out.extend_from_slice(&encode_valid_from_sortable(valid_from_ms));
}

/// Decode an edge property key into its components.
///
/// Returns `None` if the key doesn't match the expected format.
pub fn decode_edgeprop_key(key: &[u8]) -> Option<(String, NodeId, NodeId)> {
    if !key.starts_with(b"edgeprop:") {
        return None;
    }
    // Last 17 bytes: src(8) + ':' + tgt(8)
    if key.len() < 9 + 1 + 8 + 1 + 8 {
        return None;
    }
    let src_start = key.len() - 8 - 1 - 8;
    let tgt_start = key.len() - 8;

    // Check separator between src and tgt
    if key[src_start + 8] != b':' {
        return None;
    }

    let edge_type_end = src_start - 1; // position of ':' before src
    if key[edge_type_end] != b':' {
        return None;
    }

    let edge_type = decode_edge_type_name(&key[9..edge_type_end])?;
    let source_id = u64::from_be_bytes(key[src_start..src_start + 8].try_into().ok()?);
    let target_id = u64::from_be_bytes(key[tgt_start..tgt_start + 8].try_into().ok()?);

    Some((
        edge_type.into_owned(),
        NodeId::from_raw(source_id),
        NodeId::from_raw(target_id),
    ))
}

// -- Temporal edge property keys --
//
// Temporal edges keep one edgeprop entry per valid_from. The key is the
// regular `(type, src, tgt)` triple followed by a sortable i64-BE encoding
// of the validity start. Sorting by `valid_from` lets a single prefix scan
// of `edgeprop:<TYPE>:<src>:<tgt>:` enumerate every version of the edge in
// chronological order, and a bounded range scan with `valid_from_upper_bound_key`
// answers "active at time T" queries in O(log versions).

/// Encode `valid_from` (Unix epoch microseconds, signed) as 8 bytes sorted
/// lexicographically ascending by numeric value. Negative values use sign-flip
/// so timestamps before the epoch sort before positive ones; the result is a
/// total order matching `i64` comparison.
pub(crate) fn encode_valid_from_sortable(valid_from_ms: i64) -> [u8; 8] {
    ((valid_from_ms as u64) ^ (1u64 << 63)).to_be_bytes()
}

pub(crate) fn decode_valid_from_sortable(bytes: [u8; 8]) -> i64 {
    (u64::from_be_bytes(bytes) ^ (1u64 << 63)) as i64
}

/// Encode a temporal edge property key:
/// `edgeprop:<edge_type>:<source_id BE>:<target_id BE>:<valid_from sortable>`.
///
/// One entry per version. Multiple versions of the same `(src, tgt)` pair
/// coexist; an "active at T" query prefix-scans `temporal_edgeprop_pair_prefix`
/// and stops at `valid_from_upper_bound_key`.
pub fn encode_temporal_edgeprop_key(
    edge_type: &str,
    source_id: NodeId,
    target_id: NodeId,
    valid_from_ms: i64,
) -> Vec<u8> {
    let start = encode_valid_from_sortable(valid_from_ms);
    encode_edgeprop_instance_key(edge_type, source_id, target_id, &start)
}

/// Decode a temporal edge property key into `(edge_type, src, tgt, valid_from)`.
/// Returns `None` if the key isn't well-formed.
pub fn decode_temporal_edgeprop_key(key: &[u8]) -> Option<(String, NodeId, NodeId, i64)> {
    if !key.starts_with(b"edgeprop:") {
        return None;
    }
    // Tail: src(8) + ':' + tgt(8) + ':' + valid_from(8) = 27 bytes.
    if key.len() < 9 + 1 + 8 + 1 + 8 + 1 + 8 {
        return None;
    }
    let vf_start = key.len() - 8;
    let tgt_start = vf_start - 1 - 8;
    let src_start = tgt_start - 1 - 8;
    if key[src_start + 8] != b':' || key[tgt_start + 8] != b':' {
        return None;
    }
    let edge_type_end = src_start - 1;
    if key[edge_type_end] != b':' {
        return None;
    }

    let edge_type = decode_edge_type_name(&key[9..edge_type_end])?;
    let source_id = u64::from_be_bytes(key[src_start..src_start + 8].try_into().ok()?);
    let target_id = u64::from_be_bytes(key[tgt_start..tgt_start + 8].try_into().ok()?);
    let valid_from_bytes: [u8; 8] = key[vf_start..vf_start + 8].try_into().ok()?;
    let valid_from = decode_valid_from_sortable(valid_from_bytes);

    Some((
        edge_type.into_owned(),
        NodeId::from_raw(source_id),
        NodeId::from_raw(target_id),
        valid_from,
    ))
}

/// Prefix matching every temporal edgeprop entry for a given `(type, src, tgt)`
/// pair: `edgeprop:<TYPE>:<src>:<tgt>:`. Use for full-version enumeration.
pub fn temporal_edgeprop_pair_prefix(
    edge_type: &str,
    source_id: NodeId,
    target_id: NodeId,
) -> Vec<u8> {
    encode_edgeprop_instance_key(edge_type, source_id, target_id, &[])
}

/// The length of the key [`encode_edgeprop_instance_key`] makes for a suffix
/// of `suffix_len` bytes.
pub fn edgeprop_instance_key_len(edge_type: &str, suffix_len: usize) -> usize {
    9 + edge_type_key_len(edge_type) + 1 + 8 + 1 + 8 + 1 + suffix_len
}

/// The key of the instance an already encoded discriminator `suffix`
/// identifies: `edgeprop:<TYPE>:<src>:<tgt>:<suffix>`, in one allocation.
pub fn encode_edgeprop_instance_key(
    edge_type: &str,
    source_id: NodeId,
    target_id: NodeId,
    suffix: &[u8],
) -> Vec<u8> {
    let mut key = Vec::with_capacity(edgeprop_instance_key_len(edge_type, suffix.len()));
    key.extend_from_slice(b"edgeprop:");
    push_edge_type(&mut key, edge_type);
    key.push(b':');
    key.extend_from_slice(&source_id.as_raw().to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&target_id.as_raw().to_be_bytes());
    key.push(b':');
    key.extend_from_slice(suffix);
    key
}

/// Append to a key that names its pair the exclusive end of its versions
/// starting no later than `upper_ms`, or of all its records when that is
/// `None` or leaves out no version.
pub fn push_edgeprop_versions_end(out: &mut Vec<u8>, upper_ms: Option<i64>) {
    match upper_ms.and_then(|upper| upper.checked_add(1)) {
        Some(after) => push_edgeprop_version(out, after),
        // Next after the separator every one of them has there.
        None => out.push(b':' + 1),
    }
}

// -- Discriminated edge property keys --
//
// A `DISCRIMINATED BY (col)` edge type stores one edgeprop entry per discriminator
// value, keyed `edgeprop:<TYPE>:<src>:<tgt>:<discriminator>`. The discriminator is
// the LAST key component, so its encoding is order-preserving: a literal-equality
// predicate is a point lookup, a range predicate is a bounded prefix scan, and a
// bare pair prefix (`temporal_edgeprop_pair_prefix`, which is discriminator-agnostic)
// enumerates every instance. Adj posting set semantics are unchanged — a target
// appears iff at least one instance exists.
//
// TEMPORAL is the special case `DISCRIMINATED BY (valid_from)`: a `Timestamp`
// discriminator encodes to the same i64 sortable bytes as `valid_from`, so the two
// share one storage shape (no parallel path). `temporal_edgeprop_key_matches_disc`
// in the tests proves the byte-identity.

/// Order-preserving 8-byte encoding of an `f64` (total order matching `f64`
/// comparison, NaN sorting last). Positive: set the sign bit; negative: flip all
/// bits. The inverse of [`decode_f64_sortable`].
pub(crate) fn encode_f64_sortable(v: f64) -> [u8; 8] {
    let bits = v.to_bits();
    let sortable = if bits & (1u64 << 63) == 0 {
        bits | (1u64 << 63)
    } else {
        !bits
    };
    sortable.to_be_bytes()
}

pub(crate) fn decode_f64_sortable(bytes: [u8; 8]) -> f64 {
    let sortable = u64::from_be_bytes(bytes);
    let bits = if sortable & (1u64 << 63) != 0 {
        sortable & !(1u64 << 63)
    } else {
        !sortable
    };
    f64::from_bits(bits)
}

/// Encode a discriminator value as an order-preserving key suffix.
///
/// Supported discriminator types: `Int` / `Timestamp` (8-byte sign-flipped BE,
/// byte-identical to temporal `valid_from`), `Float` (8-byte sortable), `Bool`
/// (1 byte), `String` (raw UTF-8), `Binary` (the bytes verbatim) and `Blob`
/// (the serialized blob reference).
/// Every encoding is the complete value, so two keys are equal exactly when the
/// values are equal; no digest stands in for a value. `String`, `Binary` and
/// `Blob` carry no length prefix: the discriminator is the last key component
/// (so the encoding is unambiguous without one, whatever bytes it holds; an
/// empty suffix is the empty value) and raw bytes keep byte-order ==
/// value-order, which the planner relies on for range push-down on the
/// discriminator column. `Float` negative zero is positive zero, as `=` has it;
/// NaN, equal to nothing, identifies nothing. Returns `None` for NaN and for
/// any other (unsupported) `Value`.
pub fn encode_discriminator_value(value: &PropertyValue) -> Option<Vec<u8>> {
    discriminator_suffix(value).map(|suffix| suffix.as_bytes().to_vec())
}

/// The key suffix of a discriminator value: made in place for a value of
/// fixed width, borrowed from the value for one that is its own bytes.
enum DiscriminatorSuffix<'v> {
    Word([u8; 8]),
    Byte([u8; 1]),
    Bytes(&'v [u8]),
}

impl DiscriminatorSuffix<'_> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Word(word) => word,
            Self::Byte(byte) => byte,
            Self::Bytes(bytes) => bytes,
        }
    }
}

/// The one encoding of discriminator values, as
/// [`encode_discriminator_value`] documents it.
fn discriminator_suffix(value: &PropertyValue) -> Option<DiscriminatorSuffix<'_>> {
    match value {
        PropertyValue::Int(v) | PropertyValue::Timestamp(v) => {
            Some(DiscriminatorSuffix::Word(encode_valid_from_sortable(*v)))
        }
        PropertyValue::Float(f) if f.is_nan() => None,
        // `-0.0 + 0.0` is `+0.0`: one key for the two zeros `=` equates.
        PropertyValue::Float(f) => Some(DiscriminatorSuffix::Word(encode_f64_sortable(*f + 0.0))),
        PropertyValue::Bool(b) => Some(DiscriminatorSuffix::Byte([u8::from(*b)])),
        PropertyValue::String(s) => Some(DiscriminatorSuffix::Bytes(s.as_bytes())),
        PropertyValue::Binary(bytes) | PropertyValue::Blob(bytes) => {
            Some(DiscriminatorSuffix::Bytes(bytes))
        }
        _ => None,
    }
}

/// Decode a discriminator key suffix back into a `Value`, given the declared
/// discriminator [`PropertyType`] (read from the edge type schema by the caller,
/// as the store stays schema-agnostic). The declared type alone says what the
/// bytes are: eight bytes of a `Binary` are those bytes, never an instant.
pub fn decode_discriminator_value(bytes: &[u8], kind: &PropertyType) -> Option<PropertyValue> {
    match kind {
        PropertyType::Int => Some(PropertyValue::Int(decode_valid_from_sortable(
            bytes.try_into().ok()?,
        ))),
        PropertyType::Timestamp => Some(PropertyValue::Timestamp(decode_valid_from_sortable(
            bytes.try_into().ok()?,
        ))),
        PropertyType::Float => Some(PropertyValue::Float(decode_f64_sortable(
            bytes.try_into().ok()?,
        ))),
        PropertyType::Bool => match bytes {
            [0] => Some(PropertyValue::Bool(false)),
            [1] => Some(PropertyValue::Bool(true)),
            _ => None,
        },
        PropertyType::String => Some(PropertyValue::String(
            std::str::from_utf8(bytes).ok()?.to_string(),
        )),
        PropertyType::Binary => Some(PropertyValue::Binary(bytes.to_vec())),
        PropertyType::Blob => Some(PropertyValue::Blob(bytes.to_vec())),
        _ => None,
    }
}

/// The longest edge property key the store holds: it keeps a key's length in
/// two bytes. A discriminator is never cut to fit.
pub const MAX_EDGEPROP_KEY_LEN: usize = u16::MAX as usize;

/// Encode a discriminated edge property key:
/// `edgeprop:<edge_type>:<src BE>:<tgt BE>:<discriminator>`.
///
/// Returns `None` if `discriminator` is not a supported discriminator type.
pub fn encode_discriminated_edgeprop_key(
    edge_type: &str,
    source_id: NodeId,
    target_id: NodeId,
    discriminator: &PropertyValue,
) -> Option<Vec<u8>> {
    let suffix = discriminator_suffix(discriminator)?;
    Some(encode_edgeprop_instance_key(
        edge_type,
        source_id,
        target_id,
        suffix.as_bytes(),
    ))
}

/// The length of the key [`encode_discriminated_edgeprop_key`] makes, without
/// making it: a value too long for a key is refused before it is copied.
///
/// Returns `None` where the encoding does.
pub fn discriminated_edgeprop_key_len(
    edge_type: &str,
    discriminator: &PropertyValue,
) -> Option<usize> {
    let suffix = discriminator_suffix(discriminator)?;
    Some(edgeprop_instance_key_len(
        edge_type,
        suffix.as_bytes().len(),
    ))
}

/// Decode a discriminated edge property key into
/// `(edge_type, src, tgt, discriminator)`, given the discriminator's declared type.
///
/// Forward-parses (a type's name in a key has no ':') so a variable-length
/// `String`, `Binary` or `Blob` discriminator decodes unambiguously, one holding
/// ':' included.
pub fn decode_discriminated_edgeprop_key(
    key: &[u8],
    kind: &PropertyType,
) -> Option<(String, NodeId, NodeId, PropertyValue)> {
    let (edge_type, source, target, encoded) = split_discriminated_edgeprop_key(key)?;
    let discriminator = decode_discriminator_value(encoded, kind)?;
    Some((edge_type.into_owned(), source, target, discriminator))
}

/// The parts of an instance key, `edgeprop:<type>:<src>:<tgt>:<identity>`,
/// without decoding the identity: the type, the pair and the encoded
/// discriminator. A plain edge's facet key, which has no identity part, and
/// keys of other families are `None`.
pub fn split_discriminated_edgeprop_key(
    key: &[u8],
) -> Option<(Cow<'_, str>, NodeId, NodeId, &[u8])> {
    let rest = key.strip_prefix(b"edgeprop:")?;
    let type_end = rest.iter().position(|&b| b == b':')?;
    let edge_type = decode_edge_type_name(&rest[..type_end])?;
    let tail = &rest[type_end + 1..];
    // src(8) ':' tgt(8) ':' <discriminator>
    if tail.len() < 8 + 1 + 8 + 1 {
        return None;
    }
    if tail[8] != b':' || tail[17] != b':' {
        return None;
    }
    let source_id = u64::from_be_bytes(tail[0..8].try_into().ok()?);
    let target_id = u64::from_be_bytes(tail[9..17].try_into().ok()?);
    Some((
        edge_type,
        NodeId::from_raw(source_id),
        NodeId::from_raw(target_id),
        &tail[18..],
    ))
}

// -- Edge properties (facets) --

/// Properties on a specific edge (facets).
///
/// Stored separately from the posting list at key `edgeprop:<TYPE>:<src>:<tgt>`.
/// Uses interned field IDs (u32 keys) and `PropertyValue` values,
/// same as `NodeRecord` for consistency.
///
/// Supported types: string, int64, float64, bool, datetime (as string),
/// vector, binary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EdgeProperties {
    /// Properties keyed by interned field ID.
    pub props: HashMap<u32, PropertyValue>,
}

impl EdgeProperties {
    /// Create empty edge properties.
    pub fn new() -> Self {
        Self {
            props: HashMap::new(),
        }
    }

    /// Set a property by interned field ID.
    pub fn set(&mut self, field_id: u32, value: PropertyValue) {
        self.props.insert(field_id, value);
    }

    /// Get a property by interned field ID.
    pub fn get(&self, field_id: u32) -> Option<&PropertyValue> {
        self.props.get(&field_id)
    }

    /// Remove a property.
    pub fn remove(&mut self, field_id: u32) -> Option<PropertyValue> {
        self.props.remove(&field_id)
    }

    /// Number of properties.
    pub fn len(&self) -> usize {
        self.props.len()
    }

    /// Whether there are no properties.
    pub fn is_empty(&self) -> bool {
        self.props.is_empty()
    }

    /// Serialize to the canonical edge-property wire format.
    pub fn to_msgpack(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        let pairs: Vec<(u32, PropertyValue)> =
            self.props.iter().map(|(k, v)| (*k, v.clone())).collect();
        encode_edge_props(&pairs)
    }

    /// Deserialize from the canonical edge-property wire format.
    pub fn from_msgpack(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        let props = decode_edge_props(data)?.into_iter().collect();
        Ok(Self { props })
    }
}

impl Default for EdgeProperties {
    fn default() -> Self {
        Self::new()
    }
}

/// Encode an edge-property facet set to the single canonical on-disk wire
/// format: a MessagePack array of `(field_id, value)` pairs
/// sorted ascending by `field_id`, duplicate field ids collapsed last-wins.
///
/// This is the ONLY edge-property value encoder in the tree. Every writer
/// — the query executor, [`EdgeProperties::to_msgpack`], backup restore —
/// routes through it so the `edgeprop:` partition holds exactly one byte
/// layout (no dual-format readers). Sorting makes the bytes
/// deterministic: the same logical facet set always yields the same bytes
/// regardless of insertion order or `HashMap` iteration order, which is a
/// hard requirement for page-ECC, block dedup, and snapshot diffing.
pub fn encode_edge_props(
    props: &[(u32, PropertyValue)],
) -> Result<Vec<u8>, rmp_serde::encode::Error> {
    rmp_serde::to_vec(&CanonicalEdgeProps::of(props))
}

/// An edge's properties as [`encode_edge_props`] writes them, for a writer
/// that pays for the bytes before it makes them.
pub struct CanonicalEdgeProps<'p> {
    props: &'p [(u32, PropertyValue)],
    /// Which of them are written, in what order, unless it is all of them as
    /// they stand.
    order: Option<Vec<usize>>,
}

impl<'p> CanonicalEdgeProps<'p> {
    fn stand_in_order(props: &[(u32, PropertyValue)]) -> bool {
        props.is_sorted_by(|a, b| a.0 < b.0)
    }

    /// Bytes [`Self::of`] takes to order `props`: none when they are.
    pub fn sorting_bytes(props: &[(u32, PropertyValue)]) -> u64 {
        if Self::stand_in_order(props) {
            return 0;
        }
        core::mem::size_of_val(props) as u64 / core::mem::size_of::<(u32, PropertyValue)>() as u64
            * core::mem::size_of::<usize>() as u64
    }

    /// `props` in the order they are written.
    pub fn of(props: &'p [(u32, PropertyValue)]) -> Self {
        let order = (!Self::stand_in_order(props)).then(|| {
            let mut order: Vec<usize> = (0..props.len()).collect();
            order.sort_unstable_by_key(|&at| (props[at].0, at));
            // The last value given to a field is the one it has.
            order.dedup_by(|later, kept| {
                let same = props[*later].0 == props[*kept].0;
                if same {
                    *kept = *later;
                }
                same
            });
            order
        });
        Self { props, order }
    }

    /// The bytes they take encoded.
    ///
    /// # Errors
    ///
    /// A value that does not encode.
    pub fn encoded_len(&self) -> Result<usize, rmp_serde::encode::Error> {
        let mut told = crate::graph::doc_delta::EncodedLen(0);
        rmp_serde::encode::write(&mut told, self)?;
        Ok(told.0)
    }

    /// Encode them into a buffer of `len` bytes, which [`Self::encoded_len`]
    /// told.
    ///
    /// # Errors
    ///
    /// As [`Self::encoded_len`].
    pub fn to_msgpack_sized(&self, len: usize) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        let mut bytes = Vec::with_capacity(len);
        rmp_serde::encode::write(&mut bytes, self)?;
        Ok(bytes)
    }
}

impl Serialize for CanonicalEdgeProps<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.order {
            None => serializer.collect_seq(self.props),
            Some(order) => serializer.collect_seq(order.iter().map(|&at| &self.props[at])),
        }
    }
}

/// What a decoded list of edge properties allocates.
pub fn edge_props_held_bytes(props: &Vec<(u32, PropertyValue)>) -> u64 {
    let slots = props.capacity() * core::mem::size_of::<(u32, PropertyValue)>();
    let values = props.iter().map(|(_, value)| value.allocated_bytes());
    slots as u64 + values.sum::<u64>()
}

/// Decode an edge-property facet set from the canonical wire format.
/// Counterpart to [`encode_edge_props`]. Returns the pairs in
/// stored (sorted-by-`field_id`) order.
pub fn decode_edge_props(
    bytes: &[u8],
) -> Result<Vec<(u32, PropertyValue)>, rmp_serde::decode::Error> {
    rmp_serde::from_slice(bytes)
}

/// An upper bound of the heap bytes [`decode_edge_props`] takes for `bytes`,
/// read from markers and lengths alone: what a reader holding to a memory
/// budget reserves before decoding.
///
/// # Errors
///
/// `bytes` are no list of properties, or end before what they declare.
pub fn edge_props_decode_bound(bytes: &[u8]) -> Result<usize, rmp_serde::decode::Error> {
    /// The decoder makes room at once for as many as told, up to this many
    /// bytes of them.
    const AT_ONCE: usize = 1 << 20;
    let stored = stored_edge_props(bytes)?;
    let slots = stored.len() * core::mem::size_of::<(u32, PropertyValue)>();
    // Past that it doubles, the list it moves from still there.
    let list = if slots <= AT_ONCE { slots } else { 3 * slots };
    stored
        .map(|p| p.map(|p| p.decode_bound))
        .try_fold(list, |sum, bound| Ok(sum + bound?))
}

/// One property of a stored record, found without decoding its value.
#[derive(Debug, Clone, Copy)]
pub struct StoredEdgeProp<'b> {
    /// The id its name is stored under.
    pub field: u32,
    /// An upper bound of the heap bytes [`Self::decode`] takes.
    pub decode_bound: usize,
    value: &'b [u8],
}

impl StoredEdgeProp<'_> {
    /// Its value.
    ///
    /// # Errors
    ///
    /// The bytes are no property value.
    pub fn decode(&self) -> Result<PropertyValue, rmp_serde::decode::Error> {
        rmp_serde::from_slice(self.value)
    }
}

/// The properties [`encode_edge_props`] stored in `bytes`, in their order,
/// each found by markers and lengths alone: a reader of a few of them takes
/// no memory for the others.
///
/// # Errors
///
/// `bytes` are no list of properties; each item, when it ends before what it
/// declares.
pub fn stored_edge_props(
    bytes: &[u8],
) -> Result<
    impl ExactSizeIterator<Item = Result<StoredEdgeProp<'_>, rmp_serde::decode::Error>>,
    rmp_serde::decode::Error,
> {
    fn syntax(what: &str, e: &dyn core::fmt::Display) -> rmp_serde::decode::Error {
        rmp_serde::decode::Error::Syntax(format!("relationship {what}: {e}"))
    }
    let mut rest = bytes;
    let count = rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("properties", &e))?;
    // Every property takes a byte at least: a list declaring more than the
    // bytes left is refused before its declared size counts for anything.
    if count as usize > rest.len() {
        return Err(syntax(
            "properties",
            &format_args!("{count} declared, {} bytes left", rest.len()),
        ));
    }
    Ok((0..count as usize).map(move |_| {
        let parts = rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("property", &e))?;
        if parts != 2 {
            return Err(syntax("property", &format_args!("{parts} parts")));
        }
        let field =
            rmp::decode::read_int::<u32, _>(&mut rest).map_err(|e| syntax("property id", &e))?;
        let from = rest;
        let decode_bound = skip_property_value(&mut rest).map_err(|e| syntax("property", &e))?;
        Ok(StoredEdgeProp {
            field,
            decode_bound,
            value: &from[..from.len() - rest.len()],
        })
    }))
}

/// Direction of an adjacency key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjDirection {
    Out,
    In,
}

/// Decoded adjacency key components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjKeyParts {
    pub edge_type: String,
    pub direction: AdjDirection,
    pub node_id: NodeId,
}

/// Decode an adjacency key into its components.
///
/// Returns `None` if the key doesn't match the expected format.
pub fn decode_adj_key(key: &[u8]) -> Option<AdjKeyParts> {
    let (edge_type, direction, node_id) = split_adj_key(key)?;
    Some(AdjKeyParts {
        edge_type: edge_type.into_owned(),
        direction,
        node_id,
    })
}

/// The type, side and node of an adjacency key, copying nothing of an
/// ordinary name. The node's id is any eight bytes, a ':' among them
/// included.
pub fn split_adj_key(key: &[u8]) -> Option<(Cow<'_, str>, AdjDirection, NodeId)> {
    let rest = key.strip_prefix(b"adj:")?;
    let type_end = rest.iter().position(|&b| b == b':')?;
    let edge_type = decode_edge_type_name(&rest[..type_end])?;
    let tail = &rest[type_end..];
    let (direction, id) = match tail.strip_prefix(b":out:") {
        Some(id) => (AdjDirection::Out, id),
        None => (AdjDirection::In, tail.strip_prefix(b":in:")?),
    };
    let id = u64::from_be_bytes(id.try_into().ok()?);
    Some((edge_type, direction, NodeId::from_raw(id)))
}

// -- Posting list --

/// A sorted list of node IDs representing adjacency (edges).
///
/// In-memory representation is `Vec<u64>` for O(log n) insert/remove.
/// On-disk format uses group-varint UidPack encoding (2-4x compression).
/// Split posting lists for super-nodes (>512KB) are tracked separately.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PostingList {
    /// Sorted UIDs in ascending order.
    uids: Vec<u64>,
}

impl PostingList {
    /// Create an empty posting list.
    pub fn new() -> Self {
        Self { uids: Vec::new() }
    }

    /// Create a posting list from an already-sorted slice.
    ///
    /// # Panics
    ///
    /// Debug-asserts that the input is sorted and deduplicated.
    pub fn from_sorted(uids: Vec<u64>) -> Self {
        debug_assert!(
            uids.windows(2).all(|w| w[0] < w[1]),
            "uids must be sorted and unique"
        );
        Self { uids }
    }

    /// Insert a UID into the posting list (maintains sorted order).
    ///
    /// Returns `true` if the UID was newly inserted, `false` if already present.
    pub fn insert(&mut self, uid: u64) -> bool {
        match self.uids.binary_search(&uid) {
            Ok(_) => false, // already present
            Err(pos) => {
                self.uids.insert(pos, uid);
                true
            }
        }
    }

    /// Remove a UID from the posting list.
    ///
    /// Returns `true` if the UID was found and removed.
    pub fn remove(&mut self, uid: u64) -> bool {
        match self.uids.binary_search(&uid) {
            Ok(pos) => {
                self.uids.remove(pos);
                true
            }
            Err(_) => false,
        }
    }

    /// Check if a UID is in the posting list.
    pub fn contains(&self, uid: u64) -> bool {
        self.uids.binary_search(&uid).is_ok()
    }

    /// Number of UIDs in the posting list.
    pub fn len(&self) -> usize {
        self.uids.len()
    }

    /// Whether the posting list is empty.
    pub fn is_empty(&self) -> bool {
        self.uids.is_empty()
    }

    /// Iterator over UIDs in sorted order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.uids.iter().copied()
    }

    /// Get the underlying sorted UIDs slice.
    pub fn as_slice(&self) -> &[u64] {
        &self.uids
    }

    /// The sorted UIDs themselves.
    pub fn into_uids(self) -> Vec<u64> {
        self.uids
    }

    /// Serialize to compact binary format (StreamVByte UidPack encoding, V5).
    ///
    /// UIDs are delta-encoded in 256-UID blocks with StreamVByte Coder1234,
    /// achieving 2-4x compression compared to raw u64 encoding with
    /// SIMD-accelerated batch decode.
    pub fn to_bytes(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        let pack = super::codec::encode_uids(&self.uids);
        rmp_serde::to_vec(&pack)
    }

    /// Deserialize from compact binary format (group-varint UidPack encoding).
    pub fn from_bytes(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        Ok(Self::from_pack(&super::codec::UidPack::from_slice(data)?))
    }

    /// The list `pack` holds, in a list of exactly its
    /// [`total_uids`](super::codec::UidPack::total_uids).
    pub fn from_pack(pack: &super::codec::UidPack) -> Self {
        Self {
            uids: super::codec::decode_uids(pack),
        }
    }

    /// [`Self::insert`], `charge` paying for the list where it has to grow.
    ///
    /// # Errors
    ///
    /// The budget's refusal; the list stays as it was.
    pub fn insert_charged(
        &mut self,
        uid: u64,
        charge: &mut crate::budget::MemoryCharge<'_>,
    ) -> Result<bool, crate::budget::BudgetStop> {
        let Err(at) = self.uids.binary_search(&uid) else {
            return Ok(false);
        };
        crate::budget::reserve_charged(&mut self.uids, 1, charge)?;
        self.uids.insert(at, uid);
        Ok(true)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

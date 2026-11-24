//! Document merge operand types for path-targeted partial updates.
//!
//! `DocDelta` operands are written via `storage.merge()` on the `node:` partition:
//! a nested write stores its change alone. The LSM merge function applies
//! deltas during reads and compaction.
//!
//! Wire format: `[PREFIX_DOC_DELTA, msgpack(DocDelta)]`. The prefix byte tells a
//! merge operand from a full NodeRecord (prefix 0x00), and names the rules its
//! path is walked by: an operand written under other rules carries another
//! prefix and is never applied by these.

use serde::{Deserialize, Serialize};

/// Prefix byte for a full NodeRecord (PUT value).
pub const PREFIX_NODE_RECORD: u8 = 0x00;

/// Prefix byte for a DocDelta merge operand, applied by this build's rules: a
/// path walks maps by key and lists by position, and replaces nothing in its
/// way.
pub const PREFIX_DOC_DELTA: u8 = 0x02;

/// Prefix byte of the merge operands release 0.10 wrote. Its paths walked
/// maps only and made a map of whatever else stood in their way, so the same
/// operand over the same record means another document here. This build
/// never applies one: a store holding any is brought forward by the offline
/// migration, or refused.
pub const PREFIX_DOC_DELTA_0_10: u8 = 0x01;

/// Whether `data`, a stored value or merge operand of a node, is a merge
/// operand of either prefix: no record starts with these bytes.
pub fn is_delta_operand(data: &[u8]) -> bool {
    matches!(
        data.first(),
        Some(&PREFIX_DOC_DELTA | &PREFIX_DOC_DELTA_0_10)
    )
}

/// Where a DocDelta path is rooted within a `NodeRecord`.
///
/// - `Extra`: targets `NodeRecord.extra` (string-keyed overflow map for
///   FLEXIBLE/VALIDATED schema mode). Path segments are string keys.
/// - `PropField(u32)`: targets `NodeRecord.props[field_id]` where the field_id
///   was resolved by the executor at write time via `FieldInterner`. The merge
///   function navigates `props[field_id] → Value::Document → sub_path`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum PathTarget {
    /// Target the `extra` overflow map (string keys).
    #[default]
    Extra,
    /// Target `props[field_id]` — the u32 field ID is baked in at write time.
    PropField(u32),
}

/// A document merge operand — one atomic operation on a nested document property.
///
/// Written as merge operands to the `node:` partition. The merge function
/// applies them in seqno order against the base `NodeRecord`.
///
/// ## Commutativity
///
/// - `SetPath` on **different paths**: commutative (conflict-free)
/// - `SetPath` on **same path**: last-writer-wins (seqno order)
/// - `DeletePath`: idempotent (deleting absent path = no-op)
/// - `ArrayPush`: **not** commutative (element order depends on seqno)
/// - `ArrayPull`: idempotent on distinct values
/// - `ArrayAddToSet`: commutative (dedup means order doesn't matter)
/// - `Increment`: commutative (addition is commutative)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DocDelta {
    /// Set a value at a dotted path. Creates intermediate objects if missing.
    SetPath {
        target: PathTarget,
        path: Vec<String>,
        value: rmpv::Value,
    },

    /// Delete a value at a dotted path. Idempotent (missing path = no-op).
    DeletePath {
        target: PathTarget,
        path: Vec<String>,
    },

    /// Append a value to an array at path. Creates array if missing.
    ArrayPush {
        target: PathTarget,
        path: Vec<String>,
        value: rmpv::Value,
    },

    /// Remove first occurrence of a value from an array at path. Idempotent.
    ArrayPull {
        target: PathTarget,
        path: Vec<String>,
        value: rmpv::Value,
    },

    /// Add value to array only if not already present. Commutative.
    ArrayAddToSet {
        target: PathTarget,
        path: Vec<String>,
        value: rmpv::Value,
    },

    /// Atomic numeric increment at path. Commutative.
    Increment {
        target: PathTarget,
        path: Vec<String>,
        amount: f64,
    },

    /// Remove an entire top-level property from the NodeRecord.
    ///
    /// - `PropField(field_id)`: removes `props[field_id]` entirely.
    /// - `Extra`: removes the key named in `key` from the `extra` overflow map.
    ///
    /// Idempotent (removing absent property = no-op). Used by TTL reaper
    /// for Field/Subtree scope deletion without read-modify-write.
    RemoveProperty {
        target: PathTarget,
        /// Key name for Extra target. Unused for PropField (field_id is in target).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
    },

    /// Set an entire top-level property of the NodeRecord to a typed value,
    /// replacing what it held.
    ///
    /// - `PropField(field_id)`: sets `props[field_id]`.
    /// - `Extra`: sets the key named in `key` in the `extra` overflow map.
    ///
    /// The value keeps its type (timestamp, vector, blob, ...), which a
    /// document path delta would not. A `SET n.p = v` writes this instead of
    /// the whole record.
    SetProperty {
        target: PathTarget,
        /// Key name for Extra target. Unused for PropField (field_id is in target).
        /// Always encoded: the operand is a positional array, so a skipped
        /// field would shift `value` into its place.
        key: Option<String>,
        value: crate::graph::types::Value,
    },
}

impl DocDelta {
    /// Encode as a merge operand: `[PREFIX_DOC_DELTA, msgpack(self)]`.
    pub fn encode(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        let msgpack = rmp_serde::to_vec(self)?;
        let mut buf = Vec::with_capacity(1 + msgpack.len());
        buf.push(PREFIX_DOC_DELTA);
        buf.extend_from_slice(&msgpack);
        Ok(buf)
    }

    /// Decode from a merge operand (without the prefix byte).
    /// Caller must strip the `PREFIX_DOC_DELTA` byte before calling.
    pub fn decode(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        rmp_serde::from_slice(data)
    }

    /// Returns the `PathTarget` for this delta.
    pub fn target(&self) -> &PathTarget {
        match self {
            Self::SetPath { target, .. }
            | Self::DeletePath { target, .. }
            | Self::ArrayPush { target, .. }
            | Self::ArrayPull { target, .. }
            | Self::ArrayAddToSet { target, .. }
            | Self::Increment { target, .. }
            | Self::RemoveProperty { target, .. }
            | Self::SetProperty { target, .. } => target,
        }
    }

    /// Apply this delta to an `rmpv::Value` document in place.
    ///
    /// The document should be the node's DOCUMENT-typed property value.
    /// Returns `true` if the document was modified.
    pub fn apply(&self, doc: &mut rmpv::Value) -> bool {
        match self {
            DocDelta::SetPath { path, .. }
            | DocDelta::DeletePath { path, .. }
            | DocDelta::ArrayPush { path, .. }
            | DocDelta::ArrayPull { path, .. }
            | DocDelta::ArrayAddToSet { path, .. }
            | DocDelta::Increment { path, .. } => self.apply_at(doc, path),
            DocDelta::RemoveProperty { .. } | DocDelta::SetProperty { .. } => false,
        }
    }

    /// The value `doc` holds at `path`, as a write walks it: a field of a
    /// map by its name, an element of a list by its position. `None` when
    /// the path names nothing.
    pub fn value_at<'a>(doc: &'a rmpv::Value, path: &[String]) -> Option<&'a rmpv::Value> {
        let mut current = doc;
        for field in path {
            current = match current {
                rmpv::Value::Map(entries) => entries
                    .iter()
                    .find(|(key, _)| key.as_str() == Some(field.as_str()))
                    .map(|(_, value)| value)?,
                rmpv::Value::Array(items) => &items[position(field, items.len())?],
                _ => return None,
            };
        }
        Some(current)
    }

    /// Whether this delta, a write, can be applied to `doc` at `path`: the
    /// path leads, through maps, list positions and values still absent,
    /// to a place the write can take. `false` when it would have to pass
    /// through a scalar, names nothing in a list, or ends at a value of
    /// another kind than the write needs (a list to add to, a number to
    /// increment). A removal is always applicable: one that finds nothing
    /// removes nothing.
    pub fn writable_at(&self, doc: &rmpv::Value, path: &[String]) -> bool {
        // What the write needs to find where the path ends, when anything
        // stands there.
        let fits = |held: &rmpv::Value| match self {
            DocDelta::ArrayPush { .. } | DocDelta::ArrayAddToSet { .. } => held.is_array(),
            DocDelta::Increment { .. } => held.is_number(),
            _ => true,
        };
        if matches!(
            self,
            DocDelta::DeletePath { .. }
                | DocDelta::ArrayPull { .. }
                | DocDelta::RemoveProperty { .. }
                | DocDelta::SetProperty { .. }
        ) {
            return true;
        }
        let mut current = doc;
        for field in path {
            current = match current {
                // Everything below an absent value is made by the write.
                rmpv::Value::Nil => return true,
                rmpv::Value::Map(entries) => {
                    match entries
                        .iter()
                        .find(|(key, _)| key.as_str() == Some(field.as_str()))
                    {
                        Some((_, value)) => value,
                        None => return true,
                    }
                }
                rmpv::Value::Array(items) => match position(field, items.len()) {
                    Some(at) => &items[at],
                    None => return false,
                },
                _ => return false,
            };
        }
        current.is_nil() || fits(current)
    }

    /// Apply this delta to `doc` at `path` instead of its own path: what a
    /// caller holding one property's document does with a delta addressed
    /// from above it. Returns `true` if the document was modified; `false`
    /// also for a path that leads nowhere in `doc`, which is left as it was.
    pub fn apply_at(&self, doc: &mut rmpv::Value, path: &[String]) -> bool {
        match self {
            DocDelta::SetPath { value, .. } => set_at_path(doc, path, value.clone()),
            DocDelta::DeletePath { .. } => delete_at_path(doc, path),
            DocDelta::ArrayPush { value, .. } => array_push(doc, path, value.clone()),
            DocDelta::ArrayPull { value, .. } => array_pull(doc, path, value),
            DocDelta::ArrayAddToSet { value, .. } => array_add_to_set(doc, path, value.clone()),
            DocDelta::Increment { amount, .. } => increment(doc, path, *amount),
            // Whole-property deltas are handled at the merge function level
            // (NodeRecord), not on the rmpv::Value document. No-op here.
            DocDelta::RemoveProperty { .. } | DocDelta::SetProperty { .. } => false,
        }
    }
}

// --- Path manipulation helpers ---
//
// A path names its way through a document one field at a time, and the
// container it stands in decides what a field is: in a map, a key; in a
// list, the position of an element, when the field is a number within the
// list. A write makes the maps a missing value on its way needs, and
// nothing else: a field that names nothing where it stands (a position
// past a list, a name in a list, anything below a scalar) leads nowhere.
// The delta then changes nothing, and what stood in its way stays as it
// was. A writer that holds the document refuses such a write before it
// stages it ([`DocDelta::writable_at`]).

/// Whether two values of a document are the same value: maps by their
/// fields, lists by position, numbers by the value they represent. What
/// `doc_pull` removes and `doc_add_to_set` finds present.
fn same(a: &rmpv::Value, b: &rmpv::Value) -> bool {
    crate::schema::members::same_document::<&str>(a, b, &[])
}

/// The position `field` names in a list of `len` elements.
fn position(field: &str, len: usize) -> Option<usize> {
    // Only the plain decimal form: "+1" and "01" are names, not positions.
    let plain =
        field == "0" || (!field.starts_with('0') && field.bytes().all(|b| b.is_ascii_digit()));
    field.parse::<usize>().ok().filter(|at| plain && *at < len)
}

/// The value field `field` of `container` names, if it names one.
fn child<'a>(container: &'a mut rmpv::Value, field: &str) -> Option<&'a mut rmpv::Value> {
    match container {
        rmpv::Value::Map(entries) => entries
            .iter_mut()
            .find(|(key, _)| key.as_str() == Some(field))
            .map(|(_, value)| value),
        rmpv::Value::Array(items) => {
            let at = position(field, items.len())?;
            items.get_mut(at)
        }
        _ => None,
    }
}

/// Navigate to the value at `path`. `None` when the path leads nowhere.
fn navigate_to<'a>(doc: &'a mut rmpv::Value, path: &[String]) -> Option<&'a mut rmpv::Value> {
    let mut current = doc;
    for field in path {
        current = child(current, field)?;
    }
    Some(current)
}

/// Navigate to the value at `path`, making the maps a missing value on the
/// way needs: an absent value there becomes a map. `None` when the path
/// leads through a list or a scalar it names nothing in.
fn ensure_path<'a>(doc: &'a mut rmpv::Value, path: &[String]) -> Option<&'a mut rmpv::Value> {
    let mut current = doc;
    for field in path {
        current = field_for_write(current, field)?;
    }
    Some(current)
}

/// The value field `field` of `container` names for a write: made, absent,
/// when `container` is a map, which an absent value becomes. `None` in a
/// list the field names no element of, and in a scalar.
fn field_for_write<'a>(container: &'a mut rmpv::Value, field: &str) -> Option<&'a mut rmpv::Value> {
    if container.is_nil() {
        *container = rmpv::Value::Map(Vec::new());
    }
    match container {
        rmpv::Value::Map(entries) => {
            let at = match entries
                .iter()
                .position(|(key, _)| key.as_str() == Some(field))
            {
                Some(at) => at,
                None => {
                    entries.push((rmpv::Value::String(field.into()), rmpv::Value::Nil));
                    entries.len() - 1
                }
            };
            Some(&mut entries[at].1)
        }
        other => child(other, field),
    }
}

/// Set a value at a path, creating intermediate maps where a field of a
/// map is missing.
///
/// Empty path = replace the entire document at the root. Combined with
/// `PathTarget::PropField(fid)`, this lets callers replace `props[fid]`
/// wholesale with a new value (used by e.g. ATTACH DOCUMENT when promoting
/// a graph node back into a single-segment nested property).
fn set_at_path(doc: &mut rmpv::Value, path: &[String], value: rmpv::Value) -> bool {
    match path.is_empty() {
        true => {
            *doc = value;
            true
        }
        false => match ensure_path(doc, path) {
            Some(held) => {
                *held = value;
                true
            }
            None => false,
        },
    }
}

/// Delete the value at a path: a field of a map, or an element of a list,
/// those after it moving down. Returns true if something was removed.
fn delete_at_path(doc: &mut rmpv::Value, path: &[String]) -> bool {
    let Some((last, above)) = path.split_last() else {
        return false;
    };
    // No intermediate is made for a delete: a path that leads nowhere has
    // nothing to remove.
    match navigate_to(doc, above) {
        Some(rmpv::Value::Map(entries)) => {
            let before = entries.len();
            entries.retain(|(key, _)| key.as_str() != Some(last));
            entries.len() < before
        }
        Some(rmpv::Value::Array(items)) => match position(last, items.len()) {
            Some(at) => {
                items.remove(at);
                true
            }
            None => false,
        },
        _ => false,
    }
}

/// The list at `path` for a write that adds to it: an absent value there
/// becomes an empty list. `None` when the path leads nowhere, or to
/// something that is no list.
fn list_at<'a>(doc: &'a mut rmpv::Value, path: &[String]) -> Option<&'a mut Vec<rmpv::Value>> {
    let target = ensure_path(doc, path)?;
    if target.is_nil() {
        *target = rmpv::Value::Array(Vec::new());
    }
    match target {
        rmpv::Value::Array(items) => Some(items),
        _ => None,
    }
}

/// Push a value onto the list at path, creating the list if it is absent.
fn array_push(doc: &mut rmpv::Value, path: &[String], value: rmpv::Value) -> bool {
    match list_at(doc, path) {
        Some(items) => {
            items.push(value);
            true
        }
        None => false,
    }
}

/// Remove the first occurrence of a value from the list at path.
fn array_pull(doc: &mut rmpv::Value, path: &[String], value: &rmpv::Value) -> bool {
    if let Some(rmpv::Value::Array(items)) = navigate_to(doc, path)
        && let Some(at) = items.iter().position(|held| same(held, value))
    {
        items.remove(at);
        return true;
    }
    false
}

/// Add a value to the list at path only if it does not hold it already.
fn array_add_to_set(doc: &mut rmpv::Value, path: &[String], value: rmpv::Value) -> bool {
    match list_at(doc, path) {
        Some(items) if items.iter().any(|held| same(held, &value)) => false,
        Some(items) => {
            items.push(value);
            true
        }
        None => false,
    }
}

/// Atomic increment of a numeric value at path.
fn increment(doc: &mut rmpv::Value, path: &[String], amount: f64) -> bool {
    let Some(target) = ensure_path(doc, path) else {
        return false;
    };
    match target {
        rmpv::Value::Integer(n) => {
            let current = n.as_f64().unwrap_or(0.0);
            let result = current + amount;
            // Preserve integer type if both are integral.
            if amount.fract() == 0.0 && current.fract() == 0.0 {
                *target = rmpv::Value::Integer((result as i64).into());
            } else {
                *target = rmpv::Value::F64(result);
            }
            true
        }
        rmpv::Value::F64(f) => {
            *f += amount;
            true
        }
        rmpv::Value::F32(f) => {
            *target = rmpv::Value::F64(f64::from(*f) + amount);
            true
        }
        rmpv::Value::Nil => {
            // Initialize from zero.
            if amount.fract() == 0.0 {
                *target = rmpv::Value::Integer((amount as i64).into());
            } else {
                *target = rmpv::Value::F64(amount);
            }
            true
        }
        _ => false, // Non-numeric: can't increment.
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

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

/// Why a delta cannot be applied where its path leads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unfit {
    /// The path would pass through a scalar or a null, or names nothing in
    /// a list.
    NotTraversable,
    /// The value where the path ends is of another kind than the delta
    /// works on.
    TypeMismatch,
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

    /// Whether this delta can be applied at `path` of `doc`, the document
    /// its property holds or `None` for a property without a value, told
    /// apart by what stands there. Nothing standing at a field (a map
    /// without it, a property without a value) is no obstacle: a write
    /// makes what it needs, a removal finds nothing to remove. A null that
    /// is stored is a value, not an absence, the property's own included.
    ///
    /// # Errors
    ///
    /// [`Unfit::NotTraversable`]: the path would have to pass through a
    /// scalar or a null, or a write names nothing in a list.
    /// [`Unfit::TypeMismatch`]: the value where the path ends is of another
    /// kind than the delta works on (a list to add to or remove from, a
    /// number to increment).
    pub fn fits_at(&self, doc: Option<&rmpv::Value>, path: &[String]) -> Result<(), Unfit> {
        // Deleting what is not there deletes nothing, wherever the path
        // stops; a whole property is set or removed whatever it held.
        if matches!(
            self,
            DocDelta::DeletePath { .. }
                | DocDelta::RemoveProperty { .. }
                | DocDelta::SetProperty { .. }
        ) {
            return Ok(());
        }
        // `None`: nothing stands here.
        let mut current = doc;
        for field in path {
            current = match current {
                None => None,
                Some(rmpv::Value::Map(entries)) => entries
                    .iter()
                    .find(|(key, _)| key.as_str() == Some(field.as_str()))
                    .map(|(_, value)| value),
                Some(rmpv::Value::Array(items)) => match position(field, items.len()) {
                    Some(at) => Some(&items[at]),
                    // A removal finds nothing there; a write has nowhere
                    // to put what it brings.
                    None if matches!(self, DocDelta::ArrayPull { .. }) => None,
                    None => return Err(Unfit::NotTraversable),
                },
                Some(_) => return Err(Unfit::NotTraversable),
            };
        }
        match (self, current) {
            (_, None) | (DocDelta::SetPath { .. }, _) => Ok(()),
            (
                DocDelta::ArrayPush { .. }
                | DocDelta::ArrayPull { .. }
                | DocDelta::ArrayAddToSet { .. },
                Some(held),
            ) if held.is_array() => Ok(()),
            (DocDelta::Increment { .. }, Some(held)) if held.is_number() => Ok(()),
            _ => Err(Unfit::TypeMismatch),
        }
    }

    /// Apply this delta to `doc` at `path` instead of its own path: what a
    /// caller holding one property's document does with a delta addressed
    /// from above it. Returns `true` if the document was modified; `false`
    /// also for a path that leads nowhere in `doc`, which is left as it was.
    pub fn apply_at(&self, doc: &mut rmpv::Value, path: &[String]) -> bool {
        self.apply_in(doc, path, Root::Held)
    }

    /// Apply this delta at `path` of what a property holds: `None` for a
    /// property without a value, which a write gives one and a removal
    /// leaves without. A null the property holds is a value: nothing is
    /// written below it. Returns `true` if `held` was modified.
    pub fn apply_held(&self, held: &mut Option<rmpv::Value>, path: &[String]) -> bool {
        match held {
            Some(doc) => self.apply_in(doc, path, Root::Held),
            None => {
                let mut made = rmpv::Value::Nil;
                let changed = self.apply_in(&mut made, path, Root::Absent);
                if changed {
                    *held = Some(made);
                }
                changed
            }
        }
    }

    /// [`Self::apply_held`] at this delta's own path.
    pub fn apply_to_held(&self, held: &mut Option<rmpv::Value>) -> bool {
        match self {
            DocDelta::SetPath { path, .. }
            | DocDelta::DeletePath { path, .. }
            | DocDelta::ArrayPush { path, .. }
            | DocDelta::ArrayPull { path, .. }
            | DocDelta::ArrayAddToSet { path, .. }
            | DocDelta::Increment { path, .. } => self.apply_held(held, path),
            DocDelta::RemoveProperty { .. } | DocDelta::SetProperty { .. } => false,
        }
    }

    fn apply_in(&self, doc: &mut rmpv::Value, path: &[String], root: Root) -> bool {
        match self {
            DocDelta::SetPath { value, .. } => set_at_path(doc, path, root, value.clone()),
            // Nothing is removed from what is not there.
            DocDelta::DeletePath { .. } | DocDelta::ArrayPull { .. } if root == Root::Absent => {
                false
            }
            DocDelta::DeletePath { .. } => delete_at_path(doc, path),
            DocDelta::ArrayPush { value, .. } => array_push(doc, path, root, value.clone()),
            DocDelta::ArrayPull { value, .. } => array_pull(doc, path, value),
            DocDelta::ArrayAddToSet { value, .. } => {
                array_add_to_set(doc, path, root, value.clone())
            }
            DocDelta::Increment { amount, .. } => increment(doc, path, root, *amount),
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
// list. Where nothing stands (a map without the field, a property without a
// value, which its caller says and no value of the document stands for) a
// write makes the maps down to what it writes, and nothing else: a
// field that names nothing where it stands (a position past a list, a name
// in a list, anything below a scalar or a stored null) leads nowhere. The
// delta then changes nothing, and what stood in its way stays as it was. A
// writer that holds the document refuses such a write before it stages it
// ([`DocDelta::fits_at`]).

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

/// Where a write at a path lands.
enum Slot<'a> {
    /// At this value, which the document holds; a stored null is one.
    Held(&'a mut rmpv::Value),
    /// Nothing stands there: the write puts what it brings into this place,
    /// under the maps these fields name.
    Absent(&'a mut rmpv::Value, &'a [String]),
}

/// Whether the document a delta is applied to is one its property holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Root {
    /// The property holds it, a null included.
    Held,
    /// The property has no value: the document is a place to make one in.
    Absent,
}

/// Where a write at `path` of `doc` lands. `None` when the path leads
/// through a scalar or a stored null, or names nothing in a list.
fn slot_for_write<'a>(
    doc: &'a mut rmpv::Value,
    path: &'a [String],
    root: Root,
) -> Option<Slot<'a>> {
    if root == Root::Absent {
        return Some(Slot::Absent(doc, path));
    }
    let mut current = doc;
    for (at, field) in path.iter().enumerate() {
        current = match current {
            rmpv::Value::Map(entries) => {
                match entries
                    .iter()
                    .position(|(key, _)| key.as_str() == Some(field.as_str()))
                {
                    Some(held) => &mut entries[held].1,
                    None => {
                        entries
                            .push((rmpv::Value::String(field.as_str().into()), rmpv::Value::Nil));
                        let made = entries.len() - 1;
                        return Some(Slot::Absent(&mut entries[made].1, &path[at + 1..]));
                    }
                }
            }
            rmpv::Value::Array(items) => {
                let held = position(field, items.len())?;
                &mut items[held]
            }
            _ => return None,
        };
    }
    Some(Slot::Held(current))
}

/// Put `value` into `place` under the maps `fields` name.
fn fill(place: &mut rmpv::Value, fields: &[String], value: rmpv::Value) {
    *place = fields.iter().rev().fold(value, |below, field| {
        rmpv::Value::Map(vec![(rmpv::Value::String(field.as_str().into()), below)])
    });
}

/// Set a value at a path, making the maps down to it where nothing stands.
///
/// Empty path = replace the entire document at the root. Combined with
/// `PathTarget::PropField(fid)`, this lets callers replace `props[fid]`
/// wholesale with a new value (used by e.g. ATTACH DOCUMENT when promoting
/// a graph node back into a single-segment nested property).
fn set_at_path(doc: &mut rmpv::Value, path: &[String], root: Root, value: rmpv::Value) -> bool {
    match slot_for_write(doc, path, root) {
        Some(Slot::Held(held)) => *held = value,
        Some(Slot::Absent(place, fields)) => fill(place, fields, value),
        None => return false,
    }
    true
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

/// Push a value onto the list at path, making the list where nothing stands.
fn array_push(doc: &mut rmpv::Value, path: &[String], root: Root, value: rmpv::Value) -> bool {
    match slot_for_write(doc, path, root) {
        Some(Slot::Held(rmpv::Value::Array(items))) => items.push(value),
        Some(Slot::Absent(place, fields)) => fill(place, fields, rmpv::Value::Array(vec![value])),
        // No list stands there, or nothing the path reaches.
        Some(Slot::Held(_)) | None => return false,
    }
    true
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
fn array_add_to_set(
    doc: &mut rmpv::Value,
    path: &[String],
    root: Root,
    value: rmpv::Value,
) -> bool {
    match slot_for_write(doc, path, root) {
        Some(Slot::Held(rmpv::Value::Array(items))) => {
            if items.iter().any(|held| same(held, &value)) {
                return false;
            }
            items.push(value);
        }
        Some(Slot::Absent(place, fields)) => fill(place, fields, rmpv::Value::Array(vec![value])),
        Some(Slot::Held(_)) | None => return false,
    }
    true
}

/// Atomic increment of a numeric value at path; where nothing stands, the
/// amount is the value. A stored null is no number.
fn increment(doc: &mut rmpv::Value, path: &[String], root: Root, amount: f64) -> bool {
    let target = match slot_for_write(doc, path, root) {
        Some(Slot::Held(target)) => target,
        Some(Slot::Absent(place, fields)) => {
            let initial = if amount.fract() == 0.0 {
                rmpv::Value::Integer((amount as i64).into())
            } else {
                rmpv::Value::F64(amount)
            };
            fill(place, fields, initial);
            return true;
        }
        None => return false,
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
        _ => false, // Non-numeric: can't increment.
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

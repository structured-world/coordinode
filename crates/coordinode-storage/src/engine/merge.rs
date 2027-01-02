//! Merge operators for LSM storage keyspaces.
//!
//! Three merge operators for different partitions:
//!
//! - **`PostingListMerge`** (`adj:` partition): conflict-free concurrent edge writes
//!   via Add/Remove delta operands on sorted UID posting lists.
//!
//! - **`DocumentMerge`** (`node:` partition): path-targeted partial document updates
//!   via `DocDelta` operands (SetPath, DeletePath, ArrayPush, etc.). Eliminates
//!   read-modify-write for nested DOCUMENT properties.
//!
//! - **`CounterMerge`** (`counter:` partition): atomic i64 increment/decrement.
//!   Base value is i64 LE, operands are i64 LE deltas. Result = base + sum(deltas).
//!   Used for node degree cache, analytics counters. Conflict-free by construction.

use coordinode_core::budget::{BatchedWork, BudgetStop, MemoryCharge, table_bytes, table_growth};
use coordinode_core::graph::doc_delta::{
    DocDelta, Growth, PREFIX_DOC_DELTA, PREFIX_DOC_DELTA_0_10, PREFIX_NODE_RECORD, PathTarget,
};
use coordinode_core::graph::edge::PostingList;
use coordinode_core::graph::node::NodeRecord;
use coordinode_core::graph::types::{Value, document_copied_bytes};
use lsm_tree::{Error as LsmError, MergeOperator, UserValue};

/// Tag bytes for merge operand encoding.
pub(crate) const TAG_ADD: u8 = 0x01;
pub(crate) const TAG_REMOVE: u8 = 0x02;
pub(crate) const TAG_ADD_BATCH: u8 = 0x03;

/// Encode a single Add operand: `[TAG_ADD, uid_be_bytes(8)]`.
pub fn encode_add(uid: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(9);
    buf.push(TAG_ADD);
    buf.extend_from_slice(&uid.to_be_bytes());
    buf
}

/// Encode a single Remove operand: `[TAG_REMOVE, uid_be_bytes(8)]`.
pub fn encode_remove(uid: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(9);
    buf.push(TAG_REMOVE);
    buf.extend_from_slice(&uid.to_be_bytes());
    buf
}

/// Encode a batch Add operand: `[TAG_ADD_BATCH, count_be(4), uid_be(8), ...]`.
pub fn encode_add_batch(uids: &[u64]) -> Vec<u8> {
    let count = uids.len() as u32;
    let mut buf = Vec::with_capacity(1 + 4 + uids.len() * 8);
    buf.push(TAG_ADD_BATCH);
    buf.extend_from_slice(&count.to_be_bytes());
    for &uid in uids {
        buf.extend_from_slice(&uid.to_be_bytes());
    }
    buf
}

/// Merge operator for adjacency posting lists (`adj:` keyspace).
///
/// Operand format:
///   - `[0x01, uid(8B)]`        — Add single UID
///   - `[0x02, uid(8B)]`        — Remove single UID
///   - `[0x03, count(4B), uid(8B)×N]` — Add batch
///
/// Base value: UidPack-encoded posting list (group-varint, from `PostingList::to_bytes`).
/// Result: UidPack-encoded posting list with operands applied in order.
pub struct PostingListMerge;

impl MergeOperator for PostingListMerge {
    fn merge(
        &self,
        _key: &[u8],
        base_value: Option<&[u8]>,
        operands: &[&[u8]],
    ) -> Result<UserValue, LsmError> {
        // Decode the base posting list (or start empty).
        let mut plist = match base_value {
            Some(data) if !data.is_empty() => {
                PostingList::from_bytes(data).map_err(|_| LsmError::MergeOperator)?
            }
            _ => PostingList::new(),
        };

        // Apply each operand in chronological order.
        for operand in operands {
            if operand.is_empty() {
                return Err(LsmError::MergeOperator);
            }

            match operand[0] {
                TAG_ADD => {
                    if operand.len() != 9 {
                        return Err(LsmError::MergeOperator);
                    }
                    let uid = u64::from_be_bytes(
                        operand[1..9]
                            .try_into()
                            .map_err(|_| LsmError::MergeOperator)?,
                    );
                    plist.insert(uid);
                }
                TAG_REMOVE => {
                    if operand.len() != 9 {
                        return Err(LsmError::MergeOperator);
                    }
                    let uid = u64::from_be_bytes(
                        operand[1..9]
                            .try_into()
                            .map_err(|_| LsmError::MergeOperator)?,
                    );
                    plist.remove(uid);
                }
                TAG_ADD_BATCH => {
                    if operand.len() < 5 {
                        return Err(LsmError::MergeOperator);
                    }
                    let count = u32::from_be_bytes(
                        operand[1..5]
                            .try_into()
                            .map_err(|_| LsmError::MergeOperator)?,
                    ) as usize;
                    let expected_len = 5 + count * 8;
                    if operand.len() != expected_len {
                        return Err(LsmError::MergeOperator);
                    }
                    for i in 0..count {
                        let offset = 5 + i * 8;
                        let uid = u64::from_be_bytes(
                            operand[offset..offset + 8]
                                .try_into()
                                .map_err(|_| LsmError::MergeOperator)?,
                        );
                        plist.insert(uid);
                    }
                }
                _ => {
                    // Pre-merged PostingList from a previous partial compaction.
                    // LSM compaction stores partial merge results as MergeOperand
                    // entries. On subsequent compaction, these pre-merged PostingLists
                    // appear as operands (not base_value). Decode and merge contents.
                    let prev =
                        PostingList::from_bytes(operand).map_err(|_| LsmError::MergeOperator)?;
                    for &uid in prev.as_slice() {
                        plist.insert(uid);
                    }
                }
            }
        }

        // Re-encode as UidPack (group-varint compressed).
        let bytes = plist.to_bytes().map_err(|_| LsmError::MergeOperator)?;
        Ok(bytes.into())
    }
}

// ---------------------------------------------------------------------------
// Document merge operator (node: partition)
// ---------------------------------------------------------------------------

/// Merge operator for node records with DOCUMENT properties (`node:` keyspace).
///
/// Values in the `node:` partition use a prefix-byte discriminator:
/// - `0x00` + msgpack — full `NodeRecord` (from PUT / CREATE / SET whole node)
/// - `0x01` + msgpack — `DocDelta` merge operand (from partial path update)
///
/// During compaction, the merge function decodes the base NodeRecord and
/// applies all DocDelta operands in seqno order, producing a single
/// merged NodeRecord with prefix `0x00`.
///
/// Pre-merged NodeRecords (from previous compaction) may appear as operands —
/// the merge function detects them by the `0x00` prefix and uses the latest
/// one as the new base, discarding older bases.
///
/// The base and every operand end in the revision stamp of the write that
/// made them; the merged record carries the
/// stamp of the last one applied, the record's latest write.
pub struct DocumentMerge;

impl MergeOperator for DocumentMerge {
    fn merge(
        &self,
        _key: &[u8],
        base_value: Option<&[u8]>,
        operands: &[&[u8]],
    ) -> Result<UserValue, LsmError> {
        fn unstamp(value: &[u8]) -> Result<(&[u8], u64), LsmError> {
            crate::engine::revision::split(value).ok_or(LsmError::MergeOperator)
        }
        let base = base_value.map(unstamp).transpose()?;
        // Records take a handful of operands between compactions.
        let mut payloads: smallvec::SmallVec<[&[u8]; 8]> =
            smallvec::SmallVec::with_capacity(operands.len());
        let mut revision = base.map_or(crate::engine::revision::UNKNOWN, |(_, at)| at);
        for operand in operands {
            let (payload, at) = unstamp(operand)?;
            payloads.push(payload);
            revision = at;
        }
        let mut merged = self.fold(base.map(|(payload, _)| payload), &payloads)?;
        crate::engine::revision::append_stamp(&mut merged, revision);
        Ok(merged.into())
    }
}

impl DocumentMerge {
    /// The record `operands` make of `base_value`, payloads without their
    /// revision stamps, encoded with the `0x00` prefix.
    ///
    /// # Errors
    ///
    /// An operand or the base does not decode.
    pub(crate) fn fold(
        &self,
        base_value: Option<&[u8]>,
        operands: &[&[u8]],
    ) -> Result<Vec<u8>, LsmError> {
        // Decode the base NodeRecord (from a PUT), or start with None.
        let mut record = match base_value {
            Some(data) if !data.is_empty() => Some(decode_node_record(data)?),
            _ => None,
        };

        // Apply each operand in chronological (seqno) order.
        for operand in operands {
            if operand.is_empty() {
                return Err(LsmError::MergeOperator);
            }

            match operand[0] {
                PREFIX_NODE_RECORD => {
                    // Pre-merged NodeRecord from a previous compaction or a new PUT.
                    // This supersedes the current base — use it as the new base.
                    record = Some(decode_node_record(operand)?);
                }
                PREFIX_DOC_DELTA => {
                    let delta =
                        DocDelta::decode(&operand[1..]).map_err(|_| LsmError::MergeOperator)?;

                    // Ensure we have a base record. If the original PUT was compacted
                    // away but merge operands remain, create a minimal empty record.
                    let rec = record.get_or_insert_with(|| NodeRecord::with_labels(Vec::new()));

                    apply_delta(rec, &delta);
                }
                // An operand of release 0.10, whose paths were walked by
                // other rules: never applied here. A store holding one was
                // not brought forward by the offline migration.
                PREFIX_DOC_DELTA_0_10 => return Err(LsmError::MergeOperator),
                _ => {
                    // Unknown prefix: a record without one.
                    let rec =
                        NodeRecord::from_msgpack(operand).map_err(|_| LsmError::MergeOperator)?;
                    record = Some(rec);
                }
            }
        }

        // Encode the merged result with the 0x00 prefix.
        let rec = record.unwrap_or_else(|| NodeRecord::with_labels(Vec::new()));
        encode_node_record(&rec)
    }
}

/// Decode a NodeRecord from storage bytes.
/// Handles both prefixed (0x00 + msgpack) and legacy bare msgpack formats.
pub(crate) fn decode_node_record(data: &[u8]) -> Result<NodeRecord, LsmError> {
    if data.is_empty() {
        return Err(LsmError::MergeOperator);
    }

    if data[0] == PREFIX_NODE_RECORD {
        // Prefixed format: skip the 0x00 byte.
        NodeRecord::from_msgpack(&data[1..]).map_err(|_| LsmError::MergeOperator)
    } else {
        // Legacy format: bare msgpack without prefix.
        NodeRecord::from_msgpack(data).map_err(|_| LsmError::MergeOperator)
    }
}

/// Encode a NodeRecord with the 0x00 prefix byte.
fn encode_node_record(rec: &NodeRecord) -> Result<Vec<u8>, LsmError> {
    let msgpack = rec.to_msgpack().map_err(|_| LsmError::MergeOperator)?;
    // Room for the revision stamp the merge operator appends.
    let mut buf = Vec::with_capacity(1 + msgpack.len() + crate::engine::revision::STAMP_LEN);
    buf.push(PREFIX_NODE_RECORD);
    buf.extend_from_slice(&msgpack);
    Ok(buf)
}

/// Where a property of a record lies: under its field id, or by its name
/// among the undeclared ones.
#[derive(Clone, Copy)]
enum Place<'d> {
    Field(u32),
    Name(&'d str),
}

impl<'d> Place<'d> {
    /// The property `target` and `key` name; `None` for an undeclared one
    /// without a name.
    fn of(target: &PathTarget, key: Option<&'d str>) -> Option<Self> {
        match target {
            PathTarget::PropField(field) => Some(Self::Field(*field)),
            PathTarget::Extra => key.map(Self::Name),
        }
    }

    /// The property a delta addressed by a path changes, and the path below
    /// it: that of an undeclared one starts with its name. `None` for a path
    /// that names no property.
    fn below(delta: &'d DocDelta) -> Option<(Self, &'d [String])> {
        match delta.target() {
            PathTarget::PropField(field) => Some((Self::Field(*field), delta.path())),
            PathTarget::Extra => {
                let (name, below) = delta.path().split_first()?;
                Some((Self::Name(name), below))
            }
        }
    }

    fn get(self, rec: &NodeRecord) -> Option<&Value> {
        match self {
            Self::Field(field) => rec.props.get(&field),
            Self::Name(name) => rec.extra.as_ref()?.get(name),
        }
    }

    fn get_mut(self, rec: &mut NodeRecord) -> Option<&mut Value> {
        match self {
            Self::Field(field) => rec.props.get_mut(&field),
            Self::Name(name) => rec.extra.as_mut()?.get_mut(name),
        }
    }

    fn set(self, rec: &mut NodeRecord, value: Value) {
        match self {
            Self::Field(field) => rec.set(field, value),
            Self::Name(name) => rec.set_extra(name, value),
        }
    }

    fn remove(self, rec: &mut NodeRecord) -> Option<Value> {
        match self {
            Self::Field(field) => rec.remove(field),
            Self::Name(name) => rec.remove_extra(name),
        }
    }

    /// What the property allocates in `rec`, its name included.
    fn held_bytes(self, rec: &NodeRecord) -> u64 {
        match self {
            Self::Field(field) => rec.props.get(&field).map_or(0, allocated),
            Self::Name(name) => rec
                .extra
                .as_ref()
                .and_then(|extra| extra.get_key_value(name))
                .map_or(0, |(name, value)| name.capacity() as u64 + allocated(value)),
        }
    }

    /// The entries and the room of the table the property lies in.
    fn table(self, rec: &NodeRecord) -> (usize, usize) {
        match (self, &rec.extra) {
            (Self::Field(_), _) => (rec.props.len(), rec.props.capacity()),
            (Self::Name(_), Some(extra)) => (extra.len(), extra.capacity()),
            (Self::Name(_), None) => (0, 0),
        }
    }

    fn table_bytes(self, rec: &NodeRecord) -> u64 {
        self.bytes_for(self.table(rec).1)
    }

    fn bytes_for(self, room: usize) -> u64 {
        match self {
            Self::Field(_) => table_bytes::<(u32, Value)>(room),
            Self::Name(_) => table_bytes::<(String, Value)>(room),
        }
    }

    /// What the table takes to hold this property too, the copy of its name
    /// included, and what it leaves.
    fn one_more(self, rec: &NodeRecord) -> Growth {
        let (len, room) = self.table(rec);
        let (table, name) = match self {
            Self::Field(_) => (table_growth::<(u32, Value)>(len, room), 0),
            Self::Name(name) => (table_growth::<(String, Value)>(len, room), name.len()),
        };
        Growth {
            taken: table + name as u64,
            freed: if table == 0 { 0 } else { self.bytes_for(room) },
        }
    }

    /// Bytes of the table a removal may move the others to, beside the one
    /// they are in until then; nothing when it leaves the room of a table of
    /// the same size.
    fn one_less(self, rec: &NodeRecord) -> u64 {
        let (len, room) = self.table(rec);
        if len == 0 || self.bytes_for(room - 1) == self.bytes_for(room) {
            return 0;
        }
        self.bytes_for(len - 1)
    }
}

/// Apply `delta` to `rec`. A delta addressed by a path changes the one
/// property it leads into and leaves the others as they are stored, their
/// types included: a document has fewer types than a record. Returns whether
/// `rec` was changed.
fn apply_delta(rec: &mut NodeRecord, delta: &DocDelta) -> bool {
    match delta {
        DocDelta::RemoveProperty { target, key } => Place::of(target, key.as_deref())
            .and_then(|place| place.remove(rec))
            .is_some(),
        DocDelta::SetProperty { target, key, value } => {
            let Some(place) = Place::of(target, key.as_deref()) else {
                return false;
            };
            place.set(rec, value.clone());
            true
        }
        _ => match (Place::below(delta), delta) {
            (Some((place, below)), _) => apply_below(rec, place, below, delta),
            // The root of the undeclared properties: all of them are set.
            (None, DocDelta::SetPath { value, .. }) => set_all_extra(rec, value),
            (None, _) => false,
        },
    }
}

/// Whether `delta`, addressed by a path, removes the whole of the property at
/// `place`: an undeclared one is a field of the document they make together.
fn removes_whole(place: Place<'_>, below: &[String], delta: &DocDelta) -> bool {
    matches!(
        (delta, place, below),
        (DocDelta::DeletePath { .. }, Place::Name(_), [])
    )
}

/// Apply `delta` at `below` of the property at `place`. One without a value
/// has no document: the delta makes what it writes, and one that changes
/// nothing leaves the property without a value. A null the property holds is
/// a value the delta meets, not an absence.
fn apply_below(rec: &mut NodeRecord, place: Place<'_>, below: &[String], delta: &DocDelta) -> bool {
    if removes_whole(place, below, delta) {
        return place.remove(rec).is_some();
    }
    if let Some(Value::Document(document)) = place.get_mut(rec)
        && (document.is_map() || document.is_array())
    {
        // Changed where it lies, however large it is: a copy to apply the
        // delta to would replace it only to be equal but for what the delta
        // changes.
        let mut held = Some(core::mem::replace(document, rmpv::Value::Nil));
        let changed = delta.apply_held(&mut held, below);
        *document = held.unwrap_or(rmpv::Value::Nil);
        if !(document.is_map() || document.is_array()) {
            // The whole of it was replaced by a plain value.
            let plain = rmpv_to_value(document);
            place.set(rec, plain);
        }
        return changed;
    }
    let mut held = place.get(rec).map(Value::to_rmpv);
    let changed = delta.apply_held(&mut held, below);
    if changed && let Some(doc) = &held {
        place.set(rec, rmpv_to_value(doc));
    }
    changed
}

/// Apply a sequence of `DocDelta` operands to a `NodeRecord` in memory.
///
/// What the `DocumentMerge` merge path does, on a pre-loaded record. Callers
/// use this when they need to materialise the post-delta state synchronously
/// rather than queue merge operands: the canonical case is the temporal
/// close+open path, where a nested `SET n.doc.a.b = …` on a temporal node
/// must produce the full new-version NodeRecord (not a merge operand on the
/// non-temporal key).
pub fn apply_doc_deltas_to_record(rec: &mut NodeRecord, deltas: &[DocDelta]) {
    for delta in deltas {
        apply_delta(rec, delta);
    }
}

/// Bytes of a delta decoded or applied that count as one unit of work beside
/// the delta itself.
const WORK_BYTES: u64 = 1024;

/// [`apply_doc_deltas_to_record`] with everything it allocates paid before it
/// is allocated: the value each delta brings, the list, map or table it has
/// to grow, and the forms made on the way. What a delta replaces is given
/// back with it, so deltas that change one thing over and over take no more
/// than one of them. `charge` pays for `rec`, and in the end for what it has
/// become.
///
/// # Errors
///
/// The refusal of the budget, or the query stopped on the way; `rec` then has
/// the deltas before that, and is not to be used.
pub fn apply_doc_deltas_charged(
    rec: &mut NodeRecord,
    deltas: &[DocDelta],
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    let budget = charge.budget();
    let mut work = BatchedWork::new(budget);
    let (paid_before, held_before) = (charge.bytes(), rec.held_bytes());
    for delta in deltas {
        work.add(1 + delta.value_bytes() / WORK_BYTES)?;
        match delta {
            DocDelta::SetProperty { target, key, value } => {
                let Some(place) = Place::of(target, key.as_deref()) else {
                    continue;
                };
                let mut growth = match place.get(rec) {
                    Some(old) => Growth {
                        taken: 0,
                        freed: allocated(old),
                    },
                    None => place.one_more(rec),
                };
                growth.taken += value.copied_bytes();
                charge.grow(growth.taken)?;
                apply_delta(rec, delta);
                charge.shrink(growth.freed);
            }
            DocDelta::RemoveProperty { target, key } => {
                if let Some(place) = Place::of(target, key.as_deref()) {
                    remove_charged(rec, place, charge)?;
                }
            }
            _ => {
                // Looks through maps and lists of a length not known here.
                budget.check()?;
                match (Place::below(delta), delta) {
                    (Some((place, below)), _) if removes_whole(place, below, delta) => {
                        remove_charged(rec, place, charge)?;
                    }
                    (Some((place, below)), _) => {
                        change_property(rec, place, below, delta, charge)?;
                    }
                    (None, DocDelta::SetPath { value, .. }) => {
                        let made = all_extra_bytes(value);
                        charge.grow(made)?;
                        let paid = made + rec.held_bytes();
                        set_all_extra(rec, value);
                        // What was replaced, and fields of a name twice.
                        charge.shrink(paid - rec.held_bytes());
                    }
                    (None, _) => {}
                }
            }
        }
    }
    work.hand_over()?;
    // The charge moves by what the record does, whatever it held besides.
    let (paid, due) = (charge.bytes() + held_before, paid_before + rec.held_bytes());
    if due > paid {
        charge.grow(due - paid)?;
    } else {
        charge.shrink(paid - due);
    }
    Ok(())
}

/// The place of a value in a list or a map of a document.
const RMPV_SLOT: u64 = core::mem::size_of::<rmpv::Value>() as u64;

/// What `value` allocates beside its own size.
fn allocated(value: &Value) -> u64 {
    value.held_bytes() - core::mem::size_of::<Value>() as u64
}

/// Remove the property at `place` of `rec`, which `charge` pays for before and
/// after.
fn remove_charged(
    rec: &mut NodeRecord,
    place: Place<'_>,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    if place.get(rec).is_none() {
        return Ok(());
    }
    let before = place.held_bytes(rec) + place.table_bytes(rec);
    // The smaller table the others may move to.
    let _smaller = charge.budget().reserve(place.one_less(rec))?;
    place.remove(rec);
    charge.shrink(before - place.table_bytes(rec));
    Ok(())
}

/// What applying `delta` at `below` of `doc` where it lies takes, and what it
/// gives back when it changes it. A value put in is a copy, moved into a slot the
/// document has or grows by.
fn change_in_document(delta: &DocDelta, doc: &rmpv::Value, below: &[String]) -> Growth {
    let mut growth = delta.growth_at(Some(doc), below);
    growth.freed += delta.released_at(doc, below);
    let brought = brought(delta);
    if brought > 0 {
        growth.taken += brought;
        growth.freed += RMPV_SLOT;
    }
    growth
}

/// A copy of the value a delta puts into a document, its own size included; 0
/// for one that puts none. A value to remove is only looked for.
fn brought(delta: &DocDelta) -> u64 {
    match delta {
        DocDelta::SetPath { .. } | DocDelta::ArrayPush { .. } | DocDelta::ArrayAddToSet { .. } => {
            delta.value_bytes()
        }
        _ => 0,
    }
}

/// What the property value made of `doc` ([`rmpv_to_value`]) allocates.
fn made_bytes(doc: &rmpv::Value) -> u64 {
    match doc {
        rmpv::Value::String(text) => text.as_bytes().len() as u64,
        rmpv::Value::Binary(bytes) => bytes.len() as u64,
        rmpv::Value::Array(_) | rmpv::Value::Map(_) => document_copied_bytes(doc),
        _ => 0,
    }
}

/// Apply `delta` at `below` of the property at `place` of `rec`, which
/// `charge` pays for before and after.
fn change_property(
    rec: &mut NodeRecord,
    place: Place<'_>,
    below: &[String],
    delta: &DocDelta,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    let replaced = matches!(delta, DocDelta::SetPath { .. }) && below.is_empty();
    let held = place.get(rec);
    let in_place = match held {
        Some(Value::Document(doc)) if doc.is_map() || doc.is_array() => Some(doc),
        _ => None,
    };
    if let Some(doc) = in_place
        && !replaced
    {
        let growth = change_in_document(delta, doc, below);
        charge.grow(growth.taken)?;
        let changed = apply_below(rec, place, below, delta);
        charge.shrink(if changed { growth.freed } else { growth.taken });
        return Ok(());
    }

    // The document the property is read into, unless it is one already.
    let read = match (held, in_place) {
        (Some(value), None) => value.rmpv_bytes(),
        _ => 0,
    };
    let brought = brought(delta);
    // The document as the delta leaves it, and what it takes on the way.
    let (left, passing_bytes) = match (delta, held) {
        (DocDelta::SetPath { value, .. }, _) if replaced => (made_bytes(value), read + brought),
        (_, None) => {
            let made = RMPV_SLOT + delta.growth_at(None, below).taken + brought;
            (made, made)
        }
        // A list in it may double, and maps down to the value may be made.
        (_, Some(_)) => {
            let made = delta.growth_at(None, below).taken + brought;
            (read + RMPV_SLOT + made, 3 * read + made)
        }
    };
    let entry = match held {
        Some(_) => 0,
        None => place.one_more(rec).taken,
    };
    let holds = |rec: &NodeRecord| place.held_bytes(rec) + place.table_bytes(rec);
    let before = holds(rec);
    let taken = left + entry;
    let mut passing = charge.empty_like();
    passing.grow(passing_bytes)?;
    charge.grow(taken)?;
    apply_below(rec, place, below, delta);
    // Both were bounds: what was replaced and what was not needed go back.
    let paid = taken + before;
    let after = holds(rec);
    if paid > after {
        charge.shrink(paid - after);
    }
    Ok(())
}

/// Why the document deltas of a node were not decoded.
#[derive(Debug, thiserror::Error)]
pub enum DeltaOperandError {
    /// The refusal of the budget, before the delta was decoded.
    #[error(transparent)]
    Budget(#[from] BudgetStop),
    /// An operand of another kind.
    #[error("operand without the document-delta prefix")]
    NotADelta,
    /// Bytes that are no delta.
    #[error("{0}")]
    Undecodable(#[from] rmp_serde::decode::Error),
}

/// The labels the stored node record `bytes` has, paid by `charge` before
/// they are decoded. No document delta changes them.
///
/// # Errors
///
/// The refusal of the budget, or bytes that are no record.
pub fn node_labels_charged(
    bytes: &[u8],
    charge: &mut MemoryCharge<'_>,
) -> Result<Vec<coordinode_core::schema::label_id::LabelId>, DeltaOperandError> {
    let count = NodeRecord::labels_len_from_msgpack(bytes)?;
    charge.grow(
        (count * core::mem::size_of::<coordinode_core::schema::label_id::LabelId>()) as u64,
    )?;
    Ok(NodeRecord::labels_from_msgpack(bytes)?)
}

/// The document deltas `operands` encode, in their order, each paid for by
/// `charge` with the list of them before it is decoded.
///
/// # Errors
///
/// The refusal of the budget, or an operand that is no document delta.
pub fn decode_delta_operands<'o>(
    operands: impl Iterator<Item = &'o [u8]>,
    charge: &mut MemoryCharge<'_>,
) -> Result<Vec<DocDelta>, DeltaOperandError> {
    const DELTA: u64 = core::mem::size_of::<DocDelta>() as u64;
    let mut work = BatchedWork::new(charge.budget());
    let mut deltas: Vec<DocDelta> = Vec::new();
    for operand in operands {
        work.add(1 + operand.len() as u64 / WORK_BYTES)?;
        let Some((&PREFIX_DOC_DELTA, body)) = operand.split_first() else {
            return Err(DeltaOperandError::NotADelta);
        };
        if deltas.len() == deltas.capacity() {
            let old = deltas.capacity();
            let room = (2 * old).max(4);
            charge.grow(room as u64 * DELTA)?;
            deltas.reserve_exact(room - old);
            charge.shrink(old as u64 * DELTA);
        }
        charge.grow(DocDelta::decode_bound(body)? as u64)?;
        deltas.push(DocDelta::decode(body)?);
    }
    work.hand_over()?;
    Ok(deltas)
}

/// The properties `fields` and the undeclared ones `names` of the node record
/// `bytes` encode, as the document deltas `operands` leave them. Its labels
/// are left out, and other values, of any size, are passed over where they
/// lie, in the record and in the deltas. `charge` pays for what the record
/// returned holds past its own struct, before it is made.
///
/// # Errors
///
/// The refusal of the budget, or bytes that are no record or no delta.
pub fn project_node_charged<'o>(
    bytes: &[u8],
    operands: impl Iterator<Item = &'o [u8]>,
    (fields, names): (&[u32], &[&str]),
    charge: &mut MemoryCharge<'_>,
) -> Result<NodeRecord, DeltaOperandError> {
    let bound = NodeRecord::projection_bound(bytes, fields, names)? as u64;
    charge.grow(bound)?;
    let mut record = NodeRecord::project_from_msgpack(bytes, fields, names)?;
    let held = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
    if held > bound {
        charge.grow(held - bound)?;
    } else {
        charge.shrink(bound - held);
    }
    for operand in operands {
        charge.budget().work(1)?;
        let Some((&PREFIX_DOC_DELTA, body)) = operand.split_first() else {
            return Err(DeltaOperandError::NotADelta);
        };
        if DocDelta::touches(body, fields, names)? {
            let mut decoded = charge.empty_like();
            let delta = decode_delta_operands(core::iter::once(operand), &mut decoded)?;
            apply_doc_deltas_charged(&mut record, &delta, charge)?;
        }
    }
    Ok(record)
}

/// Make the fields of `doc` the undeclared properties of `rec`, in place of
/// those it has; a value without fields changes nothing.
fn set_all_extra(rec: &mut NodeRecord, doc: &rmpv::Value) -> bool {
    let rmpv::Value::Map(entries) = doc else {
        return false;
    };
    rec.extra = None;
    if !entries.is_empty() {
        let mut extra = std::collections::HashMap::with_capacity(entries.len());
        for (name, value) in entries {
            if let Some(name) = name.as_str() {
                extra.insert(name.to_string(), rmpv_to_value(value));
            }
        }
        rec.extra = Some(extra);
    }
    true
}

/// What the map [`set_all_extra`] makes of `doc` allocates.
fn all_extra_bytes(doc: &rmpv::Value) -> u64 {
    let rmpv::Value::Map(entries) = doc else {
        return 0;
    };
    let made = entries
        .iter()
        .map(|(name, value)| made_bytes(name) + made_bytes(value));
    table_bytes::<(String, Value)>(entries.len()) + made.sum::<u64>()
}

/// Convert rmpv::Value back to coordinode Value.
fn rmpv_to_value(v: &rmpv::Value) -> coordinode_core::graph::types::Value {
    match v {
        rmpv::Value::Nil => coordinode_core::graph::types::Value::Null,
        rmpv::Value::Boolean(b) => coordinode_core::graph::types::Value::Bool(*b),
        rmpv::Value::Integer(i) => {
            coordinode_core::graph::types::Value::Int(i.as_i64().unwrap_or(0))
        }
        rmpv::Value::F32(f) => coordinode_core::graph::types::Value::Float(f64::from(*f)),
        rmpv::Value::F64(f) => coordinode_core::graph::types::Value::Float(*f),
        rmpv::Value::String(s) => {
            coordinode_core::graph::types::Value::String(s.as_str().unwrap_or("").to_string())
        }
        rmpv::Value::Array(_) | rmpv::Value::Map(_) => {
            coordinode_core::graph::types::Value::Document(v.clone())
        }
        rmpv::Value::Binary(b) => coordinode_core::graph::types::Value::Binary(b.clone()),
        rmpv::Value::Ext(_, _) => coordinode_core::graph::types::Value::Null,
    }
}

// ---------------------------------------------------------------------------
// Posting list merge tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

/// Proptest fuzzing for posting list merge operator.
///
/// Generates random sequences of Add/Remove operations and verifies
/// that the result is always sorted and contains exactly the expected UIDs.
#[cfg(test)]
#[allow(clippy::expect_used)]
mod proptest_merge;

// ---------------------------------------------------------------------------
// Document merge tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod doc_merge_tests;

// ---------------------------------------------------------------------------
// Composition contract tests (what may be folded before the base is known)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::expect_used)]
mod composition_tests;

// ─── Counter merge operator (counter: partition) ─────────────────────

/// Encode a counter delta operand: i64 little-endian (8 bytes).
pub fn encode_counter_delta(delta: i64) -> Vec<u8> {
    delta.to_le_bytes().to_vec()
}

/// Decode a counter value from raw bytes (i64 little-endian).
///
/// Exactly eight bytes or nothing: data of any other length is corrupt, and a
/// corrupt counter is reported rather than read as zero. Reading it as zero
/// would turn a damaged byte range into a silent reset of whatever it counted,
/// which no reader could tell from a counter that really was zero.
pub fn decode_counter(data: &[u8]) -> Result<i64, LsmError> {
    let bytes: [u8; 8] = data.try_into().map_err(|_| LsmError::MergeOperator)?;
    Ok(i64::from_le_bytes(bytes))
}

/// Merge operator for atomic i64 counters on the `counter:` partition.
///
/// Base value: i64 LE (8 bytes), absent meaning zero, since absent is proven
/// absence here (the engine resolves the base before asking, and a compaction
/// that can prove neither a base nor its absence keeps the operands instead).
/// Operands: i64 LE deltas (8 bytes each). Result: base + sum(operands).
///
/// Order-independent: addition over the chosen domain is commutative and
/// associative, so concurrent increments produce the same total whatever order
/// the operands reach this function in, and whatever prefix of them a previous
/// compaction already folded into the base.
///
/// **The domain is i64 with its own boundaries, not a wider one folded into
/// it.** A sum that leaves the range is refused, because the alternatives are
/// worse in the same way as each other: wrapping turns a counter at its
/// maximum into a large negative number, and clamping reports a maximum that
/// no longer counts anything, and neither is distinguishable by a reader from
/// a true value. A refusal is, and it names the key. Refusing here is the last
/// line rather than the first: a total that cannot exist should be refused
/// when the write is admitted, which is the write path's to do and needs the
/// accumulated value, not this function, which sees one fold at a time.
pub struct CounterMerge;

impl MergeOperator for CounterMerge {
    fn merge(
        &self,
        _key: &[u8],
        base_value: Option<&[u8]>,
        operands: &[&[u8]],
    ) -> Result<UserValue, LsmError> {
        let mut total = match base_value {
            Some(data) => decode_counter(data)?,
            None => 0,
        };

        for operand in operands {
            let delta = decode_counter(operand)?;
            total = total.checked_add(delta).ok_or(LsmError::MergeOperator)?;
        }

        Ok(total.to_le_bytes().to_vec().into())
    }

    /// A sum of deltas is itself a delta, so a prefix may be folded where the
    /// base is not yet known.
    ///
    /// The composite is another eight-byte counter, zero is the identity of
    /// addition so folding from no base yields the prefix itself rather than a
    /// state, and addition is associative. Refusing is safe in the one
    /// direction that matters: the composed step lands on `base + sum(prefix)`,
    /// which the un-composed chain also passes through, so a chain that folds
    /// against a real base never meets an overflow the composition introduced.
    ///
    /// This matters because the statistics counters are written once per node
    /// insert and delete and are never written as a value, so no compaction
    /// above the last level can prove their base, and without folding here the
    /// chain on one key grows with the write volume while every read of it
    /// resolves the whole chain.
    fn composes_operands(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod counter_merge_tests;

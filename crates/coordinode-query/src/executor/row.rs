//! Row type: a single result tuple from query execution.

use std::collections::BTreeMap;

use coordinode_core::budget::Meter;
use coordinode_core::graph::types::{Value, map_nodes_bytes};

/// A result row: ordered map of column name → value.
///
/// Uses BTreeMap for deterministic column ordering in output.
pub type Row = BTreeMap<String, Value>;

/// A column's name as a row's keys have it or as the variable and the property
/// a dot joins, both in one order: that of the bytes of the whole name.
enum Name<'n> {
    Whole(&'n str),
    Property(&'n str, &'n str),
}

/// What a row can be asked for a column by, see [`Name`].
trait ColumnKey {
    fn name(&self) -> Name<'_>;
}

impl ColumnKey for String {
    fn name(&self) -> Name<'_> {
        Name::Whole(self)
    }
}

impl ColumnKey for (&str, &str) {
    fn name(&self) -> Name<'_> {
        Name::Property(self.0, self.1)
    }
}

impl<'k> core::borrow::Borrow<dyn ColumnKey + 'k> for String {
    fn borrow(&self) -> &(dyn ColumnKey + 'k) {
        self
    }
}

/// How `variable.property` compares with the whole name `column`.
fn property_cmp((variable, property): (&str, &str), column: &str) -> core::cmp::Ordering {
    use core::cmp::Ordering;
    let (variable, column) = (variable.as_bytes(), column.as_bytes());
    let shared = variable.len().min(column.len());
    variable[..shared]
        .cmp(&column[..shared])
        .then_with(|| match column[shared..].split_first() {
            // The column ends where the variable does, or before.
            None => Ordering::Greater,
            Some((next, rest)) => b'.'.cmp(next).then_with(|| property.as_bytes().cmp(rest)),
        })
}

impl Ord for dyn ColumnKey + '_ {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        match (self.name(), other.name()) {
            (Name::Whole(one), Name::Whole(other)) => one.cmp(other),
            (Name::Property(variable, property), Name::Whole(column)) => {
                property_cmp((variable, property), column)
            }
            (Name::Whole(column), Name::Property(variable, property)) => {
                property_cmp((variable, property), column).reverse()
            }
            (Name::Property(one, property), Name::Property(other, named)) => {
                let one = one.bytes().chain(*b".").chain(property.bytes());
                one.cmp(other.bytes().chain(*b".").chain(named.bytes()))
            }
        }
    }
}

impl PartialOrd for dyn ColumnKey + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for dyn ColumnKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for dyn ColumnKey + '_ {}

/// The value of column `var.property` in `row`, by one keyed lookup that
/// compares the two parts where they lie: nothing is assembled or allocated.
pub fn property<'r>(row: &'r Row, var: &str, property: &str) -> Option<&'r Value> {
    let key = (var, property);
    row.get(&key as &dyn ColumnKey)
}

/// Hash of `values` under which equal value lists hash alike (see
/// [`Value::hash_equal`]), its work counted by `meter`.
///
/// # Errors
///
/// What `meter` stops it with.
pub fn values_hash<'a, M: Meter>(
    values: impl IntoIterator<Item = &'a Value>,
    meter: &mut M,
) -> Result<u64, M::Stop> {
    use core::hash::Hasher as _;
    let mut state = rustc_hash::FxHasher::default();
    for value in values {
        value.hash_equal(&mut state, meter)?;
    }
    Ok(state.finish())
}

/// Hash of a row's columns under which equal rows hash alike, its work
/// counted by `meter`.
///
/// # Errors
///
/// What `meter` stops it with.
pub fn row_hash<'a, M: Meter>(
    row: impl IntoIterator<Item = (&'a String, &'a Value)>,
    meter: &mut M,
) -> Result<u64, M::Stop> {
    use core::hash::{Hash as _, Hasher as _};
    let mut state = rustc_hash::FxHasher::default();
    for (column, value) in row {
        column.hash(&mut state);
        value.hash_equal(&mut state, meter)?;
    }
    Ok(state.finish())
}

pub(crate) use coordinode_core::budget::{table_bytes, table_growth};

/// Makes room in `map` for one more entry, `charge` paying for its table: a
/// full one doubles, the new table charged before it is made and the old one
/// until it is gone. Call it before `entry`, which makes the room itself.
/// Nothing may have been removed from the map.
pub(crate) fn reserve_entry_charged<K: Eq + core::hash::Hash, V>(
    map: &mut rustc_hash::FxHashMap<K, V>,
    charge: &mut coordinode_core::budget::MemoryCharge<'_>,
) -> Result<(), coordinode_core::budget::BudgetStop> {
    let room = map.capacity();
    if map.len() == room {
        charge.grow(table_growth::<(K, V)>(room, room))?;
        map.reserve(1);
        charge.shrink(table_bytes::<(K, V)>(room));
    }
    Ok(())
}

/// Adds `item` to `set` and returns whether it was new. `charge` pays for the
/// set's table: a full one doubles, the new table charged before it is made
/// and the old one until it is gone. Nothing may have been removed from the
/// set.
pub(crate) fn insert_distinct_charged<T: Eq + core::hash::Hash>(
    set: &mut rustc_hash::FxHashSet<T>,
    item: T,
    charge: &mut coordinode_core::budget::MemoryCharge<'_>,
) -> Result<bool, coordinode_core::budget::BudgetStop> {
    let room = set.capacity();
    if set.len() == room {
        if set.contains(&item) {
            return Ok(false);
        }
        charge.grow(table_growth::<T>(room, room))?;
        set.reserve(1);
        charge.shrink(table_bytes::<T>(room));
    }
    Ok(set.insert(item))
}

/// The positions of the distinct items kept so far, chained by hash: an
/// exact deduplication compares an item only with the kept items sharing
/// its hash, not with every kept item.
#[derive(Default)]
pub struct DistinctIndex {
    /// The latest kept position with each hash.
    heads: rustc_hash::FxHashMap<u64, usize>,
    /// For each kept position, the previous kept position with its hash.
    previous: Vec<usize>,
    /// The positions the charged memory covers: never kept past this.
    reserved: usize,
}

impl DistinctIndex {
    const NONE: usize = usize::MAX;

    /// An upper bound of the memory the index holds once it has room for
    /// `positions`: the hash table and one link per position.
    fn bytes_for(positions: usize) -> u64 {
        table_bytes::<(u64, usize)>(positions) + (positions * core::mem::size_of::<usize>()) as u64
    }

    /// Makes room for `additional` more kept positions, charging `charge`
    /// with the memory before allocating it.
    pub fn reserve(
        &mut self,
        additional: usize,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        let want = self.previous.len() + additional;
        if want <= self.reserved {
            return Ok(());
        }
        // Charged so far: the bound for the room already made, nothing for
        // an index that allocated nothing.
        let charged = if self.reserved == 0 {
            0
        } else {
            Self::bytes_for(self.reserved)
        };
        charge.grow(Self::bytes_for(want) - charged)?;
        self.heads.reserve(want - self.heads.len());
        self.previous.reserve_exact(want - self.previous.len());
        self.reserved = want;
        Ok(())
    }

    /// The kept position whose item `is_equal` accepts among those with
    /// `hash`, and the number of positions it was asked about.
    ///
    /// # Errors
    ///
    /// What `is_equal` ends a comparison with: no position after it is asked
    /// about.
    pub fn find<E>(
        &self,
        hash: u64,
        mut is_equal: impl FnMut(usize) -> Result<bool, E>,
    ) -> Result<(Option<usize>, u64), E> {
        let mut asked = 0;
        let mut at = self.heads.get(&hash).copied().unwrap_or(Self::NONE);
        while at != Self::NONE {
            asked += 1;
            if is_equal(at)? {
                return Ok((Some(at), asked));
            }
            at = self.previous[at];
        }
        Ok((None, asked))
    }

    /// Every kept position with `hash`, the latest first, where items sharing
    /// a hash are all kept.
    pub fn sharing(&self, hash: u64) -> impl Iterator<Item = usize> + '_ {
        core::iter::successors(self.heads.get(&hash).copied(), |&at| {
            Some(self.previous[at]).filter(|&before| before != Self::NONE)
        })
    }

    /// Records the next kept position (the count of positions kept before
    /// it) under `hash`, within the room [`Self::reserve`] made.
    pub fn keep(&mut self, hash: u64) -> usize {
        debug_assert!(
            self.previous.len() < self.reserved,
            "kept past the reserved room"
        );
        self.link(hash)
    }

    /// [`Self::keep`] in an index that grows with what it keeps, `charge`
    /// paying for the room before it is made: for a loop that cannot tell how
    /// many of its items are distinct, which are mostly far fewer. Nothing is
    /// [reserved](Self::reserve) in such an index.
    ///
    /// # Errors
    ///
    /// The budget's refusal: nothing is kept then.
    pub fn keep_growing(
        &mut self,
        hash: u64,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> Result<usize, coordinode_core::budget::BudgetStop> {
        debug_assert_eq!(self.reserved, 0, "room was reserved and is paid for");
        reserve_entry_charged(&mut self.heads, charge)?;
        reserve_charged(&mut self.previous, 1, charge)?;
        Ok(self.link(hash))
    }

    /// Records the next position under `hash`, in the room there is.
    fn link(&mut self, hash: u64) -> usize {
        let at = self.previous.len();
        let previous = self.heads.insert(hash, at).unwrap_or(Self::NONE);
        self.previous.push(previous);
        at
    }
}

pub use coordinode_core::budget::{push_charged, reserve_charged};

/// Puts `value` into `row` under `column`. `kept` pays for what the value
/// allocates already, and here for its column before that is made; what the
/// value displaces is returned.
pub fn keep_column(
    row: &mut Row,
    column: &str,
    value: Value,
    kept: &mut coordinode_core::budget::MemoryCharge<'_>,
) -> Result<(), coordinode_core::budget::BudgetStop> {
    if let Some(displaced) = put_column(row, column, value, kept)? {
        kept.shrink(displaced.allocated_bytes());
    }
    Ok(())
}

/// [`keep_column`] for a row whose columns another charge may pay for: what
/// `value` displaces is given back, still paid for by whoever made it.
pub fn put_column(
    row: &mut Row,
    column: &str,
    value: Value,
    kept: &mut coordinode_core::budget::MemoryCharge<'_>,
) -> Result<Option<Value>, coordinode_core::budget::BudgetStop> {
    if let Some(slot) = row.get_mut(column) {
        return Ok(Some(core::mem::replace(slot, value)));
    }
    kept.grow(columns_growth(row.len(), 1) + column.len() as u64)?;
    row.insert(column.to_string(), value);
    Ok(None)
}

/// The column `variable.name`, holding exactly the bytes that
/// [`column_name_bytes`] tells.
pub fn column_name(variable: &str, name: &str) -> String {
    let mut column = String::with_capacity(variable.len() + 1 + name.len());
    column.push_str(variable);
    column.push('.');
    column.push_str(name);
    column
}

/// What the name [`column_name`]`(variable, name)` allocates, known before it
/// is made.
pub fn column_name_bytes(variable: &str, name: &str) -> u64 {
    (variable.len() + 1 + name.len()) as u64
}

/// A row of `columns`, put in it one by one: a row collected at once is
/// gathered into a list first.
pub(crate) fn row_of(columns: impl IntoIterator<Item = (String, Value)>) -> Row {
    let mut row = Row::new();
    row.extend(columns);
    row
}

/// What the nodes of a row of `len` columns grow by, at most, when `more` come.
/// The places of names and values are in the nodes: a name and a value put in
/// one cost beside them what they allocate.
pub fn columns_growth(len: usize, more: usize) -> u64 {
    map_nodes_bytes(len + more) - map_nodes_bytes(len)
}

/// Columns about to be put in a row, told before any is made: how many they
/// are, and what their names and values allocate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ColumnsToAdd {
    pub(crate) count: usize,
    pub(crate) contents: u64,
}

impl ColumnsToAdd {
    /// One column whose name and value allocate `contents`.
    pub(crate) fn one(contents: u64) -> Self {
        Self { count: 1, contents }
    }

    /// Those of `row`, copied or moved.
    pub(crate) fn of(row: &Row) -> Self {
        Self {
            count: row.len(),
            contents: row_contents_bytes(row),
        }
    }

    /// What a row of `len` columns takes for them, at most.
    pub(crate) fn growth_of(self, len: usize) -> u64 {
        columns_growth(len, self.count) + self.contents
    }

    /// What a new row of them alone holds, itself included.
    pub(crate) fn as_row(self) -> u64 {
        core::mem::size_of::<Row>() as u64 + self.growth_of(0)
    }
}

impl core::ops::Add for ColumnsToAdd {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            count: self.count + other.count,
            contents: self.contents + other.contents,
        }
    }
}

impl core::iter::Sum for ColumnsToAdd {
    fn sum<I: Iterator<Item = Self>>(columns: I) -> Self {
        columns.fold(Self::default(), core::ops::Add::add)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

/// Memory `row` holds: what a query budget charges for keeping it.
pub fn row_held_bytes(row: &Row) -> u64 {
    core::mem::size_of::<Row>() as u64 + row_columns_bytes(row)
}

/// The part of [`row_held_bytes`] beside the row's own place: its nodes and
/// what its columns allocate.
pub fn row_columns_bytes(row: &Row) -> u64 {
    map_nodes_bytes(row.len()) + row_contents_bytes(row)
}

/// What the names and the values of `row` allocate: what moves with them into
/// another row, whose nodes are its own.
pub fn row_contents_bytes(row: &Row) -> u64 {
    row.iter()
        .map(|(column, value)| column.capacity() as u64 + value.allocated_bytes())
        .sum()
}

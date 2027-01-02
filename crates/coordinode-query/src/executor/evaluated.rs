//! What evaluating an expression gives: a value read where it lies, or one
//! made for the evaluation together with what pays for it.
//!
//! A value is copied only when it outlives what it was read from, and then
//! the copy is charged before it is made. What a made value allocates is
//! charged to the budget it was made on and moves with it, so it is paid for
//! once however many owners it passes.

use core::cell::OnceCell;

use coordinode_core::budget::{
    BatchedWork, BudgetStop, CHECK_EVERY, MemoryCharge, QueryBudget, QueryCharge,
};
use coordinode_core::graph::types::{
    Value, document_copied, document_copied_bytes, document_copied_bytes_metered,
    document_held_bytes,
};

use super::body_reads::belongs_to;
use super::eval::{EvalError, rmpv_into_value, rmpv_to_value, size, size_in_document};
use super::eval_neutral::from_either_end;
use super::kinds::{Kind, kind_column, kind_column_bytes};
use super::row::{
    ColumnsToAdd, Row, column_name, column_name_bytes, columns_growth, keep_column, property,
    reserve_charged, row_of,
};
use crate::plan::expr::{ElementKind, Elements};

/// One slot of a list.
pub(crate) const SLOT: u64 = core::mem::size_of::<Value>() as u64;

/// What a value allocates beside itself.
pub(crate) fn allocated(value: &Value) -> u64 {
    value.allocated_bytes()
}

/// The value of an expression over one row.
#[derive(Debug)]
pub(crate) enum Evaluated<'v, 'b> {
    /// Read from the row, the statement or a value made around it.
    Borrowed(&'v Value),
    /// Made by the evaluation.
    Owned {
        value: Value,
        /// Pays for what `value` allocates; its own slot is its keeper's.
        charge: MemoryCharge<'b>,
    },
}

impl<'v, 'b> Evaluated<'v, 'b> {
    /// NULL, which is what a missing value reads as.
    pub(crate) const NULL: Self = Self::Borrowed(&Value::Null);

    /// The value `found`, or NULL.
    pub(crate) fn read(found: Option<&'v Value>) -> Self {
        found.map_or(Self::NULL, Self::Borrowed)
    }

    /// A made value that allocates nothing: a number, a truth value, a time.
    pub(crate) fn inline(value: Value, budget: &'b QueryBudget) -> Self {
        debug_assert_eq!(allocated(&value), 0, "{} allocates", value.type_name());
        Self::Owned {
            value,
            charge: budget.empty_charge(),
        }
    }

    /// A copy of `value`, charged before it is made.
    pub(crate) fn copy_of(value: &Value, budget: &'b QueryBudget) -> Result<Self, BudgetStop> {
        // What pays is bound first: a refusal drops it after the value.
        let mut charge = budget.empty_charge();
        let value = copied_beside(value, 0, &mut charge)?;
        Ok(Self::Owned { value, charge })
    }

    /// The value `document` holds, converted once, charged before.
    pub(crate) fn converted(
        document: &rmpv::Value,
        budget: &'b QueryBudget,
    ) -> Result<Self, BudgetStop> {
        let mut work = BatchedWork::new(budget);
        let value = Self::converted_by(document, &mut work)?;
        work.hand_over()?;
        Ok(value)
    }

    /// [`Self::converted`] where what goes over many values is counted as
    /// `work`, the caller's.
    fn converted_by(
        document: &rmpv::Value,
        work: &mut BatchedWork<'b>,
    ) -> Result<Self, BudgetStop> {
        let mut charge = work.budget().empty_charge();
        let value = if let rmpv::Value::Array(_) | rmpv::Value::Map(_) = document {
            pay(&mut charge, document_copied_bytes_metered(document, work)?)?;
            Value::Document(document_copied(document, work)?)
        } else {
            pay(&mut charge, converted_bytes(document))?;
            rmpv_to_value(document)
        };
        Ok(Self::Owned { value, charge })
    }

    /// The string `first` followed by `second`, charged before it is made.
    pub(crate) fn joined(
        first: &str,
        second: &str,
        budget: &'b QueryBudget,
    ) -> Result<Self, BudgetStop> {
        let bytes = first.len() + second.len();
        let mut charge = budget.empty_charge();
        pay(&mut charge, bytes as u64)?;
        let mut joined = String::with_capacity(bytes);
        joined.push_str(first);
        joined.push_str(second);
        Ok(Self::Owned {
            value: Value::String(joined),
            charge,
        })
    }

    /// `text` as a value, charged before it is copied.
    pub(crate) fn text(text: &str, budget: &'b QueryBudget) -> Result<Self, BudgetStop> {
        let mut charge = budget.empty_charge();
        pay(&mut charge, text.len() as u64)?;
        Ok(Self::Owned {
            value: Value::String(text.to_owned()),
            charge,
        })
    }

    /// What `make` gives, which takes no more than `most` bytes to make: they
    /// are charged before, and what the value does not hold returns.
    pub(crate) fn made_within(
        most: u64,
        budget: &'b QueryBudget,
        make: impl FnOnce() -> Value,
    ) -> Result<Self, BudgetStop> {
        let mut charge = budget.empty_charge();
        pay(&mut charge, most)?;
        let value = make();
        debug_assert!(allocated(&value) <= most, "{} bytes", allocated(&value));
        charge.shrink(most - allocated(&value));
        Ok(Self::Owned { value, charge })
    }

    pub(crate) fn as_value(&self) -> &Value {
        match self {
            Self::Borrowed(value) => value,
            Self::Owned { value, .. } => value,
        }
    }

    /// The value for a keeper whose `kept` pays for it from then on, all but
    /// the slot it is put in: a made value moves with what pays for it, a
    /// borrowed one is copied, charged before.
    pub(crate) fn into_value(self, kept: &mut MemoryCharge<'b>) -> Result<Value, EvalError> {
        self.into_value_beside(0, kept)
    }

    /// [`Self::into_value`] together with `beside` bytes the keeper is about
    /// to allocate for it, one reservation for both.
    pub(crate) fn into_value_beside(
        self,
        beside: u64,
        kept: &mut MemoryCharge<'b>,
    ) -> Result<Value, EvalError> {
        match self {
            Self::Borrowed(value) => Ok(copied_beside(value, beside, kept)?),
            // What pays is bound first: a refusal drops it after the value.
            Self::Owned { mut charge, value } => {
                pay(kept, beside)?;
                charge.transfer(charge.bytes(), kept)?;
                Ok(value)
            }
        }
    }

    /// The value, made if it was borrowed: for an owner that outlives what it
    /// was read from.
    pub(crate) fn into_owned<'o>(
        self,
        budget: &'b QueryBudget,
    ) -> Result<Evaluated<'o, 'b>, BudgetStop> {
        match self {
            Self::Borrowed(value) => Evaluated::copy_of(value, budget),
            Self::Owned { value, charge } => Ok(Evaluated::Owned { value, charge }),
        }
    }

    /// Takes the element at `at` out of this list, leaving NULL there: moved
    /// out of a made list with what pays for it, borrowed from another, or
    /// converted when that is inside a document. NULL when there is none.
    /// Measuring the share, or what is converted, is `work`, the caller's.
    pub(crate) fn take_element(
        &mut self,
        at: usize,
        work: &mut BatchedWork<'b>,
    ) -> Result<Self, EvalError> {
        match self {
            Self::Borrowed(Value::Array(items)) => Ok(Self::read(items.get(at))),
            Self::Borrowed(Value::Document(rmpv::Value::Array(items))) => match items.get(at) {
                Some(item) => Ok(Self::converted_by(item, work)?),
                None => Ok(Self::NULL),
            },
            Self::Owned {
                value: Value::Array(items),
                charge,
            } => match items.get_mut(at) {
                Some(item) => Self::split(core::mem::replace(item, Value::Null), charge, work),
                None => Ok(Self::NULL),
            },
            Self::Owned {
                value: Value::Document(rmpv::Value::Array(items)),
                charge,
            } => match items.get_mut(at) {
                Some(item) => {
                    let item = core::mem::replace(item, rmpv::Value::Nil);
                    Self::split_inside(item, charge, work)
                }
                None => Ok(Self::NULL),
            },
            _ => Ok(Self::NULL),
        }
    }

    /// The elements of this list from `from` to before `to`, both within it.
    pub(crate) fn slice(
        self,
        from: usize,
        to: usize,
        budget: &'b QueryBudget,
    ) -> Result<Self, EvalError> {
        let whole =
            matches!(self.as_value(), Value::Array(items) if (from, to) == (0, items.len()));
        if whole {
            return Ok(self);
        }
        let mut part = ListBuilder::with_slots(to.saturating_sub(from), budget)?;
        let mut list = self;
        let mut work = BatchedWork::new(budget);
        for at in from..to {
            work.add(1)?;
            part.push(list.take_element(at, &mut work)?)?;
        }
        work.hand_over()?;
        Ok(part.finish())
    }

    /// [`Self::split`] of the only value taken.
    fn split_off(value: Value, charge: &mut MemoryCharge<'b>) -> Result<Self, EvalError> {
        let mut work = BatchedWork::new(charge.budget());
        let part = Self::split(value, charge, &mut work)?;
        work.hand_over()?;
        Ok(part)
    }

    /// `value`, moved out of what `charge` pays for, with its own share.
    /// Each value in it is a unit of `work`.
    fn split(
        value: Value,
        charge: &mut MemoryCharge<'b>,
        work: &mut BatchedWork<'b>,
    ) -> Result<Self, EvalError> {
        let mut share = charge.empty_like();
        let bytes = value.allocated_bytes_metered(work)?;
        charge.transfer(bytes, &mut share)?;
        Ok(Self::Owned {
            value,
            charge: share,
        })
    }

    /// [`Self::split`] of an element of a list inside a document, which keeps
    /// the place the element was in: a part that stays a document pays for a
    /// place of its own.
    fn split_inside(
        item: rmpv::Value,
        charge: &mut MemoryCharge<'b>,
        work: &mut BatchedWork<'b>,
    ) -> Result<Self, EvalError> {
        let value = rmpv_into_value(item);
        let Value::Document(document) = &value else {
            return Self::split(value, charge, work);
        };
        let mut share = charge.empty_like();
        pay(&mut share, INSIDE_SLOT)?;
        let bytes = document_held_bytes(document, work)? - INSIDE_SLOT;
        charge.transfer(bytes, &mut share)?;
        Ok(Self::Owned {
            value,
            charge: share,
        })
    }
}

/// The most bytes of a list, a map or a document that counts no work of the
/// query when it is copied: about as many values fit in them as the query goes
/// over between two checks, and small ones touch no counter it shares.
const COPIED_AT_ONCE: u64 = CHECK_EVERY * SLOT;

/// A copy of `value`, charged to `kept` with `beside` bytes more before it is
/// made. A large one is measured and copied as work of the query, and ends
/// where that is stopped, `kept` as it was.
pub(crate) fn copied_beside(
    value: &Value,
    beside: u64,
    kept: &mut MemoryCharge<'_>,
) -> Result<Value, BudgetStop> {
    if !matches!(value, Value::Array(_) | Value::Map(_) | Value::Document(_)) {
        pay(kept, beside + value.copied_bytes())?;
        return Ok(value.clone());
    }
    let mut work = BatchedWork::new(kept.budget());
    let bytes = value.copied_bytes_metered(&mut work)?;
    pay(kept, beside + bytes)?;
    if bytes <= COPIED_AT_ONCE {
        return Ok(value.clone());
    }
    let copied = value
        .copied_metered(&mut work)
        .and_then(|copied| work.hand_over().map(|()| copied));
    if copied.is_err() {
        kept.shrink(beside + bytes);
    }
    copied
}

/// One slot of a list inside a document.
const INSIDE_SLOT: u64 = core::mem::size_of::<rmpv::Value>() as u64;

/// How many elements the list `value` is has, inside a document or not;
/// `None` when it is no list.
pub(crate) fn list_len(value: &Value) -> Option<usize> {
    match value {
        Value::Array(items) => Some(items.len()),
        Value::Document(document) => document.as_array().map(Vec::len),
        _ => None,
    }
}

/// Charges `bytes`, touching the shared budget only when there are any: most
/// values evaluated for a row allocate nothing.
pub(crate) fn pay(charge: &mut MemoryCharge<'_>, bytes: u64) -> Result<(), BudgetStop> {
    if bytes == 0 {
        return Ok(());
    }
    charge.grow(bytes)
}

/// Charges `bytes`, which arguments of a call may ask for beyond what a `u64`
/// counts, and gives them as a size. No budget admits as many, so those are
/// refused part by part, at the first that does not fit.
pub(crate) fn pay_counted(charge: &mut MemoryCharge<'_>, bytes: u128) -> Result<usize, BudgetStop> {
    const PART: u64 = 1 << 62;
    if let Ok(size) = usize::try_from(bytes) {
        pay(charge, size as u64)?;
        return Ok(size);
    }
    loop {
        charge.grow(PART)?;
    }
}

/// What [`rmpv_to_value`] allocates for `document`, which is no list or map.
fn converted_bytes(document: &rmpv::Value) -> u64 {
    match document {
        rmpv::Value::Nil | rmpv::Value::Boolean(_) | rmpv::Value::F32(_) | rmpv::Value::F64(_) => 0,
        rmpv::Value::Integer(n) if n.as_i64().is_some() => 0,
        rmpv::Value::String(s) if s.is_str() => s.as_bytes().len() as u64,
        rmpv::Value::Binary(b) => b.len() as u64,
        kept => document_copied_bytes(kept),
    }
}

/// A list made element by element, each charged before it is kept.
pub(crate) struct ListBuilder<'b> {
    items: Vec<Value>,
    charge: MemoryCharge<'b>,
}

impl<'b> ListBuilder<'b> {
    /// A list that grows as elements come.
    pub(crate) fn new(budget: &'b QueryBudget) -> Self {
        Self {
            items: Vec::new(),
            charge: budget.empty_charge(),
        }
    }

    /// A list with room for `count` elements: as many as something in memory
    /// already has, so what the slots take fits in a `u64`.
    pub(crate) fn with_slots(count: usize, budget: &'b QueryBudget) -> Result<Self, BudgetStop> {
        let mut charge = budget.empty_charge();
        pay(&mut charge, count as u64 * SLOT)?;
        Ok(Self {
            items: Vec::with_capacity(count),
            charge,
        })
    }

    pub(crate) fn push(&mut self, element: Evaluated<'_, 'b>) -> Result<(), EvalError> {
        reserve_charged(&mut self.items, 1, &mut self.charge)?;
        let element = element.into_value(&mut self.charge)?;
        self.items.push(element);
        Ok(())
    }

    /// Adds every element of `list`, which the slots left have room for.
    pub(crate) fn append(&mut self, list: Evaluated<'_, 'b>) -> Result<(), EvalError> {
        match list {
            Evaluated::Borrowed(Value::Array(items)) => {
                let mut work = BatchedWork::new(self.charge.budget());
                let mut bytes = 0;
                for item in items {
                    work.add(1)?;
                    bytes += item.copied_bytes_metered(&mut work)?;
                }
                pay(&mut self.charge, bytes)?;
                if bytes + items.len() as u64 * SLOT <= COPIED_AT_ONCE {
                    self.items.extend(items.iter().cloned());
                    return Ok(());
                }
                for item in items {
                    work.add(1)?;
                    self.items.push(item.copied_metered(&mut work)?);
                }
                work.hand_over()?;
            }
            Evaluated::Owned {
                mut charge,
                value: Value::Array(mut items),
            } => {
                // All it pays for but the slots, which go with the list.
                let slots = items.capacity() as u64 * SLOT;
                debug_assert!(charge.bytes() >= slots, "a made list pays for its slots");
                charge.transfer(charge.bytes() - slots, &mut self.charge)?;
                self.items.append(&mut items);
            }
            mut list if let Some(count) = list_len(list.as_value()) => {
                let mut work = BatchedWork::new(self.charge.budget());
                for at in 0..count {
                    work.add(1)?;
                    self.push(list.take_element(at, &mut work)?)?;
                }
                work.hand_over()?;
            }
            element => self.push(element)?,
        }
        Ok(())
    }

    /// Keeps `value`, which another charge pays for, and gives how much of
    /// that charge is its: the caller moves as much into the one
    /// [`Self::finish_with`] takes.
    pub(crate) fn push_moved(&mut self, value: Value) -> Result<u64, BudgetStop> {
        reserve_charged(&mut self.items, 1, &mut self.charge)?;
        let bytes = allocated(&value);
        self.items.push(value);
        Ok(bytes)
    }

    pub(crate) fn finish<'v>(self) -> Evaluated<'v, 'b> {
        Evaluated::Owned {
            value: Value::Array(self.items),
            charge: self.charge,
        }
    }

    /// [`Self::finish`] with `moved`, which pays for the values
    /// [`Self::push_moved`] kept.
    pub(crate) fn finish_with<'v>(
        mut self,
        mut moved: MemoryCharge<'b>,
    ) -> Result<Evaluated<'v, 'b>, EvalError> {
        moved.transfer(moved.bytes(), &mut self.charge)?;
        Ok(self.finish())
    }
}

/// A map made entry by entry, each charged before it is kept.
pub(crate) struct MapBuilder<'b> {
    entries: std::collections::BTreeMap<String, Value>,
    charge: MemoryCharge<'b>,
}

impl<'b> MapBuilder<'b> {
    pub(crate) fn new(budget: &'b QueryBudget) -> Self {
        Self {
            entries: std::collections::BTreeMap::new(),
            charge: budget.empty_charge(),
        }
    }

    /// Puts `value` under `key`, in place of what was there.
    pub(crate) fn put(&mut self, key: &str, value: Evaluated<'_, 'b>) -> Result<(), EvalError> {
        let value = value.into_value(&mut self.charge)?;
        keep_column(&mut self.entries, key, value, &mut self.charge)?;
        Ok(())
    }

    pub(crate) fn finish<'v>(self) -> Evaluated<'v, 'b> {
        Evaluated::Owned {
            value: Value::Map(self.entries),
            charge: self.charge,
        }
    }
}

/// What an expression reads names in: a row, under the variables that list
/// comprehensions, quantifiers and `reduce` bind around it. A variable bound
/// there hides the row's of that name with its properties, and the row is
/// never copied to bind one. A subquery's row stands before the outer row it
/// was made for, which is read where it is.
#[derive(Clone, Copy)]
pub(crate) struct Scope<'v> {
    row: &'v Row,
    /// The row around a subquery's `row`, for the columns that one lacks.
    around: Option<&'v Row>,
    local: Option<&'v Local<'v>>,
}

/// A variable bound inside an expression.
pub(crate) struct Local<'v> {
    name: &'v str,
    value: &'v Value,
    outer: Option<&'v Local<'v>>,
    /// What it is as an element of a list; an ordinary value when it is not
    /// one.
    kind: ElementKind,
    /// Whether a subquery evaluated for it asks for a part of it.
    asked_by_subquery: bool,
    /// What it and what is in it are, where evaluating the list found it.
    found: Option<Kind>,
    /// The columns of what `value` identifies, once a part of it was asked
    /// for; `None` in it when it identifies nothing.
    columns: OnceCell<Option<BoundColumns>>,
}

impl<'v> Local<'v> {
    /// Whether `value` identifies what has columns, and nobody looked yet. A
    /// NULL among nodes identifies none.
    pub(crate) fn unread(&self) -> bool {
        matches!(self.kind, ElementKind::Node | ElementKind::Relationship)
            && !self.value.is_null()
            && self.columns.get().is_none()
    }

    /// Whether a subquery evaluated for it asks for a part of it.
    pub(crate) fn asked_by_subquery(&self) -> bool {
        self.asked_by_subquery
    }

    /// What evaluating the list it is of found it to be.
    pub(crate) fn found(&self) -> Option<&Kind> {
        self.found.as_ref()
    }

    pub(crate) fn name(&self) -> &'v str {
        self.name
    }

    pub(crate) fn value(&self) -> &'v Value {
        self.value
    }

    /// What a MATCH binding the relationship it is would name `column`: its
    /// type or one of its ends, which its map has without a read.
    pub(crate) fn relationship_part(&self, column: &str) -> Option<&'v Value> {
        let (ElementKind::Relationship, Value::Map(map)) = (self.kind, self.value) else {
            return None;
        };
        let key = match column {
            "__type__" => "type",
            "__src__" => "source",
            "__tgt__" => "target",
            _ => return None,
        };
        map.get(key)
    }

    /// Keeps the columns `value` was found to have.
    pub(crate) fn keep_columns(&self, columns: Option<BoundColumns>) {
        self.columns.get_or_init(|| columns);
    }

    /// The columns read of it, named as a row names them.
    fn columns(&self) -> Option<&Row> {
        Some(&self.columns.get()?.as_ref()?.row)
    }

    /// Whether `column` is the variable's own or of a part of it.
    fn owns(&self, column: &str) -> bool {
        column
            .strip_prefix(self.name)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
    }
}

/// The columns of a node or a relationship an element identifies, as a MATCH
/// binding it would name them, without the variable's own.
pub(crate) struct BoundColumns {
    row: Row,
    /// Pays for them, of the statement itself: they go with the element.
    held: QueryCharge,
}

impl BoundColumns {
    /// `labels`, the columns that tell what it is, which `held` pays for.
    pub(crate) fn new(labels: Row, held: QueryCharge) -> Self {
        Self { row: labels, held }
    }

    /// The columns alone, paid for by `kept` from here on. Both pay for a
    /// moment: what paid for them is the statement's, `kept` may be a part's.
    pub(crate) fn move_into(
        self,
        row: &mut Row,
        kept: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        kept.grow(ColumnsToAdd::of(&self.row).growth_of(row.len()))?;
        row.extend(self.row);
        Ok(())
    }

    /// The columns alone and what pays for them, for the caller to pay itself
    /// before letting it go.
    pub(crate) fn into_parts(self) -> (Row, QueryCharge) {
        (self.row, self.held)
    }

    /// Adds the property `name` of `variable`, charged before it is put.
    pub(crate) fn add(
        &mut self,
        variable: &str,
        name: &str,
        value: Value,
    ) -> Result<(), BudgetStop> {
        let column = columns_growth(self.row.len(), 1) + column_name_bytes(variable, name);
        self.held.grow(column + allocated(&value))?;
        if let Some(displaced) = self.row.insert(column_name(variable, name), value) {
            self.held.shrink(column + allocated(&displaced));
        }
        Ok(())
    }
}

impl<'v> From<&'v Row> for Scope<'v> {
    fn from(row: &'v Row) -> Self {
        Self {
            row,
            around: None,
            local: None,
        }
    }
}

/// What a read of a variable or a property finds.
pub(crate) enum Found<'v> {
    Value(&'v Value),
    /// Inside a document, to be converted.
    Document(&'v rmpv::Value),
    Nothing,
}

impl<'v> Found<'v> {
    /// The value, copied or converted.
    pub(crate) fn to_value(&self) -> Value {
        match self {
            Self::Value(value) => (*value).clone(),
            Self::Document(document) => rmpv_to_value(document),
            Self::Nothing => Value::Null,
        }
    }
}

/// The value of an expression where it stands: one inside a document that
/// outlives the expression is neither copied nor converted until it is kept,
/// so a part of it is taken, or its size, at the price of that alone.
#[derive(Debug)]
pub(crate) enum Placed<'v, 'b> {
    Value(Evaluated<'v, 'b>),
    /// Inside a document, to be converted.
    Document(&'v rmpv::Value),
}

impl<'v> From<Found<'v>> for Placed<'v, '_> {
    fn from(found: Found<'v>) -> Self {
        match found {
            Found::Value(value) => Self::Value(Evaluated::Borrowed(value)),
            Found::Document(document) => Self::Document(document),
            Found::Nothing => Self::NULL,
        }
    }
}

impl<'v, 'b> Placed<'v, 'b> {
    pub(crate) const NULL: Self = Self::Value(Evaluated::NULL);

    /// What was found inside a document, or NULL.
    fn inside(found: Option<&'v rmpv::Value>) -> Self {
        found.map_or(Self::NULL, Self::Document)
    }

    /// The value itself: converted if it is inside a document, charged before.
    pub(crate) fn evaluated(
        self,
        budget: &'b QueryBudget,
    ) -> Result<Evaluated<'v, 'b>, BudgetStop> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Document(document) => Evaluated::converted(document, budget),
        }
    }

    /// The entry `key` of this map or document, NULL when it has none. Out of
    /// a made one it moves with its share of the charge, and what else was
    /// held returns.
    pub(crate) fn entry(self, key: &str) -> Result<Self, EvalError> {
        use coordinode_core::graph::document::value_at_path;
        Ok(match self {
            Self::Document(document)
            | Self::Value(Evaluated::Borrowed(Value::Document(document))) => {
                Self::inside(value_at_path(document, &[key]))
            }
            Self::Value(Evaluated::Borrowed(Value::Map(entries))) => {
                Self::Value(Evaluated::read(entries.get(key)))
            }
            Self::Value(Evaluated::Owned { mut charge, value }) => {
                let entry = match value {
                    Value::Map(mut entries) => entries.remove(key),
                    Value::Document(document) => {
                        entry_taken_out(document, key).map(rmpv_into_value)
                    }
                    _ => None,
                };
                match entry {
                    Some(entry) => Self::Value(Evaluated::split_off(entry, &mut charge)?),
                    None => Self::NULL,
                }
            }
            Self::Value(_) => Self::NULL,
        })
    }

    /// `size` of the value, neither copied nor converted.
    pub(crate) fn size(&self) -> Value {
        match self {
            Self::Value(value) => size(Some(value.as_value())),
            Self::Document(document) => size_in_document(document),
        }
    }

    /// The document this is, or is inside of.
    fn as_document(&self) -> Option<&rmpv::Value> {
        match self {
            Self::Document(document) => Some(document),
            Self::Value(value) => match value.as_value() {
                Value::Document(document) => Some(document),
                _ => None,
            },
        }
    }

    /// How many elements the list this is has, `None` when it is no list.
    pub(crate) fn list_len(&self) -> Option<usize> {
        match self {
            Self::Value(value) => list_len(value.as_value()),
            Self::Document(document) => document.as_array().map(Vec::len),
        }
    }

    pub(crate) fn is_null(&self) -> bool {
        match self {
            Self::Value(value) => value.as_value().is_null(),
            Self::Document(document) => document.is_nil(),
        }
    }

    /// `isEmpty` of the value, neither copied nor converted.
    pub(crate) fn is_empty(&self) -> Value {
        let inside = |document: &rmpv::Value| match document {
            rmpv::Value::String(text) => text.as_str().map(str::is_empty),
            rmpv::Value::Array(items) => Some(items.is_empty()),
            rmpv::Value::Map(entries) => Some(entries.is_empty()),
            _ => None,
        };
        let empty = match self {
            Self::Value(value) => match value.as_value() {
                Value::String(text) => Some(text.is_empty()),
                Value::Array(items) => Some(items.is_empty()),
                Value::Map(entries) => Some(entries.is_empty()),
                Value::Document(document) => inside(document),
                _ => None,
            },
            Self::Document(document) => inside(document),
        };
        empty.map_or(Value::Null, Value::Bool)
    }

    /// The value for one that asks for its type alone: a text, a list or a
    /// map inside a document is an empty one, and nothing of it is copied.
    pub(crate) fn of_its_type(
        self,
        budget: &'b QueryBudget,
    ) -> Result<Evaluated<'v, 'b>, BudgetStop> {
        let empty = match &self {
            Self::Document(rmpv::Value::String(text)) if text.is_str() => {
                Value::String(String::new())
            }
            Self::Document(rmpv::Value::Array(_)) => Value::Array(Vec::new()),
            Self::Document(rmpv::Value::Map(_)) => Value::Map(Default::default()),
            _ => return self.evaluated(budget),
        };
        Ok(Evaluated::inline(empty, budget))
    }

    /// [`Evaluated::take_element`] of the list this is.
    pub(crate) fn take_element(
        &mut self,
        at: usize,
        work: &mut BatchedWork<'b>,
    ) -> Result<Evaluated<'v, 'b>, EvalError> {
        match self {
            Self::Value(list) => list.take_element(at, work),
            Self::Document(document) => match document.as_array().and_then(|items| items.get(at)) {
                Some(item) => Ok(Evaluated::converted_by(item, work)?),
                None => Ok(Evaluated::NULL),
            },
        }
    }

    /// The element at `at` of the list this is, which keeps it: borrowed, or
    /// converted when the list is inside a document. NULL when there is none.
    pub(crate) fn read_element(
        &self,
        at: usize,
        work: &mut BatchedWork<'b>,
    ) -> Result<Evaluated<'_, 'b>, BudgetStop> {
        if let Self::Value(value) = self
            && let Value::Array(items) = value.as_value()
        {
            return Ok(Evaluated::read(items.get(at)));
        }
        match self.element_inside(at) {
            Some(item) => Evaluated::converted_by(item, work),
            None => Ok(Evaluated::NULL),
        }
    }

    /// The text this is, `None` for any other value.
    pub(crate) fn text(&self) -> Option<&str> {
        match self {
            Self::Value(value) => value.as_value().as_str(),
            Self::Document(document) => document.as_str(),
        }
    }

    /// The text the element at `at` of the list this is is, not copied; `None`
    /// for any other element.
    pub(crate) fn text_at(&self, at: usize) -> Option<&str> {
        if let Self::Value(value) = self
            && let Value::Array(items) = value.as_value()
        {
            return items.get(at)?.as_str();
        }
        self.element_inside(at)?.as_str()
    }

    fn element_inside(&self, at: usize) -> Option<&rmpv::Value> {
        self.as_document()?.as_array()?.get(at)
    }

    /// Whether this has entries under names of their own.
    pub(crate) fn is_map(&self) -> bool {
        match self {
            Self::Value(value) if matches!(value.as_value(), Value::Map(_)) => true,
            _ => self.as_document().is_some_and(rmpv::Value::is_map),
        }
    }

    /// `[index]` of this: a list's element, counted from the end when `index`
    /// is negative, or a map's entry. NULL when there is none. Out of a made
    /// value it moves, as [`Self::entry`] does.
    pub(crate) fn element(self, index: &Value) -> Result<Self, EvalError> {
        let at = match index {
            Value::String(key) if self.is_map() => return self.entry(key),
            Value::Int(index) => {
                let len = self.list_len();
                len.and_then(|len| from_either_end(*index, len))
            }
            _ => None,
        };
        let Some(at) = at else {
            return Ok(Self::NULL);
        };
        Ok(match self {
            Self::Document(document)
            | Self::Value(Evaluated::Borrowed(Value::Document(document))) => {
                Self::inside(document.as_array().and_then(|items| items.get(at)))
            }
            Self::Value(Evaluated::Borrowed(Value::Array(items))) => {
                Self::Value(Evaluated::read(items.get(at)))
            }
            Self::Value(Evaluated::Owned { mut charge, value }) => {
                let item = match value {
                    Value::Array(items) => items.into_iter().nth(at),
                    Value::Document(rmpv::Value::Array(items)) => {
                        items.into_iter().nth(at).map(rmpv_into_value)
                    }
                    _ => None,
                };
                match item {
                    Some(item) => Self::Value(Evaluated::split_off(item, &mut charge)?),
                    None => Self::NULL,
                }
            }
            Self::Value(_) => Self::NULL,
        })
    }

    /// The elements of this list from `from` to before `to`, both within it:
    /// a list of the same representation. Only they are copied, charged
    /// before, and the whole list is itself.
    pub(crate) fn slice(
        self,
        from: usize,
        to: usize,
        budget: &'b QueryBudget,
    ) -> Result<Evaluated<'v, 'b>, EvalError> {
        const SLOT: u64 = INSIDE_SLOT;
        if self.list_len() == Some(to - from) {
            return Ok(self.evaluated(budget)?);
        }
        let part = |items, charge| Evaluated::Owned {
            value: Value::Document(rmpv::Value::Array(items)),
            charge,
        };
        // Every value measured, copied or moved is a unit of the query's work.
        let mut work = BatchedWork::new(budget);
        match self {
            Self::Document(document)
            | Self::Value(Evaluated::Borrowed(Value::Document(document))) => {
                let items = document.as_array().and_then(|items| items.get(from..to));
                let items = items.unwrap_or_default();
                let mut charge = budget.empty_charge();
                let mut held = SLOT;
                for item in items {
                    held += document_copied_bytes_metered(item, &mut work)?;
                }
                pay(&mut charge, held)?;
                let mut copied = Vec::with_capacity(items.len());
                for item in items {
                    copied.push(document_copied(item, &mut work)?);
                }
                work.hand_over()?;
                Ok(part(copied, charge))
            }
            // What pays is bound first: it goes after what it pays for.
            Self::Value(Evaluated::Owned {
                charge: mut whole,
                value: Value::Document(rmpv::Value::Array(mut items)),
            }) => {
                let mut charge = budget.empty_charge();
                pay(&mut charge, SLOT + (to - from) as u64 * SLOT)?;
                let mut taken = Vec::with_capacity(to - from);
                // The slots are new, what is in them moves.
                let mut moved = 0;
                for item in items.drain(from..to) {
                    moved += document_held_bytes(&item, &mut work)? - SLOT;
                    taken.push(item);
                }
                work.hand_over()?;
                whole.transfer(moved, &mut charge)?;
                Ok(part(taken, charge))
            }
            Self::Value(list) => list.slice(from, to, budget),
        }
    }
}

/// What `value_at_path` finds under `key`, moved out of `document`.
fn entry_taken_out(document: rmpv::Value, key: &str) -> Option<rmpv::Value> {
    match document {
        rmpv::Value::Map(entries) => entries
            .into_iter()
            .find_map(|(name, value)| (name.as_str() == Some(key)).then_some(value)),
        rmpv::Value::Array(items) => items.into_iter().nth(key.parse().ok()?),
        _ => None,
    }
}

impl<'v> Scope<'v> {
    /// The columns of `row` and those of this scope around it: where both
    /// have one, `row`'s, unless a variable bound inside the expression hides
    /// it. This scope is over one row, see [`Self::rows_joined`].
    pub(crate) fn around<'i>(&self, row: &'i Row) -> Scope<'i>
    where
        'v: 'i,
    {
        debug_assert!(self.around.is_none(), "a scope is over two rows at most");
        Scope {
            row,
            around: Some(self.row),
            local: self.local,
        }
    }

    /// The columns of both rows of this scope as one, charged to `paid`;
    /// `None` when it is over one.
    pub(crate) fn rows_joined(
        &self,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Option<Row>, BudgetStop> {
        if self.around.is_none() {
            return Ok(None);
        }
        paid.grow(self.rows_columns().growth_of(0))?;
        let columns = self.row_columns();
        Ok(Some(row_of(
            columns.map(|(k, v)| (k.to_owned(), v.clone())),
        )))
    }

    /// This scope with `row`, which holds what its rows do, in their place.
    pub(crate) fn over<'i>(&self, row: &'i Row) -> Scope<'i>
    where
        'v: 'i,
    {
        Scope {
            row,
            around: None,
            local: self.local,
        }
    }

    /// The columns of its rows, one both have counted twice.
    fn rows_columns(&self) -> ColumnsToAdd {
        let around = self.around.map(ColumnsToAdd::of);
        ColumnsToAdd::of(self.row) + around.unwrap_or_default()
    }

    /// The variables the expression binds, the innermost first.
    pub(crate) fn locals(&self) -> impl Iterator<Item = &'v Local<'v>> + use<'v> {
        core::iter::successors(self.local, |local| local.outer)
    }

    /// No fewer than the columns [`Self::copy_into`] adds to a row.
    pub(crate) fn copied_columns(&self) -> ColumnsToAdd {
        let locals = self.locals().map(|local| {
            let found = local.found.as_ref().map(|kind| {
                ColumnsToAdd::one(kind_column_bytes(local.name) as u64 + kind.written_bytes())
            });
            ColumnsToAdd::one(local.name.len() as u64 + allocated(local.value))
                + local.columns().map(ColumnsToAdd::of).unwrap_or_default()
                + found.unwrap_or_default()
        });
        self.rows_columns() + locals.sum()
    }

    /// Copies everything bound here into `row` as columns: what a subquery
    /// run for this scope reads as its outer row.
    pub(crate) fn copy_into(&self, row: &mut Row) {
        let owned = |(k, v): (&str, &Value)| (k.to_owned(), v.clone());
        row.extend(self.row_columns().map(owned));
        for local in self.locals() {
            // One nearer has the name, and its columns are there.
            if self
                .local_entry(local.name)
                .is_some_and(|l| !core::ptr::eq(l, local))
            {
                continue;
            }
            row.retain(|column, _| !belongs_to(column, local.name));
            row.insert(local.name.to_owned(), local.value.clone());
            if let Some(kind) = &local.found {
                row.insert(kind_column(local.name), kind.written());
            }
            let columns = local.columns().into_iter().flatten();
            row.extend(columns.map(|(k, v)| (k.clone(), v.clone())));
        }
    }

    /// The value [`Self::copy_into`] puts under `column`.
    pub(crate) fn column_named(&self, column: &str) -> Option<&'v Value> {
        match self.locals().find(|local| local.owns(column)) {
            Some(local) if local.name == column => Some(local.value),
            Some(local) => local.columns()?.get(column),
            None => self.row_column(column),
        }
    }

    /// `value` bound to `name` in this scope.
    pub(crate) fn bind<'i>(&self, name: &'i str, value: &'i Value) -> Local<'i>
    where
        'v: 'i,
    {
        Local {
            name,
            value,
            outer: self.local,
            kind: ElementKind::Value,
            asked_by_subquery: false,
            found: None,
            columns: OnceCell::new(),
        }
    }

    /// [`Self::bind`] for `value` taken out of a list of `elements`, or found
    /// to be of a kind when the list was evaluated: a node or a relationship
    /// has parts to read.
    pub(crate) fn bind_element<'i>(
        &self,
        name: &'i str,
        value: &'i Value,
        elements: &Elements,
        found: Option<Kind>,
    ) -> Local<'i>
    where
        'v: 'i,
    {
        Local {
            kind: found.as_ref().map_or(elements.kind, Kind::as_element),
            asked_by_subquery: elements.asked_in_rows,
            found,
            ..self.bind(name, value)
        }
    }

    /// [`Self::bind`] for what a `reduce` gathered so far, of the kind
    /// `found`; a subquery in its step may ask for a part of it.
    pub(crate) fn bind_accumulated<'i>(
        &self,
        name: &'i str,
        value: &'i Value,
        found: Kind,
        asked_by_subquery: bool,
    ) -> Local<'i>
    where
        'v: 'i,
    {
        Local {
            kind: found.as_element(),
            asked_by_subquery,
            found: Some(found),
            ..self.bind(name, value)
        }
    }

    /// The scope inside `local`, which [`Self::bind`] made of this one.
    pub(crate) fn within<'i>(&self, local: &'i Local<'i>) -> Scope<'i>
    where
        'v: 'i,
    {
        Scope {
            row: self.row,
            around: self.around,
            local: Some(local),
        }
    }

    /// The column `name` as the row has it, whatever the expression binds:
    /// for columns that belong to no variable.
    pub(crate) fn row_column(&self, name: &str) -> Option<&'v Value> {
        self.row
            .get(name)
            .or_else(|| self.around.and_then(|around| around.get(name)))
    }

    /// Every column of the row, in the order of their names.
    pub(crate) fn row_columns(&self) -> impl Iterator<Item = (&'v str, &'v Value)> + use<'v> {
        let mut own = self.row.iter().peekable();
        let mut around = self.around.into_iter().flatten().peekable();
        core::iter::from_fn(move || {
            let from_around = match (own.peek(), around.peek()) {
                (Some((own, _)), Some((other, _))) => {
                    if own == other {
                        around.next();
                        false
                    } else {
                        other < own
                    }
                }
                (own, _) => own.is_none(),
            };
            let next = if from_around {
                around.next()
            } else {
                own.next()
            };
            next.map(|(name, value)| (name.as_str(), value))
        })
    }

    /// What the expression binds under `name`.
    pub(crate) fn local_entry(&self, name: &str) -> Option<&'v Local<'v>> {
        let mut at = self.local;
        while let Some(local) = at {
            if local.name == name {
                return Some(local);
            }
            at = local.outer;
        }
        None
    }

    /// Whether `name` is bound inside the expression, not by the row.
    pub(crate) fn hides(&self, name: &str) -> bool {
        self.local_entry(name).is_some()
    }

    /// The columns read of what `name` binds inside the expression, in the
    /// order of their names; `None` when the row binds it.
    pub(crate) fn element_columns(
        &self,
        name: &str,
    ) -> Option<impl Iterator<Item = (&'v str, &'v Value)> + use<'v>> {
        let columns = self.local_entry(name)?.columns().into_iter().flatten();
        Some(columns.map(|(name, value)| (name.as_str(), value)))
    }

    /// The value bound to `name`.
    pub(crate) fn get(&self, name: &str) -> Option<&'v Value> {
        match self.local_entry(name) {
            Some(local) => Some(local.value),
            None => self.row_column(name),
        }
    }

    /// The row's column `variable.name`, whatever the expression binds.
    fn row_property(&self, variable: &str, name: &str) -> Option<&'v Value> {
        property(self.row, variable, name).or_else(|| {
            self.around
                .and_then(|around| property(around, variable, name))
        })
    }

    /// The column `variable.name` of the row, or of what an element bound to
    /// `variable` identifies.
    pub(crate) fn column(&self, variable: &str, name: &str) -> Option<&'v Value> {
        match self.local_entry(variable) {
            Some(local) => property(local.columns()?, variable, name),
            None => self.row_property(variable, name),
        }
    }

    /// `variable.a.b` for `path` `[a, b]`: the longest leading part of it that
    /// names a column, then the rest inside the document or map it holds.
    pub(crate) fn read_path(&self, variable: &str, path: &[&str]) -> Found<'v> {
        let local = self.local_entry(variable);
        let bound = || match local {
            Some(local) => Some(local.value),
            None => self.row_column(variable),
        };
        let named = |column: &str| match local {
            Some(local) => local.columns()?.get(column),
            None => self.row_column(column),
        };
        if let [name] = path {
            // The common read, which assembles no name.
            if let Some(value) = self.column(variable, name) {
                return Found::Value(value);
            }
        } else if !path.is_empty() && local.is_none_or(|local| local.columns().is_some()) {
            let mut column = String::with_capacity(path_name_bytes(variable, path));
            if let Some((_, found)) = longest_column((variable, path), &mut column, named) {
                return found;
            }
        }
        bound()
            .and_then(|value| inside_column(value, path))
            .unwrap_or(Found::Nothing)
    }

    /// The column of the row that [`Self::read_path`] finds what it reads in,
    /// written to `column`, with how many fields of the path name it. For a
    /// row that is read again and again: the column stays where the path is
    /// found while the row has the same columns.
    pub(crate) fn column_of_path(
        &self,
        variable: &str,
        path: &[&str],
        column: &mut String,
    ) -> Option<(usize, Found<'v>)> {
        debug_assert!(self.local.is_none(), "a column of the row itself");
        let named = |column: &str| self.row_column(column);
        longest_column((variable, path), column, named).or_else(|| {
            // The name is down to the variable's own.
            let found = inside_column(named(column)?, path)?;
            Some((0, found))
        })
    }
}

/// What `rest` names inside `column`: `None` when it holds nothing to look
/// into, and a shorter part of a path may name a column that does.
pub(crate) fn inside_column<'v>(column: &'v Value, rest: &[&str]) -> Option<Found<'v>> {
    use coordinode_core::graph::document::value_at_path;
    let mut value = column;
    for (at, key) in rest.iter().enumerate() {
        value = match value {
            Value::Document(document) => {
                let found = value_at_path(document, &rest[at..]);
                return Some(found.map_or(Found::Nothing, Found::Document));
            }
            Value::Map(entries) => match entries.get(*key) {
                Some(entry) => entry,
                None => return Some(Found::Nothing),
            },
            _ if at == 0 => return None,
            _ => return Some(Found::Nothing),
        };
    }
    Some(Found::Value(value))
}

/// The longest part of `path` that names one of the columns `named` gives and
/// leaves the rest to look for in it: how many fields it takes, and what is
/// found. `column` is left with its name, or that of the variable alone.
fn longest_column<'v>(
    (variable, path): (&str, &[&str]),
    column: &mut String,
    named: impl Fn(&str) -> Option<&'v Value>,
) -> Option<(usize, Found<'v>)> {
    column.clear();
    column.push_str(variable);
    for field in path {
        column.push('.');
        column.push_str(field);
    }
    for parts in (1..=path.len()).rev() {
        let holds = named(column).and_then(|value| inside_column(value, &path[parts..]));
        if let Some(found) = holds {
            return Some((parts, found));
        }
        column.truncate(column.len() - 1 - path[parts - 1].len());
    }
    None
}

/// The length of the column name `variable.a.b`.
pub(crate) fn path_name_bytes(variable: &str, path: &[&str]) -> usize {
    variable.len() + path.iter().map(|field| 1 + field.len()).sum::<usize>()
}

/// What [`Scope::read_path`] allocates to look `path` of `variable` up.
pub(crate) fn lookup_bytes(variable: &str, path: &[&str]) -> u64 {
    match path {
        [] | [_] => 0,
        _ => path_name_bytes(variable, path) as u64,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

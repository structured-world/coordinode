//! Comparing a document property by what its definition declares: a list
//! declared as unordered members is the same as another holding the same
//! members in any order.
//!
//! The declaration is read where it lives, in the definition of the node's
//! type as the statement's snapshot holds it. A row names only the type of
//! each node it binds, so rows of different types, a node bound under
//! another name, and one parameter compared with properties of different
//! types each resolve their own declaration, and no row carries a copy of
//! one. A value an intermediate projection takes out of its node
//! (`WITH n.body AS b`) keeps where it came from, as the name of the type
//! and the fields read, in a column no name of a statement can be:
//! comparing `b` then means what comparing `n.body` meant.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use coordinode_core::budget::{
    BatchedWork, BudgetStop, MemoryCharge, Meter, QueryBudget, QueryCharge,
};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::LabelSchema;
use coordinode_core::schema::members;
use smallvec::SmallVec;

use super::eval::EvalError;
use super::evaluated::{SLOT, Scope};
use super::patterns;
use super::row::Row;
use crate::plan::expr::Expr;

/// The first character of the column a projected value's origin is kept
/// under, followed by the value's name. A statement's own columns are its
/// variables, their properties, its aliases and the rendering of an
/// expression: an identifier never holds a backtick, quoted or not, and a
/// rendering starts with a letter or `*`. No such column starts with a
/// backtick, so this one shares no name with any of them.
pub(crate) const ORIGIN_MARK: char = '`';

/// The column the origin of the value named `name` is kept under.
pub(crate) fn origin_column(name: &str) -> String {
    let mut column = String::with_capacity(origin_column_bytes(name));
    column.push(ORIGIN_MARK);
    column.push_str(name);
    column
}

/// The length of [`origin_column`] of `name`.
pub(crate) fn origin_column_bytes(name: &str) -> usize {
    ORIGIN_MARK.len_utf8() + name.len()
}

/// The variable or alias `column` keeps something beside the value of, when it
/// is such a column: its origin, the kinds of what is in it, which goes by two
/// marks, or the revision its node was read at.
pub(crate) fn kept_beside(column: &str) -> Option<&str> {
    let name = column.strip_prefix(ORIGIN_MARK)?;
    super::revisions::variable_of(column).or(Some(name.strip_prefix(ORIGIN_MARK).unwrap_or(name)))
}

/// The fields a path may name before a list of them allocates.
const INLINE_FIELDS: usize = 6;

/// A few fields: what a path usually names.
type Fields<'a> = SmallVec<[&'a str; INLINE_FIELDS]>;

/// An empty list with room for exactly `count` items, charged to `paid`
/// before it allocates, which up to `N` of them do not.
fn room_for<T, const N: usize>(
    count: usize,
    paid: &mut MemoryCharge<'_>,
) -> Result<SmallVec<[T; N]>, BudgetStop> {
    if count > N {
        paid.grow((count * core::mem::size_of::<T>()) as u64)?;
    }
    Ok(SmallVec::with_capacity(count))
}

/// A constant operand made ready for one declaration: the document it is,
/// and the same with its declared lists in the order every equal list
/// shares.
struct Ready {
    /// The declaration it is prepared under.
    declaration: usize,
    /// What is read below the property that declares.
    above: Vec<String>,
    document: rmpv::Value,
    prepared: rmpv::Value,
    /// Pays for both, of the query itself: a later evaluation compares with
    /// what an earlier one, over by then, prepared.
    _held: QueryCharge,
}

/// Counts the work of a step whose memory is paid for already.
struct PaidFor<'b>(BatchedWork<'b>);

impl Meter for PaidFor<'_> {
    type Stop = BudgetStop;

    fn work(&mut self, units: u64) -> Result<(), BudgetStop> {
        self.0.add(units)
    }

    fn scratch(&mut self, _bytes: u64) -> Result<(), BudgetStop> {
        Ok(())
    }
}

/// What a statement keeps by places in its plan. The table is paid for as
/// long as it stands, before it grows; what is kept in it pays for itself.
struct ByPlace<V> {
    kept: rustc_hash::FxHashMap<usize, V>,
    /// Pays for the table.
    table: Option<QueryCharge>,
}

impl<V> Default for ByPlace<V> {
    fn default() -> Self {
        Self {
            kept: rustc_hash::FxHashMap::default(),
            table: None,
        }
    }
}

impl<V> ByPlace<V> {
    /// Room for one more place, charged to the statement of `budget`.
    fn make_room(&mut self, budget: &Arc<QueryBudget>) -> Result<(), BudgetStop> {
        let (held, room) = (self.kept.len(), self.kept.capacity());
        if held < room {
            return Ok(());
        }
        let wanted = (2 * room).max(3);
        // The table fills seven eighths of a power of two, with a byte to
        // each slot and a group of them at its end.
        let slots = (wanted * 8).div_ceil(7).next_power_of_two();
        let bytes = slots * (core::mem::size_of::<(usize, V)>() + 1) + 32;
        // The old table stands, and is paid for, until the new one is full.
        let table = budget.hold_for_query(bytes as u64)?;
        self.kept.reserve(wanted - held);
        self.table = Some(table);
        Ok(())
    }
}

/// What a statement keeps between the rows it compares.
///
/// A constant operand is known by the place it stands in the statement's
/// plan, which holds still while the statement runs. A plan built and
/// dropped inside the statement (a trigger's body) may leave its places to
/// another one: whoever runs such a plan calls [`Self::forget`] when it is
/// done.
#[derive(Default)]
pub struct MemberCache {
    /// Each constant operand, by its place in the plan, prepared once for
    /// each declaration it is compared under.
    ready: parking_lot::Mutex<ByPlace<SmallVec<[Arc<Ready>; 1]>>>,
    /// Each constant regular expression, by its place in the plan, made
    /// ready at its first use. `None` for one that does not parse.
    patterns: parking_lot::Mutex<ByPlace<Option<Arc<patterns::Kept>>>>,
    /// Whether a row of this statement was given an origin column.
    origins: AtomicBool,
    /// Whether one was given a column of the kinds of what a value holds.
    kinds: AtomicBool,
}

impl MemberCache {
    /// Forget every prepared operand: the places they were known by are no
    /// longer the statement's. The tables go with them.
    pub(crate) fn forget(&self) {
        *self.ready.lock() = ByPlace::default();
        *self.patterns.lock() = ByPlace::default();
    }

    /// Whether some row of the statement carries an origin column.
    pub(crate) fn made_origins(&self) -> bool {
        self.origins.load(Ordering::Relaxed)
    }

    /// Notes that a row of the statement is given a column of kinds.
    pub(crate) fn note_kinds(&self) {
        self.kinds.store(true, Ordering::Relaxed);
    }

    /// Whether some row of the statement carries a column of kinds.
    pub(crate) fn made_kinds(&self) -> bool {
        self.kinds.load(Ordering::Relaxed)
    }
}

/// The definitions a statement compares document properties under, and the
/// budget the copies a comparison sorts are charged to.
#[derive(Clone, Copy)]
pub struct Declared<'e, 'b> {
    /// `None` when every document compares as one that declares nothing.
    known: Option<Known<'e>>,
    budget: &'b QueryBudget,
}

/// What a statement knows of the types it compares.
#[derive(Clone, Copy)]
struct Known<'e> {
    /// The definitions it has read, by label name.
    schemas: &'e HashMap<String, Option<Arc<LabelSchema>>>,
    /// What it keeps from one row to the next; `None` for a single
    /// evaluation.
    kept: Option<KeptAcross<'e>>,
}

/// What a statement keeps between its rows.
#[derive(Clone, Copy)]
struct KeptAcross<'e> {
    /// The constants prepared under its definitions.
    cache: &'e MemberCache,
    /// Its budget, which pays for what is kept in `cache`.
    budget: &'e Arc<QueryBudget>,
}

/// The declared lists a read reaches.
struct Reached<'e, 'r> {
    /// The declaration they belong to, for telling one from another.
    declaration: usize,
    /// What is read, the property that declares first.
    read: Fields<'r>,
    /// Each list's path from what is read.
    sets: SmallVec<[&'e [String]; 4]>,
}

impl Reached<'_, '_> {
    /// What is read below the property that declares.
    fn above(&self) -> &[&str] {
        &self.read[1..]
    }
}

impl<'e, 'b> Declared<'e, 'b> {
    /// No definitions: every document compares as one that declares
    /// nothing. What an evaluation makes is charged to `budget`.
    pub(crate) fn nothing(budget: &'b QueryBudget) -> Self {
        Self {
            known: None,
            budget,
        }
    }

    /// The definitions in `schemas`, with what an evaluation makes and
    /// compares charged to `budget` and constant operands prepared once in
    /// `cache`.
    pub fn new(
        schemas: &'e HashMap<String, Option<Arc<LabelSchema>>>,
        budget: &'b Arc<QueryBudget>,
        cache: &'e MemberCache,
    ) -> Self
    where
        'b: 'e,
    {
        Self {
            known: Some(Known {
                schemas,
                kept: Some(KeptAcross { cache, budget }),
            }),
            budget,
        }
    }

    /// The definitions in `schemas`, with what an evaluation makes and
    /// compares charged to `budget`, for one evaluation: no constant is
    /// prepared for the next one.
    pub(crate) fn once(
        schemas: &'e HashMap<String, Option<Arc<LabelSchema>>>,
        budget: &'b QueryBudget,
    ) -> Self {
        Self {
            known: Some(Known {
                schemas,
                kept: None,
            }),
            budget,
        }
    }

    /// The budget an evaluation here charges.
    pub(crate) fn budget(&self) -> &'b QueryBudget {
        self.budget
    }

    /// What is kept for the rows after this one.
    fn kept(&self) -> Option<KeptAcross<'e>> {
        self.known.and_then(|known| known.kept)
    }

    /// Whether comparisons here follow any definition at all.
    pub(crate) fn follows_definitions(&self) -> bool {
        self.known.is_some()
    }

    /// The type and the fields, the property first, that reading `fields`
    /// of `variable` reads: of the node `variable` binds, or of the node
    /// property the value bound to `variable` was taken from. `paid` pays for
    /// the fields.
    fn source<'r>(
        scope: Scope<'r>,
        variable: &str,
        fields: &[&'r str],
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Option<(&'r str, Fields<'r>)>, BudgetStop> {
        if let Some(Value::String(label)) = scope.column(variable, "__label__") {
            if fields.is_empty() {
                return Ok(None);
            }
            let mut read: Fields<'r> = room_for(fields.len(), paid)?;
            read.extend_from_slice(fields);
            return Ok(Some((label.as_str(), read)));
        }
        // The row's note of an origin is of its own variable.
        if scope.hides(variable) {
            return Ok(None);
        }
        paid.grow(origin_column_bytes(variable) as u64)?;
        let Some(Value::Array(origin)) = scope.row_column(&origin_column(variable)) else {
            return Ok(None);
        };
        let [Value::String(label), taken @ ..] = &origin[..] else {
            return Ok(None);
        };
        let mut read: Fields<'r> = room_for(taken.len() + fields.len(), paid)?;
        read.extend(taken.iter().filter_map(|name| match name {
            Value::String(name) => Some(name.as_str()),
            _ => None,
        }));
        read.extend_from_slice(fields);
        Ok(Some((label.as_str(), read)))
    }

    /// The unordered lists declared at or below `fields` of `variable`.
    /// `paid` pays for telling them.
    fn reached<'r>(
        &self,
        scope: Scope<'r>,
        variable: &str,
        fields: &[&'r str],
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Option<Reached<'e, 'r>>, BudgetStop> {
        let Some(known) = self.known else {
            return Ok(None);
        };
        let Some((label, read)) = Self::source(scope, variable, fields, paid)? else {
            return Ok(None);
        };
        let Some((property, above)) = read.split_first() else {
            return Ok(None);
        };
        let Some(def) = known
            .schemas
            .get(label)
            .and_then(Option::as_ref)
            .and_then(|schema| schema.get_property(property))
        else {
            return Ok(None);
        };
        let below = def.unordered.iter().filter_map(|path| {
            let (reaching, rest) = path.split_at_checked(above.len())?;
            reaching.iter().eq(above.iter()).then_some(rest)
        });
        let count = below.clone().count();
        if count == 0 {
            return Ok(None);
        }
        let mut sets: SmallVec<[&'e [String]; 4]> = room_for(count, paid)?;
        sets.extend(below);
        Ok(Some(Reached {
            declaration: def.unordered.as_ptr() as usize,
            read,
            sets,
        }))
    }

    /// Whether the regular expression `pattern` covers the whole of `text`;
    /// one that does not parse covers nothing. A constant standing at `slot`
    /// of the statement's plan is made ready once.
    ///
    /// # Errors
    ///
    /// The statement's budget does not cover the pattern or the search, or
    /// the pattern cannot be searched with.
    pub(crate) fn covered_by(
        &self,
        text: &str,
        pattern: &str,
        slot: Option<usize>,
    ) -> Result<bool, EvalError> {
        let (Some(slot), Some(KeptAcross { cache, budget })) = (slot, self.kept()) else {
            return patterns::covers_once(text, pattern, self.budget);
        };
        let known = cache.patterns.lock().kept.get(&slot).cloned();
        let kept = match known {
            Some(kept) => kept,
            None => {
                // Made outside the lock: rows beside this one go on.
                let made = patterns::Kept::new(pattern, budget)?;
                let mut patterns = cache.patterns.lock();
                patterns.make_room(budget)?;
                patterns.kept.entry(slot).or_insert(made).clone()
            }
        };
        match kept {
            Some(kept) => Ok(kept.covers(text, self.budget)?),
            None => Ok(false),
        }
    }

    /// The constant standing at `slot` made ready for `reached`, once per
    /// statement: the next row comparing it under the same declaration
    /// finds it by its place, without reading the constant again.
    fn ready(
        &self,
        slot: usize,
        constant: &Value,
        reached: &Reached<'_, '_>,
    ) -> Result<Option<Arc<Ready>>, BudgetStop> {
        let Some(KeptAcross { cache, budget }) = self.kept() else {
            return Ok(None);
        };
        let same_rule = |ready: &Arc<Ready>| {
            ready.declaration == reached.declaration
                && ready.above.iter().eq(reached.above().iter())
        };
        if let Some(ready) = cache
            .ready
            .lock()
            .kept
            .get(&slot)
            .and_then(|known| known.iter().find(|ready| same_rule(ready)))
        {
            return Ok(Some(Arc::clone(ready)));
        }
        // Kept for the statement: the document the constant is, its prepared
        // form and the fields it is known by. Charged before any is made.
        let above: u64 = reached
            .above()
            .iter()
            .map(|field| (core::mem::size_of::<String>() + field.len()) as u64)
            .sum();
        // The record itself and its place among those of other declarations.
        let own = core::mem::size_of::<Ready>() + 4 * core::mem::size_of::<Arc<Ready>>();
        // Each of the two forms takes this much; ordering the members of one
        // takes less, beside the paths going on, a shorter list at each level.
        let mut counted = BatchedWork::new(self.budget);
        let form = constant.rmpv_bytes_metered(&mut counted)?;
        let held = budget.hold_for_query(2 * form + above + own as u64)?;
        let levels = reached.sets.iter().map(|path| path.len() + 1);
        let paths = levels.sum::<usize>() * core::mem::size_of::<&[String]>();
        let _ordering = budget.reserve(form + paths as u64)?;
        let Some(document) = constant.document_content() else {
            return Ok(None);
        };
        let mut preparing = PaidFor(counted);
        let prepared = members::prepare(&document, &reached.sets, &mut preparing)?;
        preparing.0.hand_over()?;
        let ready = Arc::new(Ready {
            declaration: reached.declaration,
            above: reached
                .above()
                .iter()
                .map(|field| (*field).to_string())
                .collect(),
            prepared,
            document: document.into_owned(),
            _held: held,
        });
        let mut known = cache.ready.lock();
        known.make_room(budget)?;
        known.kept.entry(slot).or_default().push(Arc::clone(&ready));
        Ok(Some(ready))
    }

    /// Whether `value`, read by `read`, is the constant `constant` standing
    /// at `slot` of the statement's plan, when `read` reads a property that
    /// declares unordered members at or below what it reads, or a value
    /// taken from one. The constant is prepared once and only `value` is
    /// ordered for each row. `None` when `read` reads no such thing, and
    /// the comparison is the ordinary one.
    ///
    /// # Errors
    ///
    /// The statement's budget does not cover the comparison.
    pub(crate) fn equals_constant(
        &self,
        read: &Expr,
        value: &Value,
        slot: usize,
        constant: &Value,
        scope: Scope<'_>,
    ) -> Result<Option<bool>, BudgetStop> {
        if self.known.is_none() || !(structured(value) && structured(constant)) {
            return Ok(None);
        }
        let mut paid = self.budget.empty_charge();
        let Some((variable, fields)) = read_of(read, &mut paid)? else {
            return Ok(None);
        };
        let Some(reached) = self.reached(scope, variable, &fields, &mut paid)? else {
            return Ok(None);
        };
        self.against_constant(value, slot, constant, &reached)
            .map(Some)
    }

    fn against_constant(
        &self,
        value: &Value,
        slot: usize,
        constant: &Value,
        reached: &Reached<'_, '_>,
    ) -> Result<bool, BudgetStop> {
        if let Some(ready) = self.ready(slot, constant, reached)? {
            let mut compared = BatchedWork::new(self.budget);
            if let Some(stored) = value.document_content_metered(&mut compared)? {
                let same = members::same_prepared(
                    &stored,
                    &ready.document,
                    &ready.prepared,
                    &reached.sets,
                    &mut compared,
                )?;
                compared.hand_over()?;
                return Ok(same);
            }
        }
        same_within(value, constant, &reached.sets, self.budget)
    }

    /// Whether the values `left` and `right` evaluated to are the same
    /// value, when one of the expressions reads a property that declares
    /// unordered members at or below what it reads, or a value taken from
    /// one: both values are then compared under that declaration. `None`
    /// when neither does, and the comparison is the ordinary one.
    ///
    /// # Errors
    ///
    /// The statement's budget does not cover the comparison.
    pub(crate) fn equality(
        &self,
        left: &Expr,
        right: &Expr,
        left_value: &Value,
        right_value: &Value,
        scope: Scope<'_>,
    ) -> Result<Option<bool>, BudgetStop> {
        if self.known.is_none() || !(structured(left_value) && structured(right_value)) {
            return Ok(None);
        }
        for side in [left, right] {
            let mut paid = self.budget.empty_charge();
            let Some((variable, fields)) = read_of(side, &mut paid)? else {
                continue;
            };
            if let Some(reached) = self.reached(scope, variable, &fields, &mut paid)? {
                return same_within(left_value, right_value, &reached.sets, self.budget).map(Some);
            }
        }
        Ok(None)
    }

    /// Whether property `name` of `variable` in `row` holds `expected`,
    /// under what the property declares: what an inline `{name: value}`
    /// asks. `slot` is where `expected` stands in the statement's plan when
    /// it is a constant there.
    ///
    /// # Errors
    ///
    /// The statement's budget does not cover the comparison.
    pub(crate) fn holds(
        &self,
        row: &Row,
        variable: &str,
        name: &str,
        actual: &Value,
        expected: &Value,
        slot: Option<usize>,
    ) -> Result<bool, BudgetStop> {
        if !(structured(actual) && structured(expected)) {
            return Ok(actual == expected);
        }
        let mut paid = self.budget.empty_charge();
        match (
            self.reached(row.into(), variable, &[name], &mut paid)?,
            slot,
        ) {
            (Some(reached), Some(slot)) => self.against_constant(actual, slot, expected, &reached),
            (Some(reached), None) => same_within(actual, expected, &reached.sets, self.budget),
            (None, _) => same_within(actual, expected, NOTHING_DECLARED, self.budget),
        }
    }

    /// Where the value `expr` reads comes from, when it is a document
    /// property declaring unordered members at or below what is read, or a
    /// value taken from one: the name of the type and the fields read, as
    /// the column an intermediate projection keeps beside the value. `None`
    /// for any other expression, which keeps nothing. What the value allocates
    /// is charged to `kept` before it is made; the column it goes into is the
    /// caller's to pay for.
    ///
    /// # Errors
    ///
    /// The statement's budget does not cover it.
    pub(crate) fn origin_of(
        &self,
        expr: &Expr,
        row: &Row,
        kept: &mut MemoryCharge<'_>,
    ) -> Result<Option<Value>, BudgetStop> {
        let mut paid = self.budget.empty_charge();
        let Some((variable, fields)) = read_of(expr, &mut paid)? else {
            return Ok(None);
        };
        if self
            .reached(row.into(), variable, &fields, &mut paid)?
            .is_none()
        {
            return Ok(None);
        }
        let Some((label, read)) = Self::source(row.into(), variable, &fields, &mut paid)? else {
            return Ok(None);
        };
        if let Some(KeptAcross { cache, .. }) = self.kept() {
            cache.origins.store(true, Ordering::Relaxed);
        }
        let count = 1 + read.len();
        let names = core::iter::once(label).chain(read);
        let text: usize = names.clone().map(str::len).sum();
        kept.grow(count as u64 * SLOT + text as u64)?;
        let mut origin = Vec::with_capacity(count);
        origin.extend(names.map(|name| Value::String(name.to_owned())));
        Ok(Some(Value::Array(origin)))
    }
}

/// Drop from `rows` everything they keep beside their values: a row leaving
/// the statement carries values only.
pub(crate) fn drop_kept_beside(rows: &mut [Row]) {
    drop_marked(rows, |_| true);
}

/// Drop from `rows` where their values came from: one whose values are merged
/// with others' has no one origin. What the values identify stays, and so do
/// the revisions of the nodes among them.
pub(crate) fn drop_origins(rows: &mut [Row]) {
    // No name holds the mark, so only the other columns have it again.
    drop_marked(rows, |column| {
        !column[ORIGIN_MARK.len_utf8()..].contains(ORIGIN_MARK)
    });
}

fn drop_marked(rows: &mut [Row], dropped: impl Fn(&str) -> bool) {
    use core::ops::Bound;
    // Every column kept beside a value, and no other, starts with the mark.
    let mark = String::from(ORIGIN_MARK);
    let after = String::from(char::from(ORIGIN_MARK as u8 + 1));
    let origins = (Bound::Included(&mark), Bound::Excluded(&after));
    for row in rows {
        // Each goes as the walk comes to it.
        row.extract_if(origins, |column, _| dropped(column))
            .for_each(drop);
    }
}

/// The variables whose values `exprs` compare or read as a property, each
/// once: those of [`variables_compared_inside`], and the root of an expression
/// that is itself a read, whose value is compared by its caller or keeps where
/// it came from. A statement loads the definitions of their types before it
/// evaluates the expressions over a row. The list is charged to `paid` before
/// it grows.
pub(crate) fn compared_variables<'e>(
    exprs: impl IntoIterator<Item = &'e Expr>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Vec<&'e str>, BudgetStop> {
    variables_of_comparisons(exprs, true, paid)
}

/// The variables `exprs` compare inside, each once: the roots of the reads
/// standing on either side of an `=` or `<>` at any depth outside subqueries.
/// Enough for a caller that takes the values as they are: counting, ordering
/// or grouping by them follows no definition, and most such expressions then
/// ask nothing of a row before it is read.
pub(crate) fn variables_compared_inside<'e>(
    exprs: impl IntoIterator<Item = &'e Expr>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Vec<&'e str>, BudgetStop> {
    variables_of_comparisons(exprs, false, paid)
}

/// [`variables_compared_inside`], with the expressions' own reads if `roots`.
fn variables_of_comparisons<'e>(
    exprs: impl IntoIterator<Item = &'e Expr>,
    roots: bool,
    paid: &mut MemoryCharge<'_>,
) -> Result<Vec<&'e str>, BudgetStop> {
    use crate::plan::expr::{BinOp, ExprChildRef};
    fn note<'e>(
        side: &'e Expr,
        out: &mut Vec<&'e str>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        match variable_read(side) {
            Some((variable, _)) => super::row::push_charged(out, variable, paid),
            None => Ok(()),
        }
    }
    fn walk<'e>(
        expr: &'e Expr,
        out: &mut Vec<&'e str>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        if let Expr::Binary {
            left,
            op: BinOp::Eq | BinOp::Neq,
            right,
        } = expr
        {
            note(left, out, paid)?;
            note(right, out, paid)?;
        }
        expr.try_for_each_child(&mut |child| match child {
            ExprChildRef::Expr(child) => walk(child, out, paid),
            ExprChildRef::Plan(_) => Ok(()),
        })
    }
    let mut out = Vec::new();
    for expr in exprs {
        if roots {
            note(expr, &mut out, paid)?;
        }
        walk(expr, &mut out, paid)?;
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// The variable an expression reads and the number of fields it names below
/// it; `None` for an expression that is no such read.
pub(crate) fn variable_read(expr: &Expr) -> Option<(&str, usize)> {
    match read_below(expr) {
        (Expr::Variable(variable), named) => Some((variable, named)),
        _ => None,
    }
}

/// The expression `expr` names fields of, itself when it names none, and the
/// number of them.
fn read_below(expr: &Expr) -> (&Expr, usize) {
    let mut at = expr;
    let mut named = 0;
    while let Expr::Property { base, .. } = at {
        named += 1;
        at = base;
    }
    (at, named)
}

/// The variable a read is of and the fields it names below it.
type Read<'e> = (&'e str, Fields<'e>);

/// The variable an expression reads and the fields it names below it:
/// `n.body.ops` is `n` and `[body, ops]`, a bare `b` is `b` and no field.
/// `paid` pays for a list of them too long to lie on the stack.
fn read_of<'e>(
    expr: &'e Expr,
    paid: &mut MemoryCharge<'_>,
) -> Result<Option<Read<'e>>, BudgetStop> {
    let Some((variable, named)) = variable_read(expr) else {
        return Ok(None);
    };
    let mut fields = room_for(named, paid)?;
    note_fields(expr, &mut fields);
    Ok(Some((variable, fields)))
}

/// The expression `base.key` reads fields of, whatever it is, and the fields.
/// `paid` pays for a list of them too long to lie on the stack.
pub(crate) fn fields_below<'e>(
    base: &'e Expr,
    key: &'e str,
    paid: &mut MemoryCharge<'_>,
) -> Result<(&'e Expr, Fields<'e>), BudgetStop> {
    let (read, named) = read_below(base);
    let mut fields = room_for(named + 1, paid)?;
    fields.push(key);
    note_fields(base, &mut fields);
    Ok((read, fields))
}

/// Adds the fields `expr` names to `fields`, the ones read below it, and puts
/// them all in the order they are written in.
fn note_fields<'e>(expr: &'e Expr, fields: &mut Fields<'e>) {
    let mut at = expr;
    while let Expr::Property { base, key } = at {
        fields.push(key.as_str());
        at = base;
    }
    fields.reverse();
}

/// Whether `value` is a document or what one is made from.
pub(crate) fn structured(value: &Value) -> bool {
    matches!(value, Value::Document(_) | Value::Map(_) | Value::Array(_))
}

/// The unordered members of a value nothing is declared for.
pub(crate) const NOTHING_DECLARED: &[&[&str]] = &[];

/// Whether `left` and `right` are the same value, the lists at `sets` in any
/// order ([`Value::same_value_under`]): `budget` pays for what comparing two
/// documents allocates, and ends a comparison of large ones.
///
/// # Errors
///
/// The budget does not cover the comparison, or the statement was stopped.
pub(crate) fn same_within<S: AsRef<str>>(
    left: &Value,
    right: &Value,
    sets: &[&[S]],
    budget: &QueryBudget,
) -> Result<bool, BudgetStop> {
    if !(structured(left) && structured(right)) {
        return Ok(left == right);
    }
    let mut compared = BatchedWork::new(budget);
    let same = left.same_value_metered(right, sets, &mut compared)?;
    compared.hand_over()?;
    Ok(same)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;

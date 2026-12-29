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

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::LabelSchema;
use coordinode_core::schema::members;
use smallvec::SmallVec;

use super::row::{Row, property};
use crate::plan::expr::Expr;

/// The first character of the column a projected value's origin is kept
/// under, followed by the value's name. A statement's own columns are its
/// variables, their properties, its aliases and the rendering of an
/// expression: an identifier never holds a backtick, quoted or not, and a
/// rendering starts with a letter or `*`. No such column starts with a
/// backtick, so this one shares no name with any of them.
const ORIGIN_MARK: char = '`';

/// The column the origin of the value named `name` is kept under.
pub(crate) fn origin_column(name: &str) -> String {
    format!("{ORIGIN_MARK}{name}")
}

/// A few fields: what a path usually names.
type Fields<'a> = SmallVec<[&'a str; 6]>;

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
    ready: parking_lot::Mutex<rustc_hash::FxHashMap<usize, SmallVec<[Arc<Ready>; 1]>>>,
    /// Whether a row of this statement was given an origin column.
    origins: AtomicBool,
}

impl MemberCache {
    /// Forget every prepared operand: the places they were known by are no
    /// longer the statement's.
    pub(crate) fn forget(&self) {
        self.ready.lock().clear();
    }

    /// Whether some row of the statement carries an origin column.
    pub(crate) fn made_origins(&self) -> bool {
        self.origins.load(Ordering::Relaxed)
    }
}

/// The definitions a statement compares document properties under, and the
/// budget the copies a comparison sorts are charged to.
#[derive(Clone, Copy)]
pub struct Declared<'e> {
    /// The definitions the statement has read, by label name.
    schemas: Option<&'e HashMap<String, Option<Arc<LabelSchema>>>>,
    budget: Option<&'e QueryBudget>,
    cache: Option<&'e MemberCache>,
}

/// The declared lists a read reaches.
struct Reached<'e, 'r> {
    /// The declaration they belong to, for telling one from another.
    declaration: usize,
    /// What is read below the property that declares.
    above: SmallVec<[&'r str; 6]>,
    /// Each list's path from what is read.
    sets: SmallVec<[&'e [String]; 4]>,
}

impl<'e> Declared<'e> {
    /// No definitions: every document compares as one that declares
    /// nothing.
    pub const fn none() -> Self {
        Self {
            schemas: None,
            budget: None,
            cache: None,
        }
    }

    /// The definitions in `schemas`, with comparisons charged to `budget`
    /// and constant operands prepared once in `cache`.
    pub fn new(
        schemas: &'e HashMap<String, Option<Arc<LabelSchema>>>,
        budget: &'e QueryBudget,
        cache: &'e MemberCache,
    ) -> Self {
        Self {
            schemas: Some(schemas),
            budget: Some(budget),
            cache: Some(cache),
        }
    }

    /// The definitions in `schemas`, with comparisons charged to `budget`,
    /// for one evaluation: no constant is prepared for the next one.
    pub(crate) fn once(
        schemas: &'e HashMap<String, Option<Arc<LabelSchema>>>,
        budget: &'e QueryBudget,
    ) -> Self {
        Self {
            schemas: Some(schemas),
            budget: Some(budget),
            cache: None,
        }
    }

    /// Whether comparisons here follow any definition at all.
    pub(crate) fn follows_definitions(&self) -> bool {
        self.schemas.is_some()
    }

    /// The type and the fields, the property first, that reading `fields`
    /// of `variable` reads: of the node `variable` binds, or of the node
    /// property the value bound to `variable` was taken from.
    fn source<'r>(
        row: &'r Row,
        variable: &str,
        fields: &[&'r str],
    ) -> Option<(&'r str, Fields<'r>)> {
        if let Some(Value::String(label)) = property(row, variable, "__label__") {
            return (!fields.is_empty())
                .then(|| (label.as_str(), fields.iter().copied().collect()));
        }
        let Some(Value::Array(origin)) = row.get(&origin_column(variable)) else {
            return None;
        };
        let mut names = origin.iter().filter_map(|name| match name {
            Value::String(name) => Some(name.as_str()),
            _ => None,
        });
        let label = names.next()?;
        Some((label, names.chain(fields.iter().copied()).collect()))
    }

    /// The unordered lists declared at or below `fields` of `variable`.
    fn reached<'r>(
        &self,
        row: &'r Row,
        variable: &str,
        fields: &[&'r str],
    ) -> Option<Reached<'e, 'r>> {
        let (label, read) = Self::source(row, variable, fields)?;
        let def = self
            .schemas?
            .get(label)?
            .as_ref()?
            .get_property(read.first()?)?;
        if def.unordered.is_empty() {
            return None;
        }
        let above: SmallVec<[&'r str; 6]> = read[1..].iter().copied().collect();
        let sets: SmallVec<[&'e [String]; 4]> = def
            .unordered
            .iter()
            .filter(|path| {
                path.len() >= above.len()
                    && path.iter().zip(&above).all(|(field, read)| field == read)
            })
            .map(|path| &path[above.len()..])
            .collect();
        (!sets.is_empty()).then_some(Reached {
            declaration: def.unordered.as_ptr() as usize,
            above,
            sets,
        })
    }

    /// Hold `bytes` of the statement's budget.
    fn charged(&self, bytes: u64) -> Result<Option<MemoryCharge<'e>>, BudgetStop> {
        match self.budget {
            Some(budget) => {
                let mut held = budget.empty_charge();
                held.grow(bytes)?;
                Ok(Some(held))
            }
            None => Ok(None),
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
        let Some(cache) = self.cache else {
            return Ok(None);
        };
        let same_rule = |ready: &Arc<Ready>| {
            ready.declaration == reached.declaration
                && ready.above.len() == reached.above.len()
                && ready.above.iter().zip(&reached.above).all(|(a, b)| a == b)
        };
        if let Some(ready) = cache
            .ready
            .lock()
            .get(&slot)
            .and_then(|known| known.iter().find(|ready| same_rule(ready)))
        {
            return Ok(Some(Arc::clone(ready)));
        }
        // Kept for the statement: the document the constant is, and its
        // prepared form. Charged before either is made.
        if let Some(charge) = self.charged(4 * constant.held_bytes())? {
            charge.keep_until_query_ends();
        }
        let Some(document) = constant.document_content() else {
            return Ok(None);
        };
        let ready = Arc::new(Ready {
            declaration: reached.declaration,
            above: reached
                .above
                .iter()
                .map(|field| (*field).to_string())
                .collect(),
            prepared: members::prepare(&document, &reached.sets),
            document: document.into_owned(),
        });
        cache
            .ready
            .lock()
            .entry(slot)
            .or_default()
            .push(Arc::clone(&ready));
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
        row: &Row,
    ) -> Result<Option<bool>, BudgetStop> {
        if self.schemas.is_none() || !(structured(value) && structured(constant)) {
            return Ok(None);
        }
        let Some((variable, fields)) = read_of(read) else {
            return Ok(None);
        };
        let Some(reached) = self.reached(row, variable, &fields) else {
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
            // What ordering the row's side may copy.
            let _held = self.charged(2 * value.held_bytes())?;
            if let Some(stored) = value.document_content() {
                return Ok(members::same_prepared(
                    &stored,
                    &ready.document,
                    &ready.prepared,
                    &reached.sets,
                ));
            }
        }
        let _held = self.charged(2 * (value.held_bytes() + constant.held_bytes()))?;
        Ok(value.same_value_under(constant, &reached.sets))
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
        row: &Row,
    ) -> Result<Option<bool>, BudgetStop> {
        if self.schemas.is_none() || !(structured(left_value) && structured(right_value)) {
            return Ok(None);
        }
        for side in [left, right] {
            let Some((variable, fields)) = read_of(side) else {
                continue;
            };
            if let Some(reached) = self.reached(row, variable, &fields) {
                let _held =
                    self.charged(2 * (left_value.held_bytes() + right_value.held_bytes()))?;
                return Ok(Some(
                    left_value.same_value_under(right_value, &reached.sets),
                ));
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
        match (self.reached(row, variable, &[name]), slot) {
            (Some(reached), Some(slot)) => self.against_constant(actual, slot, expected, &reached),
            (Some(reached), None) => {
                let _held = self.charged(2 * (actual.held_bytes() + expected.held_bytes()))?;
                Ok(actual.same_value_under(expected, &reached.sets))
            }
            (None, _) => Ok(actual.same_value(expected)),
        }
    }

    /// Where the value `expr` reads comes from, when it is a document
    /// property declaring unordered members at or below what is read, or a
    /// value taken from one: the name of the type and the fields read, as
    /// the column an intermediate projection keeps beside the value. `None`
    /// for any other expression, which keeps nothing.
    pub(crate) fn origin_of(&self, expr: &Expr, row: &Row) -> Option<Value> {
        let (variable, fields) = read_of(expr)?;
        self.reached(row, variable, &fields)?;
        let (label, read) = Self::source(row, variable, &fields)?;
        if let Some(cache) = self.cache {
            cache.origins.store(true, Ordering::Relaxed);
        }
        Some(Value::Array(
            core::iter::once(label)
                .chain(read)
                .map(|name| Value::String(name.to_string()))
                .collect(),
        ))
    }
}

/// Drop from `row` what it keeps of where its values came from: a row
/// leaving the statement, or one whose values are merged with others',
/// carries values only.
pub(crate) fn drop_origins(row: &mut Row) {
    // Every origin column starts with the mark, and besides them only the
    // column of a node's revision, which stays with its node.
    let mut after = [0u8; 4];
    let after: &str = char::from(ORIGIN_MARK as u8 + 1).encode_utf8(&mut after);
    let mut mark = [0u8; 4];
    let mark: &str = ORIGIN_MARK.encode_utf8(&mut mark);
    let origins: SmallVec<[String; 2]> = row
        .range::<str, _>((
            core::ops::Bound::Included(mark),
            core::ops::Bound::Excluded(after),
        ))
        .filter(|(column, _)| !super::revisions::is_column(column))
        .map(|(column, _)| column.clone())
        .collect();
    for column in origins {
        row.remove(&column);
    }
}

/// The variables whose values `expr` compares or reads as a property: the
/// roots of the reads standing on either side of an `=` or `<>` at any depth
/// outside its subqueries, and of `expr` itself when it is a read. A
/// statement loads the definitions of their types before it evaluates
/// `expr` over a row.
pub(crate) fn compared_variables(expr: &Expr) -> Vec<String> {
    use crate::plan::expr::{BinOp, ExprChild};
    fn note(side: &Expr, out: &mut Vec<String>) {
        if let Some((variable, _)) = read_of(side)
            && !out.iter().any(|known| known == variable)
        {
            out.push(variable.to_string());
        }
    }
    fn walk(expr: &mut Expr, out: &mut Vec<String>) {
        if let Expr::Binary {
            left,
            op: BinOp::Eq | BinOp::Neq,
            right,
        } = &*expr
        {
            note(left, out);
            note(right, out);
        }
        expr.for_each_child_mut(&mut |child| {
            if let ExprChild::Expr(child) = child {
                walk(child, out);
            }
        });
    }
    let mut out = Vec::new();
    note(expr, &mut out);
    // A constant has no read in it, and the walk below takes a copy.
    if matches!(expr, Expr::Literal(_) | Expr::Variable(_) | Expr::Star) {
        return out;
    }
    // The walk over children takes them mutably; it changes nothing.
    let mut copy = expr.clone();
    walk(&mut copy, &mut out);
    out
}

/// The variable an expression reads and the fields it names below it:
/// `n.body.ops` is `n` and `[body, ops]`, a bare `b` is `b` and no field.
pub(crate) fn read_of(expr: &Expr) -> Option<(&str, Fields<'_>)> {
    let mut fields = Fields::new();
    let mut at = expr;
    loop {
        match at {
            Expr::Property { base, key } => {
                fields.push(key.as_str());
                at = base;
            }
            Expr::Variable(variable) => {
                fields.reverse();
                return Some((variable, fields));
            }
            _ => return None,
        }
    }
}

/// Whether `value` is a document or what one is made from.
pub(crate) fn structured(value: &Value) -> bool {
    matches!(value, Value::Document(_) | Value::Map(_) | Value::Array(_))
}

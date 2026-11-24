//! Comparing a document property by what its definition declares: a list
//! declared as unordered members is the same as another holding the same
//! members in any order.
//!
//! The declaration is read where it lives, in the definition of the node's
//! type as the statement's snapshot holds it. A row names only the type of
//! each node it binds, so rows of different types, a node bound under
//! another name, and one parameter compared with properties of different
//! types each resolve their own declaration, and no row carries a copy of
//! one. A value a projection takes out of its node (`WITH n.body AS b`)
//! keeps where it came from, as the name of the type and the fields read,
//! in a column of its own namespace: comparing `b` then means what comparing
//! `n.body` meant.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::LabelSchema;
use coordinode_core::schema::members;
use smallvec::SmallVec;

use super::row::{Row, property};
use crate::plan::expr::Expr;

/// The first bytes of the column a projected value's origin is kept under,
/// followed by the value's name. No name a statement can write starts with
/// a NUL, so the column shares no name with a variable or a property.
pub(crate) const ORIGIN_PREFIX: &str = "\u{0}origin\u{0}";

/// A few fields: what a path usually names.
type Fields<'a> = SmallVec<[&'a str; 6]>;

/// A constant operand made ready once for one declaration: the document it
/// is, and the same with its declared lists in the order every equal list
/// shares.
struct Ready {
    document: rmpv::Value,
    prepared: rmpv::Value,
}

/// What tells one prepared operand from another: the operand's content,
/// the declaration, and the fields read below the property.
type ReadyKey = (u64, usize, u64);

/// What a statement keeps between the rows it compares: each constant
/// operand prepared once for each declaration it is compared under.
#[derive(Default)]
pub struct MemberCache {
    /// By the operand's content, the declaration and the fields read below
    /// the property.
    ready: parking_lot::Mutex<rustc_hash::FxHashMap<ReadyKey, Vec<Arc<Ready>>>>,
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

/// The declared lists a read reaches: the declaration they belong to, and
/// each list's path from what is read.
struct Reached<'e> {
    /// The declaration, for telling one from another.
    declaration: usize,
    /// What is read below the property, hashed.
    read: u64,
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
        let Some(Value::Array(origin)) = row.get(&format!("{ORIGIN_PREFIX}{variable}")) else {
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
    fn reached(&self, row: &Row, variable: &str, fields: &[&str]) -> Option<Reached<'e>> {
        let (label, read) = Self::source(row, variable, fields)?;
        let def = self
            .schemas?
            .get(label)?
            .as_ref()?
            .get_property(read.first()?)?;
        if def.unordered.is_empty() {
            return None;
        }
        let above = &read[1..];
        let sets: SmallVec<[&'e [String]; 4]> = def
            .unordered
            .iter()
            .filter(|path| {
                path.len() >= above.len()
                    && path.iter().zip(above).all(|(field, read)| field == read)
            })
            .map(|path| &path[above.len()..])
            .collect();
        if sets.is_empty() {
            return None;
        }
        use core::hash::{Hash as _, Hasher as _};
        let mut hasher = rustc_hash::FxHasher::default();
        above.hash(&mut hasher);
        Some(Reached {
            declaration: def.unordered.as_ptr() as usize,
            read: hasher.finish(),
            sets,
        })
    }

    /// Hold `bytes` of the statement's budget while a comparison sorts.
    fn charged(
        &self,
        bytes: u64,
    ) -> Result<Option<coordinode_core::budget::MemoryCharge<'e>>, BudgetStop> {
        match self.budget {
            Some(budget) => {
                let mut held = budget.empty_charge();
                held.grow(bytes)?;
                Ok(Some(held))
            }
            None => Ok(None),
        }
    }

    /// `constant` made ready for `reached`, once per statement: the next
    /// row comparing the same operand under the same declaration finds it.
    fn ready(
        &self,
        constant: &Value,
        reached: &Reached<'_>,
    ) -> Result<Option<Arc<Ready>>, BudgetStop> {
        let (Some(cache), Some(document)) = (self.cache, constant.document_content()) else {
            return Ok(None);
        };
        use core::hash::Hasher as _;
        let mut hasher = rustc_hash::FxHasher::default();
        constant.hash_equal(&mut hasher);
        let key = (hasher.finish(), reached.declaration, reached.read);
        let mut held = cache.ready.lock();
        let known = held.entry(key).or_default();
        if let Some(ready) = known.iter().find(|ready| ready.document == *document) {
            return Ok(Some(Arc::clone(ready)));
        }
        // Kept for the statement: the operand and its prepared form.
        if let Some(charge) = self.charged(4 * constant.held_bytes())? {
            charge.keep_until_query_ends();
        }
        let ready = Arc::new(Ready {
            prepared: members::prepare(&document, &reached.sets),
            document: document.into_owned(),
        });
        known.push(Arc::clone(&ready));
        Ok(Some(ready))
    }

    /// Compare `a` and `b` under `reached`. `constant` names the operand
    /// that is the same for every row, if one is: it is prepared once.
    fn compare(
        &self,
        a: &Value,
        b: &Value,
        reached: &Reached<'_>,
        constant: Option<Side>,
    ) -> Result<bool, BudgetStop> {
        let (varying, fixed) = match constant {
            Some(Side::Left) => (b, Some(a)),
            Some(Side::Right) => (a, Some(b)),
            None => (a, None),
        };
        if let Some(fixed) = fixed
            && let Some(ready) = self.ready(fixed, reached)?
            && let Some(stored) = varying.document_content()
        {
            // What sorting the varying side may copy.
            let _held = self.charged(2 * varying.held_bytes())?;
            return Ok(members::same_prepared(
                &stored,
                &ready.document,
                &ready.prepared,
                &reached.sets,
            ));
        }
        let _held = self.charged(2 * (a.held_bytes() + b.held_bytes()))?;
        Ok(a.same_value_under(b, &reached.sets))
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
        for (side, other, constant) in [(left, right, Side::Right), (right, left, Side::Left)] {
            let Some((variable, fields)) = read_of(side) else {
                continue;
            };
            if let Some(reached) = self.reached(row, variable, &fields) {
                let constant = matches!(other, Expr::Literal(_)).then_some(constant);
                return self
                    .compare(left_value, right_value, &reached, constant)
                    .map(Some);
            }
        }
        Ok(None)
    }

    /// Whether property `name` of `variable` in `row` holds `expected`,
    /// under what the property declares: what an inline `{name: value}`
    /// asks. `constant` says `expected` is the same for every row.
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
        constant: bool,
    ) -> Result<bool, BudgetStop> {
        if !(structured(actual) && structured(expected)) {
            return Ok(actual == expected);
        }
        match self.reached(row, variable, &[name]) {
            Some(reached) => {
                self.compare(actual, expected, &reached, constant.then_some(Side::Right))
            }
            None => Ok(actual.same_value(expected)),
        }
    }

    /// Where the value `expr` reads comes from, when it is a document
    /// property declaring unordered members at or below what is read, or a
    /// value taken from one: the name of the type and the fields read, as
    /// the column a projection keeps beside the value. `None` for any other
    /// expression, which keeps nothing.
    pub(crate) fn origin_of(&self, expr: &Expr, row: &Row) -> Option<Value> {
        let (variable, fields) = read_of(expr)?;
        self.reached(row, variable, &fields)?;
        let (label, read) = Self::source(row, variable, &fields)?;
        Some(Value::Array(
            core::iter::once(label)
                .chain(read)
                .map(|name| Value::String(name.to_string()))
                .collect(),
        ))
    }
}

/// Which operand of a comparison is the same for every row.
#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
}

/// Drop from `row` what it keeps of where its values came from: a row
/// leaving the statement, or one whose values are merged with others',
/// carries values only.
pub(crate) fn drop_origins(row: &mut Row) {
    // The origins sort before every name a statement can write.
    while let Some((column, _)) = row.first_key_value() {
        if !column.starts_with(ORIGIN_PREFIX) {
            break;
        }
        row.pop_first();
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
    // The walk over children takes them mutably; it changes nothing.
    let mut copy = expr.clone();
    walk(&mut copy, &mut out);
    out
}

/// The variable an expression reads and the fields it names below it:
/// `n.body.ops` is `n` and `[body, ops]`, a bare `b` is `b` and no field.
fn read_of(expr: &Expr) -> Option<(&str, Fields<'_>)> {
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
fn structured(value: &Value) -> bool {
    matches!(value, Value::Document(_) | Value::Map(_) | Value::Array(_))
}

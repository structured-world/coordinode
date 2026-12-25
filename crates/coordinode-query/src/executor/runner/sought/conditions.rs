//! The properties a sought pattern asks for by what its match binds, stated
//! so that a match committed meanwhile is judged by its own values.

use coordinode_core::budget::MemoryCharge;
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::sought::{SoughtCondition, SoughtRead};

use super::{Asked, Values};
use crate::executor::eval_neutral::eval_neutral;
use crate::executor::row::{Row, row_held_bytes};
use crate::executor::runner::{ExecutionError, binding_columns, collect_expr_vars};
use crate::plan::expr::Expr;
use crate::planner::builder::for_each_child;

/// An element of a pattern: a node by its place, or a relationship by its
/// hop.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Element {
    Node(usize),
    Relationship(usize),
}

/// A column a filter reads of the match: `variable`, or a property of it.
struct Column {
    variable: String,
    /// The property, or the path to a member of one.
    keys: Vec<String>,
}

impl Element {
    /// The property `name` of this element.
    pub(super) fn property(self, name: String, field: Option<u32>) -> SoughtRead {
        match self {
            Self::Node(place) => SoughtRead::OfNode { place, name, field },
            Self::Relationship(hop) => SoughtRead::OfRelationship { hop, name, field },
        }
    }

    /// Whether the elements of the pattern up to `other` include this one:
    /// a filter is judged once what it is on is bound, a hop's together.
    fn is_bound_with(self, other: Self) -> bool {
        // Hop `h` binds its relationship and the node at place `h + 1`.
        let step = |element| match element {
            Self::Node(place) => place,
            Self::Relationship(hop) => hop + 1,
        };
        step(self) <= step(other)
    }
}

/// The condition that the property `name` of `on` equals `expr`, as a match
/// judges it. `None` when `expr` reads what is not kept as a value of its
/// own: the labels or the type of an element, all of its properties, or the
/// relationships of a walk.
pub(super) fn condition(
    asked: &Asked<'_>,
    on: Element,
    (name, expr): (&str, &Expr),
    values: Values<'_>,
    interner: &FieldInterner,
    building: &mut MemoryCharge<'_>,
) -> Result<Option<SoughtCondition>, ExecutionError> {
    let mut columns = Vec::new();
    if !columns_of(expr, values, &mut columns) {
        return Ok(None);
    }
    let read = |element: Element, name: &str| {
        let field = interner.lookup(name);
        element.property(name.to_owned(), field)
    };
    let mut reads = Vec::new();
    // The column of the row each value read stands for.
    let mut names: Vec<String> = Vec::new();
    for Column { variable, keys } in columns {
        let Some(element) = asked.element(&variable) else {
            return Ok(None);
        };
        // Not bound yet, it is NULL there too.
        if !element.is_bound_with(on) {
            continue;
        }
        match (element, keys.is_empty()) {
            (Element::Node(place), true) => {
                names.push(variable);
                reads.push(SoughtRead::NodeId { place });
            }
            (Element::Relationship(_), true) => return Ok(None),
            // A member is found under a property named by all of the path,
            // or by the start of it.
            (_, false) => {
                for end in 1..=keys.len() {
                    let key = keys[..end].join(".");
                    names.push(format!("{variable}.{key}"));
                    reads.push(read(element, &key));
                }
            }
        }
    }
    // What the filter reads beside the match, as it stood then.
    let mut beside = Row::new();
    let mut variables = Vec::new();
    collect_expr_vars(expr, &mut variables);
    for variable in &variables {
        let columns = binding_columns(values.row, variable);
        beside.extend(columns.map(|(name, value)| (name.clone(), value.clone())));
    }
    let own: usize = names.iter().map(|n| size_of::<String>() + n.len()).sum();
    let asked_bytes = super::expr_bytes(expr) + row_held_bytes(&beside) + own as u64;
    building.grow(asked_bytes)?;
    let expr = expr.clone();
    let value = move |read: &[Value]| {
        let mut row = beside.clone();
        for (name, value) in names.iter().zip(read) {
            // A column there is none of reads as NULL, and one with the
            // start of the path is looked for then.
            if !value.is_null() {
                row.insert(name.clone(), value.clone());
            }
        }
        eval_neutral(&expr, &row).ok()
    };
    let property = read(on, name);
    Ok(Some(SoughtCondition::new(
        property,
        reads,
        asked_bytes,
        value,
    )))
}

/// Add to `out` the columns `expr` reads of what the match binds. `false`
/// when it reads more of an element than its id or a property.
fn columns_of(expr: &Expr, values: Values<'_>, out: &mut Vec<Column>) -> bool {
    let bound = |variable: &str| values.bound.contains(variable);
    let whole = |expr: &Expr| matches!(expr, Expr::Variable(name) if bound(name));
    match expr {
        Expr::Variable(variable) => {
            if bound(variable) {
                out.push(Column {
                    variable: variable.clone(),
                    keys: Vec::new(),
                });
            }
            return true;
        }
        Expr::Property { base, key } => {
            let mut keys = vec![key.clone()];
            let mut at = base.as_ref();
            while let Expr::Property { base, key } = at {
                keys.push(key.clone());
                at = base;
            }
            if let Expr::Variable(variable) = at {
                if bound(variable) {
                    keys.reverse();
                    out.push(Column {
                        variable: variable.clone(),
                        keys,
                    });
                }
                return true;
            }
        }
        // A function of an element reads its columns by itself; the id is
        // its value.
        Expr::Call { name, args, .. } => {
            if args.first().is_some_and(whole) && !name.eq_ignore_ascii_case("id") {
                return false;
            }
        }
        Expr::MapProjection { base, .. } | Expr::Subscript { base, .. } if whole(base) => {
            return false;
        }
        Expr::ExistsSubplan(_)
        | Expr::CountSubplan(_)
        | Expr::CollectSubplan { .. }
        | Expr::PatternComprehension { .. }
        | Expr::Star => return false,
        _ => {}
    }
    let mut all = true;
    for_each_child(expr, |child| all = all && columns_of(child, values, out));
    all
}

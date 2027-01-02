//! What each element of a list identifies, where the plan cannot tell it once
//! for the whole list: `relationships(p) + [{count: 1}]` holds a relationship
//! and a map that may look alike, and `nodes(p) + $more` is known only once
//! the parameter is.
//!
//! Such a list is evaluated once, by [`told_value_of`], which gives the value
//! together with its [`Kind`]: every part the plan does tell brings its own,
//! and joining, slicing or choosing among them joins, slices or chooses the
//! kinds. The value never decides what it is. A list the plan tells of whole
//! takes none of this.
//!
//! A row passing such a value on to a later stage (`WITH .. AS xs`) keeps its
//! kinds in a column beside it, which no name of a statement can be.

use std::rc::Rc;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, Meter, QueryBudget, QueryCharge};
use coordinode_core::graph::types::Value;

use super::eval::ReadInPlace;
use super::eval_neutral::{
    Environment, Mapped, Reduction, binary, called, comprehension, from_either_end, listed,
    place_of, property_of, reduction, slice_bounds, taken, value_of,
};
use super::evaluated::{Evaluated, ListBuilder, MapBuilder, Placed, SLOT, Scope, list_len};
use super::row::row_of;
use crate::function::ScalarFn;
use crate::plan::expr::{BinOp, ElementKind, Expr, MapProjItem};
use crate::plan::origin::{Origin, Told};
use coordinode_core::graph::types::map_nodes_bytes;

/// What the name of a value's kinds column starts with, its own name
/// following: the mark of what is kept beside a value, twice.
const KIND_MARK: &str = "``";

/// The column the kinds of what the value named `name` holds are kept under.
pub(crate) fn kind_column(name: &str) -> String {
    let mut column = String::with_capacity(kind_column_bytes(name));
    column.push_str(KIND_MARK);
    column.push_str(name);
    column
}

/// Whether `kept`, what a row has under the [`kind_column`] of a value,
/// tells that the value is a node.
pub(crate) fn tells_node(kept: Option<&Value>) -> bool {
    Seen::kept(kept).itself() == ElementKind::Node
}

/// The length of [`kind_column`] of `name`.
pub(crate) fn kind_column_bytes(name: &str) -> usize {
    KIND_MARK.len() + name.len()
}

/// The name `column` keeps the kinds for, when it is a [`kind_column`].
pub(crate) fn kinds_of(column: &str) -> Option<&str> {
    column.strip_prefix(KIND_MARK)
}

/// How a node and a relationship are written in a kinds column, a node in the
/// version a row bound by the start of it, a TIMESTAMP. Everything else is NULL
/// there, a list `[kind]` when all its elements are alike and
/// `[end, kind, end, kind, ..]` by runs of alike ones when not, a map the
/// kinds of its entries.
const NODE: i64 = 0;
const RELATIONSHIP: i64 = 1;

/// What a value identifies, and what is in it does.
#[derive(Debug, Clone)]
pub(crate) enum Kind {
    /// As the plan tells.
    Told(Origin),
    /// A temporal node, in the version of it that starts here, which the row
    /// it is taken from binds.
    Version(i64),
    /// As its evaluation found.
    Made(Rc<Made>),
}

/// The kinds of what a made list or map holds.
#[derive(Debug)]
pub(crate) struct Made {
    parts: Parts,
    /// Pays for them, of the statement itself.
    _held: QueryCharge,
}

#[derive(Debug)]
pub(crate) enum Parts {
    /// Of a list, in order: one kind for as many elements as follow each
    /// other with it.
    List(Vec<Run>),
    /// Of a list of any length, every element alike.
    Every(Kind),
    /// Of a map, in written order.
    Map(Vec<(String, Kind)>),
}

/// The elements of a list before `end`, from where the run before it ends.
#[derive(Debug)]
pub(crate) struct Run {
    end: usize,
    kind: Kind,
}

impl Kind {
    /// That of a value that identifies nothing.
    pub(crate) const VALUE: Self = Self::Told(Origin::Value);

    /// What it is to the variable bound to it.
    pub(crate) fn as_element(&self) -> ElementKind {
        match self {
            Self::Told(Origin::Node | Origin::BoundNode) | Self::Version(_) => ElementKind::Node,
            Self::Told(Origin::Relationship) => ElementKind::Relationship,
            _ => ElementKind::Value,
        }
    }

    /// Where the version of the temporal node it is starts, when it is told.
    pub(crate) fn version(&self) -> Option<i64> {
        match self {
            Self::Version(from) => Some(*from),
            _ => None,
        }
    }

    /// Whether neither it nor anything in it identifies something.
    pub(crate) fn is_plain(&self) -> bool {
        matches!(self, Self::Told(origin) if !origin.holds_entity())
    }

    /// That of the element at `at` of the list it is of.
    pub(crate) fn element(&self, at: usize) -> Self {
        match self {
            Self::Told(origin) => Self::Told(origin.element()),
            Self::Version(_) => Self::VALUE,
            Self::Made(made) => match &made.parts {
                Parts::List(runs) => runs
                    .get(runs.partition_point(|run| run.end <= at))
                    .map_or(Self::VALUE, |run| run.kind.clone()),
                Parts::Every(kind) => kind.clone(),
                Parts::Map(_) => Self::VALUE,
            },
        }
    }

    /// That of the entry `key` of the map it is of.
    fn entry(&self, key: &str) -> Self {
        match self {
            Self::Told(origin) => Self::Told(origin.entry(key)),
            Self::Version(_) => Self::VALUE,
            Self::Made(made) => match &made.parts {
                // The last of equal keys is the one a map keeps.
                Parts::Map(entries) => entries
                    .iter()
                    .rev()
                    .find(|(name, _)| name == key)
                    .map_or(Self::VALUE, |(_, kind)| kind.clone()),
                Parts::List(_) | Parts::Every(_) => Self::VALUE,
            },
        }
    }

    /// What [`Self::written`] allocates beside the slot it is put in.
    pub(crate) fn written_bytes(&self) -> u64 {
        fn told(origin: &Origin) -> u64 {
            match origin {
                Origin::List(element) => SLOT + told(element),
                Origin::Map(entries) => {
                    let written = entries.iter();
                    let written = written.map(|(key, entry)| key.len() as u64 + told(entry));
                    map_nodes_bytes(entries.len()) + written.sum::<u64>()
                }
                _ => 0,
            }
        }
        match self {
            Self::Told(origin) => told(origin),
            Self::Version(_) => 0,
            Self::Made(made) => match &made.parts {
                Parts::Every(kind) => SLOT + kind.written_bytes(),
                Parts::List(runs) => runs
                    .iter()
                    .map(|run| 2 * SLOT + run.kind.written_bytes())
                    .sum(),
                Parts::Map(entries) => {
                    let written = entries.iter();
                    let written =
                        written.map(|(key, kind)| key.len() as u64 + kind.written_bytes());
                    map_nodes_bytes(entries.len()) + written.sum::<u64>()
                }
            },
        }
    }

    /// It as a value of a [`kind_column`], which [`kind_kept`] reads. The
    /// caller pays for it first.
    pub(crate) fn written(&self) -> Value {
        fn told(origin: &Origin) -> Value {
            match origin {
                Origin::Node | Origin::BoundNode => Value::Int(NODE),
                Origin::Relationship => Value::Int(RELATIONSHIP),
                Origin::List(element) => Value::Array(vec![told(element)]),
                Origin::Map(entries) => {
                    let written = entries.iter();
                    Value::Map(row_of(
                        written.map(|(key, entry)| (key.clone(), told(entry))),
                    ))
                }
                Origin::Nothing | Origin::Value | Origin::Differs => Value::Null,
            }
        }
        match self {
            Self::Told(origin) => told(origin),
            Self::Version(from) => Value::Timestamp(*from),
            Self::Made(made) => match &made.parts {
                Parts::Every(kind) => Value::Array(vec![kind.written()]),
                Parts::List(runs) => {
                    let mut written = Vec::with_capacity(2 * runs.len());
                    match runs.as_slice() {
                        [one] => written.push(one.kind.written()),
                        runs => {
                            for run in runs {
                                written.push(Value::Int(run.end as i64));
                                written.push(run.kind.written());
                            }
                        }
                    }
                    Value::Array(written)
                }
                Parts::Map(entries) => {
                    let written = entries.iter();
                    Value::Map(row_of(
                        written.map(|(key, kind)| (key.clone(), kind.written())),
                    ))
                }
            },
        }
    }

    /// The runs of a made list, each with how many elements it has.
    fn runs(&self) -> Option<impl DoubleEndedIterator<Item = (usize, usize, &Self)>> {
        let Self::Made(made) = self else {
            return None;
        };
        let Parts::List(runs) = &made.parts else {
            return None;
        };
        Some((0..runs.len()).map(|at| {
            let start = at.checked_sub(1).map_or(0, |before| runs[before].end);
            (start, runs[at].end, &runs[at].kind)
        }))
    }

    /// That of the elements from `from` to before `to` of its list.
    fn slice(&self, from: usize, to: usize, budget: &Arc<QueryBudget>) -> Result<Self, BudgetStop> {
        let Some(runs) = self.runs() else {
            return Ok(self.clone());
        };
        let mut part = KindList::new(budget)?;
        for (start, end, kind) in runs {
            let (start, end) = (start.max(from), end.min(to));
            if start < end {
                part.push(kind.clone(), end - start)?;
            }
        }
        Ok(part.finish())
    }

    /// That of its list the other way round.
    fn reversed(&self, budget: &Arc<QueryBudget>) -> Result<Self, BudgetStop> {
        let Some(runs) = self.runs() else {
            return Ok(self.clone());
        };
        let mut turned = KindList::new(budget)?;
        for (start, end, kind) in runs.rev() {
            turned.push(kind.clone(), end - start)?;
        }
        Ok(turned.finish())
    }

    /// Whether what it tells is told by `other` as well. Two found by
    /// evaluation are compared as the ones they are, not part by part.
    fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Told(one), Self::Told(other)) => one == other,
            (Self::Version(one), Self::Version(other)) => one == other,
            (Self::Made(one), Self::Made(other)) => Rc::ptr_eq(one, other),
            _ => false,
        }
    }
}

/// What is told of a value, wherever it is told: read in place to compare it
/// with what is told of an equal one.
#[derive(Clone, Copy)]
pub(crate) enum Seen<'k> {
    /// The value identifies nothing.
    Plain,
    /// By the plan.
    Told(&'k Origin),
    /// By its evaluation.
    Made(&'k Parts),
    /// Written in a [`kind_column`].
    Kept(&'k Value),
}

impl<'k> Seen<'k> {
    pub(crate) fn of(kind: &'k Kind) -> Self {
        match kind {
            Kind::Told(origin) => Self::told(origin),
            // In whatever version, it is the same node.
            Kind::Version(_) => Self::Told(&NODE_ALONE),
            Kind::Made(made) => Self::Made(&made.parts),
        }
    }

    /// What `kept`, the column kept beside a value if there is one, tells.
    pub(crate) fn kept(kept: Option<&'k Value>) -> Self {
        match kept {
            None | Some(Value::Null) => Self::Plain,
            Some(kept) => Self::Kept(kept),
        }
    }

    fn told(origin: &'k Origin) -> Self {
        if origin.holds_entity() {
            Self::Told(origin)
        } else {
            Self::Plain
        }
    }

    /// What the value itself is, whatever is in it.
    fn itself(self) -> ElementKind {
        match self {
            Self::Told(Origin::Node | Origin::BoundNode)
            | Self::Kept(Value::Int(NODE) | Value::Timestamp(_)) => ElementKind::Node,
            Self::Told(Origin::Relationship) | Self::Kept(Value::Int(RELATIONSHIP)) => {
                ElementKind::Relationship
            }
            _ => ElementKind::Value,
        }
    }

    fn element(self, at: usize) -> Self {
        match self {
            Self::Told(Origin::List(element)) => Self::told(element),
            Self::Made(Parts::Every(kind)) => Self::of(kind),
            Self::Made(Parts::List(runs)) => runs
                .get(runs.partition_point(|run| run.end <= at))
                .map_or(Self::Plain, |run| Self::of(&run.kind)),
            Self::Kept(Value::Array(parts)) => match parts.as_slice() {
                [kind] => Self::kept(Some(kind)),
                runs => {
                    let runs = runs.as_chunks::<2>().0;
                    let ended = |[end, _]: &[Value; 2]| matches!(end, Value::Int(end) if *end as usize <= at);
                    Self::kept(runs.get(runs.partition_point(ended)).map(|[_, kind]| kind))
                }
            },
            _ => Self::Plain,
        }
    }

    fn entry(self, key: &str) -> Self {
        match self {
            // The last of equal keys is the one a map keeps.
            Self::Told(Origin::Map(entries)) => entries
                .iter()
                .rev()
                .find(|(name, _)| name == key)
                .map_or(Self::Plain, |(_, entry)| Self::told(entry)),
            Self::Made(Parts::Map(entries)) => entries
                .iter()
                .rev()
                .find(|(name, _)| name == key)
                .map_or(Self::Plain, |(_, kind)| Self::of(kind)),
            Self::Kept(Value::Map(entries)) => Self::kept(entries.get(key)),
            _ => Self::Plain,
        }
    }
}

/// Whether two values equal to `value` identify the same things, `one` being
/// told of the first and `other` of the second: a node is not the number of
/// its id, nor a relationship the map that looks like it. How each of the two
/// is told makes no difference. Each value looked at is a unit of work of
/// `meter`.
pub(crate) fn same_things<M: Meter>(
    value: &Value,
    one: Seen<'_>,
    other: Seen<'_>,
    meter: &mut M,
) -> Result<bool, M::Stop> {
    meter.work(1)?;
    // Told in one way: no element has to be looked at.
    let alike = match (one, other) {
        (Seen::Plain, Seen::Plain) => true,
        (Seen::Told(one), Seen::Told(other)) => one == other,
        (Seen::Made(one), Seen::Made(other)) => core::ptr::eq(one, other),
        (Seen::Kept(one), Seen::Kept(other)) => one.equals_metered(other, meter)?,
        _ => false,
    };
    // NULL stands for a missing one of any kind.
    if alike || value.is_null() {
        return Ok(true);
    }
    match (one.itself(), other.itself()) {
        (ElementKind::Value, ElementKind::Value) => {}
        (one, other) => return Ok(one == other),
    }
    match value {
        Value::Array(items) => {
            for (at, item) in items.iter().enumerate() {
                if !same_things(item, one.element(at), other.element(at), meter)? {
                    return Ok(false);
                }
            }
        }
        Value::Map(entries) => {
            for (key, entry) in entries {
                if !same_things(entry, one.entry(key), other.entry(key), meter)? {
                    return Ok(false);
                }
            }
        }
        _ => {}
    }
    Ok(true)
}

/// Keeps `item` in `items`, its place charged to `held` before it is made.
fn keep<T>(items: &mut Vec<T>, item: T, held: &mut QueryCharge) -> Result<(), BudgetStop> {
    if items.len() == items.capacity() {
        let more = items.capacity().max(2);
        held.grow((more * core::mem::size_of::<T>()) as u64)?;
        items.reserve_exact(more);
    }
    items.push(item);
    Ok(())
}

/// The kinds of a list, made as the list is.
pub(crate) struct KindList {
    runs: Vec<Run>,
    held: QueryCharge,
}

impl KindList {
    pub(crate) fn new(budget: &Arc<QueryBudget>) -> Result<Self, BudgetStop> {
        Ok(Self {
            runs: Vec::new(),
            held: budget.hold_for_query(core::mem::size_of::<Made>() as u64)?,
        })
    }

    /// What is told of the element at `at`.
    pub(crate) fn element(&self, at: usize) -> Seen<'_> {
        self.runs
            .get(self.runs.partition_point(|run| run.end <= at))
            .map_or(Seen::Plain, |run| Seen::of(&run.kind))
    }

    /// Adds `count` elements of `kind`.
    pub(crate) fn push(&mut self, kind: Kind, count: usize) -> Result<(), BudgetStop> {
        let end = self.runs.last().map_or(0, |run| run.end) + count;
        match self.runs.last_mut() {
            _ if count == 0 => Ok(()),
            Some(run) if run.kind.is(&kind) => {
                run.end = end;
                Ok(())
            }
            _ => keep(&mut self.runs, Run { end, kind }, &mut self.held),
        }
    }

    /// Adds what `value`, which `kind` is of, adds to a list by `+`: its
    /// elements, or itself.
    fn append(&mut self, kind: &Kind, value: &Value) -> Result<(), BudgetStop> {
        let Some(count) = list_len(value) else {
            return self.push(kind.clone(), 1);
        };
        match kind.runs() {
            Some(runs) => {
                for (start, end, kind) in runs {
                    self.push(kind.clone(), end - start)?;
                }
                Ok(())
            }
            None => self.push(kind.element(0), count),
        }
    }

    pub(crate) fn finish(self) -> Kind {
        Kind::Made(Rc::new(Made {
            parts: Parts::List(self.runs),
            _held: self.held,
        }))
    }
}

/// The kinds of a map, made as the map is.
struct KindMap {
    entries: Vec<(String, Kind)>,
    held: QueryCharge,
}

impl KindMap {
    fn new(budget: &Arc<QueryBudget>) -> Result<Self, BudgetStop> {
        Ok(Self {
            entries: Vec::new(),
            held: budget.hold_for_query(core::mem::size_of::<Made>() as u64)?,
        })
    }

    fn put(&mut self, key: &str, kind: Kind) -> Result<(), BudgetStop> {
        self.held.grow(key.len() as u64)?;
        keep(&mut self.entries, (key.to_owned(), kind), &mut self.held)
    }

    fn finish(self) -> Kind {
        Kind::Made(Rc::new(Made {
            parts: Parts::Map(self.entries),
            _held: self.held,
        }))
    }
}

/// What is told of an expression the plan tells nothing of.
static PLAIN: Told = Told {
    origin: Origin::Value,
    parts: Vec::new(),
    asked: false,
    changed: false,
};

/// A node, whichever version of it.
static NODE_ALONE: Origin = Origin::Node;

/// Whether `expr` reads a variable, or a path from one: what it reads is
/// found by name, the columns read of a node or a relationship included.
fn reads_variable(expr: &Expr) -> bool {
    match expr {
        Expr::Variable(_) => true,
        Expr::Property { base, .. } => reads_variable(base),
        _ => false,
    }
}

/// What a value whose kind a row keeps as `written` is to the variable bound
/// to it, and where the version starts of the temporal node it is.
pub(crate) fn element_written(written: &Value) -> (ElementKind, Option<i64>) {
    match written {
        Value::Int(NODE) => (ElementKind::Node, None),
        Value::Timestamp(from) => (ElementKind::Node, Some(*from)),
        Value::Int(RELATIONSHIP) => (ElementKind::Relationship, None),
        _ => (ElementKind::Value, None),
    }
}

/// The kind [`Kind::written`] as `kept`.
fn kind_kept(kept: &Value, budget: &Arc<QueryBudget>) -> Result<Kind, BudgetStop> {
    Ok(match kept {
        Value::Int(NODE) => Kind::Told(Origin::Node),
        Value::Int(RELATIONSHIP) => Kind::Told(Origin::Relationship),
        Value::Timestamp(from) => Kind::Version(*from),
        Value::Array(parts) => match parts.as_slice() {
            [kind] => {
                let held = budget.hold_for_query(core::mem::size_of::<Made>() as u64)?;
                Kind::Made(Rc::new(Made {
                    parts: Parts::Every(kind_kept(kind, budget)?),
                    _held: held,
                }))
            }
            runs => {
                let mut kinds = KindList::new(budget)?;
                let mut start = 0;
                for [end, kind] in runs.as_chunks::<2>().0 {
                    if let Value::Int(end) = end {
                        let end = *end as usize;
                        kinds.push(kind_kept(kind, budget)?, end - start)?;
                        start = end;
                    }
                }
                kinds.finish()
            }
        },
        Value::Map(entries) => {
            let mut kinds = KindMap::new(budget)?;
            for (key, kind) in entries {
                kinds.put(key, kind_kept(kind, budget)?)?;
            }
            kinds.finish()
        }
        _ => Kind::VALUE,
    })
}

/// The kind of what `expr`, which [`reads_variable`], reads. Nothing is
/// evaluated for it.
pub(crate) fn kind_read(
    expr: &Expr,
    told: &Told,
    scope: Scope<'_>,
    budget: &Arc<QueryBudget>,
) -> Result<Kind, BudgetStop> {
    // Where nothing was found, the plan tells all there is but versions.
    let unfound = || match told.origin.is_known() {
        true => Kind::Told(told.origin.clone()),
        false => Kind::VALUE,
    };
    match expr {
        _ if told.origin.is_settled() => Ok(Kind::Told(told.origin.clone())),
        Expr::Variable(name) => match scope.local_entry(name) {
            Some(local) => Ok(local.found().cloned().unwrap_or_else(unfound)),
            None => {
                let _paid = budget.reserve(kind_column_bytes(name) as u64)?;
                scope
                    .row_column(&kind_column(name))
                    .map_or_else(|| Ok(unfound()), |kept| kind_kept(kept, budget))
            }
        },
        Expr::Property { base, key } => {
            let base = kind_read(base, told.parts.first().unwrap_or(&PLAIN), scope, budget)?;
            Ok(base.entry(key))
        }
        _ => Ok(Kind::VALUE),
    }
}

/// [`value_of`] with the kind of the value, which `told`, made of `expr` when
/// the statement was planned, tells or leaves to its parts. What is found
/// here is charged to `budget`, that of `env`.
pub(crate) fn told_value_of<'v, 'b, E: Environment<'b>>(
    expr: &'v Expr,
    told: &Told,
    scope: Scope<'v>,
    env: &mut E,
    budget: &'b Arc<QueryBudget>,
) -> Result<(Evaluated<'v, 'b>, Kind), E::Refusal> {
    if told.origin.is_settled() {
        let value = value_of(expr, scope, env)?;
        return Ok((value, Kind::Told(told.origin.clone())));
    }
    let part = |at: usize| told.parts.get(at).unwrap_or(&PLAIN);
    match expr {
        Expr::Variable(name) => {
            let mut kind = kind_read(expr, told, scope, budget)?;
            if matches!(kind, Kind::Told(Origin::Node | Origin::BoundNode))
                && let Some(from) = env.version_bound(name, scope)?
            {
                kind = Kind::Version(from);
            }
            Ok((value_of(expr, scope, env)?, kind))
        }
        Expr::Property { .. } | Expr::Subscript { .. } => {
            let (place, kind) = told_place_of(expr, told, scope, env, budget)?;
            Ok((place.evaluated(budget)?, kind))
        }
        Expr::Binary {
            left,
            op: BinOp::Add,
            right,
        } => {
            let (left, of_left) = told_value_of(left, part(0), scope, env, budget)?;
            let (right, of_right) = told_value_of(right, part(1), scope, env, budget)?;
            let (l, r) = (left.as_value(), right.as_value());
            let kind = if list_len(l).is_some() || list_len(r).is_some() {
                let mut kinds = KindList::new(budget)?;
                kinds.append(&of_left, l)?;
                kinds.append(&of_right, r)?;
                kinds.finish()
            } else {
                Kind::VALUE
            };
            Ok((binary(left, BinOp::Add, right, budget)?, kind))
        }
        Expr::Call { name, args, .. } => {
            let function = ScalarFn::resolve(name);
            if let (Some(read), [argument]) = (function.and_then(ReadInPlace::by), args.as_slice())
            {
                let (list, kind) = told_place_of(argument, part(0), scope, env, budget)?;
                let count = list.list_len().unwrap_or(0);
                let kind = match read {
                    ReadInPlace::Head => kind.element(0),
                    ReadInPlace::Last if count > 0 => kind.element(count - 1),
                    ReadInPlace::Tail => kind.slice(count.min(1), count, budget)?,
                    _ => Kind::VALUE,
                };
                return Ok((read.of(list, budget)?, kind));
            }
            // The one argument the answer is or is taken from.
            let mut from: Option<Kind> = None;
            let mut at = 0;
            let value = called((name, function), args, scope, env, |arg, env| {
                let (value, kind) = told_value_of(arg, part(at), scope, env, budget)?;
                at += 1;
                let chosen = match function {
                    Some(ScalarFn::Coalesce) => from.is_none() && !value.as_value().is_null(),
                    _ => at == 1,
                };
                if chosen {
                    from = Some(kind);
                }
                Ok(value)
            })?;
            let kind = from.unwrap_or(Kind::VALUE);
            let kind = match function {
                Some(ScalarFn::Coalesce | ScalarFn::NullIf) => kind,
                Some(ScalarFn::Reverse) => kind.reversed(budget)?,
                _ => Kind::VALUE,
            };
            Ok((value, kind))
        }
        Expr::List(items) => {
            let mut list = ListBuilder::with_slots(items.len(), budget)?;
            let mut kinds = KindList::new(budget)?;
            for (at, item) in items.iter().enumerate() {
                let (item, kind) = told_value_of(item, part(at), scope, env, budget)?;
                list.push(item)?;
                kinds.push(kind, 1)?;
            }
            Ok((list.finish(), kinds.finish()))
        }
        Expr::Map(entries) => {
            let mut map = MapBuilder::new(budget);
            let mut kinds = KindMap::new(budget)?;
            for (at, (key, value)) in entries.iter().enumerate() {
                let (value, kind) = told_value_of(value, part(at), scope, env, budget)?;
                map.put(key, value)?;
                kinds.put(key, kind)?;
            }
            Ok((map.finish(), kinds.finish()))
        }
        Expr::MapProjection { base, items } => {
            let mut map = MapBuilder::new(budget);
            let mut kinds = KindMap::new(budget)?;
            // The base is the first part, the computed entries the others.
            let mut computed = 0;
            for item in items {
                match item {
                    MapProjItem::Property(key) if reads_variable(base) => {
                        map.put(key, property_of(base, key, scope, env)?)?;
                        let kind = kind_read(base, part(0), scope, budget)?;
                        kinds.put(key, kind.entry(key))?;
                    }
                    MapProjItem::Property(key) => {
                        let (base, kind) = told_place_of(base, part(0), scope, env, budget)?;
                        map.put(key, base.entry(key)?.evaluated(budget)?)?;
                        kinds.put(key, kind.entry(key))?;
                    }
                    MapProjItem::Computed(key, value) => {
                        computed += 1;
                        let (value, kind) =
                            told_value_of(value, part(computed), scope, env, budget)?;
                        map.put(key, value)?;
                        kinds.put(key, kind)?;
                    }
                }
            }
            Ok((map.finish(), kinds.finish()))
        }
        Expr::Case {
            operand,
            branches,
            otherwise,
        } => match (
            taken(operand.as_deref(), branches, scope, env)?,
            otherwise.as_deref(),
        ) {
            (Some(at), _) => told_value_of(&branches[at].1, part(at), scope, env, budget),
            (None, Some(otherwise)) => {
                told_value_of(otherwise, part(branches.len()), scope, env, budget)
            }
            (None, None) => Ok((Evaluated::NULL, Kind::VALUE)),
        },
        Expr::Slice { base, start, end } => {
            let (list, kind) = told_place_of(base, part(0), scope, env, budget)?;
            let Some(len) = list.list_len() else {
                return Ok((Evaluated::NULL, Kind::VALUE));
            };
            let (from, to) = slice_bounds((start.as_deref(), end.as_deref()), len, scope, env)?;
            let kind = kind.slice(from, to, budget)?;
            Ok((list.slice(from, to, budget)?, kind))
        }
        Expr::ListComprehension {
            var,
            list,
            filter,
            map,
            elements,
        } => {
            let listed = listed(list, elements, scope, env)?;
            let mut kinds = KindList::new(budget)?;
            let mapped = Mapped {
                filter: filter.as_deref(),
                map: map.as_deref(),
                told: Some((part(0), &mut kinds, budget)),
            };
            let made = comprehension((var, elements), listed, mapped, scope, env)?;
            Ok((made, kinds.finish()))
        }
        Expr::Reduce {
            acc,
            init,
            var,
            list,
            step,
            elements,
            accumulated,
        } => {
            let parts = Reduction {
                acc,
                init,
                var,
                list,
                step,
                elements,
                accumulated: accumulated.as_deref(),
            };
            let (reduced, kind) = reduction(parts, scope, env)?;
            Ok((reduced, kind.unwrap_or(Kind::VALUE)))
        }
        _ => Ok((value_of(expr, scope, env)?, Kind::VALUE)),
    }
}

/// [`told_value_of`] with the value left where it stands, see [`place_of`].
pub(crate) fn told_place_of<'v, 'b, E: Environment<'b>>(
    expr: &'v Expr,
    told: &Told,
    scope: Scope<'v>,
    env: &mut E,
    budget: &'b Arc<QueryBudget>,
) -> Result<(Placed<'v, 'b>, Kind), E::Refusal> {
    match expr {
        _ if told.origin.is_settled() => {
            Ok((place_of(expr, scope, env)?, Kind::Told(told.origin.clone())))
        }
        Expr::Property { base, .. } if reads_variable(base) => {
            let place = place_of(expr, scope, env)?;
            Ok((place, kind_read(expr, told, scope, budget)?))
        }
        Expr::Property { base, key } => {
            let base_told = told.parts.first().unwrap_or(&PLAIN);
            let (base, kind) = told_place_of(base, base_told, scope, env, budget)?;
            Ok((base.entry(key)?, kind.entry(key)))
        }
        Expr::Subscript { base, index } => {
            let base_told = told.parts.first().unwrap_or(&PLAIN);
            let (base, kind) = told_place_of(base, base_told, scope, env, budget)?;
            let index = value_of(index, scope, env)?;
            let index = index.as_value();
            let kind = match index {
                Value::Int(index) => base
                    .list_len()
                    .and_then(|len| from_either_end(*index, len))
                    .map_or(Kind::VALUE, |at| kind.element(at)),
                Value::String(key) if base.is_map() => kind.entry(key),
                _ => Kind::VALUE,
            };
            Ok((base.element(index)?, kind))
        }
        _ => {
            let (value, kind) = told_value_of(expr, told, scope, env, budget)?;
            Ok((Placed::Value(value), kind))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

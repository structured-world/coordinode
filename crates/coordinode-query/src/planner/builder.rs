//! Logical plan builder: converts Cypher AST → logical plan tree.
//!
//! Walks the flat clause list and builds a tree of relational algebra operators.
//! Each clause modifies the "current working set" by wrapping the previous
//! operator in a new one.

use std::borrow::Cow;

use super::cypher_types;
use super::logical::{
    AggregateItem, GroupKey, LogicalOp, LogicalPlan, ProjectItem, ScoreCondition, YieldColumn,
};
use super::repeats::{RepeatGuard, repeat_guards};
use super::subquery_reads::{holds_subquery, names_read, reads_variable};
use super::substitution::{Replacement, Substitution};
use crate::cypher::ast::{
    BinaryOperator, CallYield, Clause, Direction, Expr, MapProjectionItem, MatchClause,
    NodePattern, Pattern, PatternElement, Query, RelationshipPattern, ReturnClause, ReturnItem,
    WithClause,
};
use crate::executor::runner::UNNAMED_MARK;
use crate::function::AggregateFn;
use crate::plan::expr::Elements;
use crate::plan::origin::NodeNames;
use coordinode_core::graph::types::{Value, VectorConsistencyMode};
use coordinode_cypher::syntax::Consistency;

/// Error during logical plan construction.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PlanError {
    #[error("query must contain at least one clause")]
    EmptyQuery,

    #[error("RETURN clause required for read queries")]
    MissingReturn,

    #[error("pattern is empty")]
    EmptyPattern,

    #[error("unsupported pattern structure")]
    UnsupportedPattern,

    #[error("shortestPath() {0}")]
    ShortestPathShape(String),

    #[error("recordVersion() takes exactly one argument, a node; got {got}")]
    RecordVersionArity { got: usize },

    #[error("recordVersion() is no aggregate and takes no DISTINCT")]
    RecordVersionDistinct,

    #[error("text_score() requires a paired text_match() with the same field and query")]
    UnpairedTextScore,

    #[error(
        "text_match() takes a property of a node, the text searched for and optionally its \
         language, the last two a string literal or a parameter each"
    )]
    TextMatchShape,

    #[error(
        "text_match() cannot be evaluated {location}; bind the node with MATCH and use it in \
         WHERE, WITH, RETURN or ORDER BY"
    )]
    TextMatchPosition { location: &'static str },

    #[error(
        "text_match() cannot be evaluated on a text or a node the same clause may have changed \
         by then; use it in a SET clause after this one"
    )]
    TextMatchChanged,

    #[error("wrong number of arguments: {function}() takes {takes}, got {got}")]
    AggregateArity {
        function: String,
        takes: usize,
        got: usize,
    },

    #[error("{function}() takes the percentile as a number or a parameter")]
    PercentileShape { function: String },

    #[error(
        "rrf_score() takes exactly 2 arguments: rrf_score([method_exprs...], {{vector: ..., text: ...}}); \
         k=60 is the IR standard (Cormack et al. 2009) and is not tunable"
    )]
    RrfScoreArity,

    #[error(
        "rrf_score(): first argument must be a non-empty list of method expressions \
         (e.g. [n.embedding, c.body]); got {got}"
    )]
    RrfScoreMethodsShape { got: String },

    #[error(
        "rrf_score(): second argument must be a map literal with `vector` and/or `text` keys \
         (e.g. {{vector: $qv, text: $qt}}) or a parameter resolving to such a map; got {got}"
    )]
    RrfScoreQueryShape { got: String },

    #[error(
        "rrf_score(): multiple rrf_score() calls with differing method / query arguments are \
         not supported in a single query (detected at {location}). Use WITH to materialise \
         the first call before invoking the second"
    )]
    RrfScoreMultipleCalls { location: String },

    #[error("rrf_score() cannot appear in {location} — it requires materialised rank assignment")]
    RrfScoreIllegalPosition { location: String },

    #[error(
        "doc_score() takes 2-5 arguments: doc_score(doc, query [, α, β, γ]) or \
         doc_score(doc, query, {{alpha, beta, gamma}}); got {got} argument(s)"
    )]
    DocScoreArity { got: usize },

    #[error(
        "doc_score(): first argument must be a variable bound to a Document node (e.g. `d`); got {got}"
    )]
    DocScoreDocShape { got: String },

    #[error(
        "doc_score(): weights argument must be a map with keys `alpha`, `beta`, `gamma` \
         (e.g. {{alpha: 0.4, beta: 0.4, gamma: 0.2}}) or three positional numeric arguments; \
         got {got}"
    )]
    DocScoreWeightsShape { got: String },

    #[error(
        "doc_score(): multiple doc_score() calls with differing doc / query / weights are \
         not supported in a single query (detected at {location}). Use WITH to materialise \
         the first call before invoking the second"
    )]
    DocScoreMultipleCalls { location: String },

    #[error(
        "doc_score() cannot appear in {location} — it is a correlated aggregate over HAS_CHUNK children"
    )]
    DocScoreIllegalPosition { location: String },

    #[error("failed to encode extension-op payload: {0}")]
    ExtensionPayloadEncode(String),

    #[error(
        "CREATE INDEX ... WHERE supports only `n.prop = <string | integer | boolean literal>` \
         and `n.prop IS NOT NULL`"
    )]
    UnsupportedIndexFilter,

    /// ORDER BY after a projection reads what the projection does not keep
    /// where it cannot: past DISTINCT or an aggregation only the projected
    /// columns exist (openCypher, ORDER BY scoping).
    #[error(
        "ORDER BY after a projection with {projection} can only use its columns; \
         `{variable}` is not one of them"
    )]
    OrderByOutOfScope {
        projection: &'static str,
        variable: String,
    },

    /// ORDER BY reads both a variable the projection drops and a column whose
    /// expression cannot be evaluated again before the projection (a subquery
    /// or a function giving a new value each call).
    #[error(
        "ORDER BY combines a variable the projection drops with the column `{column}`, \
         which cannot be evaluated again before the projection; return the variable \
         or order by the column alone"
    )]
    OrderByColumnNotRepeatable { column: String },
}

/// Build the optimized logical root for a single query branch (one clause
/// sequence). Shared by the leading query and each `UNION` branch. Returns the
/// optimized root plus any `AS OF TIMESTAMP` snapshot expression found. The
/// rows of a branch a client is `answered` with have their columns named as
/// the statement writes them.
fn build_branch_root(
    clauses: &[Clause],
    answered: bool,
) -> Result<(LogicalOp, Option<Expr>), PlanError> {
    if clauses.is_empty() {
        return Err(PlanError::EmptyQuery);
    }

    let mut current: Option<LogicalOp> = None;
    let mut snapshot_ts: Option<Expr> = None;

    for clause in clauses {
        if let Clause::AsOfTimestamp(expr) = clause {
            snapshot_ts = Some(expr.clone());
            continue;
        }
        current = Some(apply_clause(current, clause)?);
    }

    let mut root = current.ok_or(PlanError::EmptyQuery)?;

    // A CALL that is the root over nothing is the whole query.
    if let LogicalOp::ProcedureCall {
        input, standalone, ..
    } = &mut root
    {
        *standalone = matches!(**input, LogicalOp::Empty);
    }

    let mut over = Vec::new();
    if answered {
        (root, over) = name_answer(root)?;
    }

    // Optimization pass: detect edge vector patterns and select strategy
    let root = optimize_edge_vector_search(root);

    // Optimization pass: detect `Sort(vector_distance) + Limit(K)` and rewrite
    // to VectorTopK for HNSW-accelerated top-K search.
    let root = optimize_vector_top_k(root);

    // Planner pass: detect `rrf_score([methods…], query)` in Project / Sort items
    // and lift it into a `LogicalOp::RankFuse` below the innermost Project.
    let root = rewrite_rrf_score(root)?;

    // Planner pass: detect `doc_score(doc, query [,α,β,γ])` in Project / Sort
    // items and lift it into a `LogicalOp::DocScore` below the innermost Project.
    let root = rewrite_doc_score(root)?;

    // Planner pass: lift `temporal_active_at(r, $T)` predicates from Filter into
    // the parent Traverse's `temporal_filter`. Bounds the per-version edgeprop
    // scan in the executor instead of materializing every stored version.
    let mut root = lift_temporal_filter(root);
    super::text_searches::bind_predicates(&mut root)?;
    super::text_searches::bind_scores(&mut root)?;

    if !over.is_empty() {
        root = LogicalOp::Project {
            input: Box::new(root),
            items: over,
            distinct: false,
            asked_revisions: None,
        };
    }
    Ok((root, snapshot_ts))
}

/// Build a logical plan from a validated Cypher AST.
pub fn build_logical_plan(query: &Query) -> Result<LogicalPlan, PlanError> {
    let mut plan = build_plan(&super::statement_names::as_planned(query), true)?;
    if super::elements::tell_elements(&mut plan) {
        super::passed_on::tell_unread(&mut plan.root);
    }
    Ok(plan)
}

/// [`build_logical_plan`] for a subquery of a statement: what its lists hold
/// may come from the statement around it, whose plan tells it.
pub(crate) fn build_subquery_plan(query: &Query) -> Result<LogicalPlan, PlanError> {
    build_plan(query, false)
}

/// The plan of `query`, whose rows a client is `answered` with or an
/// expression reads.
fn build_plan(query: &Query, answered: bool) -> Result<LogicalPlan, PlanError> {
    if query.clauses.is_empty() {
        return Err(PlanError::EmptyQuery);
    }

    let (mut root, mut snapshot_ts) = build_branch_root(&query.clauses, answered)?;

    // UNION / UNION ALL: build each subsequent branch independently and wrap
    // all branches in a Union node. A plain `UNION` anywhere de-duplicates the
    // combined result (Neo4j forbids mixing UNION and UNION ALL in one query,
    // so in practice every branch shares the same flag).
    if !query.unions.is_empty() {
        let mut inputs = vec![root];
        let mut all = true;
        for branch in &query.unions {
            let (branch_root, branch_snapshot) = build_branch_root(&branch.clauses, answered)?;
            if !branch.all {
                all = false;
            }
            if branch_snapshot.is_some() && snapshot_ts.is_none() {
                snapshot_ts = branch_snapshot;
            }
            inputs.push(branch_root);
        }
        root = LogicalOp::Union { inputs, all };
    }

    // Extract per-query hints. Both hints are optional; an explicit hint
    // always overrides the planner default or auto-promotion.
    let mut vector_consistency_hint: Option<VectorConsistencyMode> = None;
    let mut read_consistency_hint: Option<
        coordinode_core::txn::read_consistency::ReadConsistencyMode,
    > = None;
    for hint in &query.hints {
        match hint {
            crate::cypher::ast::QueryHint::VectorConsistency(mode) => {
                vector_consistency_hint = Some(match mode {
                    Consistency::Current => VectorConsistencyMode::Current,
                    Consistency::Snapshot => VectorConsistencyMode::Snapshot,
                    Consistency::Exact => VectorConsistencyMode::Exact,
                });
            }
            crate::cypher::ast::QueryHint::ReadConsistency(mode) => {
                use coordinode_core::txn::read_consistency::ReadConsistencyMode;
                read_consistency_hint = Some(match mode {
                    Consistency::Current => ReadConsistencyMode::Current,
                    Consistency::Snapshot => ReadConsistencyMode::Snapshot,
                    Consistency::Exact => ReadConsistencyMode::Exact,
                });
            }
            // An execution setting, not part of the plan: the frontend
            // carries it beside the plan.
            crate::cypher::ast::QueryHint::VectorBuildWait(_) => {}
        }
    }

    // Auto-promote `read_consistency` to `snapshot` when the query
    // touches >1 modality. An explicit hint always wins — even a hint that
    // sets `current` on a cross-modality query is honoured (user knows
    // something the planner doesn't).
    let read_consistency = read_consistency_hint.unwrap_or_else(|| {
        if modality_count(&root) > 1 {
            coordinode_core::txn::read_consistency::ReadConsistencyMode::Snapshot
        } else {
            coordinode_core::txn::read_consistency::ReadConsistencyMode::Current
        }
    });

    // Vector-consistency narrower override: if the user explicitly
    // set `vector_consistency`, it wins for the vector modality. Otherwise
    // `vector_consistency` follows `read_consistency` (Current → Current,
    // Snapshot → Snapshot, Exact → Exact) — the three variants map 1:1.
    let vector_consistency = vector_consistency_hint.unwrap_or_else(|| {
        use coordinode_core::txn::read_consistency::ReadConsistencyMode as RC;
        match read_consistency {
            RC::Current => VectorConsistencyMode::Current,
            RC::Snapshot => VectorConsistencyMode::Snapshot,
            RC::Exact => VectorConsistencyMode::Exact,
        }
    });

    Ok(LogicalPlan {
        root,
        snapshot_ts: snapshot_ts.as_ref().map(super::lower_expr).transpose()?,
        vector_consistency,
        read_consistency,
    })
}

/// Count the number of distinct modalities a logical plan touches.
///
/// The read-consistency auto-promotion rule:
/// > IF query touches >1 modality (graph + vector, vector + text, etc.):
/// >     read_consistency = 'snapshot'
/// > ELSE IF query is single-modality:
/// >     read_consistency = 'current'
///
/// Modalities recognised here:
/// - **graph** — every read touches the graph (NodeScan / Traverse /
///   IndexScan). A pure graph-only query still counts as one modality.
/// - **vector** — `VectorFilter`, `VectorTopK`, `EdgeVectorSearch`, or a
///   `RankFuse` that carries a vector method.
/// - **text** — `TextFilter`, `EncryptedFilter`, or a `RankFuse` with a
///   text method.
/// - **doc** — `DocScore` (correlated HAS_CHUNK aggregate). Still counts
///   as its own modality for the cross-modality promotion rule, since it
///   mixes graph traversal + vector scoring with a distinct cache column.
fn modality_count(root: &LogicalOp) -> usize {
    // The auto-promotion rule fires when a query touches MORE THAN ONE
    // modality from the set {graph, vector, text, doc}. "Pure vector KNN"
    // and "pure graph traversal" are both single-modality.
    //
    // The subtlety: every query begins with a NodeScan / IndexScan — that's
    // the row source, not a distinct "graph modality". A VectorTopK riding on
    // a NodeScan is a single-modality vector query, NOT graph + vector.
    //
    // Graph counts as a distinct modality only when the query actually does
    // graph work — Traverse (multi-hop pattern matching) or ShortestPath. A
    // bare NodeScan/IndexScan is treated as a carrier for whatever modality
    // sits on top; if nothing else is present, the query is graph-only with
    // count = 1.
    //
    // RankFuse/DocScore operate on vector+text / chunk+vector respectively;
    // they do NOT mark graph because the underlying scan is again just the
    // carrier.
    #[derive(Default)]
    struct Mods {
        graph_carrier: bool,  // NodeScan / IndexScan present — not a modality by itself
        graph_explicit: bool, // Traverse / ShortestPath — genuine graph work
        vector: bool,
        text: bool,
        doc: bool,
    }
    fn walk(op: &LogicalOp, m: &mut Mods) {
        match op {
            LogicalOp::NodeScan { .. } | LogicalOp::IndexScan { .. } => {
                m.graph_carrier = true;
            }
            LogicalOp::Traverse { .. } | LogicalOp::ShortestPath { .. } => {
                m.graph_explicit = true;
            }
            LogicalOp::VectorFilter { .. }
            | LogicalOp::VectorTopK { .. }
            | LogicalOp::EdgeVectorSearch { .. } => {
                m.vector = true;
            }
            LogicalOp::TextFilter { .. }
            | LogicalOp::TextPredicate { .. }
            | LogicalOp::EncryptedFilter { .. } => {
                m.text = true;
            }
            LogicalOp::RankFuse {
                query_vector,
                query_text,
                ..
            } => {
                if query_vector.is_some() {
                    m.vector = true;
                }
                if query_text.is_some() {
                    m.text = true;
                }
            }
            LogicalOp::DocScore { .. } => {
                m.doc = true;
            }
            _ => {}
        }
        for child in op_children(op) {
            walk(child, m);
        }
    }
    let mut m = Mods::default();
    walk(root, &mut m);

    let explicit = [m.graph_explicit, m.vector, m.text, m.doc]
        .iter()
        .filter(|b| **b)
        .count();

    if explicit == 0 && m.graph_carrier {
        // Pure NodeScan/IndexScan query — single graph modality.
        1
    } else {
        explicit
    }
}

/// The first `VectorFilter` push-down decision found in depth-first plan order,
/// if any. Used to surface the EXPLAIN `push_down` block for a plan.
pub(crate) fn first_push_down_decision(
    op: &LogicalOp,
) -> Option<&crate::planner::push_down::PushDownDecision> {
    if let LogicalOp::VectorFilter {
        push_down: Some(decision),
        ..
    } = op
    {
        return Some(decision);
    }
    for child in op_children(op) {
        if let Some(d) = first_push_down_decision(child) {
            return Some(d);
        }
    }
    None
}

/// Direct children of a logical operator for modality-walk recursion.
pub(crate) fn op_children(op: &LogicalOp) -> Vec<&LogicalOp> {
    match op {
        LogicalOp::Filter { input, .. }
        | LogicalOp::Project { input, .. }
        | LogicalOp::Aggregate { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Traverse { input, .. }
        | LogicalOp::Unwind { input, .. }
        | LogicalOp::VectorFilter { input, .. }
        | LogicalOp::VectorTopK { input, .. }
        | LogicalOp::EdgeVectorSearch { input, .. }
        | LogicalOp::TextFilter { input, .. }
        | LogicalOp::TextPredicate { input, .. }
        | LogicalOp::EncryptedFilter { input, .. }
        | LogicalOp::ShortestPath { input, .. }
        | LogicalOp::RankFuse { input, .. }
        | LogicalOp::DocScore { input, .. }
        | LogicalOp::Update { input, .. }
        | LogicalOp::RemoveOp { input, .. }
        | LogicalOp::Delete { input, .. }
        | LogicalOp::DetachDocument { input, .. }
        | LogicalOp::AttachDocument { input, .. }
        | LogicalOp::MergeNodes { input, .. }
        | LogicalOp::CloneNode { input, .. }
        | LogicalOp::RedirectEdges { input, .. }
        | LogicalOp::RetypeNode { input, .. }
        | LogicalOp::ProcedureCall { input, .. }
        | LogicalOp::CreateEdge { input, .. } => vec![input],
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            vec![left, right]
        }
        LogicalOp::CreateNode { input, .. } => input.as_deref().into_iter().collect(),
        LogicalOp::Merge { pattern, .. } | LogicalOp::Upsert { pattern, .. } => vec![pattern],
        LogicalOp::Union { inputs, .. } => inputs.iter().collect(),
        LogicalOp::Foreach { input, body, .. } => vec![input, body],
        LogicalOp::CallSubquery { input, body, .. } => vec![input, body],
        _ => Vec::new(),
    }
}

/// The node of `pattern` its walk starts from: the first one that is in
/// `bound`, if there is one and the pattern can be walked from it to the same
/// rows.
///
/// A labelled first node with a filter of its own, inline or among
/// `conditions`, keeps the start: an index may find it, where the bound node
/// may have any number of neighbours.
fn bound_start(pattern: &Pattern, bound: &[String], conditions: &[Expr]) -> Option<usize> {
    let is_bound = |name: &String| bound.contains(name);
    let at = pattern.elements.iter().position(|element| {
        matches!(element, PatternElement::Node(np) if np.variable.as_ref().is_some_and(is_bound))
    })?;
    if at == 0 {
        return Some(0);
    }
    // A named path is given from the end it is written from.
    if pattern.path_variable.is_some() {
        return None;
    }
    if let Some(PatternElement::Node(first)) = pattern.elements.first()
        && !first.labels.is_empty()
    {
        let filters_first = |condition: &Expr| {
            let read = collect_expr_variables(condition);
            read.iter().any(|v| first.variable.as_ref() == Some(v)) && !read.iter().any(is_bound)
        };
        if !first.properties.is_empty() || conditions.iter().any(filters_first) {
            return None;
        }
    }
    let mut before: Vec<&String> = Vec::new();
    for element in &pattern.elements[..at] {
        match element {
            PatternElement::Node(np) => before.extend(&np.variable),
            PatternElement::Relationship(rp) => {
                // The relationships of a walk are given in its order, and a
                // walk of none does not look at the node it starts from.
                if let Some(length) = rp.length
                    && (rp.variable.is_some() || length.min == Some(0))
                {
                    return None;
                }
                before.extend(&rp.variable);
            }
        }
    }
    // An inline property may read what the pattern binds before it.
    let reads_before = pattern.elements.iter().any(|element| {
        let properties = match element {
            PatternElement::Node(np) => &np.properties,
            PatternElement::Relationship(rp) => &rp.properties,
        };
        properties.iter().any(|(_, value)| {
            collect_expr_variables(value)
                .iter()
                .any(|v| before.contains(&v))
                || subquery_reads(value, |name| before.iter().any(|v| *v == name)).is_some()
        })
    });
    (!reads_before).then_some(at)
}

/// The variable a subquery in `expr` reads among those `is_asked` holds for,
/// if it does. What cannot be lowered is told where the plan is made of it.
fn subquery_reads(expr: &Expr, is_asked: impl Fn(&str) -> bool) -> Option<String> {
    if matches!(
        expr,
        Expr::Literal(_) | Expr::Parameter(_) | Expr::Variable(_)
    ) {
        return None;
    }
    let lowered = super::lower_expr(expr).ok()?;
    if !holds_subquery(&lowered) {
        return None;
    }
    let read = names_read(&lowered).into_iter().find(|name| is_asked(name));
    read.map(str::to_owned)
}

/// `patterns` with each property whose subquery reads what they bind only
/// with its element, or after it, taken out and asked for in `conditions`
/// instead: `(n {k: COUNT { (n)-->() }})` is `(n) WHERE n.k = COUNT { ... }`.
/// An element the statement gives no name gets one it cannot write. A
/// relationship is bound in one step with the node it leads to, so the
/// properties of neither read it. `known` names what the rows around bind
/// already.
///
/// With them the names of the paths such conditions ask of.
fn defer_subqueries<'p>(
    patterns: &'p [Pattern],
    known: &[String],
    conditions: &mut Vec<Expr>,
) -> (Cow<'p, [Pattern]>, Vec<Route>) {
    let mut ahead = collect_pattern_variables(patterns);
    ahead.extend(patterns.iter().filter_map(|p| p.path_variable.clone()));
    ahead.retain(|name| !known.contains(name));
    let mut unnamed = (0..)
        .map(|n: usize| format!("{UNNAMED_MARK}{n}"))
        .filter(|name| !known.contains(name));
    let mut routes = Vec::new();
    let mut patterns = Cow::Borrowed(patterns);
    for at in 0..patterns.len() {
        // The relationship of the step the next node ends.
        let mut crossed: Option<String> = None;
        for element in 0..patterns[at].elements.len() {
            let is_ahead = |name: &str| ahead.iter().any(|v| v == name);
            let reads_ahead =
                |(_, value): &(String, Expr)| subquery_reads(value, is_ahead).is_some();
            let (own, properties, is_node) = match &patterns[at].elements[element] {
                PatternElement::Node(np) => (np.variable.clone(), &np.properties, true),
                // A shortest path binds no relationship to ask of.
                PatternElement::Relationship(_) if patterns[at].shortest_path => continue,
                PatternElement::Relationship(rp) => (rp.variable.clone(), &rp.properties, false),
            };
            if properties.iter().any(reads_ahead) {
                let pattern = &mut patterns.to_mut()[at];
                // The path of a pattern of one relationship is its own.
                let mut name = match pattern.elements.len() {
                    3 => pattern.path_variable.clone(),
                    _ => None,
                };
                let asked = &mut pattern.elements[element];
                conditions.extend(take_reading_ahead(asked, &mut name, is_ahead, &mut unnamed));
                if let Some(name) = name.filter(|_| !is_node) {
                    routes.push(Route {
                        pattern: at,
                        step: element / 2,
                        name,
                    });
                }
            }
            if is_node {
                let bound = [own, crossed.take()];
                ahead.retain(|name| !bound.iter().flatten().any(|v| v == name));
            } else {
                crossed = own;
            }
        }
        if let Some(path) = patterns[at].path_variable.clone() {
            ahead.retain(|name| *name != path);
        }
    }
    (patterns, routes)
}

/// The name of the path one step of a pattern alone walks. No statement
/// writes one: the planner does, to ask something of every relationship of
/// the step.
struct Route {
    /// The pattern, by its place in the clause.
    pattern: usize,
    /// The relationship, by its place among those of the pattern.
    step: usize,
    name: String,
}

/// Take from `element` the properties whose subquery reads a name `is_ahead`
/// holds for, each as the condition that asks for the same. An element with no
/// name is given one of `unnamed`. A relationship of several hops is asked of
/// by the name of its `route` instead, given one the same way: its own is of
/// the last hop alone.
fn take_reading_ahead(
    element: &mut PatternElement,
    route: &mut Option<String>,
    is_ahead: impl Fn(&str) -> bool,
    unnamed: &mut impl Iterator<Item = String>,
) -> Vec<Expr> {
    let (own, properties, several) = match element {
        PatternElement::Node(np) => (&mut np.variable, &mut np.properties, false),
        PatternElement::Relationship(rp) if rp.length.is_some() => {
            (route, &mut rp.properties, true)
        }
        PatternElement::Relationship(rp) => (&mut rp.variable, &mut rp.properties, false),
    };
    let (taken, kept) = core::mem::take(properties)
        .into_iter()
        .partition::<Vec<_>, _>(|(_, value)| subquery_reads(value, &is_ahead).is_some());
    *properties = kept;
    if own.is_none() {
        *own = unnamed.next();
    }
    let Some(own) = own else {
        return Vec::new();
    };
    let has = |of: &str, property: String, value: Expr| Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable(of.to_owned())),
            property,
        }),
        op: BinaryOperator::Eq,
        right: Box::new(value),
    };
    let asked = taken.into_iter().map(|(property, value)| {
        if !several {
            return has(own, property, value);
        }
        // Every relationship walked is to have the property.
        let one = format!("{own}```");
        Expr::ListPredicate {
            kind: crate::cypher::ListPredicateKind::All,
            pred: Box::new(has(&one, property, value)),
            var: one,
            list: Box::new(Expr::FunctionCall {
                name: "relationships".to_owned(),
                args: vec![Expr::Variable(own.clone())],
                distinct: false,
            }),
        }
    });
    asked.collect()
}

/// Whether `pattern` can be walked on from rows that bind `bound`: a walk
/// binds the relationships and the path it gives anew, so none of them may be
/// bound. What cannot is found by itself and joined to the rows by name.
fn walks_on_from(pattern: &Pattern, bound: &[String]) -> bool {
    let crossed = pattern.elements.iter().filter_map(|element| match element {
        PatternElement::Relationship(rp) => rp.variable.as_ref(),
        PatternElement::Node(_) => None,
    });
    pattern.elements.len() >= 3
        && !crossed
            .chain(&pattern.path_variable)
            .any(|name| bound.contains(name))
}

/// `op` joined to every row of the plan before it, or alone when it is the
/// first.
fn beside(current: Option<LogicalOp>, op: LogicalOp) -> LogicalOp {
    match current {
        Some(existing) => LogicalOp::CartesianProduct {
            left: Box::new(existing),
            right: Box::new(op),
        },
        None => op,
    }
}

/// The update chain or subquery `clauses` spell, as an independent plan whose
/// leaf is Empty: the executor injects the row it runs for there.
fn build_body(clauses: &[Clause]) -> Result<LogicalOp, PlanError> {
    let mut body = None;
    for clause in clauses {
        body = Some(apply_clause(body, clause)?);
    }
    body.ok_or(PlanError::EmptyQuery)
}

/// The operator a CREATE VECTOR INDEX makes.
fn create_vector_index_op(
    c: &crate::cypher::ast::CreateVectorIndexClause,
) -> Result<LogicalOp, PlanError> {
    // A trailing extension clause (e.g. an engine-extension's `SHARDED BY
    // ...`) after the known CREATE VECTOR INDEX syntax routes to an
    // extension handler: serialize the parsed clause (params + raw tail)
    // as the opaque payload and emit an Extension op. The base engine
    // registers no handler, so this errors clearly at execution; an
    // extension layer parses the tail in its own handler.
    if c.extension_tail.is_some() {
        let payload =
            rmp_serde::to_vec(c).map_err(|e| PlanError::ExtensionPayloadEncode(e.to_string()))?;
        return Ok(LogicalOp::Extension {
            name: "vector_index.create_ext".to_string(),
            payload,
        });
    }
    let online_during_build = match c
        .online_during_build
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("partial-recall") | Some("partial_recall") => {
            crate::index::OnlineDuringBuild::PartialRecall
        }
        Some("offline") => crate::index::OnlineDuringBuild::Offline,
        // Default + every other value (including the explicit "block")
        // resolves to Block. Unknown values are silently accepted to match
        // the existing OPTIONS parser tolerance for typos.
        _ => crate::index::OnlineDuringBuild::Block,
    };
    Ok(LogicalOp::CreateVectorIndex {
        name: c.name.clone(),
        label: c.label.clone(),
        property: c.property.clone(),
        m: c.m.unwrap_or(16),
        ef_construction: c.ef_construction.unwrap_or(200),
        metric: parse_vector_metric(c.metric.as_deref()),
        dimensions: c.dimensions.unwrap_or(0),
        quantization: parse_quantization_codec(c.quantization.as_deref()),
        online_during_build,
        ef_search: c.ef_search,
        rerank_candidates: c.rerank_candidates,
    })
}

/// Apply a single clause to the current plan, producing a new operator.
fn apply_clause(current: Option<LogicalOp>, clause: &Clause) -> Result<LogicalOp, PlanError> {
    match clause {
        Clause::Match(mc) => build_match_op(current, &[], mc),
        Clause::OptionalMatch(mc) => match current {
            // Found apart from the rows it is optional to, and joined to them
            // by the names it shares with them.
            Some(existing) => Ok(LogicalOp::LeftOuterJoin {
                right: Box::new(build_match_op(None, &collect_op_variables(&existing), mc)?),
                left: Box::new(existing),
            }),
            None => build_match_op(None, &[], mc),
        },
        Clause::Where(expr) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            apply_compound_where(expr, input)
        }
        Clause::Return(rc) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            build_return_op(input, rc)
        }
        Clause::With(wc) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            build_with_op(input, wc)
        }
        Clause::Unwind(uc) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::Unwind {
                input: Box::new(input),
                expr: super::lower_expr(&uc.expr)?,
                variable: uc.variable.clone(),
                elements: Elements::VALUES,
                unread_above: Vec::new(),
                asked_revisions: None,
            })
        }
        Clause::OrderBy(items) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            let items = items
                .iter()
                .map(|s| {
                    Ok(crate::plan::SortItem {
                        expr: super::lower_expr(&s.expr)?,
                        ascending: s.ascending,
                    })
                })
                .collect::<Result<Vec<_>, PlanError>>()?;
            build_order_by(input, items)
        }
        Clause::Skip(expr) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::Skip {
                input: Box::new(input),
                count: super::lower_expr(expr)?,
            })
        }
        Clause::Limit(expr) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::Limit {
                input: Box::new(input),
                count: super::lower_expr(expr)?,
            })
        }
        Clause::AsOfTimestamp(_) => {
            // Time travel is handled at the storage layer, not in the logical plan.
            // Pass through the current plan unchanged.
            Ok(current.unwrap_or(LogicalOp::Empty))
        }
        Clause::Create(cc) => build_create_op(current, &cc.patterns),
        Clause::Merge(mc) => {
            let scan = build_pattern_scan(&mc.pattern, 0, &|_| None)?;
            let merge_op = LogicalOp::Merge {
                pattern: Box::new(scan),
                on_match: lower_set_items(&mc.on_match)?,
                on_create: lower_set_items(&mc.on_create)?,
                multi: false,
                nodes: NodeNames::default(),
            };
            Ok(beside(current, merge_op))
        }
        Clause::MergeMany(mc) => {
            let scan = build_pattern_scan(&mc.pattern, 0, &|_| None)?;
            let merge_op = LogicalOp::Merge {
                pattern: Box::new(scan),
                on_match: lower_set_items(&mc.on_match)?,
                on_create: lower_set_items(&mc.on_create)?,
                multi: true,
                nodes: NodeNames::default(),
            };
            Ok(beside(current, merge_op))
        }
        Clause::Upsert(uc) => {
            let scan = build_pattern_scan(&uc.pattern, 0, &|_| None)?;
            let upsert_op = LogicalOp::Upsert {
                pattern: Box::new(scan),
                on_match: lower_set_items(&uc.on_match)?,
                on_create: Box::new(build_create_op(None, &uc.on_create)?),
                nodes: NodeNames::default(),
            };
            Ok(beside(current, upsert_op))
        }
        Clause::Delete(dc) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            let variables: Vec<String> = dc
                .exprs
                .iter()
                .filter_map(|e| {
                    if let Expr::Variable(v) = e {
                        Some(v.clone())
                    } else {
                        None
                    }
                })
                .collect();
            Ok(LogicalOp::Delete {
                input: Box::new(input),
                variables,
                detach: dc.detach,
                nodes: NodeNames::default(),
            })
        }
        Clause::MergeNodes(mn) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::MergeNodes {
                input: Box::new(input),
                source_a: mn.source_a.clone(),
                source_b: mn.source_b.clone(),
                target: mn.target.clone(),
                conflict: lower_merge_conflict(&mn.conflict)?,
                transfer_edges: mn.transfer_edges.as_ref().map(lower_transfer_endpoints),
                duplicate: lower_merge_dup_strategy(&mn.duplicate),
                transfer_edge_properties: mn.transfer_edge_properties,
                nodes: NodeNames::default(),
            })
        }
        Clause::CloneNode(cn) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::CloneNode {
                input: Box::new(input),
                source: cn.source.clone(),
                target: cn.target.clone(),
                with_edges: cn.with_edges,
                with_properties: cn.with_properties,
                set_items: lower_set_items(&cn.set_items)?,
                as_of: cn.as_of.as_ref().map(super::lower_expr).transpose()?,
                nodes: NodeNames::default(),
            })
        }
        Clause::RedirectEdges(re) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::RedirectEdges {
                input: Box::new(input),
                source: re.source.clone(),
                target: re.target.clone(),
                edge_types: re.edge_types.clone(),
                direction: lower_redirect_direction(re.direction),
                nodes: NodeNames::default(),
            })
        }
        Clause::RetypeNode(rn) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::RetypeNode {
                input: Box::new(input),
                variable: rn.variable.clone(),
                label: rn.label.clone(),
                set_items: lower_set_items(&rn.set_items)?,
                remove_items: rn.remove_items.iter().map(lower_remove_item).collect(),
                nodes: NodeNames::default(),
            })
        }
        Clause::Set(items, violation_mode) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::Update {
                input: Box::new(input),
                items: lower_set_items(items)?,
                violation_mode: lower_violation_mode(violation_mode),
                nodes: NodeNames::default(),
            })
        }
        Clause::Remove(items) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::RemoveOp {
                input: Box::new(input),
                items: items.iter().map(lower_remove_item).collect(),
                nodes: NodeNames::default(),
            })
        }
        Clause::Foreach(fc) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            let body = build_body(&fc.body)?;
            Ok(LogicalOp::Foreach {
                input: Box::new(input),
                variable: fc.variable.clone(),
                list: super::lower_expr(&fc.list)?,
                elements: Elements::VALUES,
                body: Box::new(body),
            })
        }
        Clause::CallSubquery(cs) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            // A leading importing WITH lands on the Empty leaf (the outer row
            // is injected there for correlation); an uncorrelated body starts
            // with its own scan.
            let body = build_body(&cs.body)?;
            Ok(LogicalOp::CallSubquery {
                input: Box::new(input),
                body: Box::new(body),
                optional: cs.optional,
                asked_revisions: None,
                body_revisions: None,
            })
        }
        Clause::Call(cc) => {
            let (yields, filter) = match &cc.yields {
                None | Some(CallYield::All) => (None, None),
                Some(CallYield::Items { items, filter }) => (
                    Some(
                        items
                            .iter()
                            .map(|item| YieldColumn {
                                column: item.name.clone(),
                                variable: item.binding().to_string(),
                                asked: false,
                                changed: false,
                                told: false,
                            })
                            .collect(),
                    ),
                    filter.as_ref().map(super::lower_expr).transpose()?,
                ),
            };
            Ok(LogicalOp::ProcedureCall {
                input: Box::new(current.unwrap_or(LogicalOp::Empty)),
                procedure: cc.procedure.clone(),
                args: cc
                    .args
                    .iter()
                    .map(super::lower_expr)
                    .collect::<Result<Vec<_>, _>>()?,
                yields,
                filter,
                // Settled once the whole branch is built: only a call
                // nothing precedes or follows is the whole query.
                standalone: false,
            })
        }
        Clause::AlterLabel(ac) => Ok(LogicalOp::AlterLabel {
            label: ac.label.clone(),
            mode: ac.mode.clone(),
        }),
        Clause::AlterLabelHistory(c) => Ok(LogicalOp::AlterLabelHistory {
            label: c.label.clone(),
            layout: cypher_types::history(c.layout),
        }),
        Clause::AlterNodeTypeImplies(c) => Ok(LogicalOp::AlterNodeTypeImplies {
            label: c.label.clone(),
            implies: c.implies.clone(),
        }),
        Clause::CreateTextIndex(c) => Ok(LogicalOp::CreateTextIndex {
            name: c.name.clone(),
            label: c.label.clone(),
            fields: lower_text_index_fields(&c.fields),
            default_language: c.default_language.clone(),
            language_override: c.language_override.clone(),
        }),
        Clause::DropTextIndex(c) => Ok(LogicalOp::DropTextIndex {
            name: c.name.clone(),
        }),
        Clause::CreateEncryptedIndex(c) => Ok(LogicalOp::CreateEncryptedIndex {
            name: c.name.clone(),
            label: c.label.clone(),
            property: c.property.clone(),
        }),
        Clause::DropEncryptedIndex(c) => Ok(LogicalOp::DropEncryptedIndex {
            name: c.name.clone(),
        }),
        Clause::CreateIndex(c) => {
            // A predicate the index cannot hold is refused: building the
            // index over every node instead would index, and for a unique
            // index constrain, nodes the statement left out.
            let filter = match &c.filter_expr {
                Some(expr) => {
                    Some(expr_to_partial_filter(expr).ok_or(PlanError::UnsupportedIndexFilter)?)
                }
                None => None,
            };
            Ok(LogicalOp::CreateIndex {
                name: c.name.clone(),
                label: c.label.clone(),
                property: c.property.clone(),
                unique: c.unique,
                sparse: c.sparse,
                filter,
                maintenance: c.maintenance.map(index_profile),
                on_duplicate_rename: c.on_duplicate_rename.clone(),
            })
        }
        Clause::DropIndex(c) => Ok(LogicalOp::DropIndex {
            name: c.name.clone(),
        }),
        Clause::CreateConstraint(c) => Ok(LogicalOp::CreateConstraint {
            name: c.name.clone(),
            if_not_exists: c.if_not_exists,
            label: c.label.clone(),
            properties: c.properties.clone(),
            kind: cypher_types::constraint(c.kind),
            wait: None,
            on_duplicate_rename: c.on_duplicate_rename.clone(),
            scope: None,
        }),
        Clause::DropConstraint(c) => Ok(LogicalOp::DropConstraint {
            name: c.name.clone(),
            if_exists: c.if_exists,
        }),
        Clause::AlterIndex(c) => Ok(LogicalOp::AlterIndexMaintenance {
            name: c.name.clone(),
            profile: match c.maintenance {
                crate::cypher::ast::IndexMaintenanceChoice::Profile(p) => Some(index_profile(p)),
                crate::cypher::ast::IndexMaintenanceChoice::Inherit => None,
            },
        }),
        Clause::Reindex(c) => Ok(LogicalOp::Reindex {
            name: c.name.clone(),
            label: c.label.clone(),
        }),
        Clause::AlterNamespaceIndexDefault(choice) => Ok(LogicalOp::SetNamespaceIndexDefault {
            profile: index_profile(*choice),
        }),
        Clause::CreateNamespace(c) => Ok(LogicalOp::CreateNamespace {
            name: c.name.clone(),
            if_not_exists: c.if_state_holds,
            storage: cypher_types::storage(c.storage),
        }),
        Clause::SetNamespaceStorage(c) => Ok(LogicalOp::SetNamespaceStorage {
            name: c.name.clone(),
            change: cypher_types::storage(c.change),
        }),
        Clause::DropNamespace(c) => Ok(LogicalOp::DropNamespace {
            name: c.name.clone(),
            if_exists: c.if_state_holds,
        }),
        Clause::ShowNamespaces => Ok(LogicalOp::ShowNamespaces),
        Clause::Access(change) => Ok(LogicalOp::Access(cypher_types::access(change))),
        Clause::CreateVectorIndex(c) => create_vector_index_op(c),
        Clause::DropVectorIndex(c) => Ok(LogicalOp::DropVectorIndex {
            name: c.name.clone(),
        }),
        Clause::CreateEdgeType(c) => Ok(LogicalOp::CreateEdgeType {
            name: c.name.clone(),
            temporal: c.temporal,
            properties: lower_property_decls(&c.properties),
            discriminated_by: c.discriminated_by.clone(),
        }),
        Clause::CreateNodeType(c) => Ok(LogicalOp::CreateNodeType {
            name: c.name.clone(),
            temporal: c.temporal,
            properties: lower_property_decls(&c.properties),
            implies: c.implies.clone(),
            auxiliary: c.auxiliary,
        }),
        Clause::CreateTable(c) => {
            let columns = c
                .columns
                .iter()
                .map(|col| crate::plan::TableColumn {
                    name: col.name.clone(),
                    type_name: col.type_name.clone(),
                    not_null: col.not_null,
                    unique: col.unique,
                })
                .collect();
            let primary_key = c
                .columns
                .iter()
                .filter(|col| col.primary_key)
                .map(|col| col.name.clone())
                .collect();
            Ok(LogicalOp::CreateTable {
                name: c.name.clone(),
                columns,
                primary_key,
                columnar: matches!(c.layout, crate::cypher::ast::TableStorageLayout::Columnar),
            })
        }
        Clause::DropTable(c) => Ok(LogicalOp::DropTable {
            name: c.name.clone(),
        }),
        Clause::CreateTrigger(c) => Ok(LogicalOp::CreateTrigger {
            clause: lower_create_trigger(c),
        }),
        Clause::DropTrigger(c) => Ok(LogicalOp::DropTrigger {
            name: c.name.clone(),
        }),
        Clause::ShowTriggers => Ok(LogicalOp::ShowTriggers),
        Clause::ShowSessions => Ok(LogicalOp::ShowSessions),
        Clause::ShowTransactions => Ok(LogicalOp::ShowTransactions),
        Clause::ShowChangeStreams => Ok(LogicalOp::ShowChangeStreams),
        Clause::AlterTrigger(c) => Ok(LogicalOp::AlterTrigger {
            clause: lower_alter_trigger(c),
        }),
        Clause::AttachDocument(ad) => {
            // Synthesize a MATCH for the ATTACH pattern `(a)-[:T]->(u)` so that
            // the executor receives pre-bound `source_variable` / `target_variable`
            // columns in each row (reuses existing NodeScan + Traverse machinery).
            let source_node = NodePattern {
                variable: Some(ad.source_variable.clone()),
                labels: ad.source_labels.clone(),
                properties: Vec::new(),
            };
            let target_node = NodePattern {
                variable: Some(ad.target_variable.clone()),
                labels: ad.target_labels.clone(),
                properties: Vec::new(),
            };
            let rel = RelationshipPattern {
                variable: ad.edge_variable.clone(),
                rel_types: vec![ad.edge_type.clone()],
                direction: match ad.edge_direction {
                    crate::cypher::ast::EdgeFromSource::Outgoing => Direction::Outgoing,
                    crate::cypher::ast::EdgeFromSource::Incoming => Direction::Incoming,
                },
                length: None,
                properties: Vec::new(),
            };
            let pattern = Pattern {
                elements: vec![
                    PatternElement::Node(source_node),
                    PatternElement::Relationship(rel),
                    PatternElement::Node(target_node),
                ],
                path_variable: None,
                shortest_path: false,
            };
            let match_clause = MatchClause {
                patterns: vec![pattern],
                where_clause: None,
            };
            let scan = build_match_op(None, &[], &match_clause)?;
            // Compose with the prior plan if present (e.g. user wrote
            // `MATCH ... ATTACH ...`), otherwise use the synthesized scan alone.
            let input = beside(current, scan);
            Ok(LogicalOp::AttachDocument {
                input: Box::new(input),
                source_variable: ad.source_variable.clone(),
                target_variable: ad.target_variable.clone(),
                edge_type: ad.edge_type.clone(),
                edge_direction: lower_edge_from_source(ad.edge_direction),
                target_property_path: ad.target_property_path.clone(),
                transfer: ad.transfer.as_ref().map(lower_transfer_spec).transpose()?,
                on_conflict_replace: ad.on_conflict_replace,
                on_remaining_fail: ad.on_remaining_fail,
            })
        }
        Clause::DetachDocument(dd) => {
            let input = current.unwrap_or(LogicalOp::Empty);
            Ok(LogicalOp::DetachDocument {
                input: Box::new(input),
                source_variable: dd.source_variable.clone(),
                property_path: dd.property_path.clone(),
                target_variable: dd.target_variable.clone(),
                target_labels: dd.target_labels.clone(),
                edge_type: dd
                    .edge_type
                    .clone()
                    .unwrap_or_else(|| default_edge_type(&dd.property_path)),
                edge_direction: lower_edge_from_source(dd.edge_direction),
                edge_variable: dd.edge_variable.clone(),
                transfer: dd.transfer.as_ref().map(lower_transfer_spec).transpose()?,
                nodes: NodeNames::default(),
            })
        }
    }
}

/// Derive a default edge type from a property path: `HAS_<UPPER_SNAKE(last)>`.
fn default_edge_type(path: &[String]) -> String {
    let last = path.last().map(String::as_str).unwrap_or("DOCUMENT");
    // Convert camelCase / snake_case to UPPER_SNAKE.
    let mut out = String::from("HAS_");
    let mut prev_lower = false;
    for ch in last.chars() {
        if ch == '_' {
            out.push('_');
            prev_lower = false;
            continue;
        }
        if ch.is_uppercase() {
            if prev_lower {
                out.push('_');
            }
            out.push(ch);
            prev_lower = false;
        } else {
            for upper in ch.to_uppercase() {
                out.push(upper);
            }
            prev_lower = true;
        }
    }
    out
}

/// Parse a metric string into a `VectorMetric`.
///
/// Accepts: "cosine", "euclidean" (alias for L2), "l2", "dot", "dotproduct", "l1".
/// Defaults to `Cosine` for unknown or None.
fn parse_vector_metric(s: Option<&str>) -> coordinode_core::graph::types::VectorMetric {
    use coordinode_core::graph::types::VectorMetric;
    match s.map(str::to_lowercase).as_deref() {
        Some("cosine") | None => VectorMetric::Cosine,
        Some("euclidean") | Some("l2") => VectorMetric::L2,
        Some("dot") | Some("dotproduct") | Some("dot_product") => VectorMetric::DotProduct,
        Some("l1") | Some("manhattan") => VectorMetric::L1,
        _ => VectorMetric::Cosine,
    }
}

/// Resolve the Cypher OPTIONS `quantization` string to a
/// [`QuantizationCodec`]. Case-insensitive.
///
/// Accepts:
/// - `none` / absent → `None` (f32 in RAM, default)
/// - `sq8` → `Sq8`
/// - `rabitq` / `rabitq-1bit` → `RaBitQ { bits: 1 }`
/// - `rabitq-2bit` / `rabitq-3bit` / `rabitq-4bit` → Extended-RaBitQ
///   at the indicated bit width
///
/// Unrecognized values fall back to `None` rather than erroring so a
/// typo in a DDL string doesn't fail an entire migration; the planner
/// emits no warning here — the index just behaves as if no codec was
/// requested. (Strict validation lives in the parser layer; this fn
/// is the last-resort fallback.)
fn parse_quantization_codec(s: Option<&str>) -> coordinode_vector::hnsw::QuantizationCodec {
    use coordinode_vector::hnsw::QuantizationCodec;
    match s.map(str::to_lowercase).as_deref() {
        Some("none") | None => QuantizationCodec::None,
        Some("sq8") => QuantizationCodec::Sq8,
        Some("rabitq") | Some("rabitq-1bit") => QuantizationCodec::RaBitQ { bits: 1 },
        Some("rabitq-2bit") => QuantizationCodec::RaBitQ { bits: 2 },
        Some("rabitq-3bit") => QuantizationCodec::RaBitQ { bits: 3 },
        Some("rabitq-4bit") => QuantizationCodec::RaBitQ { bits: 4 },
        _ => QuantizationCodec::None,
    }
}

/// Reconstruct a vector index descriptor and its distance metric from a
/// parsed CREATE VECTOR INDEX clause, applying the same option defaults and
/// string parsing the planner uses for the non-extension path. An engine
/// extension (e.g. a sharded-index handler) calls this to rebuild the
/// descriptor from the clause carried verbatim in an `Extension` op payload,
/// keeping the parsing of metric / quantization / online-build options as a
/// single source of truth; publishing it gives it its identities.
pub fn vector_index_definition_from_clause(
    clause: &crate::cypher::ast::CreateVectorIndexClause,
) -> (
    crate::index::IndexDescriptor,
    coordinode_core::graph::types::VectorMetric,
) {
    let metric = parse_vector_metric(clause.metric.as_deref());
    let quantization = parse_quantization_codec(clause.quantization.as_deref());
    let online_during_build = match clause
        .online_during_build
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("partial-recall") | Some("partial_recall") => {
            crate::index::OnlineDuringBuild::PartialRecall
        }
        Some("offline") => crate::index::OnlineDuringBuild::Offline,
        _ => crate::index::OnlineDuringBuild::Block,
    };
    let config = crate::index::VectorIndexConfig {
        dimensions: clause.dimensions.unwrap_or(0),
        metric,
        m: clause.m.unwrap_or(16),
        ef_construction: clause.ef_construction.unwrap_or(200),
        quantization,
        offload_vectors: false,
        ef_search: clause.ef_search,
        rerank_candidates: clause.rerank_candidates,
    };
    let mut def =
        crate::index::IndexDescriptor::hnsw(&clause.name, &clause.label, &clause.property, config);
    def.online_during_build = online_during_build;
    (def, metric)
}

/// Attempt to convert a WHERE expression to a `PartialFilter` predicate.
///
/// Supports:
/// - `n.prop = 'value'`  → `PartialFilter::PropertyEquals`
/// - `n.prop = 42`       → `PartialFilter::PropertyEqualsInt`
/// - `n.prop = true`     → `PartialFilter::PropertyEqualsBool`
/// - `EXISTS(n.prop)`    → `PartialFilter::PropertyExists`
/// - `n.prop IS NOT NULL` → `PartialFilter::PropertyExists`
///
/// Returns `None` for unsupported expressions (index is still created; filter
/// is simply not applied during backfill or at write time).
/// The engine profile a DDL profile names.
fn index_profile(choice: crate::cypher::ast::ProfileChoice) -> crate::index::IndexProfile {
    match choice {
        crate::cypher::ast::ProfileChoice::Resolved => crate::index::IndexProfile::Resolved,
        crate::cypher::ast::ProfileChoice::Derived => crate::index::IndexProfile::Derived,
    }
}

fn expr_to_partial_filter(expr: &Expr) -> Option<crate::index::definition::PartialFilter> {
    use crate::index::definition::PartialFilter;
    use coordinode_cypher::syntax::Value;

    match expr {
        // n.prop = <literal>
        Expr::BinaryOp { left, op, right } if *op == BinaryOperator::Eq => {
            let prop = extract_property_name(left)?;
            match right.as_ref() {
                Expr::Literal(Value::String(s)) => Some(PartialFilter::PropertyEquals {
                    property: prop,
                    value: s.clone(),
                }),
                Expr::Literal(Value::Int(n)) => Some(PartialFilter::PropertyEqualsInt {
                    property: prop,
                    value: *n,
                }),
                Expr::Literal(Value::Bool(b)) => Some(PartialFilter::PropertyEqualsBool {
                    property: prop,
                    value: *b,
                }),
                _ => None,
            }
        }
        // n.prop IS NOT NULL
        Expr::IsNull {
            expr: inner,
            negated: true,
        } => {
            let prop = extract_property_name(inner)?;
            Some(PartialFilter::PropertyExists { property: prop })
        }
        // EXISTS(n.prop) — represented as FunctionCall { name: "exists", args: [PropertyAccess] }
        Expr::FunctionCall { name, args, .. } if name.eq_ignore_ascii_case("exists") => {
            args.first().and_then(|a| {
                let prop = extract_property_name(a)?;
                Some(PartialFilter::PropertyExists { property: prop })
            })
        }
        _ => None,
    }
}

/// Extract the property name from a `PropertyAccess` or `Variable` expression.
///
/// Handles `n.status` (PropertyAccess) as well as bare variable strings that
/// encode property access as `"n.status"` (Variable fallback).
fn extract_property_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::PropertyAccess { property, .. } => Some(property.clone()),
        // Some parser representations encode n.prop as Variable("n.prop")
        Expr::Variable(v) if v.contains('.') => v.split_once('.').map(|(_, prop)| prop.to_string()),
        _ => None,
    }
}

/// Optimization pass: replace `Filter { input: NodeScan { label }, predicate: prop=val }` with
/// `IndexScan` when a matching B-tree index is registered in the registry.
///
/// The rewrite is applied bottom-up. Only equality predicates (`prop = literal/param`) on a
/// single-label `NodeScan` are eligible. Compound predicates (`AND`/`OR`) are not rewritten —
/// only the top-level equality is matched.
///
/// This pass is separate from `build_logical_plan` so callers without an index registry can
/// skip it without changing the planner's public signature.
/// Pull a lifted correlated equality into a correlated `IndexScan` on the join's
/// right side.
///
/// A MATCH building on a prior clause (`UNWIND ... AS e  MATCH (b:L) WHERE
/// b.prop = e.x`) plans as `Filter(CartesianProduct(left, NodeScan(b)),
/// b.prop = e.x)`: the equality references the outer `e`, so it is lifted above
/// the join and cannot be rewritten by the `Filter(NodeScan, ...)` rule. That
/// leaves `b` as a full label scan per outer row. When an index covers
/// `L(prop)` and the key does not reference `b`, rewrite to
/// `CartesianProduct(left, IndexScan(b, prop = e.x))`: the executor runs the
/// right side per outer row (the key resolves against the correlated row), so
/// the endpoint lookup becomes a point read instead of a full scan.
fn try_correlated_index_join(
    input: &LogicalOp,
    predicate: &crate::plan::expr::Expr,
    registry: &crate::index::IndexRegistry,
) -> Option<LogicalOp> {
    let LogicalOp::CartesianProduct { left, right } = input else {
        return None;
    };
    let LogicalOp::NodeScan {
        variable,
        labels,
        property_filters,
    } = right.as_ref()
    else {
        return None;
    };
    if labels.len() != 1 || !property_filters.is_empty() {
        return None;
    }
    let crate::plan::expr::Expr::Binary {
        left: pl,
        op: crate::plan::expr::BinOp::Eq,
        right: pr,
    } = predicate
    else {
        return None;
    };
    let prop = extract_index_property(pl, variable)?;
    if expr_references_var(pr, variable) {
        return None;
    }
    let scan = try_index_rewrite(variable, &labels[0], &prop, pr, registry)?;
    Some(LogicalOp::CartesianProduct {
        left: Box::new(optimize_index_selection((**left).clone(), registry)),
        right: Box::new(scan),
    })
}

pub fn optimize_index_selection(
    op: LogicalOp,
    registry: &crate::index::IndexRegistry,
) -> LogicalOp {
    match op {
        // Filter(NodeScan{single-label, no inline filters}, var.prop = key)
        // -> IndexScan when an index exists and `key` does not reference the
        // scan variable. `key` may be a literal, a parameter, or a correlated
        // outer value (e.g. `WHERE a.pid = e.s` driven per UNWIND row); the
        // executor resolves a correlated key against the outer row.
        LogicalOp::Filter { input, predicate } => {
            if let Some(PointEquality {
                variable,
                label,
                property,
                key,
            }) = scan_equality(&input, Some(&predicate))
                && let Some(scan) = try_index_rewrite(variable, label, &property, key, registry)
            {
                return scan;
            }
            // Correlated equality lifted above a join (later MATCH on a prior
            // binding): pull it into a correlated IndexScan on the right side.
            if let Some(rewritten) = try_correlated_index_join(&input, &predicate, registry) {
                return rewritten;
            }
            LogicalOp::Filter {
                input: Box::new(optimize_index_selection(*input, registry)),
                predicate,
            }
        }
        // Bare NodeScan with exactly one inline equality filter on an indexed
        // property -> IndexScan. This is the lowered form of `MATCH (a:L {p: k})`
        // / `WHERE a.p = k`. `k` must not reference the scan variable. Only a
        // single filter is rewritten (a point lookup carries one key); a
        // multi-filter scan stays a NodeScan so residual predicates still apply.
        scan @ LogicalOp::NodeScan { .. } => {
            if let Some(PointEquality {
                variable,
                label,
                property,
                key,
            }) = scan_equality(&scan, None)
                && let Some(rewritten) =
                    try_index_rewrite(variable, label, &property, key, registry)
            {
                return rewritten;
            }
            scan
        }
        // The pattern MERGE and UPSERT match is found through an index the
        // same way. It is also the template MERGE creates from, which a point
        // lookup still carries whole: it is rewritten only from one label and
        // one equality, the label, property and value it names.
        LogicalOp::Merge {
            pattern,
            on_match,
            on_create,
            multi,
            nodes,
        } => LogicalOp::Merge {
            pattern: Box::new(optimize_index_selection(*pattern, registry)),
            on_match,
            on_create,
            multi,
            nodes,
        },
        LogicalOp::Upsert {
            pattern,
            on_match,
            on_create,
            nodes,
        } => LogicalOp::Upsert {
            pattern: Box::new(optimize_index_selection(*pattern, registry)),
            on_match,
            on_create,
            nodes,
        },
        // Every other operator: the rewrite applies to each of its inputs,
        // writes included, so a MATCH feeding a SET, REMOVE or DELETE finds
        // its nodes through an index exactly as a read does.
        other => other.map_inputs(|child| optimize_index_selection(child, registry)),
    }
}

/// Lower a pattern's inline `(property, cypher-expression)` filters into neutral
/// expressions, so the operators that carry them (`NodeScan`, `Traverse`) hold
/// the language-neutral IR like the rest of the plan.
fn lower_property_filters(
    props: &[(String, crate::cypher::ast::Expr)],
) -> Result<Vec<(String, crate::plan::expr::Expr)>, PlanError> {
    props
        .iter()
        .map(|(k, v)| Ok((k.clone(), super::lower_expr(v)?)))
        .collect()
}

/// Lower a cypher `SET` item into the neutral IR (lowering its embedded
/// expressions). Pure structural fields (variables, paths, labels) pass through.
fn lower_set_item(item: &crate::cypher::ast::SetItem) -> Result<crate::plan::SetItem, PlanError> {
    use crate::cypher::ast::SetItem as C;
    use crate::plan::SetItem as N;
    Ok(match item {
        C::Property {
            variable,
            property,
            expr,
        } => N::Property {
            variable: variable.clone(),
            property: property.clone(),
            expr: super::lower_expr(expr)?,
        },
        C::PropertyPath {
            variable,
            path,
            expr,
        } => N::PropertyPath {
            variable: variable.clone(),
            path: path.clone(),
            expr: super::lower_expr(expr)?,
        },
        C::DocFunction {
            function,
            variable,
            path,
            value_expr,
        } => N::DocFunction {
            function: function.clone(),
            variable: variable.clone(),
            path: path.clone(),
            value_expr: super::lower_expr(value_expr)?,
        },
        C::ReplaceProperties { variable, expr } => N::ReplaceProperties {
            variable: variable.clone(),
            expr: super::lower_expr(expr)?,
        },
        C::MergeProperties { variable, expr } => N::MergeProperties {
            variable: variable.clone(),
            expr: super::lower_expr(expr)?,
        },
        C::AddLabel { variable, label } => N::AddLabel {
            variable: variable.clone(),
            label: label.clone(),
        },
    })
}

/// Lower a slice of cypher `SET` items into the neutral IR.
fn lower_set_items(
    items: &[crate::cypher::ast::SetItem],
) -> Result<Vec<crate::plan::SetItem>, PlanError> {
    items.iter().map(lower_set_item).collect()
}

/// Map a cypher `MERGE NODES` conflict strategy to the neutral IR, lowering any
/// embedded `SET` expressions.
fn lower_merge_conflict(
    conflict: &crate::cypher::ast::MergeNodesConflictStrategy,
) -> Result<crate::plan::MergeNodesConflictStrategy, PlanError> {
    use crate::cypher::ast::MergeNodesConflictStrategy as C;
    use crate::plan::MergeNodesConflictStrategy as N;
    Ok(match conflict {
        C::KeepFirst => N::KeepFirst,
        C::KeepLast => N::KeepLast,
        C::Coalesce => N::Coalesce,
        C::SetExpressions(items) => N::SetExpressions(lower_set_items(items)?),
    })
}

/// Lower a cypher relationship direction into the neutral IR.
fn lower_direction(d: crate::cypher::ast::Direction) -> crate::plan::Direction {
    use crate::cypher::ast::Direction as C;
    use crate::plan::Direction as N;
    match d {
        C::Outgoing => N::Outgoing,
        C::Incoming => N::Incoming,
        C::Both => N::Both,
    }
}

/// Lower a cypher variable-length bound into the neutral IR.
fn lower_length_bound(l: crate::cypher::ast::LengthBound) -> crate::plan::LengthBound {
    crate::plan::LengthBound {
        min: l.min,
        max: l.max,
    }
}

/// Map a cypher trigger target to the neutral core schema descriptor.
fn trigger_target_to_schema(
    t: &crate::cypher::ast::TriggerTarget,
) -> coordinode_core::schema::triggers::TriggerTargetSchema {
    use crate::cypher::ast::TriggerTarget as A;
    use coordinode_core::schema::triggers::TriggerTargetSchema as S;
    match t {
        A::Label(name) => S::label(name),
        A::EdgeType(name) => S::edge_type(name),
    }
}

/// Map cypher trigger events to the neutral core schema descriptor.
fn trigger_events_to_schema(
    e: crate::cypher::ast::TriggerEvents,
) -> coordinode_core::schema::triggers::TriggerEventsSchema {
    coordinode_core::schema::triggers::TriggerEventsSchema {
        on_create: e.on_create,
        on_update: e.on_update,
        on_delete: e.on_delete,
    }
}

/// Map a cypher trigger timing to the neutral core schema descriptor.
fn trigger_timing_to_schema(
    t: crate::cypher::ast::TriggerTiming,
) -> coordinode_core::schema::triggers::TriggerTimingSchema {
    use crate::cypher::ast::TriggerTiming as A;
    use coordinode_core::schema::triggers::TriggerTimingSchema as S;
    match t {
        A::BeforeCommit => S::BeforeCommit,
        A::AfterCommit => S::AfterCommit,
    }
}

/// Map a cypher on-error policy to the neutral core schema descriptor.
fn on_error_to_schema(
    p: &crate::cypher::ast::OnErrorPolicy,
) -> coordinode_core::schema::triggers::OnErrorPolicySchema {
    use crate::cypher::ast::OnErrorPolicy as A;
    use coordinode_core::schema::triggers::OnErrorPolicySchema as S;
    match p {
        A::Propagate => S::Propagate,
        A::Retry { n, backoff_ms } => S::Retry {
            n: *n,
            backoff_ms: *backoff_ms,
        },
        A::DeadLetter => S::DeadLetter,
    }
}

/// Lower a cypher `CREATE TRIGGER` clause to the neutral IR.
fn lower_create_trigger(c: &crate::cypher::ast::CreateTriggerClause) -> crate::plan::TriggerDef {
    crate::plan::TriggerDef {
        name: c.name.clone(),
        target: trigger_target_to_schema(&c.target),
        events: trigger_events_to_schema(c.events),
        timing: trigger_timing_to_schema(c.timing),
        body_source: c.body_source.clone(),
        cascade_limit: c.cascade_limit,
        cascade_fanout: c.cascade_fanout,
        on_error: c.on_error.as_ref().map(on_error_to_schema),
    }
}

/// Lower a cypher `ALTER TRIGGER` clause to the neutral IR.
fn lower_alter_trigger(c: &crate::cypher::ast::AlterTriggerClause) -> crate::plan::AlterTriggerDef {
    use crate::cypher::ast::AlterTriggerAction as A;
    use crate::plan::AlterTriggerAction as N;
    let action = match &c.action {
        A::Disable => N::Disable,
        A::Enable => N::Enable,
        A::SetBody(src) => N::SetBody(src.clone()),
        A::SetOnError(pol) => N::SetOnError(on_error_to_schema(pol)),
    };
    crate::plan::AlterTriggerDef {
        name: c.name.clone(),
        action,
    }
}

/// Map cypher `CREATE TEXT INDEX` field specs to the neutral IR.
fn lower_text_index_fields(
    fields: &[crate::cypher::ast::TextIndexFieldSpec],
) -> Vec<crate::plan::TextIndexFieldSpec> {
    fields
        .iter()
        .map(|f| crate::plan::TextIndexFieldSpec {
            property: f.property.clone(),
            analyzer: f.analyzer.clone(),
        })
        .collect()
}

/// Map cypher edge/node-type property declarations to the neutral IR.
fn lower_property_decls(
    decls: &[crate::cypher::ast::EdgePropertyDecl],
) -> Vec<crate::plan::PropertyDecl> {
    decls
        .iter()
        .map(|d| crate::plan::PropertyDecl {
            name: d.name.clone(),
            type_name: d.type_name.clone(),
            not_null: d.not_null,
        })
        .collect()
}

/// Map a cypher schema-violation mode to the neutral IR.
fn lower_violation_mode(mode: &crate::cypher::ast::ViolationMode) -> crate::plan::ViolationMode {
    match mode {
        crate::cypher::ast::ViolationMode::Fail => crate::plan::ViolationMode::Fail,
        crate::cypher::ast::ViolationMode::Skip => crate::plan::ViolationMode::Skip,
    }
}

/// Map a cypher DETACH/ATTACH edge direction to the neutral IR.
fn lower_edge_from_source(dir: crate::cypher::ast::EdgeFromSource) -> crate::plan::EdgeFromSource {
    match dir {
        crate::cypher::ast::EdgeFromSource::Outgoing => crate::plan::EdgeFromSource::Outgoing,
        crate::cypher::ast::EdgeFromSource::Incoming => crate::plan::EdgeFromSource::Incoming,
    }
}

/// Map a cypher REDIRECT EDGES direction filter to the neutral IR.
fn lower_redirect_direction(
    dir: crate::cypher::ast::RedirectDirection,
) -> crate::plan::RedirectDirection {
    match dir {
        crate::cypher::ast::RedirectDirection::Both => crate::plan::RedirectDirection::Both,
        crate::cypher::ast::RedirectDirection::Outgoing => crate::plan::RedirectDirection::Outgoing,
        crate::cypher::ast::RedirectDirection::Incoming => crate::plan::RedirectDirection::Incoming,
    }
}

/// Map a cypher MERGE NODES duplicate-edge strategy to the neutral IR.
fn lower_merge_dup_strategy(
    dup: &crate::cypher::ast::MergeNodesDuplicateStrategy,
) -> crate::plan::MergeNodesDuplicateStrategy {
    use crate::cypher::ast::MergeNodesDuplicateStrategy as C;
    use crate::plan::MergeNodesDuplicateStrategy as N;
    match dup {
        C::KeepBoth => N::KeepBoth,
        C::MergeProperties => N::MergeProperties,
        C::KeepTarget => N::KeepTarget,
    }
}

/// Map a cypher MERGE NODES transfer-edge endpoints to the neutral IR.
fn lower_transfer_endpoints(
    ep: &crate::cypher::ast::TransferEdgesEndpoints,
) -> crate::plan::TransferEdgesEndpoints {
    crate::plan::TransferEdgesEndpoints {
        src: ep.src.clone(),
        dst: ep.dst.clone(),
    }
}

/// Map a cypher `TRANSFER EDGES` spec to the neutral IR, lowering its predicate.
fn lower_transfer_spec(
    spec: &crate::cypher::ast::TransferEdgesSpec,
) -> Result<crate::plan::TransferEdgesSpec, PlanError> {
    Ok(crate::plan::TransferEdgesSpec {
        node_variable: spec.node_variable.clone(),
        target_variable: spec.target_variable.clone(),
        predicate: super::lower_expr(&spec.predicate)?,
    })
}

/// Map a cypher `REMOVE` item to the neutral IR (no expressions to lower).
fn lower_remove_item(item: &crate::cypher::ast::RemoveItem) -> crate::plan::RemoveItem {
    use crate::cypher::ast::RemoveItem as C;
    use crate::plan::RemoveItem as N;
    match item {
        C::Property { variable, property } => N::Property {
            variable: variable.clone(),
            property: property.clone(),
        },
        C::PropertyPath { variable, path } => N::PropertyPath {
            variable: variable.clone(),
            path: path.clone(),
        },
        C::Label { variable, label } => N::Label {
            variable: variable.clone(),
            label: label.clone(),
        },
    }
}

/// One equality a single-label scan can be looked up by: `variable.property
/// = key`, where `key` does not refer to the scanned node.
#[derive(Debug)]
pub struct PointEquality<'a> {
    /// The scanned node's variable.
    pub variable: &'a str,
    /// The scan's one label.
    pub label: &'a str,
    /// The property compared.
    pub property: std::borrow::Cow<'a, str>,
    /// The value it is compared with.
    pub key: &'a crate::plan::expr::Expr,
}

/// The equality `op` looks one value up by, before index selection: a
/// `Filter` of one equality over a single-label scan without inline
/// filters, or a single-label scan with exactly one inline filter. Index
/// selection rewrites exactly these shapes to an `IndexScan`.
pub fn point_equality(op: &LogicalOp) -> Option<PointEquality<'_>> {
    match op {
        LogicalOp::Filter { input, predicate } => scan_equality(input, Some(predicate)),
        scan @ LogicalOp::NodeScan { .. } => scan_equality(scan, None),
        _ => None,
    }
}

/// [`point_equality`] of `scan`, filtered by `predicate` when given.
fn scan_equality<'a>(
    scan: &'a LogicalOp,
    predicate: Option<&'a crate::plan::expr::Expr>,
) -> Option<PointEquality<'a>> {
    use crate::plan::expr::{BinOp, Expr};
    let LogicalOp::NodeScan {
        variable,
        labels,
        property_filters,
    } = scan
    else {
        return None;
    };
    let [label] = labels.as_slice() else {
        return None;
    };
    let (property, key) = match (predicate, property_filters.as_slice()) {
        (
            Some(Expr::Binary {
                left,
                op: BinOp::Eq,
                right,
            }),
            [],
        ) => (
            std::borrow::Cow::Owned(extract_index_property(left, variable)?),
            &**right,
        ),
        (None, [(property, key)]) => (std::borrow::Cow::Borrowed(property.as_str()), key),
        _ => return None,
    };
    if expr_references_var(key, variable) {
        return None;
    }
    Some(PointEquality {
        variable,
        label,
        property,
        key,
    })
}

/// Whether `idx` can answer a one-value lookup of `property` over `label`:
/// a B-tree over that property alone holding every node of the label.
pub fn answers_point_lookup(
    idx: &crate::index::IndexDefinition,
    label: &str,
    property: &str,
) -> bool {
    idx.index_type == crate::index::IndexType::BTree
        && idx.label == label
        && idx.properties.len() == 1
        && idx.properties[0] == property
        && idx.filter.is_none()
}

/// What `take` makes of the index a one-value lookup of `property` over
/// `label` goes through, borrowed from the registry; `None` when none can.
/// Of several that can, the oldest decides, so the plan does not depend on
/// registration order.
fn with_point_index<R>(
    label: &str,
    property: &str,
    registry: &crate::index::IndexRegistry,
    take: impl FnOnce(&crate::index::IndexDefinition) -> R,
) -> Option<R> {
    registry.look_at_property(label, property, |covering| {
        covering
            .filter(|idx| answers_point_lookup(idx, label, property))
            .min_by_key(|idx| idx.id)
            .map(take)
    })
}

/// Whether [`optimize_index_selection`] turns the scan under `op`, a spine
/// of `Project` and `Filter` over one `NodeScan`, into an `IndexScan`: the
/// same recognition and index choice, read from the borrowed plan.
pub fn spine_scan_becomes_index_scan(
    op: &LogicalOp,
    registry: &crate::index::IndexRegistry,
) -> bool {
    let rewritten = |eq: Option<PointEquality<'_>>| {
        eq.is_some_and(|eq| with_point_index(eq.label, &eq.property, registry, |_| ()).is_some())
    };
    match op {
        // As the rewrite: the filter's own equality first, then its input.
        LogicalOp::Filter { input, predicate } => {
            rewritten(scan_equality(input, Some(predicate)))
                || spine_scan_becomes_index_scan(input, registry)
        }
        scan @ LogicalOp::NodeScan { .. } => rewritten(scan_equality(scan, None)),
        LogicalOp::Project { input, .. } => spine_scan_becomes_index_scan(input, registry),
        _ => false,
    }
}

/// Build an `IndexScan` for `(label, property) = value_expr` if a B-tree index
/// holds every node of `label` by `property` alone. A compound index keys
/// its entries by more columns and a partial one holds only the nodes its
/// filter admits: a one-value lookup in either misses nodes, so neither
/// qualifies. Of several that do, the oldest decides, so the plan does not
/// depend on registration order.
fn try_index_rewrite(
    variable: &str,
    label: &str,
    property: &str,
    value_expr: &crate::plan::expr::Expr,
    registry: &crate::index::IndexRegistry,
) -> Option<LogicalOp> {
    // Chosen among the registry's own definitions: only the chosen one's
    // identity and name are copied out.
    let (index, index_name) =
        with_point_index(label, property, registry, |idx| (idx.id, idx.to_string()))?;
    Some(LogicalOp::IndexScan {
        variable: variable.to_string(),
        label: label.to_string(),
        index,
        index_name,
        property: property.to_string(),
        value_expr: value_expr.clone(),
    })
}

/// True if `expr` references `var` (as `Variable(var)`, `Variable("var.prop")`,
/// or a property access on `var`), in a subquery it holds as well. Rejects self-referential equality
/// (`a.x = a.y`) from index point-lookup rewriting while allowing literals,
/// parameters, and correlated outer references.
pub(crate) fn expr_references_var(expr: &crate::plan::expr::Expr, var: &str) -> bool {
    let read = names_read(expr);
    read.iter().any(|name| reads_variable(name, var))
}

/// Extract a property name from an expression that references `variable.property`.
///
/// Matches `PropertyAccess { expr: Variable(var), property }` and `Variable("var.prop")`.
pub(crate) fn extract_index_property(
    expr: &crate::plan::expr::Expr,
    variable: &str,
) -> Option<String> {
    use crate::plan::expr::Expr as PExpr;
    match expr {
        PExpr::Property { base, key } => {
            if matches!(base.as_ref(), PExpr::Variable(v) if v == variable) {
                Some(key.clone())
            } else {
                None
            }
        }
        // Fallback: some nodes use Variable("n.prop")
        PExpr::Variable(v) => {
            let expected_prefix = format!("{variable}.");
            v.strip_prefix(&expected_prefix).map(|s| s.to_string())
        }
        _ => None,
    }
}

/// Annotates `VectorTopK` nodes with `hnsw_index = Some("name, metric")` when
/// the registry has an index of the (label, property) pair whose metric ranks
/// by the node's function. EXPLAIN shows it as the node's strategy; the
/// executor resolves the index for itself, as it is by then. The filter found
/// beside it is pushed down to the search.
///
/// An `exact` plan is returned unchanged: it evaluates every vector, so there
/// is no index strategy to show or to feed a pushdown predicate to.
pub fn annotate_vector_top_k(
    op: LogicalOp,
    registry: &crate::index::VectorIndexRegistry,
    vector_consistency: VectorConsistencyMode,
) -> LogicalOp {
    if vector_consistency == VectorConsistencyMode::Exact {
        return op;
    }
    annotate_top_k_index(op, registry)
}

fn annotate_top_k_index(op: LogicalOp, registry: &crate::index::VectorIndexRegistry) -> LogicalOp {
    match op {
        LogicalOp::VectorTopK {
            input,
            vector_expr,
            query_vector,
            function,
            k,
            distance_alias,
            predicate,
            ..
        } => {
            // Determine (variable, property) from the vector expression.
            let (variable, property) = match &vector_expr {
                crate::plan::expr::Expr::Property { base, key } => match base.as_ref() {
                    crate::plan::expr::Expr::Variable(v) => (Some(v.clone()), Some(key.clone())),
                    _ => (None, None),
                },
                _ => (None, None),
            };

            // Try to determine label from the input NodeScan (best effort).
            let label = variable.as_deref().and_then(|_| extract_scan_label(&input));

            // Look up the HNSW index definition when (label, property) are known.
            // Store "name, metric" so EXPLAIN can show HnswScan(idx, cosine).
            let hnsw_index = match (label, property) {
                (Some(lbl), Some(prop)) => registry.get_definition(lbl, &prop).and_then(|def| {
                    let metric = def
                        .vector_config
                        .as_ref()
                        .map(|c| c.metric)
                        .unwrap_or(coordinode_core::graph::types::VectorMetric::Cosine);
                    // An index of another metric does not rank by the
                    // function: the rows are, one by one.
                    crate::index::vector_registry::metric_ranks_by(metric, &function)
                        .then(|| format!("{def}, {}", metric.as_str()))
                }),
                _ => None,
            };

            // Synthesise a pushdown predicate from sibling label + simple
            // WHERE leaves matching the same variable. Conservative: only
            // produce a predicate when we have a concrete label OR at least
            // one `var.prop = literal` leaf — anything else stays None and
            // the executor falls back to unfiltered HNSW.
            let predicate = predicate.or_else(|| {
                let var_str = variable.as_deref()?;
                let mut leaves: Vec<crate::planner::logical::VectorPredicate> = Vec::new();
                if let Some(lbl) = label {
                    leaves.push(crate::planner::logical::VectorPredicate::LabelEq(
                        lbl.to_string(),
                    ));
                }
                collect_simple_property_predicates(&input, var_str, &mut leaves);
                fold_predicate(leaves)
            });

            // Recurse into input, in the box it already has.
            LogicalOp::VectorTopK {
                input,
                vector_expr,
                query_vector,
                function,
                k,
                distance_alias,
                hnsw_index,
                predicate,
            }
            .map_inputs(|child| annotate_top_k_index(child, registry))
        }

        // Recurse into all other operators with children, rewriting each
        // child in place: a tree with nothing to annotate is not rebuilt.
        op @ (LogicalOp::Filter { .. }
        | LogicalOp::Project { .. }
        | LogicalOp::Sort { .. }
        | LogicalOp::Limit { .. }
        | LogicalOp::Skip { .. }
        | LogicalOp::Aggregate { .. }
        | LogicalOp::CartesianProduct { .. }
        | LogicalOp::LeftOuterJoin { .. }) => {
            op.map_inputs(|child| annotate_top_k_index(child, registry))
        }
        // Leaf nodes, DDL, Traverse, EdgeVectorSearch, and other complex operators.
        // VectorTopK always sits above the NodeScan/Traverse level, so these never
        // contain a VectorTopK child in a valid plan. Return unchanged.
        other => other,
    }
}

/// Access-path pass: replace `TextFilter { input: NodeScan }` over one label
/// with the [`LogicalOp::TextIndexScan`] source when a text index covers that
/// label and the matched property. The index answers which nodes match; the
/// scan read every node of the label to keep those. A scan with inline
/// property filters, or a text expression on another binding, keeps the
/// filter: the access path fetches the matches alone.
pub fn apply_text_index_scan_access_path(
    op: LogicalOp,
    registry: &crate::index::TextIndexRegistry,
) -> LogicalOp {
    use crate::plan::expr::Expr;

    let op = op.map_inputs(|child| apply_text_index_scan_access_path(child, registry));
    let LogicalOp::TextFilter {
        input,
        text_expr,
        label,
        query,
        language,
        score_column,
    } = op
    else {
        return op;
    };
    if let (
        LogicalOp::NodeScan {
            variable,
            labels,
            property_filters,
        },
        Expr::Property { base, key },
    ) = (input.as_ref(), &text_expr)
    {
        let on_scanned = matches!(base.as_ref(), Expr::Variable(v) if v == variable);
        if let [label] = labels.as_slice()
            && on_scanned
            && property_filters.is_empty()
            && registry.has_index(label, key)
        {
            return LogicalOp::TextIndexScan {
                label: label.clone(),
                property: key.clone(),
                binding: variable.clone(),
                query,
                language,
                score_column,
            };
        }
    }
    LogicalOp::TextFilter {
        input,
        text_expr,
        label,
        query,
        language,
        score_column,
    }
}

/// Access-path pass: answer `count(n)` / `count(*)` over a bare one-label
/// scan from that label's node counter ([`LogicalOp::NodeCountFromCounter`]).
/// Only that exact shape: no inline property filter, no group key, the one
/// aggregate counting the scanned rows themselves. `eligible` says whether
/// the catalog lets the counter stand for the scan; the executor asks again,
/// since the plan may be cached past a catalog change, and runs the
/// aggregate it replaced when the answer has become no.
pub fn apply_node_count_from_counter(op: LogicalOp, eligible: &dyn Fn(&str) -> bool) -> LogicalOp {
    use crate::plan::expr::Expr;

    let op = op.map_inputs(|child| apply_node_count_from_counter(child, eligible));
    let LogicalOp::Aggregate {
        input,
        group_by,
        aggregates,
        ..
    } = &op
    else {
        return op;
    };
    let LogicalOp::NodeScan {
        variable,
        labels,
        property_filters,
    } = input.as_ref()
    else {
        return op;
    };
    let ([label], [item]) = (labels.as_slice(), aggregates.as_slice()) else {
        return op;
    };
    // count(n) over the scanned nodes counts every row (a node is never
    // null, and nodes are distinct, so DISTINCT changes nothing); count(*)
    // counts the rows outright.
    let counts_rows = match &item.arg {
        Expr::Star => true,
        Expr::Variable(v) => v == variable,
        _ => false,
    };
    if !group_by.is_empty()
        || !property_filters.is_empty()
        || !item.function.eq_ignore_ascii_case("count")
        || !counts_rows
        || !eligible(label)
    {
        return op;
    }
    let label = label.clone();
    let column = item.alias.clone().unwrap_or_else(|| item.function.clone());
    LogicalOp::NodeCountFromCounter {
        label,
        column,
        fallback: Box::new(op),
    }
}

/// Access-path pass: replace `VectorTopK { input: bare NodeScan }` with
/// the [`LogicalOp::HnswScan`] SOURCE operator when the query is a pure
/// vector top-K over one label with a registered HNSW index.
///
/// "Bare" means the chain between VectorTopK and NodeScan contains no
/// Filter / Traverse / anything that narrows or widens the row set —
/// only a star-preserving Project is allowed. Those queries keep the
/// scan-then-rank path, which composes with filtered HNSW search.
///
/// Runs AFTER [`annotate_vector_top_k`] so the registry lookup and the
/// label/property extraction logic stay in one place conceptually; this
/// pass re-derives them because the annotation only carries a display
/// string.
///
/// An `exact` plan is returned unchanged: it asked for every vector to be
/// evaluated, and the index is exactly what it declined.
pub fn apply_hnsw_scan_access_path(
    op: LogicalOp,
    registry: &crate::index::VectorIndexRegistry,
    vector_consistency: VectorConsistencyMode,
) -> LogicalOp {
    if vector_consistency == VectorConsistencyMode::Exact {
        return op;
    }
    promote_hnsw_scan(op, registry)
}

fn promote_hnsw_scan(op: LogicalOp, registry: &crate::index::VectorIndexRegistry) -> LogicalOp {
    match op {
        LogicalOp::VectorTopK {
            input,
            vector_expr,
            query_vector,
            function,
            k,
            distance_alias,
            hnsw_index,
            predicate,
        } => {
            let rewrite = hnsw_scan_target(
                &input,
                &vector_expr,
                &query_vector,
                &function,
                &predicate,
                registry,
            );
            match rewrite {
                Some(target) => LogicalOp::HnswScan {
                    label: target.label,
                    property: target.property,
                    binding: target.binding,
                    query_vector,
                    k,
                    function,
                    distance_alias,
                    index_name: target.index_name,
                    vectors_only: target.vectors_only,
                },
                None => LogicalOp::VectorTopK {
                    input,
                    vector_expr,
                    query_vector,
                    function,
                    k,
                    distance_alias,
                    hnsw_index,
                    predicate,
                }
                .map_inputs(|child| promote_hnsw_scan(child, registry)),
            }
        }
        // Each child rewritten in place: a tree with nothing to promote is
        // not rebuilt.
        op @ (LogicalOp::Project { .. }
        | LogicalOp::Filter { .. }
        | LogicalOp::Sort { .. }
        | LogicalOp::Limit { .. }
        | LogicalOp::Skip { .. }
        | LogicalOp::Aggregate { .. }
        | LogicalOp::Unwind { .. }
        | LogicalOp::ProcedureCall { .. }
        | LogicalOp::CartesianProduct { .. }
        | LogicalOp::LeftOuterJoin { .. }) => {
            op.map_inputs(|child| promote_hnsw_scan(child, registry))
        }
        // VectorTopK never hides below other operator kinds in a valid
        // plan; leaves / DDL / writes are returned unchanged.
        other => other,
    }
}

/// Where an HnswScan answers a `VectorTopK`.
struct HnswScanTarget {
    binding: String,
    label: String,
    property: String,
    index_name: String,
    vectors_only: bool,
}

/// Decide whether a `VectorTopK` qualifies for the HnswScan access path,
/// when ALL of:
///
/// - the input is a BARE single-label `NodeScan` with no inline
///   property filters, or one filtered only by `<ordering expression> IS
///   NOT NULL` (any other Filter / Traverse in between disqualifies —
///   those compose with filtered HNSW search instead),
/// - the vector expression is `scan_variable.property`,
/// - the pushdown predicate is absent or just the scan label
///   (annotate_vector_top_k synthesises `LabelEq` even for pure scans),
/// - the registry has an index for `(label, property)` whose metric
///   matches the ORDER BY function, so the index order IS the result
///   order,
/// - the nodes without a vector cannot change the answer: ascending they
///   follow every score, descending they come first unless the filter
///   keeps them out.
fn hnsw_scan_target(
    input: &LogicalOp,
    vector_expr: &crate::plan::expr::Expr,
    query_vector: &crate::plan::expr::Expr,
    function: &str,
    predicate: &Option<crate::planner::logical::VectorPredicate>,
    registry: &crate::index::VectorIndexRegistry,
) -> Option<HnswScanTarget> {
    // The ordering expression's own `IS NOT NULL`: the scalar is NULL
    // exactly when the node's value or the query is not a vector, so the
    // filter keeps the nodes the index holds and no others.
    let (scan, vectors_only) = match input {
        LogicalOp::Filter {
            input: scan,
            predicate:
                crate::plan::expr::Expr::IsNull {
                    operand,
                    negated: true,
                },
        } if matches!(
            operand.as_ref(),
            crate::plan::expr::Expr::Call { name, args, distinct: false }
                if name == function
                    && args.len() == 2
                    && &args[0] == vector_expr
                    && &args[1] == query_vector
        ) =>
        {
            (scan.as_ref(), true)
        }
        other => (other, false),
    };
    let LogicalOp::NodeScan {
        variable,
        labels,
        property_filters,
    } = scan
    else {
        return None;
    };
    if labels.len() != 1 || !property_filters.is_empty() {
        return None;
    }
    let label = &labels[0];

    let crate::plan::expr::Expr::Property {
        base,
        key: property,
    } = vector_expr
    else {
        return None;
    };
    let crate::plan::expr::Expr::Variable(v) = base.as_ref() else {
        return None;
    };
    if v != variable {
        return None;
    }

    use crate::planner::logical::VectorPredicate;
    match predicate {
        None => {}
        Some(VectorPredicate::LabelEq(l)) if l == label => {}
        Some(_) => return None,
    }

    let def = registry.get_definition(label, property)?;
    let metric = def
        .vector_config
        .as_ref()
        .map(|c| c.metric)
        .unwrap_or(coordinode_core::graph::types::VectorMetric::Cosine);
    if !crate::index::vector_registry::metric_ranks_by(metric, function) {
        return None;
    }
    // A node without a vector orders with a NULL key, before every score
    // descending: the index, which holds only vectors, cannot answer a
    // descending top k unless the query keeps such nodes out. Ascending
    // they come after every score, which the scan supplies itself when the
    // index has fewer than k.
    if !vectors_only && !matches!(function, "vector_distance" | "vector_manhattan") {
        return None;
    }

    Some(HnswScanTarget {
        binding: variable.clone(),
        label: label.clone(),
        property: property.clone(),
        index_name: def.to_string(),
        vectors_only,
    })
}

/// Extract a single label from a NodeScan (or Filter over NodeScan) in the plan subtree.
/// Walk an op tree below a VectorTopK and harvest every simple
/// `variable.property = literal` predicate that references the same
/// variable. Pushed as `VectorPredicate::PropertyEq` leaves onto `out`.
///
/// Conservative: only matches `Filter { predicate: BinaryOp Eq }` nodes
/// where both sides reduce to (`PropertyAccess(var, prop)` and
/// `Literal(...)`). Anything more complex (numeric range, IS NULL, OR
/// branches, parameters) is ignored; the executor falls back to the
/// post-filter for those.
fn collect_simple_property_predicates(
    op: &LogicalOp,
    variable: &str,
    out: &mut Vec<crate::planner::logical::VectorPredicate>,
) {
    match op {
        LogicalOp::Filter { input, predicate } => {
            extract_predicate_leaves(predicate, variable, out);
            collect_simple_property_predicates(input, variable, out);
        }
        LogicalOp::Project { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. } => {
            collect_simple_property_predicates(input, variable, out);
        }
        _ => {}
    }
}

/// Pull `VectorPredicate::PropertyEq` leaves out of a single Cypher
/// expression. Recurses into top-level `AND` conjunctions so a filter
/// like `n.category = 'X' AND n.active = true` yields two leaves.
fn extract_predicate_leaves(
    expr: &crate::plan::expr::Expr,
    variable: &str,
    out: &mut Vec<crate::planner::logical::VectorPredicate>,
) {
    use crate::plan::expr::{BinOp, Expr as PExpr};

    match expr {
        PExpr::Binary {
            left,
            op: BinOp::And,
            right,
        } => {
            extract_predicate_leaves(left, variable, out);
            extract_predicate_leaves(right, variable, out);
        }
        PExpr::Binary {
            left,
            op: BinOp::Eq,
            right,
        } => {
            if let Some(leaf) = property_eq_leaf(left, right, variable)
                .or_else(|| property_eq_leaf(right, left, variable))
            {
                out.push(leaf);
            }
        }
        PExpr::Binary {
            left,
            op: cmp @ (BinOp::Gt | BinOp::Gte | BinOp::Lt | BinOp::Lte),
            right,
        } => {
            // Numeric comparison: try the prop-on-left form, then prop-on-right
            // (which flips the operator: `5 <= n.score` becomes `n.score >= 5`).
            let op_forward = numeric_cmp_from_op(*cmp);
            if let Some(leaf) = property_cmp_leaf(left, right, variable, op_forward) {
                out.push(leaf);
            } else if let Some(flipped) = flip_numeric_cmp(*cmp)
                && let Some(leaf) = property_cmp_leaf(right, left, variable, flipped)
            {
                out.push(leaf);
            }
        }
        _ => {}
    }
}

fn numeric_cmp_from_op(op: crate::plan::expr::BinOp) -> crate::planner::logical::NumericCmp {
    use crate::plan::expr::BinOp as B;
    use crate::planner::logical::NumericCmp as N;
    match op {
        B::Gt => N::Gt,
        B::Gte => N::Ge,
        B::Lt => N::Lt,
        B::Lte => N::Le,
        // The caller restricts us to the four comparison ops above; this
        // branch is unreachable in practice but keeps the function total.
        _ => N::Eq2Ne(),
    }
}

/// Helper used by `numeric_cmp_from_op` when an unexpected operator slips
/// through. Returning a default-ish variant keeps the planner from panicking;
/// the executor's PropertyCmp arm then rejects the leaf when the variant
/// doesn't match the requested semantic. Marked deliberately inconvenient so
/// nobody mistakes it for a real comparator.
impl crate::planner::logical::NumericCmp {
    #[allow(non_snake_case)]
    fn Eq2Ne() -> Self {
        // Choose Ge as the dead-default; a Gt would equally do — the
        // upstream extract_predicate_leaves guards against this path.
        Self::Ge
    }
}

fn flip_numeric_cmp(op: crate::plan::expr::BinOp) -> Option<crate::planner::logical::NumericCmp> {
    use crate::plan::expr::BinOp as B;
    use crate::planner::logical::NumericCmp as N;
    Some(match op {
        // `lit < prop` ↔ `prop > lit`
        B::Lt => N::Gt,
        B::Lte => N::Ge,
        B::Gt => N::Lt,
        B::Gte => N::Le,
        _ => return None,
    })
}

/// Build a `VectorPredicate::PropertyCmp` from a `(prop_side, literal_side)`
/// pair when `prop_side` is `PropertyAccess(variable, prop)` and
/// `literal_side` is a numeric `Literal(...)`. Non-numeric literals reject.
fn property_cmp_leaf(
    prop_side: &crate::plan::expr::Expr,
    literal_side: &crate::plan::expr::Expr,
    variable: &str,
    op: crate::planner::logical::NumericCmp,
) -> Option<crate::planner::logical::VectorPredicate> {
    use crate::plan::expr::{Expr as PExpr, UnOp};
    let prop_name = match prop_side {
        PExpr::Property { base, key } => match base.as_ref() {
            PExpr::Variable(v) if v == variable => key.clone(),
            _ => return None,
        },
        _ => return None,
    };
    // Accept Int / Float literals (and unary-neg of them). Strings / bools /
    // arrays reject — the executor's numeric() helper would reject them too,
    // but rejecting at plan time keeps the predicate descriptor honest.
    let value = match literal_side {
        PExpr::Literal(coordinode_core::graph::types::Value::Int(_))
        | PExpr::Literal(coordinode_core::graph::types::Value::Float(_)) => match literal_side {
            PExpr::Literal(v) => v.clone(),
            _ => return None,
        },
        PExpr::Unary {
            op: UnOp::Neg,
            operand: inner,
        } => match inner.as_ref() {
            PExpr::Literal(coordinode_core::graph::types::Value::Int(i)) => {
                coordinode_core::graph::types::Value::Int(-i)
            }
            PExpr::Literal(coordinode_core::graph::types::Value::Float(f)) => {
                coordinode_core::graph::types::Value::Float(-f)
            }
            _ => return None,
        },
        _ => return None,
    };
    Some(crate::planner::logical::VectorPredicate::PropertyCmp {
        property: prop_name,
        op,
        value,
    })
}

/// Build a `VectorPredicate::PropertyEq` from a `(prop_side, literal_side)`
/// pair when `prop_side` is `PropertyAccess(variable, prop)` and
/// `literal_side` is a `Literal(...)` of a directly-comparable type.
fn property_eq_leaf(
    prop_side: &crate::plan::expr::Expr,
    literal_side: &crate::plan::expr::Expr,
    variable: &str,
) -> Option<crate::planner::logical::VectorPredicate> {
    use crate::plan::expr::Expr as PExpr;
    let prop_name = match prop_side {
        PExpr::Property { base, key } => match base.as_ref() {
            PExpr::Variable(v) if v == variable => key.clone(),
            _ => return None,
        },
        _ => return None,
    };
    let value = match literal_side {
        PExpr::Literal(v) => v.clone(),
        _ => return None,
    };
    Some(crate::planner::logical::VectorPredicate::PropertyEq {
        property: prop_name,
        value,
    })
}

/// Combine a vector of leaves into a single `VectorPredicate` via nested
/// `And`. Returns `None` for empty input so the caller falls back to the
/// "no predicate" path.
fn fold_predicate(
    mut leaves: Vec<crate::planner::logical::VectorPredicate>,
) -> Option<crate::planner::logical::VectorPredicate> {
    let first = leaves.pop()?;
    Some(leaves.into_iter().rev().fold(first, |acc, leaf| {
        crate::planner::logical::VectorPredicate::And(Box::new(leaf), Box::new(acc))
    }))
}

fn extract_scan_label(op: &LogicalOp) -> Option<&str> {
    match op {
        LogicalOp::NodeScan { labels, .. } if labels.len() == 1 => Some(&labels[0]),
        LogicalOp::Filter { input, .. } => extract_scan_label(input),
        LogicalOp::IndexScan { label, .. } => Some(label),
        _ => None,
    }
}

/// Walk a plan subtree looking for any `Traverse` node. Used by
/// [`optimize_push_down`] to decide whether the strategy rule applies.
fn contains_traverse(op: &LogicalOp) -> bool {
    match op {
        LogicalOp::Traverse { .. } => true,
        LogicalOp::Project { input, .. }
        | LogicalOp::Filter { input, .. }
        | LogicalOp::VectorFilter { input, .. }
        | LogicalOp::EdgeVectorSearch { input, .. }
        | LogicalOp::VectorTopK { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Aggregate { input, .. } => contains_traverse(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            contains_traverse(left) || contains_traverse(right)
        }
        _ => false,
    }
}

/// Extract `(label, property)` from a vector expression like `n.embedding`.
/// Returns `None` for non-property expressions or when the property holder
/// is not a single-variable reference.
fn extract_vector_label_prop<'a>(
    vector_expr: &'a crate::plan::expr::Expr,
    plan: &'a LogicalOp,
) -> Option<(&'a str, &'a str)> {
    match vector_expr {
        crate::plan::expr::Expr::Property { base, key } => match base.as_ref() {
            crate::plan::expr::Expr::Variable(_) => {
                let label = extract_scan_label(plan)?;
                Some((label, key.as_str()))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Compute the push-down decision for a `VectorFilter` whose upstream input
/// contains a `Traverse`. Pulls per-index statistics via [`StorageStats`]
/// when available; falls back to the default crossover and selectivity
/// constants otherwise.
///
/// `enclosing_limit` is the LIMIT value of the enclosing ancestor (the
/// optimizer pass walks top-down and remembers Limit values it has seen
/// on the way down). `None` means no LIMIT in scope — falls back to
/// top_k = 100.
///
/// Estimation is approximate by design — the planner compares costs
/// ordinally, without histograms or per-shard fan-out. What is guaranteed
/// is that the rule fires and produces a deterministic decision; the
/// EXPLAIN-visible cost numbers may tighten over releases without breaking
/// the strategy contract.
fn compute_push_down_decision(
    vector_expr: &crate::plan::expr::Expr,
    input: &LogicalOp,
    condition: &ScoreCondition,
    enclosing_limit: Option<usize>,
    stats: Option<&dyn coordinode_core::graph::stats::StorageStats>,
) -> crate::planner::push_down::PushDownDecision {
    use crate::planner::push_down::{VectorIndexParams, select_push_down_strategy};

    // ── estimate |C| from the upstream traversal ──────────────────────
    //
    // Conservative default when stats are unavailable: 1000 candidates —
    // above both crossover ceilings (200/500) but below typical HNSW size.
    // This keeps the planner from defaulting to graph-first on huge
    // traversals when we have no information.
    let estimated_candidates = stats
        .and_then(|s| {
            // Use the label of the deepest NodeScan as a fan-out anchor.
            let label = extract_scan_label(input)?;
            s.node_count_for_label(label).map(|n| n as usize)
        })
        .unwrap_or(1_000);

    // ── per-index parameters ───────────────────────────────────────────
    let (label_opt, prop_opt) = extract_vector_label_prop(vector_expr, input)
        .map(|(l, p)| (Some(l), Some(p)))
        .unwrap_or((None, None));

    let index_size = stats
        .and_then(|s| match (label_opt, prop_opt) {
            (Some(l), Some(p)) => s.vector_index_size(l, p).map(|n| n as usize),
            _ => None,
        })
        .unwrap_or(estimated_candidates.saturating_mul(10).max(10_000));

    let index_dim = stats
        .and_then(|s| match (label_opt, prop_opt) {
            (Some(l), Some(p)) => s.vector_index_dim(l, p),
            _ => None,
        })
        .unwrap_or(128);

    let crossover = stats
        .and_then(|s| match (label_opt, prop_opt) {
            (Some(l), Some(p)) => s.vector_index_crossover(l, p),
            _ => None,
        })
        .unwrap_or(500); // arch default for node-typed indexes

    let index = VectorIndexParams {
        size: index_size,
        dim: index_dim,
        m: 16,
        ef_search: 200,
        crossover_threshold: crossover,
    };

    // ── vector selectivity heuristic ───────────────────────────────────
    //
    // For `vector_similarity(...) > 0.9`, low threshold means very few
    // matches; for `vector_distance(...) < 0.1`, similarly selective. The
    // current heuristic is intentionally simple — neutral 0.5 unless the
    // threshold is extreme; it does not read the index's distribution.
    let threshold = condition.estimated_threshold();
    let vector_selectivity = if condition.keeps_below() {
        // distance < threshold: lower threshold = fewer matches = lower selectivity
        (threshold * 0.5).clamp(0.001, 1.0)
    } else {
        // similarity > threshold: higher threshold = fewer matches = lower selectivity
        ((1.0 - threshold) * 0.5).clamp(0.001, 1.0)
    };

    // ── top-K from LIMIT (passed down from ancestor) ──────────────────
    //
    // The vector-first cost formula includes a `K × graph_verify_cost`
    // term. The optimizer pass walks top-down and remembers the LIMIT
    // value of any ancestor Limit operator it has crossed; that value
    // reaches us via `enclosing_limit`. If `None` (no LIMIT in scope or
    // it was an unevaluated parameter), we use 100 — large enough to
    // make vector_first non-trivially priced, small enough not to
    // dominate the cost comparison.
    let top_k = enclosing_limit.unwrap_or(100);

    select_push_down_strategy(estimated_candidates, index, vector_selectivity, top_k)
}

/// Extract a literal integer value from a `Limit { count }` expression
/// (only `LIMIT 25` style, not `LIMIT $n`). Returns `None` for
/// parameters or computed expressions — those fall through to the
/// default top_k in `compute_push_down_decision`.
fn extract_literal_limit(count: &crate::plan::expr::Expr) -> Option<usize> {
    match count {
        crate::plan::expr::Expr::Literal(coordinode_core::graph::types::Value::Int(n))
            if *n > 0 =>
        {
            Some(*n as usize)
        }
        _ => None,
    }
}

/// Planner pass implementing the **graph predicate push-down rule**.
///
/// Walks the plan tree bottom-up; for every `VectorFilter` whose upstream
/// input contains a `Traverse`, computes a
/// [`PushDownDecision`](crate::planner::push_down::PushDownDecision) and
/// annotates the operator. The decision picks one of three strategies
/// (graph-first / ACORN-filtered / vector-first) deterministically from
/// the cost model.
///
/// **Invariant** (contract-tested in `push_down_invariant_*` regression
/// tests): no plan emerging from this pass may contain a `VectorFilter`
/// directly preceded by `Traverse` with `push_down == None`.
///
/// Composes with the edge-vector-search rewrite (runs before, may rewrite
/// `VectorFilter` to `EdgeVectorSearch`) and [`annotate_vector_top_k`]
/// (runs in parallel, independent dimension).
pub fn optimize_push_down(
    op: LogicalOp,
    stats: Option<&dyn coordinode_core::graph::stats::StorageStats>,
) -> LogicalOp {
    optimize_push_down_with_limit(op, None, &|| stats)
}

/// [`optimize_push_down`] that asks `stats` for the statistics only when a
/// decision needs them, so a plan with no `VectorFilter` over a `Traverse`
/// (every write, most reads) never pays for computing them.
pub fn optimize_push_down_lazy<'s>(
    op: LogicalOp,
    stats: &dyn Fn() -> Option<&'s dyn coordinode_core::graph::stats::StorageStats>,
) -> LogicalOp {
    optimize_push_down_with_limit(op, None, stats)
}

/// `child` rewritten by `rewrite` in the box it already has, so a pass over
/// a plan allocates nothing for the operators it keeps.
fn rewrite_boxed(
    mut child: Box<LogicalOp>,
    rewrite: impl FnOnce(LogicalOp) -> LogicalOp,
) -> Box<LogicalOp> {
    let taken = std::mem::replace(&mut *child, LogicalOp::Empty);
    *child = rewrite(taken);
    child
}

/// Inner recursion that carries the enclosing LIMIT value top-down. When
/// a `Limit { count }` operator is visited, its literal value replaces
/// the enclosing value for all descendants — so a `VectorFilter` beneath
/// it sees the correct top-K for cost estimation.
fn optimize_push_down_with_limit<'s>(
    op: LogicalOp,
    enclosing_limit: Option<usize>,
    stats: &dyn Fn() -> Option<&'s dyn coordinode_core::graph::stats::StorageStats>,
) -> LogicalOp {
    match op {
        LogicalOp::VectorFilter {
            input,
            vector_expr,
            query_vector,
            function,
            condition,
            push_down,
        } => {
            // Recurse into input first so nested filters get a chance.
            let new_input = rewrite_boxed(input, |child| {
                optimize_push_down_with_limit(child, enclosing_limit, stats)
            });

            // If the input contains a Traverse and we don't already have a
            // decision, compute one. Preserve any pre-set decision (e.g.,
            // attached by a future cost-aware build pass).
            let decision = if push_down.is_some() {
                push_down
            } else if contains_traverse(&new_input) {
                Some(compute_push_down_decision(
                    &vector_expr,
                    &new_input,
                    &condition,
                    enclosing_limit,
                    stats(),
                ))
            } else {
                None
            };

            LogicalOp::VectorFilter {
                input: new_input,
                vector_expr,
                query_vector,
                function,
                condition,
                push_down: decision,
            }
        }

        // Limit refreshes the enclosing top-K for everything below it.
        LogicalOp::Limit { input, count } => {
            let new_limit = extract_literal_limit(&count).or(enclosing_limit);
            LogicalOp::Limit { input, count }
                .map_inputs(|child| optimize_push_down_with_limit(child, new_limit, stats))
        }

        // Other unary and binary operators propagate enclosing_limit
        // unchanged, each child rewritten in place.
        op @ (LogicalOp::Filter { .. }
        | LogicalOp::Project { .. }
        | LogicalOp::Sort { .. }
        | LogicalOp::Skip { .. }
        | LogicalOp::Aggregate { .. }
        | LogicalOp::CartesianProduct { .. }
        | LogicalOp::LeftOuterJoin { .. }) => {
            op.map_inputs(|child| optimize_push_down_with_limit(child, enclosing_limit, stats))
        }
        // Operators with no input or already terminal — pass through unchanged.
        other => other,
    }
}

/// Optimization pass: detect VectorFilter on edge variables after Traverse,
/// and rewrite to EdgeVectorSearch with the appropriate strategy.
///
/// Pattern detected:
///   VectorFilter { input: Traverse { edge_variable: Some(r), ... }, vector_expr: r.prop, ... }
///
/// When the vector expression references the edge variable of the input Traverse,
/// this is an edge vector query. The planner selects graph-first vs vector-first
/// based on estimated fan-out.
fn optimize_edge_vector_search(op: LogicalOp) -> LogicalOp {
    match op {
        LogicalOp::VectorFilter {
            input,
            vector_expr,
            query_vector,
            function,
            condition,
            push_down: _,
        } => {
            // First, recursively optimize children
            let input = Box::new(optimize_edge_vector_search(*input));

            // Check if input is a Traverse with an edge variable, and the vector_expr
            // references that edge variable (i.e., this is an edge vector filter).
            // Extract needed values before moving input.
            let edge_info = if let LogicalOp::Traverse {
                ref source,
                ref edge_types,
                ref edge_variable,
                ref target_variable,
                ..
            } = *input
            {
                edge_variable.as_ref().and_then(|ev| {
                    extract_variable_property(&vector_expr, ev).map(|prop| {
                        (
                            source.clone(),
                            edge_types.first().cloned().unwrap_or_default(),
                            ev.clone(),
                            target_variable.clone(),
                            prop,
                        )
                    })
                })
            } else {
                None
            };

            if let Some((source_var, edge_type, edge_var, target_var, prop)) = edge_info {
                // This is an edge vector query. Select strategy.
                // Default fan-out estimate: 200 (average node degree).
                // In future, this will use schema statistics.
                let default_fan_out = 200.0;

                // Vector selectivity approximation from threshold:
                // For distance < T: selectivity ≈ T (most distance thresholds are 0.0-1.0)
                // For similarity > T: selectivity ≈ 1.0 - T
                let threshold = condition.estimated_threshold();
                let selectivity = if condition.keeps_below() {
                    threshold.clamp(0.01, 1.0)
                } else {
                    (1.0 - threshold).clamp(0.01, 1.0)
                };

                let strategy =
                    super::logical::select_edge_vector_strategy(default_fan_out, selectivity);

                return LogicalOp::EdgeVectorSearch {
                    input,
                    edge_type,
                    vector_property: prop,
                    vector_expr,
                    query_vector,
                    function,
                    condition,
                    source_variable: source_var,
                    target_variable: target_var,
                    edge_variable: Some(edge_var),
                    strategy,
                };
            }

            // Not an edge vector pattern — keep as VectorFilter
            LogicalOp::VectorFilter {
                input,
                vector_expr,
                query_vector,
                function,
                condition,
                push_down: None,
            }
        }

        // Recursively optimize all operator children
        LogicalOp::Filter { input, predicate } => LogicalOp::Filter {
            input: Box::new(optimize_edge_vector_search(*input)),
            predicate,
        },
        LogicalOp::Project {
            input,
            items,
            distinct,
            asked_revisions,
        } => LogicalOp::Project {
            input: Box::new(optimize_edge_vector_search(*input)),
            items,
            distinct,
            asked_revisions,
        },
        LogicalOp::Aggregate {
            input,
            group_by,
            aggregates,
            kinds,
        } => LogicalOp::Aggregate {
            input: Box::new(optimize_edge_vector_search(*input)),
            group_by,
            aggregates,
            kinds,
        },
        LogicalOp::Sort { input, items } => LogicalOp::Sort {
            input: Box::new(optimize_edge_vector_search(*input)),
            items,
        },
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(optimize_edge_vector_search(*input)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(optimize_edge_vector_search(*input)),
            count,
        },
        LogicalOp::Traverse {
            input,
            source,
            edge_types,
            direction,
            target_variable,
            target_labels,
            length,
            edge_variable,
            target_filters,
            edge_filters,
            temporal_filter,
            path_variable,
            repeat_guard,
        } => LogicalOp::Traverse {
            input: Box::new(optimize_edge_vector_search(*input)),
            source,
            edge_types,
            direction,
            target_variable,
            target_labels,
            length,
            edge_variable,
            target_filters,
            edge_filters,
            temporal_filter,
            path_variable,
            repeat_guard,
        },
        LogicalOp::TextFilter {
            input,
            text_expr,
            label,
            query,
            language,
            score_column,
        } => LogicalOp::TextFilter {
            input: Box::new(optimize_edge_vector_search(*input)),
            text_expr,
            label,
            query,
            language,
            score_column,
        },
        LogicalOp::EncryptedFilter {
            input,
            field_expr,
            token_expr,
        } => LogicalOp::EncryptedFilter {
            input: Box::new(optimize_edge_vector_search(*input)),
            field_expr,
            token_expr,
        },
        LogicalOp::CartesianProduct { left, right } => LogicalOp::CartesianProduct {
            left: Box::new(optimize_edge_vector_search(*left)),
            right: Box::new(optimize_edge_vector_search(*right)),
        },
        LogicalOp::LeftOuterJoin { left, right } => LogicalOp::LeftOuterJoin {
            left: Box::new(optimize_edge_vector_search(*left)),
            right: Box::new(optimize_edge_vector_search(*right)),
        },

        // Leaf nodes and ops that don't contain VectorFilter — return as-is
        other => other,
    }
}

/// Optimization pass: detect `Sort(vector_distance) + Limit(K)` patterns and
/// rewrite to `LogicalOp::VectorTopK` for HNSW-accelerated top-K search.
///
/// Detects two shapes:
///
/// **Pattern A (direct function call in ORDER BY):**
/// ```text
/// Limit(k) { Sort([SortItem { expr: vector_distance(n.prop, q), asc: true }]) { X } }
///   → VectorTopK(k, fn, vector_expr=n.prop, query_vector=q, input: X)
/// ```
///
/// **Pattern B (alias via Project, from `WITH` clause):**
/// ```text
/// Limit(k) {
///   Sort([SortItem { expr: Variable("d"), asc: true }]) {
///     Project([..., vector_distance(n.prop, q) AS d]) { X }
///   }
/// }
///   → VectorTopK(k, fn, vector_expr=n.prop, query_vector=q, distance_alias=Some("d"), input: X)
/// ```
///
/// The rewrite unwraps the inner `Project` when its only computation is the
/// vector_distance expression bound to the alias. Other projected columns are
/// preserved by leaving the outer `Project` (if any) untouched.
///
/// `vector_similarity`/`vector_dot` use DESC ordering (higher is better), so
/// we detect `ascending: false` for those.
fn optimize_vector_top_k(op: LogicalOp) -> LogicalOp {
    // Walk the tree bottom-up: recurse into children first, then try to rewrite
    // the current node.
    let op = descend_optimize_top_k(op);
    rewrite_top_k_at_root(op)
}

fn descend_optimize_top_k(op: LogicalOp) -> LogicalOp {
    match op {
        LogicalOp::Filter { input, predicate } => LogicalOp::Filter {
            input: Box::new(optimize_vector_top_k(*input)),
            predicate,
        },
        LogicalOp::Project {
            input,
            items,
            distinct,
            asked_revisions,
        } => LogicalOp::Project {
            input: Box::new(optimize_vector_top_k(*input)),
            items,
            distinct,
            asked_revisions,
        },
        LogicalOp::Aggregate {
            input,
            group_by,
            aggregates,
            kinds,
        } => LogicalOp::Aggregate {
            input: Box::new(optimize_vector_top_k(*input)),
            group_by,
            aggregates,
            kinds,
        },
        LogicalOp::Sort { input, items } => LogicalOp::Sort {
            input: Box::new(optimize_vector_top_k(*input)),
            items,
        },
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(optimize_vector_top_k(*input)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(optimize_vector_top_k(*input)),
            count,
        },
        LogicalOp::Unwind {
            input,
            expr,
            variable,
            elements,
            unread_above,
            asked_revisions,
        } => LogicalOp::Unwind {
            input: Box::new(optimize_vector_top_k(*input)),
            expr,
            variable,
            elements,
            unread_above,
            asked_revisions,
        },
        LogicalOp::ProcedureCall {
            input,
            procedure,
            args,
            yields,
            filter,
            standalone,
        } => LogicalOp::ProcedureCall {
            input: Box::new(optimize_vector_top_k(*input)),
            procedure,
            args,
            yields,
            filter,
            standalone,
        },
        LogicalOp::CartesianProduct { left, right } => LogicalOp::CartesianProduct {
            left: Box::new(optimize_vector_top_k(*left)),
            right: Box::new(optimize_vector_top_k(*right)),
        },
        LogicalOp::LeftOuterJoin { left, right } => LogicalOp::LeftOuterJoin {
            left: Box::new(optimize_vector_top_k(*left)),
            right: Box::new(optimize_vector_top_k(*right)),
        },
        // Write/DDL/leaf ops: no children to optimize
        other => other,
    }
}

/// Attempt to rewrite a `Limit { Sort { ... } }` subtree into `VectorTopK`.
///
/// Returns the input unchanged when the pattern does not match.
fn rewrite_top_k_at_root(op: LogicalOp) -> LogicalOp {
    // Match: Limit { count: int literal, input: Sort { single item, ASC, ... } }
    let LogicalOp::Limit {
        input: limit_input,
        count,
    } = op
    else {
        return op;
    };

    // k must be a non-negative integer literal.
    let k = match &count {
        crate::plan::expr::Expr::Literal(Value::Int(n)) if *n >= 0 => *n as usize,
        _ => {
            return LogicalOp::Limit {
                input: limit_input,
                count,
            };
        }
    };

    // A projection over a sort whose key it does not return (ORDER BY reads
    // a variable before the projection): the top k is taken below it, as a
    // per-row projection keeps the rows and their order.
    if let LogicalOp::Project {
        input: projected,
        items,
        distinct: false,
        asked_revisions,
    } = *limit_input
    {
        if !matches!(projected.as_ref(), LogicalOp::Sort { .. }) {
            return LogicalOp::Limit {
                input: Box::new(LogicalOp::Project {
                    input: projected,
                    items,
                    distinct: false,
                    asked_revisions,
                }),
                count,
            };
        }
        return match rewrite_top_k_at_root(LogicalOp::Limit {
            input: projected,
            count,
        }) {
            LogicalOp::Limit { input, count } => LogicalOp::Limit {
                input: Box::new(LogicalOp::Project {
                    input,
                    items,
                    distinct: false,
                    asked_revisions,
                }),
                count,
            },
            top_k => LogicalOp::Project {
                input: Box::new(top_k),
                items,
                distinct: false,
                asked_revisions,
            },
        };
    }

    // Inner must be Sort with exactly one item.
    let inner_sort = match *limit_input {
        LogicalOp::Sort { input, items } if items.len() == 1 => (input, items),
        other => {
            return LogicalOp::Limit {
                input: Box::new(other),
                count,
            };
        }
    };
    let (sort_input, mut sort_items) = inner_sort;
    let sort_item = sort_items.remove(0);

    // Try Pattern A: the sort expression is a direct vector_distance call.
    if let Some((vector_expr, query_vector, function)) = match_vector_distance_call(&sort_item.expr)
    {
        // Ascending for distance/manhattan, descending for similarity/dot_product.
        if !is_valid_direction(&function, sort_item.ascending) {
            return limit_over_sort(sort_input, sort_item, count);
        }

        // Pattern A correctness check: when Sort.input is a Project that does NOT
        // carry through the vector variable as a full node reference, VectorTopK
        // would see a row missing `n.embedding` and produce an empty result. The
        // unoptimized Sort path, by contrast, computes vector_distance via the
        // original row which is still valid. Fall back to Sort+Limit in this case.
        //
        // This happens for: `MATCH (n) RETURN n.name ORDER BY vector_distance(n.emb,...) LIMIT K`
        // — Project drops `n.embedding`, so VectorTopK input rows don't have it.
        if let LogicalOp::Project { items, .. } = sort_input.as_ref()
            && !project_preserves_vector_expr(&vector_expr, items)
        {
            return limit_over_sort(sort_input, sort_item, count);
        }

        return LogicalOp::VectorTopK {
            input: sort_input,
            vector_expr,
            query_vector,
            function,
            k,
            distance_alias: None,
            hnsw_index: None,
            predicate: None,
        };
    }

    // Pattern A2: the sort expression is a direct maxsim_score call.
    // ColBERT-style late-interaction: DESC order always (higher score wins).
    if let Some((doc_expr, query_expr)) = match_maxsim_score_call(&sort_item.expr) {
        if sort_item.ascending {
            // ASC would mean "lowest similarity first" which is never the
            // intent for late-interaction retrieval. Fall back to the
            // generic Sort + Limit so the user's literal request stands.
            return limit_over_sort(sort_input, sort_item, count);
        }
        // Correctness check: when Sort.input is a Project that does NOT
        // carry through the variable bound to the doc property, MaxSimTopK
        // would see rows missing the multi-vector and score zero. The
        // generic Sort + Limit path computes against the original row
        // which still binds the variable. Fall back in that case.
        if let LogicalOp::Project { items, .. } = sort_input.as_ref()
            && !project_preserves_vector_expr(&doc_expr, items)
        {
            return limit_over_sort(sort_input, sort_item, count);
        }
        return LogicalOp::MaxSimTopK {
            input: sort_input,
            doc_expr,
            query_expr,
            k,
            score_alias: None,
        };
    }

    // Pattern B: sort expr is a variable reference to an alias defined in
    // the inner Project.
    if let crate::plan::expr::Expr::Variable(alias) = &sort_item.expr {
        return match top_k_by_alias(*sort_input, alias, sort_item.ascending, k) {
            Ok(top_k) => top_k,
            Err(sort_input) => limit_over_sort(sort_input, sort_item, count),
        };
    }

    // Neither pattern matched: rebuild the original tree
    limit_over_sort(sort_input, sort_item, count)
}

/// The first `k` rows of `input` by the vector distance it projects as
/// `alias`, or `input` back when it projects no such distance, the order is
/// not the one its metric ranks by, or only distinct rows are kept: the first
/// `k` of those may come from more than `k` rows.
fn top_k_by_alias(
    input: LogicalOp,
    alias: &str,
    ascending: bool,
    k: usize,
) -> Result<LogicalOp, Box<LogicalOp>> {
    let LogicalOp::Project {
        input: proj_input,
        mut items,
        distinct: false,
        asked_revisions,
    } = input
    else {
        return Err(Box::new(input));
    };
    // A distance the rows were grouped by is computed below the grouping,
    // from vectors its rows no longer have.
    let ranked = items
        .iter()
        .position(|it| it.alias.as_deref() == Some(alias) && it.slot.is_none())
        .and_then(|idx| Some((idx, match_vector_distance_call(&items[idx].expr)?)))
        .filter(|(_, (_, _, function))| is_valid_direction(function, ascending))
        .and_then(|(idx, call)| {
            // VectorTopK adds the distance to the rows the items then read, in
            // a column apart from what these bind. A `*` passes it on, which
            // only the alias itself may be.
            let mut columns = GroupColumns(collect_op_variables(&proj_input));
            items.iter().for_each(|item| columns.keep_read(&item.expr));
            let column = columns.give(alias);
            let star = items
                .iter()
                .any(|item| matches!(item.expr, crate::plan::expr::Expr::Star));
            (column == alias || !star).then_some((idx, call, column))
        });
    let Some((idx, (vector_expr, query_vector, function), column)) = ranked else {
        return Err(Box::new(LogicalOp::Project {
            input: proj_input,
            items,
            distinct: false,
            asked_revisions,
        }));
    };

    items[idx].slot = Some(column.clone());
    Ok(LogicalOp::Project {
        input: Box::new(LogicalOp::VectorTopK {
            input: proj_input,
            vector_expr,
            query_vector,
            function,
            k,
            distance_alias: Some(column),
            hnsw_index: None,
            predicate: None,
        }),
        items,
        distinct: false,
        asked_revisions,
    })
}

/// Check whether a Project's items preserve the variable referenced by `vector_expr`.
///
/// `vector_expr` is expected to be `Variable(var).property`. A Project preserves it if:
/// - One of its items is `Expr::Star` (pass-through), OR
/// - One of its items is `Expr::Variable(var)` without alias rename (full node ref), OR
/// - One of its items is the exact same PropertyAccess `var.property`
///
/// When true, VectorTopK can run over the Project's output rows.
/// When false, VectorTopK would see a row missing the vector column — fall back.
fn project_preserves_vector_expr(
    vector_expr: &crate::plan::expr::Expr,
    items: &[ProjectItem],
) -> bool {
    use crate::plan::expr::Expr as PExpr;
    let PExpr::Property {
        base: inner,
        key: property,
    } = vector_expr
    else {
        return false;
    };
    let PExpr::Variable(var_name) = inner.as_ref() else {
        return false;
    };

    for item in items {
        match &item.expr {
            PExpr::Star => return true,
            PExpr::Variable(v)
                if v == var_name
                    // Only a passthrough if the alias is either None or same as var.
                    // An aliased variable (`n AS m`) would rename the row key.
                    && (item.alias.is_none() || item.alias.as_ref() == Some(v)) =>
            {
                return true;
            }
            PExpr::Property {
                base: item_inner,
                key: item_prop,
            } => {
                if let PExpr::Variable(item_var) = item_inner.as_ref()
                    && item_var == var_name
                    && item_prop == property
                    && item.alias.is_none()
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Whether `expr` has one value for every row: it reads no variable, runs no
/// subquery and calls no function, any of which may answer each row anew.
fn is_one_for_every_row(expr: &crate::plan::expr::Expr) -> bool {
    use crate::plan::expr::{Expr as PExpr, ExprChildRef};
    if matches!(expr, PExpr::Variable(_) | PExpr::Star | PExpr::Call { .. }) {
        return false;
    }
    let each = expr.try_for_each_child(&mut |child| match child {
        ExprChildRef::Expr(child) if is_one_for_every_row(child) => Ok(()),
        ExprChildRef::Expr(_) | ExprChildRef::Plan(_) => Err(()),
    });
    each.is_ok()
}

/// Match `vector_distance(<vector_expr>, <query_vector>)` function call, its
/// query one for every row: a ranking compares all of them to one vector.
/// Returns `(vector_expr, query_vector, function_name)` if matched.
fn match_vector_distance_call(
    expr: &crate::plan::expr::Expr,
) -> Option<(crate::plan::expr::Expr, crate::plan::expr::Expr, String)> {
    if let crate::plan::expr::Expr::Call { name, args, .. } = expr
        && matches!(
            name.as_str(),
            "vector_distance" | "vector_similarity" | "vector_dot" | "vector_manhattan"
        )
        && let [vector, query] = args.as_slice()
        && is_one_for_every_row(query)
    {
        return Some((vector.clone(), query.clone(), name.clone()));
    }
    None
}

/// Match a `maxsim_score(doc_expr, query_expr)` call shape used by the
/// MaxSimTopK rewrite, its query one for every row. Returns
/// `(doc_expr, query_expr)` when the call matches; otherwise `None`.
fn match_maxsim_score_call(
    expr: &crate::plan::expr::Expr,
) -> Option<(crate::plan::expr::Expr, crate::plan::expr::Expr)> {
    if let crate::plan::expr::Expr::Call { name, args, .. } = expr
        && name == "maxsim_score"
        && let [doc, query] = args.as_slice()
        && is_one_for_every_row(query)
    {
        return Some((doc.clone(), query.clone()));
    }
    None
}

/// Validate that the ORDER BY direction matches the metric semantics.
///
/// - `vector_distance`, `vector_manhattan`: lower is better → ASC is valid
/// - `vector_similarity`, `vector_dot`: higher is better → DESC is valid
fn is_valid_direction(function: &str, ascending: bool) -> bool {
    match function {
        "vector_distance" | "vector_manhattan" => ascending,
        "vector_similarity" | "vector_dot" => !ascending,
        _ => false,
    }
}

/// Rebuild a `Limit { Sort { ... } }` subtree (used when optimization was rejected).
fn limit_over_sort(
    sort_input: Box<LogicalOp>,
    sort_item: crate::plan::SortItem,
    count: crate::plan::expr::Expr,
) -> LogicalOp {
    LogicalOp::Limit {
        input: Box::new(LogicalOp::Sort {
            input: sort_input,
            items: vec![sort_item],
        }),
        count,
    }
}

/// Extract the property name if `expr` is `variable.property`.
fn extract_variable_property(expr: &crate::plan::expr::Expr, variable: &str) -> Option<String> {
    if let crate::plan::expr::Expr::Property { base, key } = expr
        && let crate::plan::expr::Expr::Variable(var) = base.as_ref()
        && var == variable
    {
        return Some(key.clone());
    }
    None
}

/// Add the patterns of a MATCH and its WHERE to `current`, the plan of the
/// clauses before it. `around` names what the rows it is later joined to bind.
///
/// Each pattern is walked on from the plan so far when that binds a node of
/// it, and found by itself, from a node bound here or `around` if it names
/// one, when not.
fn build_match_op(
    mut current: Option<LogicalOp>,
    around: &[String],
    mc: &MatchClause,
) -> Result<LogicalOp, PlanError> {
    let mut conditions = mc.where_clause.as_ref().map_or_else(Vec::new, flatten_and);
    let follows = current.is_some();
    let known = [
        around,
        &current.as_ref().map_or_else(Vec::new, collect_op_variables),
    ]
    .concat();
    let (patterns, routes) = defer_subqueries(&mc.patterns, &known, &mut conditions);
    let clause_binds = collect_pattern_variables(&patterns);
    for (place, pattern) in patterns.iter().enumerate() {
        let route_of = |step: usize| {
            let mut own = routes.iter().filter(|route| route.pattern == place);
            own.find(|route| route.step == step)
                .map(|route| route.name.clone())
        };
        let here = current.as_ref().map_or_else(Vec::new, collect_op_variables);
        if walks_on_from(pattern, &here) {
            let names_bound = |element: &PatternElement| {
                matches!(element, PatternElement::Node(np)
                    if np.variable.as_ref().is_some_and(|v| here.contains(v)))
            };
            if pattern.shortest_path {
                if pattern.elements.iter().any(names_bound) {
                    current = Some(build_shortest_path(pattern, current, &here)?);
                    continue;
                }
            } else if let Some(at) = bound_start(pattern, &here, &conditions) {
                current = Some(build_pattern_chain(pattern, at, current, &route_of)?);
                continue;
            }
        }
        let bound = [around, &here].concat();
        let start = bound_start(pattern, &bound, &conditions).unwrap_or(0);
        let mut found = build_pattern_scan(pattern, start, &route_of)?;
        // What a condition asks of this pattern alone is asked before its
        // rows join the others.
        if follows {
            let named = collect_pattern_variables(std::slice::from_ref(pattern));
            let (own, others) = conditions.into_iter().partition::<Vec<_>, _>(|condition| {
                let read = collect_expr_variables(condition);
                // A subquery may read what another pattern of the clause binds,
                // beside which it can only be asked once both are found.
                let elsewhere = |name: &str| {
                    clause_binds.iter().any(|v| v == name)
                        && !named.iter().any(|v| v == name)
                        && !here.iter().any(|v| v == name)
                };
                !read.is_empty()
                    && read.iter().all(|v| named.contains(v))
                    && subquery_reads(condition, elsewhere).is_none()
            });
            conditions = others;
            if !own.is_empty() {
                found = apply_compound_where(&conjoin_predicates(own), found)?;
            }
        }
        current = Some(beside(current, found));
    }
    let plan = current.filter(|_| !patterns.is_empty());
    let plan = plan.ok_or(PlanError::EmptyPattern)?;
    // Decomposed into a VectorFilter, TextFilter, Filter pipeline.
    if conditions.is_empty() {
        return Ok(plan);
    }
    apply_compound_where(&conjoin_predicates(conditions), plan)
}

/// The scan that finds the nodes `np` describes.
fn build_node_scan(np: &NodePattern) -> Result<LogicalOp, PlanError> {
    Ok(LogicalOp::NodeScan {
        variable: np.variable.clone().unwrap_or_default(),
        labels: np.labels.clone(),
        property_filters: lower_property_filters(&np.properties)?,
    })
}

/// Build a single-pair shortest-path plan from `p = shortestPath((a)-[*]->(b))`.
///
/// The search runs between the endpoints of each row of `current`. One its
/// rows bind already, by a name in `bound` the pattern says nothing more of,
/// is taken from them; any other is scanned, carrying its inline label and
/// property filters, and joined to them. The path is bound to the named-path
/// variable.
fn build_shortest_path(
    pattern: &Pattern,
    current: Option<LogicalOp>,
    bound: &[String],
) -> Result<LogicalOp, PlanError> {
    // Capped at the engine's hop ceiling; the executor clamps again to be safe.
    const SHORTEST_PATH_DEFAULT_MAX_HOPS: u64 = 10;

    let (src_np, rel, tgt_np) = match pattern.elements.as_slice() {
        [
            PatternElement::Node(a),
            PatternElement::Relationship(r),
            PatternElement::Node(b),
        ] => (a, r, b),
        _ => {
            return Err(PlanError::ShortestPathShape(
                "expects a single relationship between two nodes, e.g. \
                 shortestPath((a)-[:KNOWS*]->(b))"
                    .to_string(),
            ));
        }
    };

    let source = src_np
        .variable
        .clone()
        .ok_or_else(|| PlanError::ShortestPathShape("source node must be named".to_string()))?;
    let target = tgt_np
        .variable
        .clone()
        .ok_or_else(|| PlanError::ShortestPathShape("target node must be named".to_string()))?;
    let path_variable = pattern.path_variable.clone().ok_or_else(|| {
        PlanError::ShortestPathShape(
            "must be assigned to a path variable, e.g. p = shortestPath(...)".to_string(),
        )
    })?;

    let endpoint = |plan: Option<LogicalOp>, np: &NodePattern| match plan {
        Some(plan) if is_bare(np) && np.variable.as_ref().is_some_and(|v| bound.contains(v)) => {
            Ok(plan)
        }
        plan => Ok::<_, PlanError>(beside(plan, build_node_scan(np)?)),
    };
    let from_source = endpoint(current, src_np)?;
    let input = endpoint(Some(from_source), tgt_np)?;

    let max_depth = rel
        .length
        .and_then(|l| l.max)
        .unwrap_or(SHORTEST_PATH_DEFAULT_MAX_HOPS);

    Ok(LogicalOp::ShortestPath {
        input: Box::new(input),
        source,
        target,
        edge_types: rel.rel_types.clone(),
        direction: lower_direction(rel.direction),
        max_depth,
        path_variable,
    })
}

/// Build the plan that finds `pattern` by itself, walked from its element
/// `at`, a node. `route_of` is as [`build_pattern_chain`] has it.
fn build_pattern_scan(
    pattern: &Pattern,
    at: usize,
    route_of: &dyn Fn(usize) -> Option<String>,
) -> Result<LogicalOp, PlanError> {
    if pattern.elements.is_empty() {
        return Err(PlanError::EmptyPattern);
    }
    if pattern.shortest_path {
        return build_shortest_path(pattern, None, &[]);
    }
    build_pattern_chain(pattern, at, None, route_of)
}

/// Whether `np` says no more of a node than its name.
fn is_bare(np: &NodePattern) -> bool {
    np.labels.is_empty() && np.properties.is_empty()
}

/// Build the walk of `pattern` from its element `at`, a node: a Traverse for
/// each relationship after it, then for each before it, crossed the other way.
///
/// The rows of `base` bind the node already. One the pattern says more of is
/// read again and joined to them by its name.
///
/// `route_of` names the path of the relationship at a place of the pattern,
/// when a condition asks of it.
fn build_pattern_chain(
    pattern: &Pattern,
    at: usize,
    base: Option<LogicalOp>,
    route_of: &dyn Fn(usize) -> Option<String>,
) -> Result<LogicalOp, PlanError> {
    let (before, rest) = pattern.elements.split_at(at);
    let Some((PatternElement::Node(start), after)) = rest.split_first() else {
        return Err(PlanError::UnsupportedPattern);
    };
    let mut current = match base {
        Some(input) if is_bare(start) => input,
        base => beside(base, build_node_scan(start)?),
    };

    // Every step, as it is walked: its relationship under the place it is
    // written at, and the node it leads to.
    let mut steps = Vec::with_capacity(pattern.elements.len() / 2);
    for (n, step) in after.chunks(2).enumerate() {
        let [
            PatternElement::Relationship(rel),
            PatternElement::Node(target),
        ] = step
        else {
            return Err(PlanError::UnsupportedPattern);
        };
        steps.push(((before.len() / 2 + n, rel), target));
    }
    let forward = steps.len();
    for (n, step) in before.chunks(2).enumerate().rev() {
        let [
            PatternElement::Node(target),
            PatternElement::Relationship(rel),
        ] = step
        else {
            return Err(PlanError::UnsupportedPattern);
        };
        steps.push(((n, rel), target));
    }
    let written: Vec<_> = steps.iter().map(|(written, _)| *written).collect();
    let mut steps = steps.into_iter().zip(repeat_guards(&written));

    let mut source = start.variable.as_ref();
    for (((place, rel), target), guard) in steps.by_ref().take(forward) {
        let step = (rel, lower_direction(rel.direction), guard);
        current = build_step(current, source, step, target, route_of(place))?;
        source = target.variable.as_ref();
    }
    source = start.variable.as_ref();
    for (((place, rel), target), guard) in steps {
        let backward = match rel.direction {
            Direction::Outgoing => Direction::Incoming,
            Direction::Incoming => Direction::Outgoing,
            Direction::Both => Direction::Both,
        };
        let step = (rel, lower_direction(backward), guard);
        current = build_step(current, source, step, target, route_of(place))?;
        source = target.variable.as_ref();
    }

    // Named path on a single-relationship pattern (`p = (a)-[:R*]->(b)` or a
    // one-hop `p = (a)-[:R]->(b)`): bind the route on the lone Traverse so the
    // executor reconstructs it. Multi-relationship linear named paths are not
    // yet projected (the path would have to span multiple Traverse ops). A
    // route the planner asks something of is named so already.
    if let Some(pv) = &pattern.path_variable
        && pattern.elements.len() == 3
        && let LogicalOp::Traverse { path_variable, .. } = &mut current
    {
        *path_variable = Some(pv.clone());
    }
    Ok(current)
}

/// One step of a walk: from the node `source` names across `rel`, in the
/// direction given, to `target`; its path is bound to `route`.
fn build_step(
    input: LogicalOp,
    source: Option<&String>,
    (rel, direction, repeat_guard): (&RelationshipPattern, crate::plan::Direction, RepeatGuard),
    target: &NodePattern,
    route: Option<String>,
) -> Result<LogicalOp, PlanError> {
    Ok(LogicalOp::Traverse {
        input: Box::new(input),
        source: source.cloned().unwrap_or_default(),
        edge_types: rel.rel_types.clone(),
        direction,
        target_variable: target.variable.clone().unwrap_or_default(),
        target_labels: target.labels.clone(),
        length: rel.length.map(lower_length_bound),
        edge_variable: rel.variable.clone(),
        target_filters: lower_property_filters(&target.properties)?,
        edge_filters: lower_property_filters(&rel.properties)?,
        temporal_filter: None,
        path_variable: route,
        repeat_guard,
    })
}

/// The columns of the rows an aggregation makes, each given to one key or
/// aggregate. Only the projection above reads them.
#[derive(Default)]
struct GroupColumns(Vec<String>);

impl GroupColumns {
    /// Takes the columns `key` keeps, when it is one that names them.
    fn keep(&mut self, key: &crate::plan::expr::Expr) {
        use crate::plan::expr::Expr as PExpr;
        match key {
            PExpr::Variable(name) => self.0.push(name.clone()),
            PExpr::Property { base, key } => {
                if let PExpr::Variable(name) = base.as_ref() {
                    self.0.push(format!("{name}.{key}"));
                }
            }
            _ => {}
        }
    }

    /// Takes the names `expr` reads of its row.
    fn keep_read(&mut self, expr: &crate::plan::expr::Expr) {
        use crate::plan::expr::{Expr as PExpr, ExprChildRef};
        if let PExpr::Variable(name) = expr {
            self.0.push(name.clone());
        }
        let walked = expr.try_for_each_child(&mut |child| {
            if let ExprChildRef::Expr(child) = child {
                self.keep_read(child);
            }
            Ok::<_, core::convert::Infallible>(())
        });
        match walked {
            Ok(()) => {}
        }
    }

    /// A column for what is `wanted` as one: that name, or, where another
    /// column has it, the first free one with underscores before it. An entity's columns
    /// are under its name, so a name below or above another is not free.
    fn give(&mut self, wanted: &str) -> String {
        let within = |name: &str, of: &str| {
            name.strip_prefix(of)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        };
        let mut name = wanted.to_owned();
        while self
            .0
            .iter()
            .any(|taken| within(taken, &name) || within(&name, taken))
        {
            crate::plan::names::set_apart(&mut name);
        }
        self.0.push(name.clone());
        name
    }
}

/// The aggregate a call of `function`, written `name`, computes into `column`.
fn aggregate_item(
    function: AggregateFn,
    name: &str,
    args: &[Expr],
    distinct: bool,
    column: String,
) -> Result<AggregateItem, PlanError> {
    let (arg, percentile) = match (function, args) {
        (AggregateFn::Count, [rows @ Expr::Star]) => (rows, None),
        (_, [arg, rest @ ..]) if args.len() == function.arity() && *arg != Expr::Star => {
            (arg, rest.first())
        }
        _ => {
            return Err(PlanError::AggregateArity {
                function: name.to_owned(),
                takes: function.arity(),
                got: args.iter().filter(|arg| **arg != Expr::Star).count(),
            });
        }
    };
    let arg = super::lower_expr(arg)?;
    let percentile_expr = percentile
        .map(|percentile| percentile_argument(name, percentile))
        .transpose()?;
    Ok(AggregateItem {
        function: name.to_owned(),
        arg,
        distinct,
        alias: Some(column),
        percentile_expr,
    })
}

/// The percentile given to `function`: a numeric literal, or a parameter,
/// whose value is known only as the query runs. It is one for the whole
/// group, so nothing that reads a row can say it.
fn percentile_argument(
    function: &str,
    argument: &Expr,
) -> Result<crate::plan::expr::Expr, PlanError> {
    use crate::plan::expr::{Expr as PExpr, UnOp};
    let lowered = super::lower_expr(argument)?;
    let negated = match &lowered {
        PExpr::Literal(Value::Int(_) | Value::Float(_)) | PExpr::Parameter(_) => {
            return Ok(lowered);
        }
        PExpr::Unary {
            op: UnOp::Neg,
            operand,
        } => match operand.as_ref() {
            PExpr::Literal(Value::Int(n)) => Some(-(*n as f64)),
            PExpr::Literal(Value::Float(f)) => Some(-f),
            _ => None,
        },
        _ => None,
    };
    match negated {
        Some(number) => Ok(PExpr::Literal(Value::Float(number))),
        None => Err(PlanError::PercentileShape {
            function: function.to_owned(),
        }),
    }
}

/// Build the items of a RETURN or a WITH into Project, over an Aggregate when
/// one of them aggregates.
fn build_projection(
    input: LogicalOp,
    items: &[ReturnItem],
    distinct: bool,
) -> Result<LogicalOp, PlanError> {
    if !items.iter().any(|item| is_aggregate_expr(&item.expr)) {
        let items = items
            .iter()
            .map(|item| {
                Ok(ProjectItem {
                    expr: super::lower_expr(&item.expr)?,
                    alias: item.alias.clone(),
                    kinds: None,
                    slot: None,
                })
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        return Ok(LogicalOp::Project {
            input: Box::new(input),
            items,
            distinct,
            asked_revisions: None,
        });
    }

    // Every item that does not aggregate is a key. Those that keep their
    // columns come first: the others are named apart from them.
    let mut columns = GroupColumns::default();
    let mut group_by = Vec::new();
    for item in items.iter().filter(|item| !is_aggregate_expr(&item.expr)) {
        let expr = super::lower_expr(&item.expr)?;
        columns.keep(&expr);
        group_by.push(GroupKey { expr, column: None });
    }
    let mut keys = group_by.iter_mut();
    let mut aggregates = Vec::new();
    let mut projected = Vec::with_capacity(items.len());
    for item in items {
        if let Expr::FunctionCall {
            name,
            args,
            distinct,
        } = &item.expr
            && let Some(function) = AggregateFn::resolve(name)
        {
            let named = item.alias.as_ref().unwrap_or(name);
            let column = columns.give(named);
            projected.push(ProjectItem {
                expr: crate::plan::expr::Expr::Variable(column.clone()),
                alias: match column == *named {
                    true => item.alias.clone(),
                    false => Some(named.clone()),
                },
                kinds: None,
                slot: None,
            });
            aggregates.push(aggregate_item(function, name, args, *distinct, column)?);
        } else if let Some(key) = keys.next() {
            if !key.expr.names_a_column() && key.expr != crate::plan::expr::Expr::Star {
                key.column = Some(columns.give(item.alias.as_deref().unwrap_or("key")));
            }
            projected.push(ProjectItem {
                expr: key.expr.clone(),
                alias: item.alias.clone(),
                kinds: None,
                slot: key.column.clone(),
            });
        }
    }

    Ok(LogicalOp::Project {
        input: Box::new(LogicalOp::Aggregate {
            input: Box::new(input),
            group_by,
            aggregates,
            kinds: Vec::new(),
        }),
        items: projected,
        distinct,
        asked_revisions: None,
    })
}

/// Build a RETURN clause.
fn build_return_op(input: LogicalOp, rc: &ReturnClause) -> Result<LogicalOp, PlanError> {
    build_projection(input, &rc.items, rc.distinct)
}

/// Order the rows of `input` by `items`.
///
/// After a projection, ORDER BY sees the projection's columns and, unless
/// the projection is DISTINCT or aggregates, every variable in scope before
/// it (openCypher). A projection drops what it does not return, so a key
/// reading such a variable is evaluated below the projection, with the
/// projection's aliases replaced by the expressions they name; the
/// projection then runs over the ordered rows. Keys the projection's
/// columns answer keep the order above it.
fn build_order_by(
    input: LogicalOp,
    items: Vec<crate::plan::SortItem>,
) -> Result<LogicalOp, PlanError> {
    let LogicalOp::Project {
        input: below,
        items: columns,
        distinct,
        asked_revisions,
    } = input
    else {
        return Ok(LogicalOp::Sort {
            input: Box::new(input),
            items,
        });
    };
    let projected = reading_as_projected(&columns);
    let items = items
        .into_iter()
        .map(|key| replaced_in(key, &projected))
        .collect::<Result<Vec<_>, PlanError>>()?;
    let outputs = ProjectionOutputs::of(&columns);
    let dropped = items.iter().find_map(|item| {
        // Only a row-preserving projection can add a private sort column.
        if !outputs.star
            && (distinct || matches!(below.as_ref(), LogicalOp::Aggregate { .. }))
            && neutral_expr_contains_call(&item.expr, &|name| name == "text_score")
        {
            return Some("text_score".to_owned());
        }
        outputs.first_unresolved(&item.expr, &mut Vec::new())
    });
    let Some(variable) = dropped else {
        return Ok(LogicalOp::Sort {
            input: Box::new(LogicalOp::Project {
                input: below,
                items: columns,
                distinct,
                asked_revisions,
            }),
            items,
        });
    };
    if distinct || matches!(below.as_ref(), LogicalOp::Aggregate { .. }) {
        return Err(PlanError::OrderByOutOfScope {
            projection: if distinct {
                "DISTINCT"
            } else {
                "an aggregation"
            },
            variable: crate::plan::names::as_written(&variable).into_owned(),
        });
    }
    // A projection has a handful of columns: a slice is the lookup.
    let aliases = columns
        .iter()
        .filter_map(|c| c.alias.as_deref().map(|a| (a, Cow::Borrowed(&c.expr))));
    let replaced = reading_below(aliases, repeatable);
    let items = items
        .into_iter()
        .map(|key| replaced_in(key, &replaced))
        .collect::<Result<Vec<_>, PlanError>>()?;
    Ok(LogicalOp::Project {
        input: Box::new(LogicalOp::Sort {
            input: below,
            items,
        }),
        items: columns,
        distinct,
        asked_revisions,
    })
}

/// The column a projection makes of `expr`, named `alias` where it is, as the
/// statement writes it.
pub(crate) fn output_name(expr: &crate::plan::expr::Expr, alias: Option<&str>) -> String {
    use crate::executor::runner::DisplayName;
    use crate::plan::names;
    match alias {
        Some(alias) => names::as_written(alias).into_owned(),
        None if names::holds_dotted(expr) => {
            let mut written = expr.clone();
            names::for_each_in_expr(&mut written, &mut names::spell);
            DisplayName(&written).to_string()
        }
        None => DisplayName(expr).to_string(),
    }
}

/// `root` with the columns of its rows named as the statement writes them, and
/// the items of a projection to put over it where that takes one more. As it
/// was, with none, when no name is of a variable written with a dot.
///
/// That projection goes over the plan once everything else is in it: what is
/// computed and in which order is settled below, and it moves the values.
fn name_answer(root: LogicalOp) -> Result<(LogicalOp, Vec<ProjectItem>), PlanError> {
    Ok(match root {
        LogicalOp::Limit { input, count } => {
            let (input, over) = name_answer(*input)?;
            let input = Box::new(input);
            (LogicalOp::Limit { input, count }, over)
        }
        LogicalOp::Skip { input, count } => {
            let (input, over) = name_answer(*input)?;
            let input = Box::new(input);
            (LogicalOp::Skip { input, count }, over)
        }
        LogicalOp::Project {
            input,
            items,
            distinct,
            asked_revisions,
        } => {
            let apart = gives_apart(&items, &input);
            // A `*` passes on what a row has, to be named after.
            let over = match apart && passes_all(&items) {
                true => given_by(&items, &input),
                false => Vec::new(),
            };
            let items = match apart && over.is_empty() {
                true => as_written(items),
                false => items,
            };
            let project = LogicalOp::Project {
                input,
                items,
                distinct,
                asked_revisions,
            };
            (project, over)
        }
        LogicalOp::Sort { input, items: keys } => match *input {
            LogicalOp::Project {
                input,
                items,
                distinct,
                // Nobody asks before the plan is whole.
                asked_revisions: _,
            } => name_ordered(input, items, distinct, keys)?,
            other => name_bound(LogicalOp::Sort {
                input: Box::new(other),
                items: keys,
            }),
        },
        other => name_bound(other),
    })
}

/// [`name_answer`] of the projection of `below` to `items` in the order of
/// `keys`.
///
/// A key tells the property `r.n` from the column written `r.n`, and a row
/// named as written does not. So the rows are put in order before they are
/// named: below the projection, or, where only it has the value of a key,
/// takes equal rows once or passes on all there is, between it and another
/// that names what it gives.
fn name_ordered(
    below: Box<LogicalOp>,
    items: Vec<ProjectItem>,
    distinct: bool,
    keys: Vec<crate::plan::SortItem>,
) -> Result<(LogicalOp, Vec<ProjectItem>), PlanError> {
    let apart = gives_apart(&items, &below);
    if apart
        && !distinct
        && !passes_all(&items)
        && let Some(keys) = keys_below(&keys, &items)
    {
        let project = LogicalOp::Project {
            input: Box::new(LogicalOp::Sort {
                input: below,
                items: keys,
            }),
            items: as_written(items),
            distinct,
            asked_revisions: None,
        };
        return Ok((project, Vec::new()));
    }
    let over = match apart {
        true => given_by(&items, &below),
        false => Vec::new(),
    };
    let sort = LogicalOp::Sort {
        input: Box::new(LogicalOp::Project {
            input: below,
            items,
            distinct,
            asked_revisions: None,
        }),
        items: keys,
    };
    Ok((sort, over))
}

/// [`name_answer`] of `root`, which answers with the variables it binds.
fn name_bound(root: LogicalOp) -> (LogicalOp, Vec<ProjectItem>) {
    let items = answered_variables(&root);
    let items = variable_items(items);
    match items.iter().any(is_named_apart) {
        true => (root, as_written(items)),
        false => (root, Vec::new()),
    }
}

/// What a `*` over the rows of `op` passes on: the variables the statement
/// names, not the elements its patterns give no name.
fn items_of_all(op: &LogicalOp) -> Vec<ProjectItem> {
    let mut names = answered_variables(op);
    names.retain(|name| !name.is_empty() && !name.starts_with(UNNAMED_MARK));
    variable_items(names)
}

/// An item for each of `names`, variables rows may bind, passing it on where
/// one does.
fn variable_items(mut names: Vec<String>) -> Vec<ProjectItem> {
    names.sort_unstable();
    names.dedup();
    let item = |name: String| ProjectItem {
        slot: Some(name.clone()),
        expr: crate::plan::expr::Expr::Variable(name),
        alias: None,
        kinds: None,
    };
    names.into_iter().map(item).collect()
}

/// Whether `item` makes a column the statement writes otherwise than the plan.
fn is_named_apart(item: &ProjectItem) -> bool {
    use crate::plan::expr::Expr as PExpr;
    match (&item.alias, &item.expr) {
        (Some(alias), _) => crate::plan::names::is_dotted(alias),
        (None, PExpr::Star | PExpr::Call { .. }) => false,
        (None, expr) => crate::plan::names::holds_dotted(expr),
    }
}

/// Names the column of `item` as the statement writes it.
fn name_as_written(item: &mut ProjectItem) {
    if is_named_apart(item) {
        item.alias = Some(output_name(&item.expr, item.alias.as_deref()));
    }
}

/// The variable or alias written with a dot that `item` gives.
fn dotted_name(item: &ProjectItem) -> Option<&str> {
    let name = match (&item.alias, &item.expr) {
        (Some(name), _) | (None, crate::plan::expr::Expr::Variable(name)) => name,
        _ => return None,
    };
    crate::plan::names::is_dotted(name).then_some(name)
}

/// Where `item` stands among those of an answer: a name the statement gives
/// wins over a property passed on under the same, so it comes after it. The
/// property is of a shorter name.
fn rank_in_answer(item: &ProjectItem) -> usize {
    dotted_name(item).map_or(0, str::len)
}

/// Whether the projection of `below` to `items` makes a column the statement
/// writes otherwise than the plan.
fn gives_apart(items: &[ProjectItem], below: &LogicalOp) -> bool {
    items.iter().any(is_named_apart)
        || (passes_all(items) && items_of_all(below).iter().any(is_named_apart))
}

/// Whether one of `items` is a `*`.
fn passes_all(items: &[ProjectItem]) -> bool {
    items
        .iter()
        .any(|item| item.expr == crate::plan::expr::Expr::Star)
}

/// `items` with their columns named as the statement writes them, in the order
/// an answer has them.
fn as_written(mut items: Vec<ProjectItem>) -> Vec<ProjectItem> {
    items.sort_by_key(rank_in_answer);
    items.iter_mut().for_each(name_as_written);
    items
}

/// The items passing on, as an answer has them, what a projection of `below`
/// to `items` gives: for a `*` one for each variable there is.
fn given_by(items: &[ProjectItem], below: &LogicalOp) -> Vec<ProjectItem> {
    let mut answer = Vec::with_capacity(items.len());
    for item in items {
        match item.expr {
            crate::plan::expr::Expr::Star => answer.extend(items_of_all(below)),
            _ => answer.push(item.clone()),
        }
    }
    answer.sort_by_key(rank_in_answer);
    answer.into_iter().map(given_on).collect()
}

/// The item giving the column a projection made of `item` on, named as the
/// statement writes it.
fn given_on(item: ProjectItem) -> ProjectItem {
    use crate::plan::expr::Expr as PExpr;
    let alias = is_named_apart(&item).then(|| output_name(&item.expr, item.alias.as_deref()));
    let slot = match (&item.alias, &item.expr) {
        (None, PExpr::Variable(name)) if item.slot.is_some() => Some(name.clone()),
        _ => None,
    };
    let expr = match (item.alias, item.expr) {
        (Some(column), _) => PExpr::Variable(column),
        (None, expr) if expr.names_a_column() => expr,
        // It is there already, and not computed again.
        (None, expr) => PExpr::Variable(crate::executor::runner::DisplayName(&expr).to_string()),
    };
    ProjectItem {
        expr,
        alias,
        kinds: None,
        slot,
    }
}

/// `keys` over the rows a projection of `columns` is made of, or `None` when
/// one has a value only the projection gives: one computed there, and not
/// again for the order, or a column a subquery reads.
fn keys_below(
    keys: &[crate::plan::SortItem],
    columns: &[ProjectItem],
) -> Option<Vec<crate::plan::SortItem>> {
    use crate::plan::expr::Expr as PExpr;
    let aliases = columns.iter().filter_map(|column| {
        let value = match &column.slot {
            Some(slot) => Cow::Owned(PExpr::Variable(slot.clone())),
            None => Cow::Borrowed(&column.expr),
        };
        column.alias.as_deref().map(|alias| (alias, value))
    });
    let replaced = reading_below(aliases, |value| {
        value.names_a_column() || matches!(value, PExpr::Literal(_) | PExpr::Parameter(_))
    });
    let made_above = |name: &str| {
        name == "doc_score"
            || FusionScalar::from_name(name).is_some()
            || AggregateFn::resolve(name).is_some()
    };
    let mut below = Vec::with_capacity(keys.len());
    for key in keys {
        let mut key = key.clone();
        let mut asks = false;
        key.expr.for_each_subplan_mut(&mut |_| asks = true);
        if asks {
            let mut read = false;
            crate::plan::names::for_each_in_expr(&mut key.expr, &mut |name| {
                let names = |column: &ProjectItem| column.alias.as_deref() == Some(&**name);
                read |= columns.iter().any(names);
            });
            if read {
                return None;
            }
        }
        replaced.make_in(&mut key.expr).ok()?;
        if neutral_expr_contains_call(&key.expr, &made_above) {
            return None;
        }
        below.push(key);
    }
    Some(below)
}

/// Has a key read a property from the column of `columns` that gives it under
/// its own spelling: `n.age` where that is projected under the quoted name
/// `n.age`.
fn reading_as_projected(columns: &[ProjectItem]) -> Substitution<'static> {
    use crate::plan::expr::Expr as PExpr;
    let as_spelled = |column: &ProjectItem| {
        let PExpr::Property { base, key } = &column.expr else {
            return None;
        };
        let PExpr::Variable(variable) = &**base else {
            return None;
        };
        let alias = column.alias.as_ref()?;
        let written = crate::plan::names::as_written(alias);
        let property = written.strip_prefix(variable.as_str())?.strip_prefix('.')?;
        (property == key).then(|| Replacement {
            read: column.expr.clone(),
            by: Cow::Owned(PExpr::Variable(alias.clone())),
            movable: true,
        })
    };
    Substitution {
        replacements: columns.iter().filter_map(as_spelled).collect(),
        // Its rows have the columns too.
        in_collected: true,
    }
}

/// Has a key read what the aliases of a projection name, so it evaluates
/// before the projection. `movable` tells which may be evaluated there.
fn reading_below<'a>(
    aliases: impl Iterator<Item = (&'a str, Cow<'a, crate::plan::expr::Expr>)>,
    movable: impl Fn(&crate::plan::expr::Expr) -> bool,
) -> Substitution<'a> {
    let replacements = aliases.map(|(alias, value)| Replacement {
        read: crate::plan::expr::Expr::Variable(alias.to_owned()),
        movable: movable(&value),
        by: value,
    });
    Substitution {
        replacements: replacements.collect(),
        in_collected: false,
    }
}

/// `key` with `replaced`, or the refusal of a column that cannot be evaluated
/// again.
fn replaced_in(
    mut key: crate::plan::SortItem,
    replaced: &Substitution<'_>,
) -> Result<crate::plan::SortItem, PlanError> {
    replaced
        .make_in(&mut key.expr)
        .map_err(|column| PlanError::OrderByColumnNotRepeatable {
            column: crate::plan::names::as_written(&column).into_owned(),
        })?;
    Ok(key)
}

/// What the rows of a projection hold, for resolving an ORDER BY key over
/// them: every column (`*`), whole variables carried through (with their
/// properties), and the named columns.
struct ProjectionOutputs<'a> {
    star: bool,
    whole: Vec<&'a str>,
    columns: Vec<String>,
}

impl<'a> ProjectionOutputs<'a> {
    fn of(items: &'a [ProjectItem]) -> Self {
        use crate::plan::expr::Expr as PExpr;
        let mut outputs = Self {
            star: false,
            whole: Vec::new(),
            columns: Vec::new(),
        };
        for item in items {
            match (&item.expr, item.alias.as_deref()) {
                (PExpr::Star, _) => outputs.star = true,
                (PExpr::Variable(v), None) => outputs.whole.push(v),
                // A renamed variable is carried with its properties too.
                (PExpr::Variable(_), Some(alias)) => outputs.whole.push(alias),
                (_, Some(alias)) => outputs.columns.push(alias.to_string()),
                (PExpr::Property { base, key }, None) => {
                    if let PExpr::Variable(v) = base.as_ref() {
                        outputs.columns.push(format!("{v}.{key}"));
                    }
                }
                _ => {}
            }
        }
        outputs
    }

    /// The first variable `expr` reads that these rows do not hold; `bound`
    /// holds the names local binders in scope introduce.
    fn first_unresolved(
        &self,
        expr: &crate::plan::expr::Expr,
        bound: &mut Vec<String>,
    ) -> Option<String> {
        use crate::plan::expr::Expr as PExpr;
        if self.star {
            return None;
        }
        let held = |name: &str, bound: &[String]| {
            bound.iter().any(|b| b == name)
                || self.whole.contains(&name)
                || self.columns.iter().any(|c| c == name)
        };
        match expr {
            PExpr::Variable(name) => {
                let var = name.split('.').next().unwrap_or(name);
                (!held(name, bound) && !held(var, bound)).then(|| var.to_string())
            }
            PExpr::Property { base, key } => match base.as_ref() {
                PExpr::Variable(v) => {
                    (!held(v, bound) && !held(&format!("{v}.{key}"), bound)).then(|| v.clone())
                }
                other => self.first_unresolved(other, bound),
            },
            PExpr::ListComprehension {
                var,
                list,
                filter,
                map,
                ..
            } => self.first_unresolved(list, bound).or_else(|| {
                bound.push(var.clone());
                let found = filter
                    .iter()
                    .chain(map.iter())
                    .find_map(|e| self.first_unresolved(e, bound));
                bound.pop();
                found
            }),
            PExpr::ListQuantifier {
                var,
                list,
                predicate,
                ..
            } => self.first_unresolved(list, bound).or_else(|| {
                bound.push(var.clone());
                let found = self.first_unresolved(predicate, bound);
                bound.pop();
                found
            }),
            PExpr::Reduce {
                acc,
                init,
                var,
                list,
                step,
                ..
            } => self
                .first_unresolved(init, bound)
                .or_else(|| self.first_unresolved(list, bound))
                .or_else(|| {
                    bound.push(acc.clone());
                    bound.push(var.clone());
                    let found = self.first_unresolved(step, bound);
                    bound.truncate(bound.len() - 2);
                    found
                }),
            // A subquery reads its outer row through its own correlation;
            // where its keys stand is left as it is.
            PExpr::ExistsSubplan(_)
            | PExpr::CountSubplan(_)
            | PExpr::CollectSubplan { .. }
            | PExpr::PatternComprehension { .. } => None,
            // Other score operators carry their columns through the projection.
            call @ PExpr::Call { .. }
                if crate::executor::eval::expr_score_requirements_neutral(call).any() =>
            {
                None
            }
            other => {
                let mut found = None;
                for_each_child(other, |child| {
                    if found.is_none() {
                        found = self.first_unresolved(child, bound);
                    }
                });
                found
            }
        }
    }
}

/// Says `predicate`, a condition on the rows a projection of `items` gives, as
/// the same condition on the row each is projected from. `None` unless every
/// name it reads is passed on as it is, or stands for a bare variable, or for a
/// property of one that the condition reads as a value; and when `paid` cannot
/// cover the literals of a condition that is copied to be said anew. Planning
/// passes none: no run pays for a plan.
pub(crate) fn say_before_projection(
    predicate: &mut Cow<'_, crate::plan::expr::Expr>,
    items: &[ProjectItem],
    paid: Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
) -> Option<()> {
    use crate::plan::expr::Expr as PExpr;
    // A `*` after a name may take the name back.
    if items.iter().skip(1).any(|item| item.expr == PExpr::Star)
        || ProjectionOutputs::of(items)
            .first_unresolved(predicate, &mut Vec::new())
            .is_some()
    {
        return None;
    }
    // From the last: a name given twice is the last one's.
    let given: Vec<(&str, &PExpr)> = items
        .iter()
        .rev()
        .filter_map(|item| match (item.alias.as_deref(), &item.expr) {
            (Some(alias), expr) => Some((alias, expr)),
            (None, expr @ PExpr::Variable(name)) => Some((name, expr)),
            _ => None,
        })
        .collect();
    let mut read = Vec::new();
    crate::executor::runner::collect_expr_vars(predicate, &mut read);
    let same_before = |name: &String| match given.iter().find(|(alias, _)| alias == name) {
        None | Some((_, PExpr::Variable(_))) => true,
        Some((_, PExpr::Property { base, .. })) => {
            matches!(**base, PExpr::Variable(_)) && reads_as_value(predicate, name)
        }
        Some(_) => false,
    };
    if !read.iter().all(same_before) {
        return None;
    }
    let is_renamed = |name: &String| {
        given
            .iter()
            .find(|(alias, _)| alias == name)
            .is_some_and(|(_, expr)| !matches!(expr, PExpr::Variable(same) if same == name))
    };
    if !read.iter().any(is_renamed) {
        return Some(());
    }
    // A condition with variables of its own is left to the filter.
    if binds_locals(predicate) {
        return None;
    }
    if let (Cow::Borrowed(predicate), Some(paid)) = (&*predicate, paid) {
        paid.grow(predicate.literal_bytes()).ok()?;
    }
    let given = given
        .into_iter()
        .map(|(alias, expr)| (alias, Cow::Borrowed(expr)));
    // What is put in is a variable or a property of one.
    reading_below(given, |_| true)
        .make_in(predicate.to_mut())
        .ok()
}

/// Whether `expr` holds an expression with variables of its own.
fn binds_locals(expr: &crate::plan::expr::Expr) -> bool {
    use crate::plan::expr::Expr as PExpr;
    if matches!(
        expr,
        PExpr::ListComprehension { .. } | PExpr::ListQuantifier { .. } | PExpr::Reduce { .. }
    ) {
        return true;
    }
    let mut any = false;
    for_each_child(expr, |child| any |= binds_locals(child));
    any
}

/// Whether `expr` reads the variable `name` only as an operand of comparisons,
/// tests and arithmetic, where any expression of the same value may stand for
/// it. A function may tell a variable from a value, and a field read of one
/// may find a column of that name.
fn reads_as_value(expr: &crate::plan::expr::Expr, name: &str) -> bool {
    use crate::plan::expr::Expr as PExpr;
    match expr {
        PExpr::Variable(_) => true,
        PExpr::Binary { .. }
        | PExpr::Unary { .. }
        | PExpr::IsNull { .. }
        | PExpr::IsTyped { .. }
        | PExpr::In { .. }
        | PExpr::StringMatch { .. } => {
            let mut all = true;
            for_each_child(expr, |child| all &= reads_as_value(child, name));
            all
        }
        other => {
            let mut read = Vec::new();
            crate::executor::runner::collect_expr_vars(other, &mut read);
            read.iter().all(|read| read != name)
        }
    }
}

/// Call `f` on each direct child expression of `expr` that is evaluated in
/// the same scope (local binders and subqueries are the caller's).
pub(crate) fn for_each_child(
    expr: &crate::plan::expr::Expr,
    mut f: impl FnMut(&crate::plan::expr::Expr),
) {
    use crate::plan::expr::{Expr as PExpr, ExprChildRef};
    if matches!(
        expr,
        PExpr::ListComprehension { .. }
            | PExpr::ListQuantifier { .. }
            | PExpr::Reduce { .. }
            | PExpr::ExistsSubplan(_)
            | PExpr::CountSubplan(_)
            | PExpr::CollectSubplan { .. }
            | PExpr::PatternComprehension { .. }
    ) {
        return;
    }
    let Ok(()) = expr.try_for_each_child(&mut |child| {
        if let ExprChildRef::Expr(child) = child {
            f(child);
        }
        Ok::<(), core::convert::Infallible>(())
    });
}

/// Whether evaluating `expr` again over the same row gives the value the
/// projection gave: no subquery (the sort evaluates without storage) and no
/// function returning a new value per call.
pub(crate) fn repeatable(expr: &crate::plan::expr::Expr) -> bool {
    use crate::plan::expr::Expr as PExpr;
    match expr {
        PExpr::ExistsSubplan(_)
        | PExpr::CountSubplan(_)
        | PExpr::CollectSubplan { .. }
        | PExpr::PatternComprehension { .. } => false,
        PExpr::Call { name, .. }
            if ["rand", "randomuuid", "timestamp", "now"]
                .iter()
                .any(|f| name.eq_ignore_ascii_case(f)) =>
        {
            false
        }
        other => {
            let mut all = true;
            for_each_child(other, |child| all &= repeatable(child));
            if let PExpr::ListComprehension {
                list, filter, map, ..
            } = other
            {
                all &= repeatable(list)
                    && filter.as_deref().is_none_or(repeatable)
                    && map.as_deref().is_none_or(repeatable);
            }
            if let PExpr::ListQuantifier {
                list, predicate, ..
            } = other
            {
                all &= repeatable(list) && repeatable(predicate);
            }
            if let PExpr::Reduce {
                init, list, step, ..
            } = other
            {
                all &= repeatable(init) && repeatable(list) && repeatable(step);
            }
            all
        }
    }
}

/// Build a WITH clause into Project (scope barrier).
fn build_with_op(input: LogicalOp, wc: &WithClause) -> Result<LogicalOp, PlanError> {
    let mut result = build_projection(input, &wc.items, wc.distinct)?;

    // Apply WHERE filter after WITH
    if let Some(ref pred) = wc.where_clause {
        result = LogicalOp::Filter {
            input: Box::new(result),
            predicate: super::lower_expr(pred)?,
        };
    }

    Ok(result)
}

/// The row column the id of the node at `at` in a CREATE pattern lives under;
/// `None` where the pattern has no node there.
///
/// A path node written without a variable still has to be addressable by the
/// relationships beside it, and distinctly from the other anonymous nodes of
/// the same path, so it gets one of an unnamed element, which no identifier
/// can spell: a quoted one ends at a backtick. A lone anonymous node has nobody referring to it and keeps
/// the executor's default.
fn node_column(elements: &[PatternElement], pattern_idx: usize, at: usize) -> Option<String> {
    let PatternElement::Node(np) = elements.get(at)? else {
        return None;
    };
    match &np.variable {
        Some(v) => Some(v.clone()),
        None if elements.len() > 1 => Some(format!("{UNNAMED_MARK}node{pattern_idx}_{at}")),
        None => None,
    }
}

/// Build the operations of a CREATE of `patterns`, for the rows of `current`.
fn build_create_op(
    current: Option<LogicalOp>,
    patterns: &[Pattern],
) -> Result<LogicalOp, PlanError> {
    let mut result = current.unwrap_or(LogicalOp::Empty);

    for (pattern_idx, pattern) in patterns.iter().enumerate() {
        let elements = &pattern.elements;
        let is_path = elements.len() > 1;

        // Two-pass: first create all nodes, then all edges.
        // This ensures that both source and target nodes exist in the row
        // before CreateEdge tries to read their IDs.

        // Pass 1: create nodes. A variable with no labels or properties refers
        // to a node bound earlier and creates nothing; an anonymous path node
        // cannot refer to anything, so it is always a new node.
        for (elem_idx, element) in elements.iter().enumerate() {
            if let PatternElement::Node(np) = element {
                let has_content = !np.labels.is_empty() || !np.properties.is_empty();
                if has_content || (is_path && np.variable.is_none()) {
                    result = LogicalOp::CreateNode {
                        input: Some(Box::new(result)),
                        variable: node_column(elements, pattern_idx, elem_idx),
                        labels: np.labels.clone(),
                        properties: lower_property_filters(&np.properties)?,
                    };
                }
            }
        }

        // Pass 2: create edges (nodes are now in scope with their IDs)
        for (i, element) in elements.iter().enumerate() {
            if let PatternElement::Relationship(rp) = element {
                let source_var = i
                    .checked_sub(1)
                    .and_then(|before| node_column(elements, pattern_idx, before))
                    .unwrap_or_default();
                let target_var = node_column(elements, pattern_idx, i + 1).unwrap_or_default();

                // Swap source/target for incoming direction
                let (src, tgt) = match rp.direction {
                    Direction::Incoming => (target_var, source_var),
                    _ => (source_var, target_var),
                };

                result = LogicalOp::CreateEdge {
                    input: Box::new(result),
                    source: src,
                    target: tgt,
                    edge_type: rp.rel_types.first().cloned().unwrap_or_default(),
                    direction: lower_direction(rp.direction),
                    variable: rp.variable.clone(),
                    properties: lower_property_filters(&rp.properties)?,
                };
            }
        }
    }

    Ok(result)
}

/// Check if an expression is a call of a catalog aggregating function.
fn is_aggregate_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::FunctionCall { name, .. } if AggregateFn::resolve(name).is_some()
    )
}

/// Try to extract a VectorFilter from a WHERE predicate.
///
/// Detects patterns like:
///   `vector_distance(n.embedding, [1.0, 0.0]) < 0.5`
///   `vector_similarity(n.embedding, $query) >= $min`
///   `0.8 < vector_dot(n.embedding, $query)`
///
/// The vector and the weight may belong to a row outside the pattern (a
/// condition of an OPTIONAL MATCH or of a subquery): the filter reads that row
/// too, as a generic one does, so such a condition keeps its score for the
/// blend.
///
/// Returns Some(VectorFilter) if the predicate matches, None otherwise.
fn try_extract_vector_filter(expr: &Expr, input: LogicalOp) -> Option<LogicalOp> {
    let Expr::BinaryOp { left, op, right } = expr else {
        return None;
    };
    let mirrored = match op {
        BinaryOperator::Lt => BinaryOperator::Gt,
        BinaryOperator::Lte => BinaryOperator::Gte,
        BinaryOperator::Gt => BinaryOperator::Lt,
        BinaryOperator::Gte => BinaryOperator::Lte,
        _ => return None,
    };
    let (scored, comparison, threshold) = if is_fixed_operand(right) {
        (left, *op, right)
    } else if is_fixed_operand(left) {
        (right, mirrored, left)
    } else {
        // The threshold is the row's own: keep as Filter.
        return None;
    };
    let (call, weight) = split_weight(scored)?;
    let Expr::FunctionCall { name, args, .. } = call else {
        return None;
    };
    let is_vector_fn = matches!(
        name.as_str(),
        "vector_distance" | "vector_similarity" | "vector_dot" | "vector_manhattan"
    );
    let [vector_expr, query_vector] = args.as_slice() else {
        return None;
    };
    // VectorFilter takes a constant query vector. When both args are row property
    // references (variable-vs-variable comparison), fall through to generic Filter
    // which correctly evaluates both from the row.
    let query_is_constant = matches!(
        query_vector,
        Expr::Literal(_) | Expr::Parameter(_) | Expr::List(_)
    );
    if !is_vector_fn || !query_is_constant {
        return None;
    }
    // One that holds a subquery is answered from the graph, as a Filter does.
    let query_vector = super::lower_expr(query_vector).ok()?;
    if holds_subquery(&query_vector) {
        return None;
    }

    Some(LogicalOp::VectorFilter {
        input: Box::new(input),
        vector_expr: super::lower_expr(vector_expr).ok()?,
        query_vector,
        function: name.clone(),
        condition: ScoreCondition {
            comparison: super::expr_lower::lower_binop(comparison),
            threshold: super::lower_expr(threshold).ok()?,
            weight: weight.map(super::lower_expr).transpose().ok()?,
        },
        push_down: None,
    })
}

/// Whether `expr` has one value for every row: a literal, a parameter, or
/// either with a sign.
fn is_fixed_operand(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(_) | Expr::Parameter(_) => true,
        Expr::UnaryOp { expr, .. } => is_fixed_operand(expr),
        _ => false,
    }
}

/// The function call in `scored` and the weight it is multiplied by, if any:
/// `vector_fn(a, b)`, `vector_fn(a, b) * weight` or `weight * vector_fn(a, b)`.
///
/// The weight is a value of the row (e.g., `n._recency`), a number or a
/// parameter; a computed one stays in a generic Filter.
fn split_weight(scored: &Expr) -> Option<(&Expr, Option<&Expr>)> {
    let Expr::BinaryOp {
        left,
        op: BinaryOperator::Mul,
        right,
    } = scored
    else {
        return Some((scored, None));
    };
    let (call, weight) = match (left.as_ref(), right.as_ref()) {
        (call @ Expr::FunctionCall { .. }, weight) => (call, weight),
        (weight, call @ Expr::FunctionCall { .. }) => (call, weight),
        _ => return None,
    };
    (matches!(weight, Expr::PropertyAccess { .. } | Expr::Variable(_)) || is_fixed_operand(weight))
        .then_some((call, Some(weight)))
}

/// Find the last variable name from a logical operator (for traversal chaining).
/// Split a compound WHERE predicate into a pipeline of specialized operators.
/// A text search can bind the query and language at execution time.
///
/// Decomposes AND-connected predicates into:
///   VectorFilter(s) → TextFilter(s) → generic Filter (remaining property predicates)
///
/// Example: `vector_distance(n.e, $q) < 0.3 AND text_match(n.body, "hello") AND n.age > 25`
///   → VectorFilter(input, n.e, $q, <0.3)
///     → TextFilter(_, n.body, "hello")
///       → Filter(_, n.age > 25)
fn apply_compound_where(predicate: &Expr, input: LogicalOp) -> Result<LogicalOp, PlanError> {
    // Step 1: Flatten AND into conjuncts
    let conjuncts = flatten_and(predicate);

    let mut vector_conjuncts = Vec::new();
    let mut text_conjuncts = Vec::new();
    let mut encrypted_conjuncts = Vec::new();
    let mut remaining_conjuncts = Vec::new();

    // Step 2: Classify each conjunct
    for conj in &conjuncts {
        if try_extract_vector_filter(conj, LogicalOp::Empty).is_some() {
            vector_conjuncts.push(conj.clone());
        } else if let Some(LogicalOp::TextFilter { text_expr, .. }) =
            try_extract_text_filter(conj, LogicalOp::Empty)
            && !super::text_searches::is_of_outside(&input, &text_expr)
        {
            text_conjuncts.push(conj.clone());
        } else if let Some(LogicalOp::EncryptedFilter { field_expr, .. }) =
            try_extract_encrypted_filter(conj, LogicalOp::Empty)
            && !super::text_searches::is_of_outside(&input, &field_expr)
        {
            encrypted_conjuncts.push(conj.clone());
        } else {
            remaining_conjuncts.push(conj.clone());
        }
    }

    // If nothing was split (single predicate or no specialized), fast path
    if vector_conjuncts.is_empty() && text_conjuncts.is_empty() && encrypted_conjuncts.is_empty() {
        return Ok(LogicalOp::Filter {
            input: Box::new(input),
            predicate: super::lower_expr(predicate)?,
        });
    }

    // Step 3: Build pipeline — vector filters first (most selective typically)
    let mut result = input;
    for vf_expr in &vector_conjuncts {
        if let Some(vf) = try_extract_vector_filter(vf_expr, result.clone()) {
            result = vf;
        }
    }

    // Text filters next
    for tf_expr in &text_conjuncts {
        if let Some(tf) = try_extract_text_filter(tf_expr, result.clone()) {
            result = tf;
        }
    }

    // Encrypted filters next (SSE equality lookups — very cheap hash lookup)
    for ef_expr in &encrypted_conjuncts {
        if let Some(ef) = try_extract_encrypted_filter(ef_expr, result.clone()) {
            result = ef;
        }
    }

    // Remaining predicates as generic Filter (combined with AND)
    if !remaining_conjuncts.is_empty() {
        let combined = conjoin_predicates(remaining_conjuncts);
        result = LogicalOp::Filter {
            input: Box::new(result),
            predicate: super::lower_expr(&combined)?,
        };
    }

    Ok(result)
}

/// Collect variables introduced by a list of MATCH patterns.
///
/// Used by cross-MATCH predicate lifting to determine which variables
/// a MATCH branch introduces vs which come from prior clauses.
fn collect_pattern_variables(patterns: &[Pattern]) -> Vec<String> {
    let mut vars = Vec::new();
    for pattern in patterns {
        for elem in &pattern.elements {
            match elem {
                PatternElement::Node(np) => {
                    if let Some(v) = &np.variable {
                        vars.push(v.clone());
                    }
                }
                PatternElement::Relationship(rp) => {
                    if let Some(v) = &rp.variable {
                        vars.push(v.clone());
                    }
                }
            }
        }
    }
    vars
}

/// Collect variables introduced by a logical operator subtree.
///
/// The scope a later clause sees, at the planner level (operates on
/// LogicalOp, not during execution).
pub(super) fn collect_op_variables(op: &LogicalOp) -> Vec<String> {
    op_variables(op, false)
}

/// The variables the rows of `op` may have when they are the answer: those
/// [`collect_op_variables`] gives, which clauses are joined on, and those a
/// clause changing the graph makes. A row of an UPSERT has the ones of the
/// branch it took, so they are not all bound.
fn answered_variables(op: &LogicalOp) -> Vec<String> {
    op_variables(op, true)
}

/// [`answered_variables`] or [`collect_op_variables`] of `op`.
fn op_variables(op: &LogicalOp, answered: bool) -> Vec<String> {
    let below = |op: &LogicalOp| op_variables(op, answered);
    // The column of a node created without a name.
    let unnamed = || answered.then(|| crate::executor::runner::ANONYMOUS_NODE_BINDING.to_owned());
    match op {
        LogicalOp::NodeScan { variable, .. } | LogicalOp::IndexScan { variable, .. } => {
            vec![variable.clone()]
        }
        LogicalOp::HnswScan { binding, .. } | LogicalOp::TextIndexScan { binding, .. } => {
            vec![binding.clone()]
        }
        LogicalOp::Traverse {
            input,
            target_variable,
            edge_variable,
            path_variable,
            ..
        } => {
            let mut vars = below(input);
            vars.push(target_variable.clone());
            vars.extend(edge_variable.iter().chain(path_variable).cloned());
            vars
        }
        LogicalOp::ShortestPath {
            input,
            path_variable,
            ..
        } => {
            let mut vars = below(input);
            vars.push(path_variable.clone());
            vars
        }
        LogicalOp::EdgeVectorSearch {
            input,
            target_variable,
            edge_variable,
            ..
        } => {
            let mut vars = below(input);
            vars.push(target_variable.clone());
            vars.extend(edge_variable.clone());
            vars
        }
        LogicalOp::CreateNode {
            input, variable, ..
        } => {
            let mut vars = input.as_deref().map_or_else(Vec::new, below);
            vars.extend(variable.clone().or_else(unnamed));
            vars
        }
        LogicalOp::CreateEdge {
            input, variable, ..
        } => {
            let mut vars = below(input);
            vars.extend(variable.clone());
            vars
        }
        LogicalOp::Merge { pattern, .. } => below(pattern),
        LogicalOp::Upsert {
            pattern, on_create, ..
        } if answered => {
            let mut vars = below(pattern);
            vars.extend(below(on_create));
            vars
        }
        LogicalOp::MergeNodes { input, target, .. }
        | LogicalOp::CloneNode { input, target, .. }
            if answered =>
        {
            let mut vars = below(input);
            vars.push(target.clone());
            vars
        }
        LogicalOp::DetachDocument {
            input,
            target_variable,
            edge_variable,
            ..
        } if answered => {
            let mut vars = below(input);
            vars.push(target_variable.clone());
            vars.extend(edge_variable.clone());
            vars
        }
        LogicalOp::RetypeNode { input, .. }
        | LogicalOp::RedirectEdges { input, .. }
        | LogicalOp::AttachDocument { input, .. }
            if answered =>
        {
            below(input)
        }
        // What the body returns joins the row it ran for; a body that returns
        // nothing leaves the row as it was.
        LogicalOp::CallSubquery { input, body, .. } => {
            let mut vars = below(input);
            let mut returned = &**body;
            while let LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. } = returned
            {
                returned = input;
            }
            if matches!(returned, LogicalOp::Project { .. }) {
                vars.extend(below(returned));
            }
            vars
        }
        // Project (WITH / RETURN) is a scope barrier: only the projected
        // columns survive. Return the OUTPUT variable names (alias, or the bare
        // variable for `WITH a`); `*` passes the input scope through. This is
        // what lets a correlated subquery's leading `WITH a` (whose input is an
        // injected Empty leaf) expose `a` for a following bound-continuation
        // MATCH.
        LogicalOp::Project { input, items, .. } => {
            let mut vars = Vec::new();
            for item in items {
                match &item.alias {
                    Some(a) => vars.push(a.clone()),
                    None => match &item.expr {
                        crate::plan::expr::Expr::Variable(v) => vars.push(v.clone()),
                        crate::plan::expr::Expr::Star => vars.extend(below(input)),
                        _ => {}
                    },
                }
            }
            vars
        }
        LogicalOp::Filter { input, .. }
        | LogicalOp::VectorFilter { input, .. }
        | LogicalOp::TextFilter { input, .. }
        | LogicalOp::TextPredicate { input, .. }
        | LogicalOp::EncryptedFilter { input, .. }
        | LogicalOp::Aggregate { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::VectorTopK { input, .. }
        | LogicalOp::MaxSimTopK { input, .. }
        | LogicalOp::RankFuse { input, .. }
        | LogicalOp::DocScore { input, .. }
        | LogicalOp::Update { input, .. }
        | LogicalOp::RemoveOp { input, .. }
        | LogicalOp::Delete { input, .. }
        | LogicalOp::Foreach { input, .. } => below(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            let mut vars = below(left);
            vars.extend(below(right));
            vars
        }
        LogicalOp::Unwind {
            input, variable, ..
        } => {
            let mut vars = below(input);
            vars.push(variable.clone());
            vars
        }
        LogicalOp::ProcedureCall { input, yields, .. } => {
            let mut vars = below(input);
            vars.extend(yields.iter().flatten().map(|y| y.variable.clone()));
            vars
        }
        _ => Vec::new(),
    }
}

/// The variables both sides of a join bind, each once, in the order `right`
/// binds them: what their rows are joined on. None makes it a product.
pub(crate) fn shared_variables(left: &LogicalOp, right: &LogicalOp) -> Vec<String> {
    let bound = collect_op_variables(left);
    let mut shared: Vec<String> = Vec::new();
    for name in collect_op_variables(right) {
        // Nodes without a name share the empty one and nothing else.
        if !name.is_empty() && bound.contains(&name) && !shared.contains(&name) {
            shared.push(name);
        }
    }
    shared
}

/// A scan the right side of a join starts with, of a node its left side binds
/// too: it need read only the nodes the left rows bind.
pub(crate) struct BoundStart<'p> {
    /// The variable of the scan, where the plan keeps it.
    pub(crate) variable: &'p String,
    /// The shared nodes the walk out of the scan reaches.
    pub(crate) reached: Vec<&'p String>,
}

/// The scans of `right` that find a variable in `shared`. A scan under an
/// operator that keeps some of its rows by the others, a LIMIT or a top K, is
/// not one: with fewer rows it would keep different ones.
pub(crate) fn bound_starts<'p>(
    right: &'p LogicalOp,
    shared: &[impl AsRef<str>],
) -> Vec<BoundStart<'p>> {
    fn visit<'p, S: AsRef<str>>(
        op: &'p LogicalOp,
        shared: &[S],
        mut reached: Vec<&'p String>,
        out: &mut Vec<BoundStart<'p>>,
    ) {
        let is_shared = |name: &String| shared.iter().any(|s| s.as_ref() == name);
        match op {
            LogicalOp::NodeScan { variable, .. } if is_shared(variable) => {
                reached.retain(|name| *name != variable);
                out.push(BoundStart { variable, reached });
            }
            LogicalOp::Traverse {
                input,
                target_variable,
                ..
            } => {
                if is_shared(target_variable) && !reached.contains(&target_variable) {
                    reached.push(target_variable);
                }
                visit(input, shared, reached, out);
            }
            LogicalOp::Filter { input, .. }
            | LogicalOp::VectorFilter { input, .. }
            | LogicalOp::TextFilter { input, .. }
            | LogicalOp::TextPredicate { input, .. }
            | LogicalOp::EncryptedFilter { input, .. }
            | LogicalOp::ShortestPath { input, .. } => visit(input, shared, reached, out),
            LogicalOp::CartesianProduct { left, right } => {
                visit(left, shared, Vec::new(), out);
                visit(right, shared, Vec::new(), out);
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    visit(right, shared, Vec::new(), &mut out);
    out
}

/// Collect all variable names referenced in an expression.
///
/// Walks the expression tree and returns every `Variable(name)` and
/// the base variable from `PropertyAccess { expr: Variable(name), .. }`.
fn collect_expr_variables(expr: &Expr) -> Vec<String> {
    let mut vars = Vec::new();
    collect_expr_variables_inner(expr, &mut vars);
    vars
}

fn collect_expr_variables_inner(expr: &Expr, vars: &mut Vec<String>) {
    match expr {
        Expr::Variable(name) => vars.push(name.clone()),
        Expr::PropertyAccess { expr, .. } => collect_expr_variables_inner(expr, vars),
        Expr::BinaryOp { left, right, .. } => {
            collect_expr_variables_inner(left, vars);
            collect_expr_variables_inner(right, vars);
        }
        Expr::UnaryOp { expr, .. } => collect_expr_variables_inner(expr, vars),
        Expr::FunctionCall { args: items, .. } | Expr::List(items) => {
            for item in items {
                collect_expr_variables_inner(item, vars);
            }
        }
        Expr::MapProjection { expr, items } => {
            collect_expr_variables_inner(expr, vars);
            for item in items {
                if let MapProjectionItem::Computed(_, e) = item {
                    collect_expr_variables_inner(e, vars);
                }
            }
        }
        Expr::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            if let Some(op) = operand {
                collect_expr_variables_inner(op, vars);
            }
            for (cond, result) in when_clauses {
                collect_expr_variables_inner(cond, vars);
                collect_expr_variables_inner(result, vars);
            }
            if let Some(el) = else_clause {
                collect_expr_variables_inner(el, vars);
            }
        }
        Expr::In { expr, list } => {
            collect_expr_variables_inner(expr, vars);
            collect_expr_variables_inner(list, vars);
        }
        Expr::IsNull { expr, .. } => collect_expr_variables_inner(expr, vars),
        Expr::IsTyped { expr, .. } => collect_expr_variables_inner(expr, vars),
        Expr::StringMatch { expr, pattern, .. } => {
            collect_expr_variables_inner(expr, vars);
            collect_expr_variables_inner(pattern, vars);
        }
        Expr::MapLiteral(entries) => {
            for (_, e) in entries {
                collect_expr_variables_inner(e, vars);
            }
        }
        Expr::PatternPredicate(pattern) => collect_pattern_references(pattern, vars),
        Expr::Subscript { expr, index } => {
            collect_expr_variables_inner(expr, vars);
            collect_expr_variables_inner(index, vars);
        }
        Expr::Slice { expr, start, end } => {
            collect_expr_variables_inner(expr, vars);
            if let Some(s) = start {
                collect_expr_variables_inner(s, vars);
            }
            if let Some(e) = end {
                collect_expr_variables_inner(e, vars);
            }
        }
        Expr::Reduce {
            acc,
            init,
            var,
            list,
            expr,
        } => {
            collect_expr_variables_inner(init, vars);
            collect_expr_variables_inner(list, vars);
            // acc / var are bound locally inside the fold; drop them from the
            // outer variable dependencies of the step expression.
            let mut inner = Vec::new();
            collect_expr_variables_inner(expr, &mut inner);
            vars.extend(inner.into_iter().filter(|v| v != acc && v != var));
        }
        Expr::ListPredicate {
            var, list, pred, ..
        } => {
            collect_expr_variables_inner(list, vars);
            let mut inner = Vec::new();
            collect_expr_variables_inner(pred, &mut inner);
            vars.extend(inner.into_iter().filter(|v| v != var));
        }
        Expr::ListComprehension {
            var,
            list,
            pred,
            map,
        } => {
            collect_expr_variables_inner(list, vars);
            let mut inner = Vec::new();
            if let Some(p) = pred {
                collect_expr_variables_inner(p, &mut inner);
            }
            if let Some(m) = map {
                collect_expr_variables_inner(m, &mut inner);
            }
            vars.extend(inner.into_iter().filter(|v| v != var));
        }
        // Inner MATCH binds its own scope; outer-correlation vars are
        // provisioned by the outer clauses — no extra deps contributed here.
        Expr::ExistsSubquery(_)
        | Expr::CountSubquery(_)
        | Expr::CollectSubquery { .. }
        | Expr::PatternComprehension { .. } => {}
        Expr::Literal(_) | Expr::Parameter(_) | Expr::Star => {}
    }
}

/// Collect the variables a pattern predicate names and those its property
/// expressions reference.
fn collect_pattern_references(pattern: &Pattern, vars: &mut Vec<String>) {
    for elem in &pattern.elements {
        let (variable, properties) = match elem {
            PatternElement::Node(node) => (&node.variable, &node.properties),
            PatternElement::Relationship(rel) => (&rel.variable, &rel.properties),
        };
        vars.extend(variable.clone());
        for (_, value) in properties {
            collect_expr_variables_inner(value, vars);
        }
    }
}

/// Flatten nested AND expressions into a flat list of conjuncts.
/// `a AND b AND c` → `[a, b, c]`
fn flatten_and(expr: &Expr) -> Vec<Expr> {
    match expr {
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            let mut result = flatten_and(left);
            result.extend(flatten_and(right));
            result
        }
        other => vec![other.clone()],
    }
}

/// Combine a list of predicates into a single AND expression.
/// Caller guarantees at least one predicate (only called when `!remaining.is_empty()`).
fn conjoin_predicates(mut predicates: Vec<Expr>) -> Expr {
    // Safe: called only from apply_compound_where when predicates is non-empty.
    let first = predicates.remove(0);
    predicates
        .into_iter()
        .fold(first, |acc, pred| Expr::BinaryOp {
            left: Box::new(acc),
            op: BinaryOperator::And,
            right: Box::new(pred),
        })
}

fn try_extract_text_filter(expr: &Expr, input: LogicalOp) -> Option<LogicalOp> {
    let Expr::FunctionCall { name, args, .. } = expr else {
        return None;
    };
    if !super::text_searches::is_text_match(name) {
        return None;
    }
    let (text, query, language) = match args.as_slice() {
        [text, query] => (text, query, None),
        [text, query, language] => (text, query, Some(language)),
        _ => return None,
    };
    // Index searches need terms that are constant across rows in one call.
    let term = |arg: &Expr| match arg {
        Expr::Literal(_) | Expr::Parameter(_) => super::lower_expr(arg).ok(),
        _ => None,
    };
    let query = term(query)?;
    let language = match language {
        Some(language) => Some(term(language)?),
        None => None,
    };
    let text_expr = super::lower_expr(text).ok()?;
    let label = super::text_searches::proven_label(&input, &text_expr).map(str::to_owned);
    Some(LogicalOp::TextFilter {
        input: Box::new(input),
        text_expr,
        label,
        query,
        language,
        score_column: None,
    })
}

/// An `encrypted_match` of a variable's property and a token that is the same
/// for every row, whose entries one read finds for all of them. Any other
/// shape is evaluated per row.
fn try_extract_encrypted_filter(expr: &Expr, input: LogicalOp) -> Option<LogicalOp> {
    let Expr::FunctionCall { name, args, .. } = expr else {
        return None;
    };
    let [field, token @ (Expr::Literal(_) | Expr::Parameter(_))] = args.as_slice() else {
        return None;
    };
    if !name.eq_ignore_ascii_case("encrypted_match") {
        return None;
    }
    let field_expr = super::lower_expr(field).ok()?;
    crate::executor::eval_neutral::variable_property(&field_expr)?;
    Some(LogicalOp::EncryptedFilter {
        input: Box::new(input),
        field_expr,
        token_expr: super::lower_expr(token).ok()?,
    })
}

// =============================================================================
// rrf_score planner post-pass
// =============================================================================

/// Signature captured from the first `rrf_score(...)` / `cc_score(...)` /
/// `dbsf_score(...)` call-site encountered. Multiple call-sites must all
/// produce identical signatures (same method list, same query parts, same
/// fusion variant).
#[derive(Debug, Clone, PartialEq)]
struct RrfCallSig {
    methods: Vec<crate::plan::expr::Expr>,
    query_vector: Option<crate::plan::expr::Expr>,
    query_text: Option<crate::plan::expr::Expr>,
    fusion: crate::planner::logical::FusionStrategy,
}

/// Tags the three fusion scalars by name so the parser can dispatch the
/// correct argument shape (RRF: 2 args, CC/DBSF: 3 args including weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FusionScalar {
    Rrf,
    Cc,
    Dbsf,
}

impl FusionScalar {
    fn fn_name(self) -> &'static str {
        match self {
            Self::Rrf => "rrf_score",
            Self::Cc => "cc_score",
            Self::Dbsf => "dbsf_score",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "rrf_score" => Some(Self::Rrf),
            "cc_score" => Some(Self::Cc),
            "dbsf_score" => Some(Self::Dbsf),
            _ => None,
        }
    }
}

/// Returns true if any function call in a neutral expression tree has a name
/// satisfying `pred`. Used to enforce illegal-position rules (fusion-score /
/// doc-score scoring functions) on neutral operator fields such as LIMIT/SKIP
/// counts. A scoring call inside a correlated subplan is scoped to that
/// subquery, not the enclosing expression, so subplan forms do not count.
pub(super) fn neutral_expr_contains_call(
    expr: &crate::plan::expr::Expr,
    pred: &dyn Fn(&str) -> bool,
) -> bool {
    use crate::plan::expr::{Expr as PExpr, MapProjItem};
    match expr {
        PExpr::Call { name, args, .. } => {
            pred(name) || args.iter().any(|a| neutral_expr_contains_call(a, pred))
        }
        PExpr::Property { base, .. } => neutral_expr_contains_call(base, pred),
        PExpr::Binary { left, right, .. } => {
            neutral_expr_contains_call(left, pred) || neutral_expr_contains_call(right, pred)
        }
        PExpr::Unary { operand, .. } => neutral_expr_contains_call(operand, pred),
        PExpr::List(items) => items.iter().any(|e| neutral_expr_contains_call(e, pred)),
        PExpr::Map(entries) => entries
            .iter()
            .any(|(_, v)| neutral_expr_contains_call(v, pred)),
        PExpr::MapProjection { base, items } => {
            neutral_expr_contains_call(base, pred)
                || items.iter().any(|it| match it {
                    MapProjItem::Computed(_, e) => neutral_expr_contains_call(e, pred),
                    MapProjItem::Property(_) => false,
                })
        }
        PExpr::In { item, list } => {
            neutral_expr_contains_call(item, pred) || neutral_expr_contains_call(list, pred)
        }
        PExpr::IsNull { operand, .. } | PExpr::IsTyped { operand, .. } => {
            neutral_expr_contains_call(operand, pred)
        }
        PExpr::StringMatch { value, pattern, .. } => {
            neutral_expr_contains_call(value, pred) || neutral_expr_contains_call(pattern, pred)
        }
        PExpr::Case {
            operand,
            branches,
            otherwise,
        } => {
            operand
                .as_deref()
                .is_some_and(|e| neutral_expr_contains_call(e, pred))
                || branches.iter().any(|(w, t)| {
                    neutral_expr_contains_call(w, pred) || neutral_expr_contains_call(t, pred)
                })
                || otherwise
                    .as_deref()
                    .is_some_and(|e| neutral_expr_contains_call(e, pred))
        }
        PExpr::Subscript { base, index } => {
            neutral_expr_contains_call(base, pred) || neutral_expr_contains_call(index, pred)
        }
        PExpr::Slice { base, start, end } => {
            neutral_expr_contains_call(base, pred)
                || start
                    .as_deref()
                    .is_some_and(|e| neutral_expr_contains_call(e, pred))
                || end
                    .as_deref()
                    .is_some_and(|e| neutral_expr_contains_call(e, pred))
        }
        PExpr::ListComprehension {
            list, filter, map, ..
        } => {
            neutral_expr_contains_call(list, pred)
                || filter
                    .as_deref()
                    .is_some_and(|e| neutral_expr_contains_call(e, pred))
                || map
                    .as_deref()
                    .is_some_and(|e| neutral_expr_contains_call(e, pred))
        }
        PExpr::ListQuantifier {
            list, predicate, ..
        } => neutral_expr_contains_call(list, pred) || neutral_expr_contains_call(predicate, pred),
        PExpr::Reduce {
            init, list, step, ..
        } => {
            neutral_expr_contains_call(init, pred)
                || neutral_expr_contains_call(list, pred)
                || neutral_expr_contains_call(step, pred)
        }
        PExpr::ExistsSubplan(_)
        | PExpr::CountSubplan(_)
        | PExpr::CollectSubplan { .. }
        | PExpr::PatternComprehension { .. }
        | PExpr::Literal(_)
        | PExpr::Parameter(_)
        | PExpr::Variable(_)
        | PExpr::Star => false,
    }
}

// ---- Fusion-rewrite machinery (neutral IR) ----
// The post-build fusion rewrite runs over Project and Sort items, both of which
// carry the neutral expression IR.

fn match_fusion_call_neutral(
    expr: &crate::plan::expr::Expr,
) -> Option<(FusionScalar, &[crate::plan::expr::Expr])> {
    if let crate::plan::expr::Expr::Call { name, args, .. } = expr
        && let Some(kind) = FusionScalar::from_name(name)
    {
        return Some((kind, args));
    }
    None
}

fn parse_fusion_weights_neutral(
    expr: &crate::plan::expr::Expr,
    kind: FusionScalar,
) -> Result<std::collections::BTreeMap<String, f64>, PlanError> {
    use crate::plan::expr::{Expr as PExpr, UnOp};
    let fields = match expr {
        PExpr::Map(fields) => fields,
        other => {
            return Err(PlanError::RrfScoreQueryShape {
                got: format!(
                    "{}: weights must be a map literal, got {other:?}",
                    kind.fn_name()
                ),
            });
        }
    };
    let mut weights = std::collections::BTreeMap::new();
    for (key, value) in fields {
        let key_str = match key.as_str() {
            "vector" | "text" => key.clone(),
            other => {
                return Err(PlanError::RrfScoreQueryShape {
                    got: format!(
                        "{}: weights has unknown key `{other}` (expected `vector` and/or `text`)",
                        kind.fn_name()
                    ),
                });
            }
        };
        let w = match value {
            PExpr::Literal(Value::Float(f)) => *f,
            PExpr::Literal(Value::Int(i)) => *i as f64,
            PExpr::Unary {
                op: UnOp::Neg,
                operand: inner,
            } => match inner.as_ref() {
                PExpr::Literal(Value::Float(f)) => -*f,
                PExpr::Literal(Value::Int(i)) => -(*i as f64),
                _ => {
                    return Err(PlanError::RrfScoreQueryShape {
                        got: format!(
                            "{}: weight for `{key_str}` must be a numeric literal, got {value:?}",
                            kind.fn_name()
                        ),
                    });
                }
            },
            other => {
                return Err(PlanError::RrfScoreQueryShape {
                    got: format!(
                        "{}: weight for `{key_str}` must be a numeric literal, got {other:?}",
                        kind.fn_name()
                    ),
                });
            }
        };
        if !w.is_finite() || w < 0.0 {
            return Err(PlanError::RrfScoreQueryShape {
                got: format!(
                    "{}: weight for `{key_str}` must be a finite non-negative number, got {w}",
                    kind.fn_name()
                ),
            });
        }
        weights.insert(key_str, w);
    }
    if weights.is_empty() {
        return Err(PlanError::RrfScoreQueryShape {
            got: format!(
                "{}: weights map is empty (needs at least one of `vector`, `text`)",
                kind.fn_name()
            ),
        });
    }
    Ok(weights)
}

fn parse_fusion_signature_neutral(
    kind: FusionScalar,
    args: &[crate::plan::expr::Expr],
) -> Result<RrfCallSig, PlanError> {
    use crate::plan::expr::Expr as PExpr;
    let expected_arity = match kind {
        FusionScalar::Rrf => 2,
        FusionScalar::Cc | FusionScalar::Dbsf => 3,
    };
    if args.len() != expected_arity {
        return Err(PlanError::RrfScoreArity);
    }
    let methods = match &args[0] {
        PExpr::List(items) if !items.is_empty() => items.clone(),
        PExpr::List(_) => {
            return Err(PlanError::RrfScoreMethodsShape {
                got: "empty list".to_string(),
            });
        }
        other => {
            return Err(PlanError::RrfScoreMethodsShape {
                got: format!("{other:?}"),
            });
        }
    };
    let (query_vector, query_text) = match &args[1] {
        PExpr::Map(fields) => {
            let mut qv = None;
            let mut qt = None;
            for (k, v) in fields {
                match k.as_str() {
                    "vector" => qv = Some(v.clone()),
                    "text" => qt = Some(v.clone()),
                    other => {
                        return Err(PlanError::RrfScoreQueryShape {
                            got: format!(
                                "map with unknown key `{other}` (expected `vector` and/or `text`)"
                            ),
                        });
                    }
                }
            }
            if qv.is_none() && qt.is_none() {
                return Err(PlanError::RrfScoreQueryShape {
                    got: "empty map (needs at least one of `vector`, `text`)".to_string(),
                });
            }
            (qv, qt)
        }
        // The map itself is known at execution: each method reads its part.
        query @ (PExpr::Parameter(_) | PExpr::Variable(_)) => {
            let part = |key: &str| {
                Some(PExpr::Property {
                    base: Box::new(query.clone()),
                    key: key.to_string(),
                })
            };
            (part("vector"), part("text"))
        }
        other => {
            return Err(PlanError::RrfScoreQueryShape {
                got: format!("{other:?}"),
            });
        }
    };
    let fusion = match kind {
        FusionScalar::Rrf => crate::planner::logical::FusionStrategy::Rrf { k: 60 },
        FusionScalar::Cc => crate::planner::logical::FusionStrategy::ConvexCombination {
            weights: parse_fusion_weights_neutral(&args[2], kind)?,
        },
        FusionScalar::Dbsf => crate::planner::logical::FusionStrategy::Dbsf {
            weights: parse_fusion_weights_neutral(&args[2], kind)?,
        },
    };
    Ok(RrfCallSig {
        methods,
        query_vector,
        query_text,
        fusion,
    })
}

fn collect_rrf_sig_in_expr_neutral(
    expr: &crate::plan::expr::Expr,
    found: &mut Option<RrfCallSig>,
    location: &str,
) -> Result<(), PlanError> {
    use crate::plan::expr::Expr as PExpr;
    if let Some((kind, args)) = match_fusion_call_neutral(expr) {
        let sig = parse_fusion_signature_neutral(kind, args)?;
        match found {
            None => *found = Some(sig),
            Some(existing) if *existing == sig => {}
            Some(_) => {
                return Err(PlanError::RrfScoreMultipleCalls {
                    location: location.to_string(),
                });
            }
        }
        return Ok(());
    }
    match expr {
        PExpr::Binary { left, right, .. } => {
            collect_rrf_sig_in_expr_neutral(left, found, location)?;
            collect_rrf_sig_in_expr_neutral(right, found, location)?;
        }
        PExpr::Unary { operand, .. } => collect_rrf_sig_in_expr_neutral(operand, found, location)?,
        PExpr::Property { base, .. } => collect_rrf_sig_in_expr_neutral(base, found, location)?,
        PExpr::List(items) => {
            for it in items {
                collect_rrf_sig_in_expr_neutral(it, found, location)?;
            }
        }
        PExpr::Map(fields) => {
            for (_, v) in fields {
                collect_rrf_sig_in_expr_neutral(v, found, location)?;
            }
        }
        PExpr::Call { args, .. } => {
            for a in args {
                collect_rrf_sig_in_expr_neutral(a, found, location)?;
            }
        }
        PExpr::In { item, list } => {
            collect_rrf_sig_in_expr_neutral(item, found, location)?;
            collect_rrf_sig_in_expr_neutral(list, found, location)?;
        }
        PExpr::IsNull { operand, .. } => collect_rrf_sig_in_expr_neutral(operand, found, location)?,
        PExpr::StringMatch { value, pattern, .. } => {
            collect_rrf_sig_in_expr_neutral(value, found, location)?;
            collect_rrf_sig_in_expr_neutral(pattern, found, location)?;
        }
        PExpr::Subscript { base, index } => {
            collect_rrf_sig_in_expr_neutral(base, found, location)?;
            collect_rrf_sig_in_expr_neutral(index, found, location)?;
        }
        PExpr::Case {
            operand,
            branches,
            otherwise,
        } => {
            if let Some(o) = operand.as_deref() {
                collect_rrf_sig_in_expr_neutral(o, found, location)?;
            }
            for (c, v) in branches {
                collect_rrf_sig_in_expr_neutral(c, found, location)?;
                collect_rrf_sig_in_expr_neutral(v, found, location)?;
            }
            if let Some(e) = otherwise.as_deref() {
                collect_rrf_sig_in_expr_neutral(e, found, location)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn rewrite_rrf_in_expr_neutral(expr: &mut crate::plan::expr::Expr) {
    use crate::plan::expr::Expr as PExpr;
    if let PExpr::Call { name, .. } = expr
        && let Some(kind) = FusionScalar::from_name(name)
    {
        let column = match kind {
            FusionScalar::Rrf => "__rrf_score__",
            FusionScalar::Cc | FusionScalar::Dbsf => "__hybrid_score__",
        };
        *expr = PExpr::Variable(column.to_string());
        return;
    }
    match expr {
        PExpr::Binary { left, right, .. } => {
            rewrite_rrf_in_expr_neutral(left);
            rewrite_rrf_in_expr_neutral(right);
        }
        PExpr::Unary { operand, .. } => rewrite_rrf_in_expr_neutral(operand),
        PExpr::Property { base, .. } => rewrite_rrf_in_expr_neutral(base),
        PExpr::List(items) => {
            for it in items {
                rewrite_rrf_in_expr_neutral(it);
            }
        }
        PExpr::Map(fields) => {
            for (_, v) in fields {
                rewrite_rrf_in_expr_neutral(v);
            }
        }
        PExpr::Call { args, .. } => {
            for a in args {
                rewrite_rrf_in_expr_neutral(a);
            }
        }
        PExpr::In { item, list } => {
            rewrite_rrf_in_expr_neutral(item);
            rewrite_rrf_in_expr_neutral(list);
        }
        PExpr::IsNull { operand, .. } => rewrite_rrf_in_expr_neutral(operand),
        PExpr::StringMatch { value, pattern, .. } => {
            rewrite_rrf_in_expr_neutral(value);
            rewrite_rrf_in_expr_neutral(pattern);
        }
        PExpr::Subscript { base, index } => {
            rewrite_rrf_in_expr_neutral(base);
            rewrite_rrf_in_expr_neutral(index);
        }
        PExpr::Case {
            operand,
            branches,
            otherwise,
        } => {
            if let Some(o) = operand.as_deref_mut() {
                rewrite_rrf_in_expr_neutral(o);
            }
            for (c, v) in branches {
                rewrite_rrf_in_expr_neutral(c);
                rewrite_rrf_in_expr_neutral(v);
            }
            if let Some(e) = otherwise.as_deref_mut() {
                rewrite_rrf_in_expr_neutral(e);
            }
        }
        _ => {}
    }
}

/// Wrap the input of the topmost Project with a RankFuse operator, rewrite
/// rrf_score call-sites, and (if Sort references `__rrf_score__` directly)
/// inject a pass-through projection item so the score survives into Sort.
///
/// Expected plan shapes after this transform:
/// - `Limit → Sort → Project(rewritten, may include pass-through) → RankFuse → rest`
/// - `Sort → Project(rewritten, with pass-through) → RankFuse → rest`
/// - `Project(rewritten) → RankFuse → rest`
fn rewrite_rrf_score(op: LogicalOp) -> Result<LogicalOp, PlanError> {
    // First pass: detect illegal placements (any RRF reference in Filter/WHERE,
    // Aggregate group_by, Merge ON MATCH, etc.) — anywhere that isn't Project
    // items or Sort items.
    validate_rrf_placement(&op)?;

    // Collect the RRF signature from Project / Sort items only.
    let mut sig: Option<RrfCallSig> = None;
    collect_rrf_sig(&op, &mut sig)?;

    let Some(sig) = sig else {
        // No rrf_score usage — return unchanged.
        return Ok(op);
    };

    // Wrap the topmost Project.input with RankFuse and rewrite items.
    let mut sort_touches_rrf = false;
    let op = wrap_rank_fuse(op, &sig, &mut sort_touches_rrf);

    // If Sort (or any op ABOVE Project) referenced __rrf_score__ directly, the
    // Project must pass __rrf_score__ through.
    let op = if sort_touches_rrf {
        ensure_rrf_passthrough(op)
    } else {
        op
    };

    Ok(op)
}

/// Verify no `rrf_score(...)` appears in an illegal position (WHERE,
/// aggregate args, pattern filters, etc.). Only Project items and Sort items
/// are legal sites.
fn validate_rrf_placement(op: &LogicalOp) -> Result<(), PlanError> {
    match op {
        LogicalOp::Filter { input, predicate } => {
            if neutral_expr_contains_call(predicate, &|n| FusionScalar::from_name(n).is_some()) {
                return Err(PlanError::RrfScoreIllegalPosition {
                    location: "WHERE clause".to_string(),
                });
            }
            validate_rrf_placement(input)
        }
        LogicalOp::Aggregate {
            input,
            group_by,
            aggregates,
            ..
        } => {
            for e in group_by {
                if neutral_expr_contains_call(&e.expr, &|n| FusionScalar::from_name(n).is_some()) {
                    return Err(PlanError::RrfScoreIllegalPosition {
                        location: "GROUP BY key".to_string(),
                    });
                }
            }
            for a in aggregates {
                if neutral_expr_contains_call(&a.arg, &|n| FusionScalar::from_name(n).is_some()) {
                    return Err(PlanError::RrfScoreIllegalPosition {
                        location: "aggregate function argument".to_string(),
                    });
                }
            }
            validate_rrf_placement(input)
        }
        LogicalOp::Project { input, items, .. } => {
            for it in items {
                // rrf_score is legal here; don't recurse into its args —
                // they're structural (method list + query map), not expressions
                // evaluated in the normal sense.
                if match_fusion_call_neutral(&it.expr).is_some() {
                    continue;
                }
                // Any OTHER rrf_score inside a nested expression is legal too
                // (we handle blends like `rrf_score(...) * 0.5 + x`).
            }
            validate_rrf_placement(input)
        }
        LogicalOp::Sort { input, items } => {
            for _it in items {
                // rrf_score legal in ORDER BY.
            }
            validate_rrf_placement(input)
        }
        LogicalOp::Limit { input, count } => {
            if neutral_expr_contains_call(count, &|n| FusionScalar::from_name(n).is_some()) {
                return Err(PlanError::RrfScoreIllegalPosition {
                    location: "LIMIT expression".to_string(),
                });
            }
            validate_rrf_placement(input)
        }
        LogicalOp::Skip { input, count } => {
            if neutral_expr_contains_call(count, &|n| FusionScalar::from_name(n).is_some()) {
                return Err(PlanError::RrfScoreIllegalPosition {
                    location: "SKIP expression".to_string(),
                });
            }
            validate_rrf_placement(input)
        }
        LogicalOp::Traverse { input, .. }
        | LogicalOp::VectorFilter { input, .. }
        | LogicalOp::VectorTopK { input, .. }
        | LogicalOp::EdgeVectorSearch { input, .. }
        | LogicalOp::TextFilter { input, .. }
        | LogicalOp::EncryptedFilter { input, .. }
        | LogicalOp::Unwind { input, .. }
        | LogicalOp::ShortestPath { input, .. }
        | LogicalOp::Update { input, .. }
        | LogicalOp::RemoveOp { input, .. }
        | LogicalOp::RetypeNode { input, .. }
        | LogicalOp::Delete { input, .. }
        | LogicalOp::DetachDocument { input, .. }
        | LogicalOp::ProcedureCall { input, .. }
        | LogicalOp::AttachDocument { input, .. } => validate_rrf_placement(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            validate_rrf_placement(left)?;
            validate_rrf_placement(right)
        }
        LogicalOp::CreateNode { input, .. } => {
            if let Some(inp) = input {
                validate_rrf_placement(inp)?;
            }
            Ok(())
        }
        LogicalOp::CreateEdge { input, .. } => validate_rrf_placement(input),
        LogicalOp::Merge { pattern, .. } | LogicalOp::Upsert { pattern, .. } => {
            validate_rrf_placement(pattern)
        }
        LogicalOp::RankFuse { input, .. } => validate_rrf_placement(input),
        _ => Ok(()),
    }
}

/// Traverse Project / Sort operators and collect the (single) RRF signature.
fn collect_rrf_sig(op: &LogicalOp, sig: &mut Option<RrfCallSig>) -> Result<(), PlanError> {
    match op {
        LogicalOp::Project { input, items, .. } => {
            for it in items {
                collect_rrf_sig_in_expr_neutral(&it.expr, sig, "RETURN")?;
            }
            collect_rrf_sig(input, sig)
        }
        LogicalOp::Sort { input, items } => {
            for it in items {
                collect_rrf_sig_in_expr_neutral(&it.expr, sig, "ORDER BY")?;
            }
            collect_rrf_sig(input, sig)
        }
        LogicalOp::Limit { input, .. } | LogicalOp::Skip { input, .. } => {
            collect_rrf_sig(input, sig)
        }
        _ => Ok(()),
    }
}

/// Walk to the innermost Project and wrap its input with RankFuse. Rewrite all
/// `rrf_score(...)` usages to `Variable("__rrf_score__")` in Project / Sort
/// items along the way. Sets `sort_touches_rrf` if a Sort item directly
/// references rrf_score (which, after rewrite, becomes a Variable ref that
/// Project must preserve).
fn wrap_rank_fuse(op: LogicalOp, sig: &RrfCallSig, sort_touches_rrf: &mut bool) -> LogicalOp {
    match op {
        LogicalOp::Project {
            input,
            mut items,
            distinct,
            asked_revisions,
        } => {
            // Rewrite items first.
            for it in items.iter_mut() {
                rewrite_rrf_in_expr_neutral(&mut it.expr);
            }
            // Project.input is where we place RankFuse. Don't recurse further
            // into Project.input — RankFuse wraps whatever match/filter/traverse
            // subtree sits below Project.
            let fused_input = LogicalOp::RankFuse {
                input,
                methods: sig.methods.clone(),
                query_vector: sig.query_vector.clone(),
                query_text: sig.query_text.clone(),
                shard_overfetch_cap: None,
                fusion: sig.fusion.clone(),
            };
            LogicalOp::Project {
                input: Box::new(fused_input),
                items,
                distinct,
                asked_revisions,
            }
        }
        LogicalOp::Sort { input, mut items } => {
            for it in items.iter_mut() {
                if neutral_expr_contains_call(&it.expr, &|n| FusionScalar::from_name(n).is_some()) {
                    *sort_touches_rrf = true;
                }
                rewrite_rrf_in_expr_neutral(&mut it.expr);
            }
            LogicalOp::Sort {
                input: Box::new(wrap_rank_fuse(*input, sig, sort_touches_rrf)),
                items,
            }
        }
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(wrap_rank_fuse(*input, sig, sort_touches_rrf)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(wrap_rank_fuse(*input, sig, sort_touches_rrf)),
            count,
        },
        // No Project found along the Sort/Limit/Skip spine — just return as-is.
        // (A plan with Sort referencing rrf_score() but NO Project is ill-formed,
        // but we let the executor guard handle it.)
        other => other,
    }
}

/// If Project's items don't already include `__rrf_score__`, inject a
/// pass-through so Sort (above Project) can read it via `Variable("__rrf_score__")`.
fn ensure_rrf_passthrough(op: LogicalOp) -> LogicalOp {
    match op {
        LogicalOp::Project {
            input,
            mut items,
            distinct,
            asked_revisions,
        } => {
            let already_present = items.iter().any(|it| {
                it.alias.as_deref() == Some("__rrf_score__")
                    || matches!(&it.expr, crate::plan::expr::Expr::Variable(v) if v == "__rrf_score__")
            });
            if !already_present {
                items.push(ProjectItem {
                    expr: crate::plan::expr::Expr::Variable("__rrf_score__".to_string()),
                    alias: Some("__rrf_score__".to_string()),
                    kinds: None,
                    slot: None,
                });
            }
            LogicalOp::Project {
                input,
                items,
                distinct,
                asked_revisions,
            }
        }
        LogicalOp::Sort { input, items } => LogicalOp::Sort {
            input: Box::new(ensure_rrf_passthrough(*input)),
            items,
        },
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(ensure_rrf_passthrough(*input)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(ensure_rrf_passthrough(*input)),
            count,
        },
        other => other,
    }
}

// =============================================================================
// doc_score planner post-pass
// =============================================================================

/// Canonical signature captured from a `doc_score(...)` call-site. Multiple
/// call-sites in one plan must all produce the same signature.
#[derive(Debug, Clone, PartialEq)]
struct DocScoreSig {
    doc_variable: String,
    query_vector: crate::plan::expr::Expr,
    alpha: crate::plan::expr::Expr,
    beta: crate::plan::expr::Expr,
    gamma: crate::plan::expr::Expr,
}

/// Canonical default weight expressions for doc_score.
fn default_doc_weight(value: f64) -> crate::plan::expr::Expr {
    crate::plan::expr::Expr::Literal(Value::Float(value))
}

// ---- Neutral-IR twins of the doc-score rewrite machinery (Project path) ----

fn match_doc_score_neutral(expr: &crate::plan::expr::Expr) -> Option<&[crate::plan::expr::Expr]> {
    if let crate::plan::expr::Expr::Call { name, args, .. } = expr
        && name == "doc_score"
    {
        return Some(args);
    }
    None
}

fn parse_doc_signature_neutral(args: &[crate::plan::expr::Expr]) -> Result<DocScoreSig, PlanError> {
    use crate::plan::expr::Expr as PExpr;
    if args.len() < 2 || args.len() > 5 || args.len() == 4 {
        return Err(PlanError::DocScoreArity { got: args.len() });
    }
    let doc_variable = match &args[0] {
        PExpr::Variable(v) => v.clone(),
        other => {
            return Err(PlanError::DocScoreDocShape {
                got: format!("{other:?}"),
            });
        }
    };
    let query_vector = args[1].clone();
    let (alpha, beta, gamma) = match args.len() {
        2 => (
            default_doc_weight(0.5),
            default_doc_weight(0.3),
            default_doc_weight(0.2),
        ),
        3 => match &args[2] {
            PExpr::Map(fields) => {
                let mut a = default_doc_weight(0.5);
                let mut b = default_doc_weight(0.3);
                let mut g = default_doc_weight(0.2);
                for (k, v) in fields {
                    match k.as_str() {
                        "alpha" => a = v.clone(),
                        "beta" => b = v.clone(),
                        "gamma" => g = v.clone(),
                        other => {
                            return Err(PlanError::DocScoreWeightsShape {
                                got: format!(
                                    "map with unknown key `{other}` (expected `alpha`, `beta`, `gamma`)"
                                ),
                            });
                        }
                    }
                }
                (a, b, g)
            }
            other => {
                return Err(PlanError::DocScoreWeightsShape {
                    got: format!("single-arg weights must be a map literal, got {other:?}"),
                });
            }
        },
        5 => (args[2].clone(), args[3].clone(), args[4].clone()),
        _ => unreachable!("arity guard above excludes other lengths"),
    };
    Ok(DocScoreSig {
        doc_variable,
        query_vector,
        alpha,
        beta,
        gamma,
    })
}

fn collect_doc_sig_in_expr_neutral(
    expr: &crate::plan::expr::Expr,
    found: &mut Option<DocScoreSig>,
    location: &str,
) -> Result<(), PlanError> {
    use crate::plan::expr::Expr as PExpr;
    if let Some(args) = match_doc_score_neutral(expr) {
        let sig = parse_doc_signature_neutral(args)?;
        match found {
            None => *found = Some(sig),
            Some(existing) if *existing == sig => {}
            Some(_) => {
                return Err(PlanError::DocScoreMultipleCalls {
                    location: location.to_string(),
                });
            }
        }
        return Ok(());
    }
    match expr {
        PExpr::Binary { left, right, .. } => {
            collect_doc_sig_in_expr_neutral(left, found, location)?;
            collect_doc_sig_in_expr_neutral(right, found, location)?;
        }
        PExpr::Unary { operand, .. } => collect_doc_sig_in_expr_neutral(operand, found, location)?,
        PExpr::Property { base, .. } => collect_doc_sig_in_expr_neutral(base, found, location)?,
        PExpr::List(items) => {
            for it in items {
                collect_doc_sig_in_expr_neutral(it, found, location)?;
            }
        }
        PExpr::Map(fields) => {
            for (_, v) in fields {
                collect_doc_sig_in_expr_neutral(v, found, location)?;
            }
        }
        PExpr::Call { args, .. } => {
            for a in args {
                collect_doc_sig_in_expr_neutral(a, found, location)?;
            }
        }
        PExpr::In { item, list } => {
            collect_doc_sig_in_expr_neutral(item, found, location)?;
            collect_doc_sig_in_expr_neutral(list, found, location)?;
        }
        PExpr::IsNull { operand, .. } => collect_doc_sig_in_expr_neutral(operand, found, location)?,
        PExpr::StringMatch { value, pattern, .. } => {
            collect_doc_sig_in_expr_neutral(value, found, location)?;
            collect_doc_sig_in_expr_neutral(pattern, found, location)?;
        }
        PExpr::Subscript { base, index } => {
            collect_doc_sig_in_expr_neutral(base, found, location)?;
            collect_doc_sig_in_expr_neutral(index, found, location)?;
        }
        PExpr::Case {
            operand,
            branches,
            otherwise,
        } => {
            if let Some(o) = operand.as_deref() {
                collect_doc_sig_in_expr_neutral(o, found, location)?;
            }
            for (c, v) in branches {
                collect_doc_sig_in_expr_neutral(c, found, location)?;
                collect_doc_sig_in_expr_neutral(v, found, location)?;
            }
            if let Some(e) = otherwise.as_deref() {
                collect_doc_sig_in_expr_neutral(e, found, location)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn rewrite_doc_in_expr_neutral(expr: &mut crate::plan::expr::Expr) {
    use crate::plan::expr::Expr as PExpr;
    if let PExpr::Call { name, .. } = expr
        && name == "doc_score"
    {
        *expr = PExpr::Variable("__doc_score__".to_string());
        return;
    }
    match expr {
        PExpr::Binary { left, right, .. } => {
            rewrite_doc_in_expr_neutral(left);
            rewrite_doc_in_expr_neutral(right);
        }
        PExpr::Unary { operand, .. } => rewrite_doc_in_expr_neutral(operand),
        PExpr::Property { base, .. } => rewrite_doc_in_expr_neutral(base),
        PExpr::List(items) => items.iter_mut().for_each(rewrite_doc_in_expr_neutral),
        PExpr::Map(fields) => fields
            .iter_mut()
            .for_each(|(_, v)| rewrite_doc_in_expr_neutral(v)),
        PExpr::Call { args, .. } => args.iter_mut().for_each(rewrite_doc_in_expr_neutral),
        PExpr::In { item, list } => {
            rewrite_doc_in_expr_neutral(item);
            rewrite_doc_in_expr_neutral(list);
        }
        PExpr::IsNull { operand, .. } => rewrite_doc_in_expr_neutral(operand),
        PExpr::StringMatch { value, pattern, .. } => {
            rewrite_doc_in_expr_neutral(value);
            rewrite_doc_in_expr_neutral(pattern);
        }
        PExpr::Subscript { base, index } => {
            rewrite_doc_in_expr_neutral(base);
            rewrite_doc_in_expr_neutral(index);
        }
        PExpr::Case {
            operand,
            branches,
            otherwise,
        } => {
            if let Some(o) = operand.as_deref_mut() {
                rewrite_doc_in_expr_neutral(o);
            }
            for (c, v) in branches {
                rewrite_doc_in_expr_neutral(c);
                rewrite_doc_in_expr_neutral(v);
            }
            if let Some(e) = otherwise.as_deref_mut() {
                rewrite_doc_in_expr_neutral(e);
            }
        }
        _ => {}
    }
}

/// Verify no `doc_score(...)` appears in an illegal position (WHERE, GROUP BY,
/// aggregate args, etc.). Only Project items and Sort items are legal sites.
fn validate_doc_placement(op: &LogicalOp) -> Result<(), PlanError> {
    match op {
        LogicalOp::Filter { input, predicate } => {
            if neutral_expr_contains_call(predicate, &|n| n == "doc_score") {
                return Err(PlanError::DocScoreIllegalPosition {
                    location: "WHERE clause".to_string(),
                });
            }
            validate_doc_placement(input)
        }
        LogicalOp::Aggregate {
            input,
            group_by,
            aggregates,
            ..
        } => {
            for e in group_by {
                if neutral_expr_contains_call(&e.expr, &|n| n == "doc_score") {
                    return Err(PlanError::DocScoreIllegalPosition {
                        location: "GROUP BY key".to_string(),
                    });
                }
            }
            for a in aggregates {
                if neutral_expr_contains_call(&a.arg, &|n| n == "doc_score") {
                    return Err(PlanError::DocScoreIllegalPosition {
                        location: "aggregate function argument".to_string(),
                    });
                }
            }
            validate_doc_placement(input)
        }
        LogicalOp::Project { input, .. } | LogicalOp::Sort { input, .. } => {
            validate_doc_placement(input)
        }
        LogicalOp::Limit { input, count } | LogicalOp::Skip { input, count } => {
            if neutral_expr_contains_call(count, &|n| n == "doc_score") {
                return Err(PlanError::DocScoreIllegalPosition {
                    location: "LIMIT/SKIP expression".to_string(),
                });
            }
            validate_doc_placement(input)
        }
        LogicalOp::Traverse { input, .. }
        | LogicalOp::VectorFilter { input, .. }
        | LogicalOp::VectorTopK { input, .. }
        | LogicalOp::EdgeVectorSearch { input, .. }
        | LogicalOp::TextFilter { input, .. }
        | LogicalOp::EncryptedFilter { input, .. }
        | LogicalOp::Unwind { input, .. }
        | LogicalOp::ShortestPath { input, .. }
        | LogicalOp::Update { input, .. }
        | LogicalOp::RemoveOp { input, .. }
        | LogicalOp::RetypeNode { input, .. }
        | LogicalOp::Delete { input, .. }
        | LogicalOp::DetachDocument { input, .. }
        | LogicalOp::ProcedureCall { input, .. }
        | LogicalOp::AttachDocument { input, .. } => validate_doc_placement(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            validate_doc_placement(left)?;
            validate_doc_placement(right)
        }
        LogicalOp::CreateNode { input, .. } => {
            if let Some(inp) = input {
                validate_doc_placement(inp)?;
            }
            Ok(())
        }
        LogicalOp::CreateEdge { input, .. } => validate_doc_placement(input),
        LogicalOp::Merge { pattern, .. } | LogicalOp::Upsert { pattern, .. } => {
            validate_doc_placement(pattern)
        }
        LogicalOp::RankFuse { input, .. } | LogicalOp::DocScore { input, .. } => {
            validate_doc_placement(input)
        }
        _ => Ok(()),
    }
}

fn collect_doc_sig(op: &LogicalOp, sig: &mut Option<DocScoreSig>) -> Result<(), PlanError> {
    match op {
        LogicalOp::Project { input, items, .. } => {
            for it in items {
                collect_doc_sig_in_expr_neutral(&it.expr, sig, "RETURN")?;
            }
            collect_doc_sig(input, sig)
        }
        LogicalOp::Sort { input, items } => {
            for it in items {
                collect_doc_sig_in_expr_neutral(&it.expr, sig, "ORDER BY")?;
            }
            collect_doc_sig(input, sig)
        }
        LogicalOp::Limit { input, .. } | LogicalOp::Skip { input, .. } => {
            collect_doc_sig(input, sig)
        }
        _ => Ok(()),
    }
}

fn wrap_doc_score(op: LogicalOp, sig: &DocScoreSig, sort_touches_doc: &mut bool) -> LogicalOp {
    match op {
        LogicalOp::Project {
            input,
            mut items,
            distinct,
            asked_revisions,
        } => {
            for it in items.iter_mut() {
                rewrite_doc_in_expr_neutral(&mut it.expr);
            }
            let fused_input = LogicalOp::DocScore {
                input,
                doc_variable: sig.doc_variable.clone(),
                query_vector: sig.query_vector.clone(),
                alpha: sig.alpha.clone(),
                beta: sig.beta.clone(),
                gamma: sig.gamma.clone(),
            };
            LogicalOp::Project {
                input: Box::new(fused_input),
                items,
                distinct,
                asked_revisions,
            }
        }
        LogicalOp::Sort { input, mut items } => {
            for it in items.iter_mut() {
                if neutral_expr_contains_call(&it.expr, &|n| n == "doc_score") {
                    *sort_touches_doc = true;
                }
                rewrite_doc_in_expr_neutral(&mut it.expr);
            }
            LogicalOp::Sort {
                input: Box::new(wrap_doc_score(*input, sig, sort_touches_doc)),
                items,
            }
        }
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(wrap_doc_score(*input, sig, sort_touches_doc)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(wrap_doc_score(*input, sig, sort_touches_doc)),
            count,
        },
        other => other,
    }
}

fn ensure_doc_passthrough(op: LogicalOp) -> LogicalOp {
    match op {
        LogicalOp::Project {
            input,
            mut items,
            distinct,
            asked_revisions,
        } => {
            let already_present = items.iter().any(|it| {
                it.alias.as_deref() == Some("__doc_score__")
                    || matches!(&it.expr, crate::plan::expr::Expr::Variable(v) if v == "__doc_score__")
            });
            if !already_present {
                items.push(ProjectItem {
                    expr: crate::plan::expr::Expr::Variable("__doc_score__".to_string()),
                    alias: Some("__doc_score__".to_string()),
                    kinds: None,
                    slot: None,
                });
            }
            LogicalOp::Project {
                input,
                items,
                distinct,
                asked_revisions,
            }
        }
        LogicalOp::Sort { input, items } => LogicalOp::Sort {
            input: Box::new(ensure_doc_passthrough(*input)),
            items,
        },
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(ensure_doc_passthrough(*input)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(ensure_doc_passthrough(*input)),
            count,
        },
        other => other,
    }
}

/// Planner pass: detect a temporal time-slice predicate in a Filter and lift
/// it into the immediately-below Traverse's `temporal_filter` field.
///
/// Recognises `temporal_active_at(r, $T)` (or with literal/Int argument):
/// → sets `upper_ms = T` (for bounded prefix scan) and `lower_ms = T`
///   (server-side `valid_to > T OR NULL` check after key decode).
///
/// Walks the tree recursively; only the immediate `Filter { Traverse }` pair
/// is rewritten. Other shapes fall through unchanged. The original Filter is
/// kept as a safety net for correctness — the predicate is evaluated again
/// against materialized rows. Eliminating it is a future optimization.
pub(crate) fn lift_temporal_filter(op: LogicalOp) -> LogicalOp {
    match op {
        LogicalOp::Filter { input, predicate } => {
            // Try to extract a temporal slice from this predicate.
            let candidate = extract_temporal_slice(&predicate);
            let lifted_input = match (candidate, *input) {
                (
                    Some((edge_var, upper_ms, lower_ms)),
                    LogicalOp::Traverse {
                        input: t_input,
                        source,
                        edge_types,
                        direction,
                        target_variable,
                        target_labels,
                        length,
                        edge_variable,
                        target_filters,
                        edge_filters,
                        temporal_filter,
                        path_variable,
                        repeat_guard,
                    },
                ) if edge_variable.as_deref() == Some(edge_var.as_str())
                    && temporal_filter.is_none() =>
                {
                    LogicalOp::Traverse {
                        input: Box::new(lift_temporal_filter(*t_input)),
                        source,
                        edge_types,
                        direction,
                        target_variable,
                        target_labels,
                        length,
                        edge_variable,
                        target_filters,
                        edge_filters,
                        temporal_filter: Some(crate::planner::logical::TemporalFilter {
                            edge_variable: edge_var,
                            upper_ms: Some(upper_ms),
                            lower_ms: Some(lower_ms),
                        }),
                        path_variable,
                        repeat_guard,
                    }
                }
                (_, other) => lift_temporal_filter(other),
            };
            LogicalOp::Filter {
                input: Box::new(lifted_input),
                predicate,
            }
        }
        // Recursive descent for everything else (preserves shape).
        LogicalOp::Project {
            input,
            items,
            distinct,
            asked_revisions,
        } => LogicalOp::Project {
            input: Box::new(lift_temporal_filter(*input)),
            items,
            distinct,
            asked_revisions,
        },
        LogicalOp::Sort { input, items } => LogicalOp::Sort {
            input: Box::new(lift_temporal_filter(*input)),
            items,
        },
        LogicalOp::Limit { input, count } => LogicalOp::Limit {
            input: Box::new(lift_temporal_filter(*input)),
            count,
        },
        LogicalOp::Skip { input, count } => LogicalOp::Skip {
            input: Box::new(lift_temporal_filter(*input)),
            count,
        },
        other => other,
    }
}

/// Inspect a Filter predicate and, if it is a literal-argument temporal
/// helper call, extract the edge variable name + the upper / lower millisecond
/// bounds that should be propagated as a `TemporalFilter` on the Traverse.
///
/// Recognises:
/// - `temporal_active_at(r, T)`  → `(r, upper=T,    lower=T)`
/// - `temporal_overlaps(r, T0, T1)` → `(r, upper=T1-1, lower=T0)` (strict end)
///
/// Parameter expressions are NOT lifted here — the planner runs before
/// parameter substitution. A second pass (`lift_temporal_filter`) is invoked
/// AFTER substitution in `execute()` to catch the bound-parameter case.
fn extract_temporal_slice(predicate: &crate::plan::expr::Expr) -> Option<(String, i64, i64)> {
    use crate::plan::expr::Expr as PExpr;
    let PExpr::Call { name, args, .. } = predicate else {
        return None;
    };
    let literal_ts = |e: &PExpr| -> Option<i64> {
        match e {
            PExpr::Literal(Value::Int(n)) => Some(*n),
            PExpr::Literal(Value::Timestamp(n)) => Some(*n),
            _ => None,
        }
    };
    match name.as_str() {
        "temporal_active_at" if args.len() == 2 => {
            let PExpr::Variable(var) = &args[0] else {
                return None;
            };
            let t = literal_ts(&args[1])?;
            Some((var.clone(), t, t))
        }
        "temporal_overlaps" if args.len() == 3 => {
            let PExpr::Variable(var) = &args[0] else {
                return None;
            };
            let t0 = literal_ts(&args[1])?;
            let t1 = literal_ts(&args[2])?;
            // Overlaps semantics: valid_from < t1. Express as upper bound on
            // valid_from of `t1 - 1` (inclusive) so existing prefix-scan
            // bounded-key logic gives the correct half-open interval.
            Some((var.clone(), t1.saturating_sub(1), t0))
        }
        _ => None,
    }
}

fn rewrite_doc_score(op: LogicalOp) -> Result<LogicalOp, PlanError> {
    validate_doc_placement(&op)?;

    let mut sig: Option<DocScoreSig> = None;
    collect_doc_sig(&op, &mut sig)?;

    let Some(sig) = sig else {
        return Ok(op);
    };

    let mut sort_touches_doc = false;
    let op = wrap_doc_score(op, &sig, &mut sort_touches_doc);
    let op = if sort_touches_doc {
        ensure_doc_passthrough(op)
    } else {
        op
    };

    Ok(op)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod numeric_predicate_tests;

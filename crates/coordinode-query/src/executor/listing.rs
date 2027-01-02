//! The statements that list what a node holds rather than the graph's data:
//! `SHOW TRIGGERS`, and this member's live operations with `SHOW SESSIONS`,
//! `SHOW TRANSACTIONS` and `SHOW CHANGE STREAMS`.
//!
//! What the statement reads and what it answers with are paid for before they
//! are made. A refusal ends it without any row.

use core::fmt;

use coordinode_core::budget::{BatchedWork, MemoryCharge, QueryBudget};
use coordinode_core::graph::types::Value;
use coordinode_core::operations::IntrospectionScope;
use coordinode_core::schema::triggers::{
    TriggerEventsSchema, TriggerSchema, TriggerTargetSchema, TriggerTimingSchema,
};
use coordinode_core::txn::command::TransactionId;
use coordinode_modality::{LocalTriggerStore, TriggerStore as _};
use rustc_hash::{FxHashMap, FxHashSet};

use super::row::{Row, insert_distinct_charged, push_charged, put_column, reserve_entry_charged};
use super::runner::{ExecutionContext, ExecutionError};
use crate::procedure::{shown_value, text_value};

/// The rows of a listing, made one column at a time.
struct Listing<'b> {
    rows: Vec<Row>,
    /// The row being made.
    row: Row,
    /// Pays for both.
    kept: MemoryCharge<'b>,
}

impl<'b> Listing<'b> {
    fn new(budget: &'b QueryBudget) -> Self {
        Self {
            rows: Vec::new(),
            row: Row::new(),
            kept: budget.empty_charge(),
        }
    }

    /// A column whose value allocates nothing.
    fn plain(&mut self, column: &str, value: Value) -> Result<(), ExecutionError> {
        debug_assert_eq!(value.allocated_bytes(), 0, "{column} is not paid for");
        put_column(&mut self.row, column, value, &mut self.kept)?;
        Ok(())
    }

    /// A column with a copy of `text`.
    fn text(&mut self, column: &str, text: &str) -> Result<(), ExecutionError> {
        let value = text_value(text, &mut self.kept)?;
        put_column(&mut self.row, column, value, &mut self.kept)?;
        Ok(())
    }

    /// A column with `shown` as text.
    fn shown(&mut self, column: &str, shown: impl fmt::Display) -> Result<(), ExecutionError> {
        let value = shown_value(shown, &mut self.kept)?;
        put_column(&mut self.row, column, value, &mut self.kept)?;
        Ok(())
    }

    /// A column with `text` itself, which `paid` pays for so far.
    fn moved(
        &mut self,
        column: &str,
        text: String,
        paid: &mut MemoryCharge<'b>,
    ) -> Result<(), ExecutionError> {
        paid.transfer(text.capacity() as u64, &mut self.kept)?;
        put_column(&mut self.row, column, Value::String(text), &mut self.kept)?;
        Ok(())
    }

    /// The row being made has all its columns.
    fn end_row(&mut self) -> Result<(), ExecutionError> {
        push_charged(
            &mut self.rows,
            core::mem::take(&mut self.row),
            &mut self.kept,
        )?;
        Ok(())
    }

    /// The rows, paid for until the statement ends.
    fn finish(self) -> Vec<Row> {
        self.kept.keep_until_query_ends();
        self.rows
    }
}

/// A count as a column shows it.
fn count(n: u64) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

/// The events a trigger fires on, as `SHOW TRIGGERS` names them.
fn event_names(events: TriggerEventsSchema) -> &'static str {
    match (events.on_create, events.on_update, events.on_delete) {
        (true, true, true) => "CREATE,UPDATE,DELETE",
        (true, true, false) => "CREATE,UPDATE",
        (true, false, true) => "CREATE,DELETE",
        (true, false, false) => "CREATE",
        (false, true, true) => "UPDATE,DELETE",
        (false, true, false) => "UPDATE",
        (false, false, true) => "DELETE",
        (false, false, false) => "",
    }
}

/// `SHOW TRIGGERS`: one row per trigger, those this transaction created or
/// changed as it left them. A definition that cannot be decoded is left out.
pub(super) fn execute_show_triggers(
    ctx: &mut ExecutionContext<'_>,
) -> Result<Vec<Row>, ExecutionError> {
    ctx.sync_txn_state();
    let budget: &QueryBudget = &ctx.budget;
    let mut listing = Listing::new(budget);
    LocalTriggerStore.visit_definitions(&mut ctx.txn, budget, |stored| {
        // Its texts are parts of its encoding, so they take no more than it.
        let mut decoded = budget.reserve(stored.len() as u64)?;
        let Ok(trigger) = rmp_serde::from_slice::<TriggerSchema>(stored) else {
            return Ok(());
        };
        let (kind, target) = match trigger.target {
            TriggerTargetSchema::Label { name } => ("label", name),
            TriggerTargetSchema::EdgeType { name } => ("edge_type", name),
        };
        let timing = match trigger.timing {
            TriggerTimingSchema::BeforeCommit => "BEFORE_COMMIT",
            TriggerTimingSchema::AfterCommit => "AFTER_COMMIT",
        };
        listing.moved("name", trigger.name, &mut decoded)?;
        listing.text("target_kind", kind)?;
        listing.moved("target_name", target, &mut decoded)?;
        listing.text("events", event_names(trigger.events))?;
        listing.text("timing", timing)?;
        listing.plain("enabled", Value::Bool(trigger.enabled))?;
        listing.moved("body_source", trigger.body_source, &mut decoded)?;
        listing.end_row()
    })?;
    Ok(listing.finish())
}

/// `SHOW SESSIONS`: one row per live client session on this node: its id, peer,
/// age, in-flight request count, and the number of open transactions held
/// here it is attached to. Reads the injected session registry; with none
/// wired (embedded / tests) the result is empty.
pub(super) fn execute_show_sessions(
    ctx: &mut ExecutionContext<'_>,
) -> Result<Vec<Row>, ExecutionError> {
    let Some(ops) = ctx.operations else {
        return Ok(Vec::new());
    };
    let budget: &QueryBudget = &ctx.budget;
    let mut work = BatchedWork::new(budget);
    // An attachment to a transaction that ended, or lives on another member,
    // is not an open transaction here.
    let mut table = budget.empty_charge();
    let mut open: FxHashSet<TransactionId> = FxHashSet::default();
    if let Some(view) = ctx.transactions {
        let mut read = budget.empty_charge();
        for t in view.transactions(&mut read)? {
            work.add(1)?;
            insert_distinct_charged(&mut open, t.transaction, &mut table)?;
        }
    }
    let mut read = budget.empty_charge();
    let mut listing = Listing::new(budget);
    for s in ops.sessions(&mut read)? {
        work.add(1 + s.attached.len() as u64)?;
        let attached = s.attached.iter().filter(|t| open.contains(*t)).count();
        listing.shown("session", format_args!("s-{}", s.session_id))?;
        listing.moved("peer", s.peer, &mut read)?;
        listing.plain("age_ms", count(s.age_ms))?;
        listing.plain("in_flight", count(s.in_flight))?;
        listing.plain("open_transactions", count(attached as u64))?;
        listing.end_row()?;
    }
    work.finish()?;
    Ok(listing.finish())
}

/// `SHOW TRANSACTIONS`: one row per open interactive transaction this node
/// holds as its owner, attached to a session or not: its ID, a session
/// attached to it here (null when none is), age, what ends it when idle,
/// and the milliseconds left before the idle reaper does (null while a
/// command runs on it).
pub(super) fn execute_show_transactions(
    ctx: &mut ExecutionContext<'_>,
) -> Result<Vec<Row>, ExecutionError> {
    let Some(view) = ctx.transactions else {
        return Ok(Vec::new());
    };
    let budget: &QueryBudget = &ctx.budget;
    let mut work = BatchedWork::new(budget);
    let mut read = budget.empty_charge();
    let sessions = match ctx.operations {
        Some(ops) => ops.sessions(&mut read)?,
        None => Vec::new(),
    };
    // The first session attached to each transaction.
    let mut table = budget.empty_charge();
    let mut attached: FxHashMap<TransactionId, usize> = FxHashMap::default();
    for (at, session) in sessions.iter().enumerate() {
        work.add(1 + session.attached.len() as u64)?;
        for transaction in &session.attached {
            reserve_entry_charged(&mut attached, &mut table)?;
            attached.entry(*transaction).or_insert(at);
        }
    }
    let mut listing = Listing::new(budget);
    for t in view.transactions(&mut read)? {
        work.add(1)?;
        match attached.get(&t.transaction).map(|&at| &sessions[at]) {
            Some(session) => {
                listing.shown("session", format_args!("s-{}", session.session_id))?;
                listing.text("peer", &session.peer)?;
            }
            None => {
                listing.plain("session", Value::Null)?;
                listing.plain("peer", Value::Null)?;
            }
        }
        listing.shown("txid", t.transaction)?;
        listing.plain("age_ms", count(t.age_ms))?;
        listing.text("timeout_outcome", t.timeout_outcome.as_str())?;
        listing.plain("expires_in_ms", t.expires_in_ms.map_or(Value::Null, count))?;
        listing.end_row()?;
    }
    work.finish()?;
    Ok(listing.finish())
}

/// `SHOW CHANGE STREAMS`: one row per live change-stream delivery on this
/// node the caller may see, of either transport. A caller other than the
/// trusted host or the deployment's administrator sees its namespace's
/// streams only, and the peer, principal and registration behind another
/// principal's stream only as that namespace's administrator. `delivered` is
/// where the last batch the transport took ends (null before the first), and
/// `lag` the applied entries past it, or past the start before the first
/// batch; null when this node does not know what it applied.
pub(super) fn execute_show_change_streams(
    ctx: &mut ExecutionContext<'_>,
) -> Result<Vec<Row>, ExecutionError> {
    let Some(ops) = ctx.operations else {
        return Ok(Vec::new());
    };
    let scope = match (ctx.actor, ctx.namespace_catalog) {
        (None, _) => IntrospectionScope::everything(),
        (Some(principal), Some(catalog)) => catalog
            .introspection_scope(Some(principal))
            .map_err(ExecutionError::Catalog)?,
        // A store of one namespace keeps no catalog of rights: its own
        // streams' identities only.
        (Some(_), None) => IntrospectionScope {
            namespace: None,
            identities: false,
        },
    };
    let budget: &QueryBudget = &ctx.budget;
    let mut work = BatchedWork::new(budget);
    let mut read = budget.empty_charge();
    let mut listing = Listing::new(budget);
    for s in ops.change_streams(&mut read)? {
        work.add(1)?;
        if scope
            .namespace
            .as_ref()
            .is_some_and(|namespace| *namespace != s.namespace)
        {
            continue;
        }
        let shown = scope.identities || (ctx.actor.is_some() && s.principal.as_ref() == ctx.actor);
        let from = s.delivered.unwrap_or(s.start);
        listing.text("transport", s.transport.as_str())?;
        listing.moved("namespace", s.namespace, &mut read)?;
        if shown {
            listing.moved("peer", s.peer, &mut read)?;
        } else {
            listing.plain("peer", Value::Null)?;
        }
        match &s.principal {
            Some(p) if shown => {
                listing.shown("principal", format_args!("{}@{}", p.subject, p.trust_scope))?;
            }
            _ => listing.plain("principal", Value::Null)?,
        }
        match s.consumer {
            Some(consumer) if shown => listing.moved("consumer", consumer, &mut read)?,
            _ => listing.plain("consumer", Value::Null)?,
        }
        listing.moved("interest", s.interest, &mut read)?;
        listing.plain("age_ms", count(s.age_ms))?;
        listing.plain("start", count(s.start))?;
        listing.plain("delivered", s.delivered.map_or(Value::Null, count))?;
        listing.plain("inside_unit", Value::Bool(s.inside_unit))?;
        listing.plain("applied", s.applied.map_or(Value::Null, count))?;
        let lag = s.applied.and_then(|applied| applied.checked_sub(from));
        listing.plain("lag", lag.map_or(Value::Null, count))?;
        listing.plain("credit", s.credit.map_or(Value::Null, count))?;
        listing.text("waiting", s.waiting.as_str())?;
        listing.end_row()?;
    }
    work.finish()?;
    Ok(listing.finish())
}

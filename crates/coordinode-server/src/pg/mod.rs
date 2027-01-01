//! PostgreSQL wire-protocol frontend (:7085).
//!
//! Exposes the database over the Postgres wire protocol so any Postgres client
//! (psql, JDBC, BI tools, language drivers) can run SQL against CoordiNode
//! relational tables. This is the network binding for the SQL frontend: the
//! [`pgwire`] crate handles framing, SSL negotiation, and the startup handshake;
//! a query arrives here as text, is lowered once by `Database::prepare_sql`, runs
//! on the dialect-agnostic execution path the embedded API uses, and the result
//! set is encoded back as Postgres rows.
//!
//! Scope: the Simple Query sub-protocol with trust authentication (no password),
//! served only where the deployment chose `client_access: trusted`; a
//! deployment serving verified principals refuses every query here, since
//! this binding verifies no credential.
//! A message may carry several statements, each run in turn under its own
//! statement timeout, which a connection sets with `SET statement_timeout`
//! (the [`timeout`] module). A small [`catalog`] shim answers the
//! introspection probes drivers send on connect (`version()`, `SHOW ...`). The extended (parameterized /
//! prepared-statement) protocol, authentication, and tabular catalog
//! introspection (`information_schema` / `pg_catalog` relations) are not wired
//! yet; until then this binding is meant for trusted local / inter-service
//! access, gated behind an explicitly-configured listen address.

use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream;
use tokio::net::TcpListener;
use tracing::{error, info};

use pgwire::api::query::SimpleQueryHandler;
use pgwire::api::results::{DataRowEncoder, FieldFormat, FieldInfo, QueryResponse, Response, Tag};
use pgwire::api::{ClientInfo, PgWireServerHandlers, Type};
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::tokio::process_socket;

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::time::Instant;

use coordinode_core::budget::BudgetStop;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::StatementTimeout;
use coordinode_embed::db::{AdmittedRun, DatabaseError};
use coordinode_session::{CommandSlots, SessionSlots, SlotWaitEnd};

use timeout::TimeoutCommand;

mod catalog;
mod split;
mod timeout;

/// The database-backed Simple Query handler.
///
/// Holds the shared database handle the gRPC/REST services also use, so SQL over
/// the wire sees the same state. SQL execution is synchronous and serialized
/// through the database write lock (it seeds the plan cache), which is adequate
/// for the trusted, low-concurrency access this binding currently targets.
struct PgBackend {
    /// The databases a connection's `database` startup parameter selects
    /// from: a connection works in the namespace it named when it started,
    /// and in no other.
    databases: crate::services::namespace::Databases,
    /// This connection's slots within the member's, the ones every other
    /// way a command reaches the member takes too.
    slots: SessionSlots,
    /// Where the server's statement timeout is read, live: the one a
    /// connection that set none runs under.
    executor: crate::services::statement::StatementExecutor,
    /// The statement timeout this connection set; `None` for the server's.
    // no-std: spin::Mutex; taken once per statement.
    statement_timeout: parking_lot::Mutex<Option<StatementTimeout>>,
    /// The latest commit this connection wrote or read, 0 before any. Its
    /// next statement reads a view holding it: a PostgreSQL client has no way
    /// to name such a bound itself.
    observed_ts: AtomicU64,
}

impl PgBackend {
    /// The backend of one connection, in `slots`, its statements timed by
    /// `executor`'s statement timeout until it sets its own.
    fn new(
        databases: crate::services::namespace::Databases,
        slots: SessionSlots,
        executor: crate::services::statement::StatementExecutor,
    ) -> Self {
        Self {
            databases,
            slots,
            executor,
            statement_timeout: parking_lot::Mutex::new(None),
            observed_ts: AtomicU64::new(0),
        }
    }

    /// The statement timeout statements of this connection run under now.
    fn effective_timeout(&self) -> StatementTimeout {
        self.statement_timeout
            .lock()
            .unwrap_or_else(|| self.executor.statement_timeout())
    }
}

/// Map a CoordiNode [`Value`] to the Postgres type advertised in `RowDescription`.
///
/// Simple Query always returns values in text format, so the client reads them
/// as text regardless; the type is metadata. Scalar table columns map to their
/// natural Postgres type; everything richer is surfaced as `TEXT`.
fn pg_type(value: &Value) -> Type {
    match value {
        Value::Null | Value::String(_) => Type::TEXT,
        Value::Bool(_) => Type::BOOL,
        Value::Int(_) | Value::Timestamp(_) => Type::INT8,
        Value::Float(_) => Type::FLOAT8,
        _ => Type::TEXT,
    }
}

/// A readable text rendering for a non-scalar value (vectors, maps, blobs, …).
/// SQL table columns are scalar, so this is only reached for graph-shaped data
/// read back through a SQL query; a debug rendering is enough to be lossless to
/// the eye without inventing a wire encoding for each modality.
fn value_text(value: &Value) -> String {
    format!("{value:?}")
}

/// Encode one cell into the row encoder, matching the Rust type to the value so
/// the text encoding is correct. `Null` is encoded as a SQL NULL.
fn encode_cell(encoder: &mut DataRowEncoder, value: &Value) -> PgWireResult<()> {
    match value {
        Value::Null => encoder.encode_field(&None::<&str>),
        Value::Bool(b) => encoder.encode_field(b),
        Value::Int(i) => encoder.encode_field(i),
        Value::Timestamp(t) => encoder.encode_field(t),
        Value::Float(f) => encoder.encode_field(f),
        Value::String(s) => encoder.encode_field(s),
        other => encoder.encode_field(&value_text(other)),
    }
}

/// Build a `Query` response from a result set of column-keyed rows.
///
/// Columns come from the first row's keys (a row is a sorted key->value map, so
/// header order and per-row encode order both follow that key order and stay
/// consistent). A zero-row result carries no column info, so it is described
/// with an empty schema.
fn query_response(rows: &[BTreeMap<String, Value>]) -> PgWireResult<Response> {
    let fields: Vec<FieldInfo> = rows
        .first()
        .map(|row| {
            row.iter()
                .map(|(name, v)| {
                    FieldInfo::new(name.clone(), None, None, pg_type(v), FieldFormat::Text)
                })
                .collect()
        })
        .unwrap_or_default();
    let schema = Arc::new(fields);

    let mut encoded = Vec::with_capacity(rows.len());
    for row in rows {
        let mut encoder = DataRowEncoder::new(Arc::clone(&schema));
        for value in row.values() {
            encode_cell(&mut encoder, value)?;
        }
        encoded.push(Ok(encoder.take_row()));
    }
    Ok(Response::Query(QueryResponse::new(
        schema,
        stream::iter(encoded),
    )))
}

/// The Postgres command tag of a statement that writes, derived from its verb.
/// The affected-row count is not surfaced by the execution path yet, so it is
/// reported as 0.
fn command_tag(query: &str) -> Tag {
    let mut words = split::leading_words(query);
    let verb = words.next().unwrap_or("").to_ascii_uppercase();
    // The object a CREATE or DROP names: a namespace is the one other than
    // a table this frontend creates and drops.
    let namespace = words
        .next()
        .is_some_and(|object| object.eq_ignore_ascii_case("namespace"));
    match (verb.as_str(), namespace) {
        ("INSERT", _) => Tag::new("INSERT").with_oid(0).with_rows(0),
        ("UPDATE", _) => Tag::new("UPDATE").with_rows(0),
        ("DELETE", _) => Tag::new("DELETE").with_rows(0),
        ("CREATE", true) => Tag::new("CREATE NAMESPACE"),
        ("DROP", true) => Tag::new("DROP NAMESPACE"),
        ("ALTER", true) => Tag::new("ALTER NAMESPACE"),
        ("CREATE", false) => Tag::new("CREATE TABLE"),
        ("DROP", false) => Tag::new("DROP TABLE"),
        _ => Tag::new("OK"),
    }
}

/// The SQLSTATE a PostgreSQL driver branches on for `error` (PostgreSQL
/// documentation, Appendix A "PostgreSQL Error Codes"). A duplicate key is
/// `23505 unique_violation`, a missing required value `23502
/// not_null_violation`, a value of another type than a constraint requires
/// `23514 check_violation`; changing a key column, which PostgreSQL permits
/// and this server does not, is `42P10 invalid_column_reference`. A write
/// conflict is `40001 serialization_failure`, the class drivers retry the
/// whole transaction on; write pressure, and a unique value not yet proved
/// free while its index is being built, is `53000 insufficient_resources`;
/// a write refused because the disk is below its reserve is `53100
/// disk_full`;
/// a write that reached a follower is `25006 read_only_sql_transaction`, what
/// a PostgreSQL standby answers. A name a table already holds is `42P07
/// duplicate_table`, one another catalog object holds `42710
/// duplicate_object`; a missing table is `42P01 undefined_table`, another
/// missing object `42704 undefined_object`; a catalog change the catalog's
/// state refuses is `55000 object_not_in_prerequisite_state`. Vectors their
/// metric cannot evaluate, and a vector an index refuses, are `22000
/// data_exception`. Text that does not parse is `42601 syntax_error`.
/// Everything else stays `XX000 internal_error`.
fn sqlstate(error: &coordinode_embed::db::DatabaseError) -> &'static str {
    use coordinode_core::schema::definition::ConstraintKind;
    use coordinode_embed::db::DatabaseError;
    use coordinode_query::executor::runner::CatalogObject;
    match error {
        DatabaseError::Parse(_) => "42601",
        DatabaseError::CatalogObjectExists {
            object: CatalogObject::Label,
            ..
        } => "42P07",
        DatabaseError::CatalogObjectExists { .. } => "42710",
        DatabaseError::CatalogObjectMissing {
            object: CatalogObject::Label,
            ..
        } => "42P01",
        DatabaseError::CatalogObjectMissing { .. } => "42704",
        DatabaseError::CatalogRefused(_) => "55000",
        // The name is held by an object other than the one asked for.
        DatabaseError::CatalogObjectDiffers { .. } => "42710",
        // The object is not in the state the change was prepared against.
        DatabaseError::CatalogRevisionMismatch { .. } => "55000",
        DatabaseError::DuplicateKey { .. } | DatabaseError::UniqueViolation { .. } => "23505",
        DatabaseError::ConstraintViolation { kind, .. }
            if matches!(**kind, ConstraintKind::Type(_)) =>
        {
            "23514"
        }
        DatabaseError::ConstraintViolation { .. } => "23502",
        // check_violation: the value breaks a rule of its column's definition.
        DatabaseError::DuplicateMember { .. } => "23514",
        DatabaseError::KeyImmutable { .. } => "42P10",
        DatabaseError::TransactionConflict { .. } => "40001",
        // insufficient_resources: the server catching up, and the same
        // statement succeeds once it has.
        // A unique value not proved free while its index is being built is
        // the same: the statement succeeds once the build has caught up.
        // So is a member running as many commands as it takes: the statement
        // did not run, and runs once a slot frees.
        DatabaseError::WriteBackpressure
        | DatabaseError::UniquenessUnresolved { .. }
        | DatabaseError::MemberBusy => "53000",
        // query_canceled: the statement's timer ran out, or it was
        // cancelled, PostgreSQL's answer to both.
        DatabaseError::Budget(
            coordinode_core::budget::BudgetStop::Deadline
            | coordinode_core::budget::BudgetStop::Cancelled,
        ) => "57014",
        // disk_full: the disk is below its reserve, writes wait for space.
        DatabaseError::StorageFull { .. } => "53100",
        // read_only_sql_transaction: this member takes no writes, the leader
        // does, and a read-only member is read-only for the same reason.
        DatabaseError::NotLeader { .. } | DatabaseError::Mismatched(_) => "25006",
        // data_exception: vectors their metric cannot evaluate, as pgvector
        // answers vectors of different dimensions or with a NaN component.
        DatabaseError::VectorDomain(_) | DatabaseError::VectorRefused { .. } => "22000",
        // invalid_catalog_name: what PostgreSQL answers a connection whose
        // `database` it does not hold; a namespace is that database here.
        DatabaseError::NamespaceRequired | DatabaseError::UnknownNamespace(_) => "3D000",
        // duplicate_database, invalid_name, object_in_use: what PostgreSQL
        // answers CREATE DATABASE of a taken or malformed name, and DROP
        // DATABASE of the one the connection is open on.
        DatabaseError::NamespaceExists(_) => "42P04",
        DatabaseError::NamespaceRefused { .. } => "42602",
        DatabaseError::NamespaceInUse(_) => "55006",
        // insufficient_privilege: PostgreSQL's answer to a role without the
        // privilege a statement needs.
        DatabaseError::AccessRefused(_) => "42501",
        // invalid_parameter_value: the principal names another namespace
        // than the session's.
        DatabaseError::NamespaceMismatch { .. } => "22023",
        _ => "XX000",
    }
}

#[async_trait]
impl SimpleQueryHandler for PgBackend {
    async fn do_query<C>(&self, client: &mut C, query: &str) -> PgWireResult<Vec<Response>>
    where
        C: ClientInfo + Unpin + Send + Sync,
    {
        let refused = |e: coordinode_embed::db::DatabaseError| {
            PgWireError::UserError(Box::new(ErrorInfo::new(
                "ERROR".to_owned(),
                sqlstate(&e).to_owned(),
                e.to_string(),
            )))
        };
        // Who the connection acts as, decided as for every client: it carries
        // no credential this binding verifies, so it acts with full trust
        // only where the deployment chose that explicitly, and is refused
        // where it serves verified principals.
        self.databases
            .access()
            .authenticate(
                crate::client_access::PresentedCertificate::None,
                &tonic::metadata::MetadataMap::new(),
                false,
            )
            .map_err(|status| {
                // invalid_authorization_specification: PostgreSQL's answer to
                // a connection whose authentication fails.
                PgWireError::UserError(Box::new(ErrorInfo::new(
                    "FATAL".to_owned(),
                    "28000".to_owned(),
                    status.message().to_owned(),
                )))
            })?;
        // The namespace the connection named at startup: the startup
        // parameters are fixed for the connection's life, so it works in
        // that namespace alone, and one the deployment does not hold answers
        // nothing, as PostgreSQL answers no connection to a missing database.
        let namespace = client
            .metadata()
            .get(pgwire::api::METADATA_DATABASE)
            .map(String::as_str);
        let database = self.databases.in_namespace(namespace).map_err(refused)?;

        // Each statement of the message runs in turn, under its own timer;
        // the first that fails ends the message, as PostgreSQL's implicit
        // transaction does (55.2.2.1 "Multiple Statements in a Simple
        // Query").
        let mut responses = Vec::new();
        for statement in split::statements(query) {
            match self.run(statement, namespace, &database).await {
                Ok(response) => responses.push(response),
                Err(error) => {
                    responses.push(Response::Error(error));
                    break;
                }
            }
        }
        if responses.is_empty() {
            responses.push(Response::EmptyQuery);
        }
        Ok(responses)
    }
}

impl PgBackend {
    /// Run one statement of a Simple Query in `database`, the namespace the
    /// connection named: the answer, or the error that ends the message.
    async fn run(
        &self,
        statement: &str,
        namespace: Option<&str>,
        database: &Arc<parking_lot::RwLock<coordinode_embed::Database>>,
    ) -> Result<Response, Box<ErrorInfo>> {
        let refused = |e: coordinode_embed::db::DatabaseError| {
            Box::new(ErrorInfo::new(
                "ERROR".to_owned(),
                sqlstate(&e).to_owned(),
                message(&e),
            ))
        };
        if let Some(command) = timeout::command(statement) {
            return self.set_timeout(command?);
        }
        // Answer driver / client introspection probes (version(), SHOW, ...)
        // without touching the execution path: they reference server
        // built-ins the SQL frontend does not implement.
        if let Some(rows) = catalog::intercept(statement, namespace.unwrap_or_default()) {
            return query_response(&rows).map_err(wire_error);
        }
        // Its timer starts as it is taken up, its wait for a slot included.
        let deadline = self
            .effective_timeout()
            .limit()
            .and_then(|limit| Instant::now().checked_add(limit));
        // Lowered once: whether it writes, where it may run and how it is
        // answered are its plan's to say, not its text's, and one that does
        // not parse is refused as that wherever it was sent.
        let prepared = crate::services::blocking(|| {
            crate::services::read_by(database, deadline)?.prepare_sql(statement)
        })
        .map_err(refused)?;
        // A write waits for a member just elected to be ready before it takes
        // a slot, so it keeps none from the commands that are.
        if prepared.writes() {
            self.databases
                .await_write_authority(deadline)
                .await
                .map_err(refused)?;
        }
        // Held until the statement ends. With none free it waits for one
        // within its time; one past the waiting places too did not run.
        let _slot = self
            .slots
            .claim()
            .ok_or_else(|| refused(DatabaseError::MemberBusy))?
            .slot(deadline)
            .await
            .map_err(|failed| {
                refused(match failed.end() {
                    SlotWaitEnd::TimedOut => DatabaseError::Budget(BudgetStop::Deadline),
                    SlotWaitEnd::Stopped => DatabaseError::Budget(BudgetStop::Cancelled),
                    SlotWaitEnd::Closed => DatabaseError::MemberBusy,
                })
            })?;
        // The protocol runs a connection's statements one after another, so
        // the bound is published by the same task that reads it here.
        let observed = self.observed_ts.load(Ordering::Relaxed);
        let after_ts = (observed > 0).then_some(observed);
        let result = loop {
            let ran = crate::services::blocking(|| {
                let ran = crate::services::read_by(database, deadline)?
                    .execute_admitted_sql(&prepared, after_ts, deadline)?;
                // The database is unlocked again: the wait holds up nobody.
                Ok(match ran {
                    AdmittedRun::Done(result) => AdmittedRun::Done(result.when_in_view(deadline)?),
                    AdmittedRun::AdmitAgain(()) => AdmittedRun::AdmitAgain(()),
                })
            })
            .map_err(refused)?;
            match ran {
                AdmittedRun::Done(result) => break result,
                // The lead moved under it before it proposed anything.
                AdmittedRun::AdmitAgain(()) => self
                    .databases
                    .await_write_authority(deadline)
                    .await
                    .map_err(refused)?,
            }
        };
        let stats = &result.write_stats;
        let receipt = crate::services::causal::receipt(
            stats.commit_ts,
            stats.applied_index,
            stats.read_ts,
            self.executor.history(),
        );
        self.observed_ts
            .fetch_max(receipt.operation_time, Ordering::Relaxed);
        if prepared.writes() {
            return Ok(Response::Execution(command_tag(statement)));
        }
        query_response(&result.rows).map_err(wire_error)
    }

    /// Apply a statement about the connection's statement timeout.
    fn set_timeout(&self, command: TimeoutCommand) -> Result<Response, Box<ErrorInfo>> {
        match command {
            TimeoutCommand::Show => {
                let mut row = BTreeMap::new();
                row.insert(
                    "statement_timeout".to_owned(),
                    Value::String(timeout::render(self.effective_timeout())),
                );
                query_response(&[row]).map_err(wire_error)
            }
            // A connection here runs no transaction block, and outside one
            // PostgreSQL's SET LOCAL has no effect.
            TimeoutCommand::Set { local: true, .. } => Ok(Response::Execution(Tag::new("SET"))),
            TimeoutCommand::Set {
                local: false,
                value,
            } => {
                *self.statement_timeout.lock() = value;
                Ok(Response::Execution(Tag::new("SET")))
            }
            TimeoutCommand::Reset => {
                *self.statement_timeout.lock() = None;
                Ok(Response::Execution(Tag::new("RESET")))
            }
        }
    }
}

impl From<timeout::Refused> for Box<ErrorInfo> {
    fn from(refused: timeout::Refused) -> Self {
        Box::new(ErrorInfo::new(
            "ERROR".to_owned(),
            refused.sqlstate.to_owned(),
            refused.message,
        ))
    }
}

/// The message a client is told for `error`: PostgreSQL's own wording for a
/// statement its timer or a cancellation ended (`ProcessInterrupts`), the
/// error's text otherwise.
fn message(error: &DatabaseError) -> String {
    match error {
        DatabaseError::Budget(BudgetStop::Deadline) => {
            "canceling statement due to statement timeout".to_owned()
        }
        DatabaseError::Budget(BudgetStop::Cancelled) => {
            "canceling statement due to user request".to_owned()
        }
        other => other.to_string(),
    }
}

/// A failure encoding an answer, as the statement's error.
fn wire_error(error: PgWireError) -> Box<ErrorInfo> {
    Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        "XX000".to_owned(),
        error.to_string(),
    ))
}

/// The handler factory `process_socket` needs. Only the Simple Query handler is
/// overridden; startup falls back to the trust (no-auth) `NoopHandler`, and the
/// extended-query / copy / cancel handlers to their no-op defaults.
struct PgHandlers {
    backend: Arc<PgBackend>,
}

impl PgWireServerHandlers for PgHandlers {
    fn simple_query_handler(&self) -> Arc<impl SimpleQueryHandler> {
        Arc::clone(&self.backend)
    }
}

/// Bind the Postgres wire listener on `addr` and serve connections until the
/// task is dropped. Each accepted socket is handled on its own task, its
/// statements running in a session of `slots`, the member's, in the
/// namespace of `databases` its `database` startup parameter names, each
/// under `executor`'s statement timeout until the connection sets its own.
///
/// # Errors
///
/// Returns an error if the listen address cannot be bound.
pub async fn serve(
    addr: SocketAddr,
    databases: crate::services::namespace::Databases,
    slots: CommandSlots,
    executor: crate::services::statement::StatementExecutor,
) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr).await?;
    info!(port = addr.port(), "PostgreSQL wire server listening");
    loop {
        let (socket, peer) = match listener.accept().await {
            Ok(pair) => pair,
            Err(e) => {
                error!(error = %e, "pg: accept failed");
                continue;
            }
        };
        // A connection is a session: its own slots within the member's.
        let handlers = Arc::new(PgHandlers {
            backend: Arc::new(PgBackend::new(
                databases.clone(),
                slots.session(),
                executor.clone(),
            )),
        });
        tokio::spawn(async move {
            if let Err(e) = process_socket(socket, None, handlers).await {
                error!(%peer, error = %e, "pg: connection error");
            }
        });
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

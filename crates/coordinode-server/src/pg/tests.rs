//! End-to-end tests for the Postgres wire frontend: a real `tokio-postgres`
//! client connects over TCP, runs SQL through the Simple Query protocol, and
//! verifies the rows the server encodes back.

use std::sync::Arc;

use parking_lot::RwLock;
use tempfile::TempDir;
use tokio_postgres::{NoTls, SimpleQueryMessage};

use coordinode_embed::Database;

/// Open a database, bind the pg listener on an ephemeral port, and return a
/// connected client plus the temp dir (kept alive for the test's duration).
async fn connect() -> (tokio_postgres::Client, TempDir) {
    connect_in(
        coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots(),
    )
    .await
}

/// [`connect`] with the member's commands running in `slots`.
async fn connect_in(slots: coordinode_session::CommandSlots) -> (tokio_postgres::Client, TempDir) {
    let dir = TempDir::new().expect("temp dir");
    let db = Database::open(dir.path()).expect("open db");
    let port = listen(Arc::new(RwLock::new(db)), slots).await;
    (
        client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await,
        dir,
    )
}

/// Serve the pg protocol over `database`'s deployment on an ephemeral port,
/// each connection's statements in a session of `slots`; the port.
async fn listen(database: Arc<RwLock<Database>>, slots: coordinode_session::CommandSlots) -> u16 {
    let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database));
    listen_timed(database, slots, executor).await
}

/// [`listen`] with the server's statement timeout read from `executor`.
async fn listen_timed(
    database: Arc<RwLock<Database>>,
    slots: coordinode_session::CommandSlots,
    executor: crate::services::statement::StatementExecutor,
) -> u16 {
    let databases = crate::services::namespace::Databases::of(database);
    listen_over(databases, slots, executor).await
}

/// [`listen_timed`] over the databases of a member as a server gives them.
async fn listen_over(
    databases: crate::services::namespace::Databases,
    slots: coordinode_session::CommandSlots,
    executor: crate::services::statement::StatementExecutor,
) -> u16 {
    // Bind to port 0 so the OS picks a free port, then read it back.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        loop {
            let (socket, _) = listener.accept().await.expect("accept");
            let handlers = Arc::new(super::PgHandlers {
                backend: Arc::new(super::PgBackend::new(
                    databases.clone(),
                    slots.session(),
                    executor.clone(),
                )),
            });
            tokio::spawn(async move {
                let _ = pgwire::tokio::process_socket(socket, None, handlers).await;
            });
        }
    });
    addr.port()
}

/// A client of the pg server on `port`, connected to the namespace `dbname`.
async fn client(port: u16, dbname: &str) -> tokio_postgres::Client {
    let conn_str = format!("host=127.0.0.1 port={port} user=postgres dbname={dbname}");
    let (client, connection) = tokio_postgres::connect(&conn_str, NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    client
}

/// A statement that writes, sent to a member just elected, waits for what the
/// leader before it committed without keeping the database: it ends with the
/// connection's statement timeout, and with `25006` once the member leads no
/// more. Nothing of it is written.
/// Bug prevented: the statement waited with the database locked for an apply
/// that a member without the lead never reaches.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_on_a_leader_yet_to_apply_its_term_keeps_no_database() {
    use std::time::Duration;
    use tokio_postgres::error::SqlState;

    let group = crate::services::just_elected::JustElected::open().await;
    let port = listen_over(
        group.databases(),
        coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots(),
        crate::services::statement::StatementExecutor::new(Arc::clone(group.database())),
    )
    .await;
    let client = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;

    let timed = client
        .simple_query("SET statement_timeout TO 500; CREATE TABLE Late (id BIGINT PRIMARY KEY)")
        .await
        .expect_err("no apply comes");
    assert_eq!(timed.code(), Some(&SqlState::QUERY_CANCELED), "{timed:?}");

    let write = client
        .simple_query("SET statement_timeout TO 0; CREATE TABLE Late (id BIGINT PRIMARY KEY)");
    let mut write = std::pin::pin!(write);
    let early = tokio::time::timeout(Duration::from_millis(500), write.as_mut()).await;
    assert!(early.is_err(), "nothing it waits for has come: {early:?}");
    group.database_is_free().await;

    let ((), refused) = tokio::join!(group.lose_the_lead(), write);
    let refused = refused.expect_err("the table is not created here");
    assert_eq!(
        refused.code(),
        Some(&SqlState::READ_ONLY_SQL_TRANSACTION),
        "{refused:?}"
    );
    // An empty table would answer no rows as well: the catalog decides.
    assert!(!group.defines("Late").await, "no refused table is created");
    group.close("Late", 0).await;
}

/// Where a statement may run and how it is answered follow from what it does,
/// whatever comments it opens with. Commented writes run on a member just
/// elected and answer no rows; once the member leads no more, a commented
/// read still answers its rows there, text that does not parse is a syntax
/// error, and only the write is refused for want of the lead.
/// Bug prevented: the first word of the text decided, so `/*app*/ SELECT` was
/// taken for a write: refused on a member that does not lead, and answered
/// without its rows on the one that does.
#[tokio::test(flavor = "multi_thread")]
async fn a_statement_runs_where_its_plan_may_whatever_comments_it_opens_with() {
    use tokio_postgres::error::SqlState;

    let mut group = crate::services::just_elected::JustElected::open().await;
    let port = listen_over(
        group.databases(),
        coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots(),
        group.executor(),
    )
    .await;
    let client = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;
    let write = client.simple_query(
        "/*app*/ CREATE TABLE Kept (id BIGINT PRIMARY KEY); \
         /*app*/ INSERT INTO Kept (id) VALUES (1)",
    );
    group.let_apply();
    let written = write.await.expect("the member leads and is ready");
    assert!(data_rows(&written).is_empty(), "{written:?}");

    group.lose_the_lead().await;
    let read = client
        .simple_query("/*app*/ SELECT id FROM Kept")
        .await
        .expect("a read needs no lead");
    let ids: Vec<_> = data_rows(&read)
        .into_iter()
        .map(|row| row.get("id").cloned())
        .collect();
    assert_eq!(ids, [Some("1".to_owned())]);
    for (statement, code) in [
        ("/*app*/ SELEC id FROM Kept", SqlState::SYNTAX_ERROR),
        (
            "/*app*/ INSERT INTO Kept (id) VALUES (2)",
            SqlState::READ_ONLY_SQL_TRANSACTION,
        ),
    ] {
        let refused = client.simple_query(statement).await.expect_err(statement);
        assert_eq!(refused.code(), Some(&code), "{statement}: {refused:?}");
    }
    assert!(group.defines("Kept").await, "the created table is defined");
    group.close("Kept", 1).await;
}

/// `CREATE NAMESPACE` over the wire answers its own command tag, `SHOW
/// NAMESPACES` lists it, and a connection naming it works in it; a second
/// creation is `42P04 duplicate_database`.
#[tokio::test(flavor = "multi_thread")]
async fn sql_creates_a_namespace_a_connection_then_names() {
    let (client_default, dir) = connect().await;
    let messages = client_default
        .simple_query("CREATE NAMESPACE tenant_c")
        .await
        .expect("create namespace");
    assert!(
        messages
            .iter()
            .any(|m| matches!(m, SimpleQueryMessage::CommandComplete(_))),
        "{messages:?}"
    );
    let names: Vec<String> = data_rows(
        &client_default
            .simple_query("SHOW NAMESPACES")
            .await
            .expect("show"),
    )
    .into_iter()
    .filter_map(|row| row.get("name").cloned())
    .collect();
    assert!(names.contains(&"tenant_c".to_owned()), "{names:?}");

    // Its storage settings change over the wire and are listed.
    client_default
        .simple_query("ALTER NAMESPACE tenant_c SET STORAGE (compression: 'zstd:5')")
        .await
        .expect("alter namespace storage");
    let compression: Vec<String> = data_rows(
        &client_default
            .simple_query("SHOW NAMESPACES")
            .await
            .expect("show"),
    )
    .into_iter()
    .filter(|row| row.get("name").map(String::as_str) == Some("tenant_c"))
    .filter_map(|row| row.get("compression").cloned())
    .collect();
    assert_eq!(compression, vec!["zstd:5".to_owned()]);

    let refused = client_default
        .simple_query("CREATE NAMESPACE tenant_c")
        .await
        .expect_err("a second creation");
    assert_eq!(
        refused.as_db_error().map(|e| e.code().code()),
        Some("42P04")
    );
    drop(dir);
}

/// A connection works in the namespace its `database` names: two
/// connections to two namespaces each see only their own table, and one
/// naming a namespace the deployment does not hold is refused with
/// `3D000 invalid_catalog_name`, as PostgreSQL refuses a missing database.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_works_in_the_namespace_it_names() {
    let dir = TempDir::new().expect("temp dir");
    let db = Database::open(dir.path()).expect("open db");
    db.create_namespace("tenant_b").expect("create namespace");
    let port = listen(
        Arc::new(RwLock::new(db)),
        coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots(),
    )
    .await;

    let a = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;
    let b = client(port, "tenant_b").await;
    for (conn, name) in [(&a, "a"), (&b, "b")] {
        conn.simple_query("CREATE TABLE Owner (id BIGINT PRIMARY KEY, name STRING)")
            .await
            .expect("create table in each namespace");
        conn.simple_query(&format!(
            "INSERT INTO Owner (id, name) VALUES (1, '{name}')"
        ))
        .await
        .expect("insert");
    }
    for (conn, name) in [(&a, "a"), (&b, "b")] {
        let rows = data_rows(
            &conn
                .simple_query("SELECT name FROM Owner")
                .await
                .expect("select"),
        );
        assert_eq!(rows.len(), 1, "one row per namespace");
        assert_eq!(rows[0].get("name").map(String::as_str), Some(name));
    }

    let nowhere = client(port, "nowhere").await;
    let refused = nowhere
        .simple_query("SELECT name FROM Owner")
        .await
        .expect_err("an unknown namespace is refused");
    assert_eq!(
        refused.as_db_error().map(|e| e.code().code()),
        Some("3D000"),
        "{refused:?}"
    );
}

/// Collect the data rows of a simple query into a vector of column-keyed maps.
fn data_rows(messages: &[SimpleQueryMessage]) -> Vec<std::collections::BTreeMap<String, String>> {
    let mut out = Vec::new();
    for msg in messages {
        if let SimpleQueryMessage::Row(row) = msg {
            let mut map = std::collections::BTreeMap::new();
            for i in 0..row.len() {
                let name = row.columns()[i].name().to_string();
                let val = row.get(i).unwrap_or("").to_string();
                map.insert(name, val);
            }
            out.push(map);
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn sql_crud_over_the_wire() {
    let (client, _dir) = connect().await;

    // DDL + INSERT through the wire.
    client
        .simple_query("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .await
        .expect("create table");
    client
        .simple_query("INSERT INTO Account (id, name) VALUES (1, 'Alice')")
        .await
        .expect("insert");

    // SELECT round-trips the row.
    let rows = data_rows(
        &client
            .simple_query("SELECT id, name FROM Account WHERE id = 1")
            .await
            .expect("select"),
    );
    assert_eq!(rows.len(), 1, "expected one row");
    assert_eq!(rows[0].get("name").map(String::as_str), Some("Alice"));
    assert_eq!(rows[0].get("id").map(String::as_str), Some("1"));

    // UPDATE then read back the new value.
    client
        .simple_query("UPDATE Account SET name = 'Alicia' WHERE id = 1")
        .await
        .expect("update");
    let rows = data_rows(
        &client
            .simple_query("SELECT name FROM Account WHERE id = 1")
            .await
            .expect("select after update"),
    );
    assert_eq!(rows[0].get("name").map(String::as_str), Some("Alicia"));

    // DELETE removes the row.
    client
        .simple_query("DELETE FROM Account WHERE id = 1")
        .await
        .expect("delete");
    let rows = data_rows(
        &client
            .simple_query("SELECT name FROM Account WHERE id = 1")
            .await
            .expect("select after delete"),
    );
    assert_eq!(rows.len(), 0, "deleted row must be gone");
}

#[tokio::test(flavor = "multi_thread")]
async fn introspection_probes_are_answered() {
    let (client, _dir) = connect().await;

    // version() and SHOW are answered by the catalog shim, not the SQL engine.
    let rows = data_rows(
        &client
            .simple_query("SELECT version()")
            .await
            .expect("version"),
    );
    assert_eq!(rows.len(), 1);
    assert!(
        rows[0]
            .get("version")
            .is_some_and(|v| v.starts_with("PostgreSQL"))
    );

    let rows = data_rows(
        &client
            .simple_query("SHOW transaction_isolation")
            .await
            .expect("show"),
    );
    assert_eq!(
        rows[0].get("transaction_isolation").map(String::as_str),
        Some("read committed")
    );

    // The shim must not swallow real SQL: a normal query still runs.
    client
        .simple_query("CREATE TABLE Probe (id BIGINT PRIMARY KEY)")
        .await
        .expect("real SQL still executes after probes");
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_sql_returns_error_not_disconnect() {
    let (client, _dir) = connect().await;
    // A parse error must come back as a Postgres ErrorResponse, and the
    // connection must stay usable for the next query. The statement is broken
    // in every dialect (an unclosed parenthesis): the parser's generic dialect
    // reads keywords as names, so `SELECT FROM WHERE bogus` is a valid scan of
    // a table called WHERE to it.
    let err = client.simple_query("SELECT * FROM (").await;
    assert!(err.is_err(), "invalid SQL must surface as an error");
    // Connection still alive: a valid statement succeeds afterwards.
    client
        .simple_query("CREATE TABLE T (id BIGINT PRIMARY KEY)")
        .await
        .expect("connection still usable after error");
}

/// A node constraint violation carries the SQLSTATE PostgreSQL gives the same
/// refusal: a missing required value is `23502 not_null_violation`, for a
/// plain NOT NULL and a node key alike, and a value of another type than the
/// constraint requires is `23514 check_violation`.
#[test]
fn constraint_violations_carry_their_postgres_sqlstate() {
    use coordinode_core::schema::definition::{ConstraintKind, PropertyType};
    use coordinode_embed::db::DatabaseError;
    use coordinode_query::executor::runner::ExecutionError;

    let violation = |kind| {
        DatabaseError::from(ExecutionError::ConstraintViolation {
            constraint: "c".into(),
            kind: Box::new(kind),
            label: "T".into(),
            property: "p".into(),
            element_id: "0000000000001".into(),
        })
    };
    assert_eq!(
        super::sqlstate(&violation(ConstraintKind::NotNull)),
        "23502"
    );
    assert_eq!(
        super::sqlstate(&violation(ConstraintKind::NodeKey)),
        "23502"
    );
    assert_eq!(
        super::sqlstate(&violation(ConstraintKind::Type(PropertyType::Int))),
        "23514"
    );
}

/// Catalog refusals carry the SQLSTATE PostgreSQL gives them: a table name
/// taken is `42P07`, another object's `42710`; a missing table `42P01`,
/// another missing object `42704`; a change the catalog's state refuses
/// `55000`.
#[test]
fn catalog_refusals_carry_their_postgres_sqlstate() {
    use coordinode_embed::db::DatabaseError;
    use coordinode_query::executor::runner::{CatalogObject, ExecutionError};

    let exists = |object| {
        DatabaseError::from(ExecutionError::CatalogObjectExists {
            object,
            name: "x".into(),
        })
    };
    let missing = |object| {
        DatabaseError::from(ExecutionError::CatalogObjectMissing {
            object,
            name: "x".into(),
        })
    };
    let cases = [
        (exists(CatalogObject::Label), "42P07"),
        (exists(CatalogObject::Constraint), "42710"),
        (exists(CatalogObject::Index), "42710"),
        (missing(CatalogObject::Label), "42P01"),
        (missing(CatalogObject::Constraint), "42704"),
        (
            DatabaseError::from(ExecutionError::CatalogRefused("x".into())),
            "55000",
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(super::sqlstate(&error), expected, "{error:?}");
    }
}

/// A driver sees a duplicate key as `23505 unique_violation`, the code it
/// branches on for exactly this, and a key change as `42P10`.
/// Refusals a client retries carry the SQLSTATE a PostgreSQL driver retries
/// on, not `XX000`: a write conflict is `40001 serialization_failure` in both
/// its interactive and auto-commit spellings, write pressure is `53000
/// insufficient_resources`, and a write that reached a follower is `25006
/// read_only_sql_transaction`, what a PostgreSQL standby answers.
#[test]
fn retryable_refusals_carry_the_sqlstate_drivers_retry_on() {
    use coordinode_embed::db::DatabaseError;
    use coordinode_query::executor::runner::ExecutionError;

    let cases = [
        (
            DatabaseError::TransactionConflict {
                transaction: Some(coordinode_embed::TransactionId::from_raw([1; 16])),
                message: "conflict".to_string(),
            },
            "40001",
        ),
        (
            DatabaseError::from(ExecutionError::Conflict("conflict".to_string())),
            "40001",
        ),
        (DatabaseError::WriteBackpressure, "53000"),
        (DatabaseError::from(ExecutionError::Backpressure), "53000"),
        // Not 23505: the value is not known to be held.
        (
            DatabaseError::from(ExecutionError::UniquenessUnresolved {
                index: "user_email".to_string(),
                limit: 1,
            }),
            "53000",
        ),
        (DatabaseError::NotLeader { leader_id: Some(2) }, "25006"),
        (
            DatabaseError::from(ExecutionError::NotLeader { leader_id: None }),
            "25006",
        ),
        (
            DatabaseError::from(ExecutionError::Storage(
                coordinode_storage::error::StorageError::OutOfSpace {
                    path: "/data".to_string(),
                    available_bytes: 1,
                    min_free_bytes: 2,
                },
            )),
            "53100",
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(super::sqlstate(&error), expected, "{error:?}");
    }
}

/// Vectors their metric cannot evaluate, and a vector an index refuses, are
/// `22000 data_exception`, as pgvector answers vectors of different
/// dimensions or with a NaN component; never `XX000`, whatever the path.
#[test]
fn vector_domain_errors_are_data_exceptions() {
    use coordinode_embed::db::DatabaseError;
    use coordinode_query::executor::eval::EvalError;
    use coordinode_query::executor::runner::ExecutionError;
    use coordinode_vector::hnsw::VectorDomainError;

    let cases = [
        DatabaseError::from(ExecutionError::VectorDomain(VectorDomainError::Empty)),
        DatabaseError::from(ExecutionError::Arithmetic(EvalError::VectorDomain(
            VectorDomainError::ZeroVectorCosine,
        ))),
        DatabaseError::from(ExecutionError::VectorRefused {
            label: "Doc".into(),
            property: "embedding".into(),
            element_id: "n:1".into(),
            error: VectorDomainError::NonFinite { index: 0 },
        }),
    ];
    for error in cases {
        assert_eq!(super::sqlstate(&error), "22000", "{error:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn key_errors_carry_their_sqlstate() {
    use tokio_postgres::error::SqlState;

    let (client, _dir) = connect().await;
    client
        .simple_query("CREATE TABLE Account (id BIGINT PRIMARY KEY, name VARCHAR)")
        .await
        .expect("create");
    client
        .simple_query("INSERT INTO Account (id, name) VALUES (1, 'a')")
        .await
        .expect("insert");

    let err = client
        .simple_query("INSERT INTO Account (id, name) VALUES (1, 'b')")
        .await
        .expect_err("duplicate key");
    assert_eq!(err.code(), Some(&SqlState::UNIQUE_VIOLATION), "{err:?}");

    let err = client
        .simple_query("UPDATE Account SET id = 2 WHERE id = 1")
        .await
        .expect_err("key change");
    assert_eq!(
        err.code(),
        Some(&SqlState::INVALID_COLUMN_REFERENCE),
        "{err:?}"
    );
}

/// A SQL statement takes one of the member's command slots, as every other
/// command does: with the only one held elsewhere and no room to wait it is
/// refused before it runs as insufficient_resources, and runs once the slot
/// is free.
#[tokio::test(flavor = "multi_thread")]
async fn a_statement_past_the_members_slots_is_refused_before_it_runs() {
    use coordinode_session::{CommandSlots, SlotCount};
    use tokio_postgres::error::SqlState;

    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 0);
    let (client, _dir) = connect_in(slots.clone()).await;
    client
        .simple_query("CREATE TABLE Busy (id BIGINT PRIMARY KEY)")
        .await
        .expect("create");

    let held = slots
        .take()
        .expect("another command holds the member's one slot");
    let err = client
        .simple_query("INSERT INTO Busy (id) VALUES (1)")
        .await
        .expect_err("no slot is free");
    assert_eq!(
        err.code(),
        Some(&SqlState::INSUFFICIENT_RESOURCES),
        "{err:?}"
    );

    drop(held);
    client
        .simple_query("INSERT INTO Busy (id) VALUES (2)")
        .await
        .expect("runs once the slot is free");
    let rows = data_rows(
        &client
            .simple_query("SELECT id FROM Busy")
            .await
            .expect("select"),
    );
    assert_eq!(rows.len(), 1, "the refused insert did not run");
}

/// A server whose member has one command slot and room for four commands to
/// wait for it: a client of the default namespace, the slots and the
/// executor whose statement timeout is the server's.
async fn one_slot_server() -> (
    tokio_postgres::Client,
    coordinode_session::CommandSlots,
    crate::services::statement::StatementExecutor,
    TempDir,
) {
    let dir = TempDir::new().expect("temp dir");
    let database = Database::open(dir.path()).expect("open db");
    let (client, slots, executor) = one_slot_server_over(database).await;
    (client, slots, executor, dir)
}

/// [`one_slot_server`] over `database`: an in-memory one keeps the disk out
/// of a test that measures time.
async fn one_slot_server_over(
    database: Database,
) -> (
    tokio_postgres::Client,
    coordinode_session::CommandSlots,
    crate::services::statement::StatementExecutor,
) {
    use coordinode_session::{CommandSlots, SlotCount};
    let database = Arc::new(RwLock::new(database));
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, SlotCount::new(4).expect("session slots"), 4);
    let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database));
    let port = listen_timed(database, slots.clone(), executor.clone()).await;
    let client = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;
    client
        .simple_query("CREATE TABLE Busy (id BIGINT PRIMARY KEY)")
        .await
        .expect("create");
    (client, slots, executor)
}

/// The one value a single-row, single-column answer holds.
async fn shown(client: &tokio_postgres::Client, query: &str) -> String {
    let rows = data_rows(&client.simple_query(query).await.expect("show"));
    let [row] = rows.as_slice() else {
        panic!("one row, got {rows:?}");
    };
    row.values().next().cloned().expect("one value")
}

/// `statement_timeout` takes PostgreSQL's spellings: SET with milliseconds or
/// a unit, SHOW in the largest whole unit, zero for none, RESET and DEFAULT
/// back to the server's value; SET LOCAL outside a transaction block changes
/// nothing; a value PostgreSQL refuses is refused as invalid_parameter_value.
#[tokio::test(flavor = "multi_thread")]
async fn statement_timeout_is_set_shown_and_reset_as_postgresql_does() {
    use tokio_postgres::error::SqlState;
    let (client, _slots, executor, _dir) = one_slot_server().await;
    let server = super::timeout::render(executor.statement_timeout());
    assert_eq!(shown(&client, "SHOW statement_timeout").await, server);

    client
        .simple_query("SET statement_timeout TO '2s'")
        .await
        .expect("set");
    assert_eq!(shown(&client, "SHOW statement_timeout").await, "2s");
    client
        .simple_query("SET statement_timeout = 1500")
        .await
        .expect("set");
    assert_eq!(shown(&client, "SHOW statement_timeout").await, "1500ms");
    client
        .simple_query("SET LOCAL statement_timeout TO 10")
        .await
        .expect("set local");
    assert_eq!(
        shown(&client, "SHOW statement_timeout").await,
        "1500ms",
        "SET LOCAL outside a transaction block changes nothing"
    );
    client
        .simple_query("SET statement_timeout TO 0")
        .await
        .expect("set");
    assert_eq!(shown(&client, "SHOW statement_timeout").await, "0");
    client
        .simple_query("RESET statement_timeout")
        .await
        .expect("reset");
    assert_eq!(shown(&client, "SHOW statement_timeout").await, server);
    client
        .simple_query("SET statement_timeout TO 75; SET statement_timeout TO DEFAULT")
        .await
        .expect("set default");
    assert_eq!(shown(&client, "SHOW statement_timeout").await, server);

    let err = client
        .simple_query("SET statement_timeout TO -1")
        .await
        .expect_err("negative");
    assert_eq!(
        err.code(),
        Some(&SqlState::INVALID_PARAMETER_VALUE),
        "{err:?}"
    );
}

/// A statement's timer runs from when it is taken up, its wait for a command
/// slot included: with the member's one slot held, a statement under the
/// connection's timeout ends with 57014 query_canceled and never runs, and
/// one under the server's timeout the same; with no limit it waits for the
/// slot and runs once it is freed.
#[tokio::test(flavor = "multi_thread")]
async fn a_statement_waits_for_a_slot_within_its_timeout_and_ends_with_57014() {
    use coordinode_core::txn::command::StatementTimeout;
    use tokio_postgres::error::SqlState;
    let (client, slots, executor, _dir) = one_slot_server().await;
    let held = slots.take().expect("the member's one slot");

    client
        .simple_query("SET statement_timeout TO 100")
        .await
        .expect("set");
    let err = client
        .simple_query("INSERT INTO Busy (id) VALUES (1)")
        .await
        .expect_err("its time ran out waiting for the slot");
    assert_eq!(err.code(), Some(&SqlState::QUERY_CANCELED), "{err:?}");
    let message = err.as_db_error().map(|db| db.message().to_owned());
    assert_eq!(
        message.as_deref(),
        Some("canceling statement due to statement timeout"),
        "PostgreSQL's wording"
    );

    // The server's timeout, for a connection that set none.
    client
        .simple_query("RESET statement_timeout")
        .await
        .expect("reset");
    executor.set_statement_timeout(StatementTimeout::Limit(std::time::Duration::from_millis(
        100,
    )));
    let err = client
        .simple_query("INSERT INTO Busy (id) VALUES (2)")
        .await
        .expect_err("the server's time ran out");
    assert_eq!(err.code(), Some(&SqlState::QUERY_CANCELED), "{err:?}");

    client
        .simple_query("SET statement_timeout TO 0")
        .await
        .expect("no limit");
    let release = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        drop(held);
    });
    client
        .simple_query("INSERT INTO Busy (id) VALUES (3)")
        .await
        .expect("it waits for the slot and runs");
    release.await.expect("released");
    let rows = data_rows(
        &client
            .simple_query("SELECT id FROM Busy")
            .await
            .expect("select"),
    );
    let ids: Vec<&str> = rows.iter().map(|row| row["id"].as_str()).collect();
    assert_eq!(ids, ["3"], "the timed-out statements never ran");
    assert_eq!(slots.available(), 1);
}

/// Each statement of a Simple Query message runs under its own timer and
/// its own settings: two statements that each wait for the slot less than
/// the timeout, together longer, both run; a SET earlier in the message
/// applies to the statements after it; the first that fails ends the
/// message, and nothing after it runs.
#[tokio::test(flavor = "multi_thread")]
async fn each_statement_of_a_simple_query_has_its_own_timer() {
    use tokio_postgres::error::SqlState;
    // In memory: the timer is what is measured, not the disk under the
    // writes.
    let (client, slots, _executor) =
        one_slot_server_over(Database::open_in_memory().expect("open in memory")).await;
    let held = slots.take().expect("the member's one slot");
    // Holds the slot 600 ms, lets the first statement have it, then takes it
    // back before the second for another 600 ms: each waits under the
    // 1000 ms timeout, the message's two waits together over it.
    let contender = slots.clone();
    let hold = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(600)).await;
        drop(held);
        let again = contender
            .claim()
            .expect("a place")
            .slot(None)
            .await
            .expect("the slot again");
        tokio::time::sleep(std::time::Duration::from_millis(600)).await;
        drop(again);
    });
    let started = std::time::Instant::now();
    client
        .simple_query(
            "SET statement_timeout TO 1000; INSERT INTO Busy (id) VALUES (1); \
             INSERT INTO Busy (id) VALUES (2)",
        )
        .await
        .expect("each statement waited less than its own timeout");
    // More than one statement's budget passed in the message: a timer shared
    // by the message would have ended it.
    let spent = started.elapsed();
    assert!(
        spent > std::time::Duration::from_millis(1000),
        "the message took {spent:?}, no more than one budget"
    );
    hold.await.expect("contender");

    let held = slots.take().expect("the member's one slot");
    let err = client
        .simple_query("SET statement_timeout TO 50; INSERT INTO Busy (id) VALUES (3)")
        .await
        .expect_err("the SET applies to the statement after it");
    assert_eq!(err.code(), Some(&SqlState::QUERY_CANCELED), "{err:?}");
    drop(held);
    // The message below checks the end at the first failure, not timing:
    // the server's own timeout again, not the 50 ms just set.
    client
        .simple_query("RESET statement_timeout")
        .await
        .expect("reset");

    let err = client
        .simple_query(
            "INSERT INTO Busy (id) VALUES (4); INSERT INTO Busy (id) VALUES (1); \
             INSERT INTO Busy (id) VALUES (5)",
        )
        .await
        .expect_err("the second statement repeats a key");
    assert_eq!(err.code(), Some(&SqlState::UNIQUE_VIOLATION), "{err:?}");
    let rows = data_rows(
        &client
            .simple_query("SELECT id FROM Busy")
            .await
            .expect("select"),
    );
    let mut ids: Vec<&str> = rows.iter().map(|row| row["id"].as_str()).collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        ["1", "2", "4"],
        "the statements before the failure ran, none after it"
    );
}

/// Simple Query on a Raft-backed member under transient lag (its apply
/// held): an ordinary write with no limit waits and lands once the apply
/// resumes; one under `SET statement_timeout` ends within its time with
/// PostgreSQL's 57014 rather than waiting the lag out, and the connection
/// stays usable. Its write was already handed to the log, so whether it
/// lands is the operation's outcome, not the timeout's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_simple_query_waits_out_transient_lag_within_its_timeout() {
    use tokio_postgres::error::SqlState;

    let (executor, node, _dir) = crate::services::cypher::tests::raft_statement_executor().await;
    let database = executor.database().clone();
    let engine = database.read().engine_shared();
    let port = listen_timed(
        database,
        coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots(),
        executor,
    )
    .await;
    let client = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;
    client
        .simple_query("CREATE TABLE Lag (id BIGINT PRIMARY KEY)")
        .await
        .expect("create");

    // Hold apply until released.
    let hold = || {
        let gate = engine.raft_fence().expect("Raft apply gate");
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let mut held_tx = Some(held_tx);
            gate.with_applies_paused(&mut |_, _| {
                held_tx
                    .take()
                    .expect("one callback")
                    .send(())
                    .expect("held");
                release_rx.recv().expect("release apply");
                Ok(())
            })
            .expect("hold apply");
        });
        held_rx.recv().expect("apply is held");
        (release_tx, holder)
    };

    let (release, holder) = hold();
    client
        .simple_query("SET statement_timeout TO 300")
        .await
        .expect("set");
    let started = std::time::Instant::now();
    let err = client
        .simple_query("INSERT INTO Lag (id) VALUES (1)")
        .await
        .expect_err("its time ran out in the lag");
    assert_eq!(err.code(), Some(&SqlState::QUERY_CANCELED), "{err:?}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "it ended within its time, not the lag's: {:?}",
        started.elapsed()
    );
    release.send(()).expect("release");
    holder.join().expect("holder");

    // An ordinary write with no limit waits for the apply and lands.
    client
        .simple_query("SET statement_timeout TO 0")
        .await
        .expect("no limit");
    let (release, holder) = hold();
    let writer = {
        let conn = format!(
            "host=127.0.0.1 port={port} user=postgres dbname={}",
            coordinode_core::namespace::DEFAULT_NAMESPACE
        );
        tokio::spawn(async move {
            let (other, connection) = tokio_postgres::connect(&conn, NoTls)
                .await
                .expect("connect");
            tokio::spawn(connection);
            other
                .simple_query("SET statement_timeout TO 0; INSERT INTO Lag (id) VALUES (2)")
                .await
                .expect("the ordinary write runs");
            // Read where it was written: another connection may be answered
            // from a view below an earlier commit still landing.
            other
                .simple_query("SELECT id FROM Lag WHERE id = 2")
                .await
                .expect("select")
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert!(
        !writer.is_finished(),
        "the write waits while the apply is held"
    );
    release.send(()).expect("release");
    holder.join().expect("holder");
    let read = tokio::time::timeout(std::time::Duration::from_secs(20), writer)
        .await
        .expect("it lands once the apply resumes")
        .expect("task");
    assert_eq!(data_rows(&read).len(), 1, "the ordinary write landed");
    node.shutdown().await.expect("shutdown");
}

/// A connection reads what it wrote: a `SELECT` after its own acknowledged
/// `INSERT` waits, within its statement timeout, for an earlier-stamped commit
/// still landing that keeps the row out of every complete view. Another
/// connection, which wrote nothing, is answered from the view there is. On a
/// standalone node and on a member of a group alike.
/// Bug prevented: the connection did not carry its commit to its next
/// statement, which then answered without the row.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_connection_reads_its_own_write_behind_an_earlier_commit() {
    use tokio_postgres::error::SqlState;

    const READ: &str = "SELECT id FROM Own WHERE id = 1";
    let slots =
        || coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots();

    let dir = TempDir::new().expect("temp dir");
    let standalone = Arc::new(RwLock::new(Database::open(dir.path()).expect("open db")));
    let (member, node, _member_dir) =
        crate::services::cypher::tests::raft_statement_executor().await;
    let served = [
        (
            "standalone",
            Arc::clone(&standalone),
            listen(standalone, slots()).await,
        ),
        (
            "member",
            member.database().clone(),
            listen_timed(member.database().clone(), slots(), member).await,
        ),
    ];
    for (mode, database, port) in served {
        let writer = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;
        let other = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;
        writer
            .simple_query("CREATE TABLE Own (id BIGINT PRIMARY KEY)")
            .await
            .expect("create");

        let engine = database.read().engine_shared();
        let oracle = engine.oracle().expect("an oracle");
        let (_, landing) = engine
            .pending_commits()
            .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
            .expect("hold an earlier commit in flight");
        writer
            .simple_query("INSERT INTO Own (id) VALUES (1)")
            .await
            .expect("insert");

        writer
            .simple_query("SET statement_timeout TO 300")
            .await
            .expect("set");
        let waited = writer.simple_query(READ).await;
        assert_eq!(
            waited.as_ref().err().and_then(|e| e.code()),
            Some(&SqlState::QUERY_CANCELED),
            "{mode}: no view holds the row yet: {waited:?}"
        );
        other
            .simple_query("SET statement_timeout TO 300")
            .await
            .expect("set");
        let rows = other.simple_query(READ).await.expect("waits for nothing");
        assert_eq!(data_rows(&rows).len(), 0, "{mode}: the view there is");

        drop(landing);
        writer
            .simple_query("SET statement_timeout TO 0")
            .await
            .expect("no limit");
        let rows = writer.simple_query(READ).await.expect("select");
        assert_eq!(data_rows(&rows).len(), 1, "{mode}: its own row");
    }
    node.shutdown().await.expect("shutdown");
}

/// A SQL statement keeps nobody out of the database while another call waits
/// in it: the transaction that call's rebuild waits for commits, and the call
/// is answered.
/// Bug prevented: each SQL statement took the database to itself, queued
/// behind the waiting call, and the commit queued behind the statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sql_statement_beside_a_waiting_call_keeps_no_commit_out() {
    use coordinode_core::graph::types::Value;
    use coordinode_query::index::BuildPhase;
    use std::time::Duration;

    const PATIENCE: Duration = Duration::from_secs(4);
    let dir = TempDir::new().expect("temp dir");
    let mut db = Database::open(dir.path()).expect("open db");
    for statement in [
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    db.execute_sql("CREATE TABLE Item (id BIGINT PRIMARY KEY)")
        .expect("a table");
    let older = db.begin_transaction().expect("begin");
    let database = Arc::new(RwLock::new(db));
    let port = listen(
        Arc::clone(&database),
        coordinode_embed::replication::routing::CheckedRoutingLimits::default().command_slots(),
    )
    .await;
    let client = client(port, coordinode_core::namespace::DEFAULT_NAMESPACE).await;

    let calling = tokio::task::spawn_blocking({
        let database = Arc::clone(&database);
        move || {
            database.read().execute_cypher_shared(
                "CALL db.reindex('user_email', 10000) YIELD state RETURN state",
                None,
                None,
                None,
                None,
            )
        }
    });
    let waits = async {
        loop {
            let builds = database.read().index_build_status().expect("inspect");
            if builds
                .iter()
                .any(|build| build.phase == Some(BuildPhase::AwaitingOlderTransactions))
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(PATIENCE, waits)
        .await
        .expect("the rebuild waits for the open transaction");

    let writing = tokio::spawn(async move {
        client
            .simple_query("INSERT INTO Item (id) VALUES (1)")
            .await
            .expect("written");
        data_rows(
            &client
                .simple_query("SELECT id FROM Item")
                .await
                .expect("read"),
        )
        .len()
    });
    // Answered, or queued: a writer keeps new readers out once it queues.
    let asked = async {
        while !writing.is_finished() && database.try_read().is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(PATIENCE, asked)
        .await
        .expect("the SQL statements run or ask for the database");

    let committing = tokio::task::spawn_blocking({
        let database = Arc::clone(&database);
        move || database.read().commit_transaction(older).map(drop)
    });
    tokio::time::timeout(PATIENCE, committing)
        .await
        .expect("the commit the rebuild waits for gets in")
        .expect("the commit ends")
        .expect("committed");
    let rows = calling
        .await
        .expect("the call ends")
        .expect("answered")
        .rows;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        rows[0].get("state"),
        Some(&Value::String("PUBLISHED".to_string()))
    );
    assert_eq!(writing.await.expect("the SQL statements end"), 1);
}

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
    let databases = crate::services::namespace::Databases::of(database);
    // Bind to port 0 so the OS picks a free port, then read it back.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        loop {
            let (socket, _) = listener.accept().await.expect("accept");
            let handlers = Arc::new(super::PgHandlers {
                backend: Arc::new(super::PgBackend {
                    databases: databases.clone(),
                    slots: slots.session(),
                }),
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

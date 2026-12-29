//! `recordVersion(n)` through the Rust client against a real server: a query
//! returns a node's values and the revision of the write that made them, and
//! that revision guards a later save.
//!
//! ## Running
//!
//! ```bash
//! cargo build -p coordinode-server
//! cargo nextest run -p coordinode-integration --test record_version
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::time::Duration;

use coordinode_client::schema::{self, ScalarType, SchemaMode, SchemaPackage};
use coordinode_client::{
    ClientError, CommitOptions, CoordinodeClient, Expect, Reason, Row, Transaction, Transport,
    Value, record_version,
};
use coordinode_integration::harness::{CoordinodeProcess, NAMESPACE};

/// A node by its ID.
const BY_ID: &str =
    "MATCH (n:Item) WHERE id(n) = $id RETURN n.state AS state, recordVersion(n) AS record_version";
/// A node by a property without an index, and without its ID beforehand: the
/// ID, the application's own revision and the database's together.
const BY_PROPERTY: &str = "MATCH (t:Topic {name: $key}) \
     RETURN id(t) AS id, t.revision AS revision, recordVersion(t) AS record_version";
/// The same through a unique key of bytes, the application's revision bytes.
const BY_KEY: &str = "MATCH (c:Current {topic: $key}) \
     RETURN id(c) AS id, c.revision AS revision, recordVersion(c) AS record_version";
/// The same key shape where the application's revision is an integer.
const BY_NUMBERED_KEY: &str = "MATCH (q:Question {question: $key}) \
     RETURN id(q) AS id, q.revision AS revision, recordVersion(q) AS record_version";
/// The node a relationship leads to, with its content.
const BY_LINK: &str = "MATCH (s:Statement {statement: $key})-[:ASKS]->(q:Question) \
     RETURN id(q) AS id, q.revision AS revision, q.question AS content, \
            recordVersion(q) AS record_version";
/// Two nodes of one join, the definition renamed on its way through `WITH`
/// and holding a property of its own named `version`.
const BY_JOIN: &str = "MATCH (n:Item) WHERE id(n) = $id \
     MATCH (d:Definition {version: $key})-[:DEFINES]->(n) \
     WITH n, d AS definition \
     RETURN definition.version AS version, definition.from AS from, definition.to AS to, \
            definition.body AS content, id(definition) AS id, \
            recordVersion(definition) AS record_version, \
            recordVersion(n) AS item_record_version";

async fn client(server: &CoordinodeProcess, transport: Transport) -> CoordinodeClient {
    CoordinodeClient::builder(server.endpoint())
        .namespace(NAMESPACE)
        .transport(transport)
        .build()
        .await
        .expect("connect coordinode-client")
}

fn params<const N: usize>(entries: [(&str, Value); N]) -> HashMap<String, Value> {
    entries
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

fn text(value: &str) -> Value {
    Value::String(value.to_owned())
}

fn bytes(value: &[u8]) -> Value {
    Value::Bytes(value.to_vec())
}

/// The one row `rows` holds.
fn only(mut rows: Vec<Row>) -> Row {
    assert_eq!(rows.len(), 1, "one row: {rows:?}");
    rows.remove(0)
}

fn int(row: &Row, column: &str) -> i64 {
    match row.get(column) {
        Some(Value::Int(value)) => *value,
        other => panic!("expected an integer {column}, got {other:?}"),
    }
}

/// The revision `column` holds, as the client reads it.
fn version(row: &Row, column: &str) -> u64 {
    record_version(row, column)
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("a null {column}: {row:?}"))
}

/// Run a write returning the ID of the node it wrote as `id`, in a
/// transaction of its own: the ID, and the timestamp of the commit itself. A
/// statement's receipt may be later than its commit, so it is not what a
/// revision is compared with.
async fn write(
    client: &mut CoordinodeClient,
    query: &str,
    params: HashMap<String, Value>,
) -> (i64, u64) {
    let mut tx = client.begin().await.expect("begin");
    let row = read_in(&mut tx, query, params).await;
    let committed = tx
        .commit(CommitOptions::default())
        .await
        .unwrap_or_else(|e| panic!("commit of {query}: {e}"));
    (int(&row, "id"), committed.commit_ts)
}

/// A read at or after the commit `after`.
async fn read_after(
    client: &mut CoordinodeClient,
    query: &str,
    params: HashMap<String, Value>,
    after: u64,
) -> Vec<Row> {
    client
        .execute_causal_read_with_params(query, params, after.into())
        .await
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .0
}

async fn read_in(tx: &mut Transaction, query: &str, params: HashMap<String, Value>) -> Row {
    only(
        tx.execute_with_params(query, params)
            .await
            .unwrap_or_else(|e| panic!("{query}: {e}")),
    )
}

/// Set the state of item `id` in a transaction of its own, only while the
/// item is at `expected`; the commit's timestamp.
async fn save(
    client: &mut CoordinodeClient,
    id: i64,
    state: &str,
    expected: u64,
) -> Result<u64, ClientError> {
    let mut tx = client.begin().await?;
    tx.execute_with_params(
        "MATCH (n:Item) WHERE id(n) = $id SET n.state = $state",
        params([("id", Value::Int(id)), ("state", text(state))]),
    )
    .await?;
    let committed = tx
        .commit(CommitOptions {
            expect: vec![Expect::version(u64::try_from(id).unwrap(), expected)],
            ..CommitOptions::default()
        })
        .await?;
    Ok(committed.commit_ts)
}

/// Strict labels found by a unique key of bytes, with an application revision
/// of bytes on one of them and an integer one on another.
fn catalog() -> SchemaPackage {
    use ScalarType::{Binary, Int64};
    let required = |name, scalar| schema::property(name, scalar, true);
    SchemaPackage {
        labels: vec![
            schema::label(
                "Current",
                SchemaMode::Strict,
                vec![required("topic", Binary), required("revision", Binary)],
            ),
            schema::label(
                "Question",
                SchemaMode::Strict,
                vec![required("question", Binary), required("revision", Int64)],
            ),
            schema::label(
                "Statement",
                SchemaMode::Strict,
                vec![required("statement", Binary)],
            ),
            schema::label(
                "Definition",
                SchemaMode::Strict,
                vec![
                    required("version", Binary),
                    required("from", Int64),
                    schema::property("to", Int64, false),
                    required("body", Binary),
                ],
            ),
        ],
        constraints: vec![
            schema::unique("current_topic", "Current", ["topic"]),
            schema::unique("question_key", "Question", ["question"]),
            schema::unique("statement_key", "Statement", ["statement"]),
            schema::unique("definition_version", "Definition", ["version"]),
        ],
        ready_wait: Some(Duration::from_secs(30)),
        ..SchemaPackage::default()
    }
}

/// Each shape of read an application makes returns the values and the
/// revision of the write that made them, in one statement, over a session and
/// as a unary call alike. Nodes written by different commits answer each with
/// its own, under the name `WITH` gave them; an application's own `version`
/// and `revision` stay what it stored.
#[tokio::test]
async fn every_shape_of_read_returns_the_revision_of_the_node_it_names() {
    const ITEM: &str = "CREATE (n:Item {state: 'open'}) RETURN id(n) AS id";
    const DEFINITION: &str =
        "CREATE (d:Definition {version: $key, from: 1, to: 9, body: $body}) RETURN id(d) AS id";
    const DEFINES: &str = "MATCH (d:Definition {version: $key}) MATCH (n:Item) WHERE id(n) = $id \
                           CREATE (d)-[:DEFINES]->(n) RETURN id(d) AS id";
    // Keys no text has.
    const TOPIC: &[u8] = &[0xff, 0, 1];
    const STATEMENT: &[u8] = &[0xff, 0, 2];
    const QUESTION: &[u8] = &[0xff, 0, 3];
    const LINKED: &[u8] = &[0xff, 0, 4];
    const OTHER: &[u8] = &[0xff, 0, 5];
    const REVISION: &[u8] = &[7, 0, 0xfe];
    const BODY: &[u8] = &[0, 0xfd];

    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let published = app.publish_schema(catalog()).await.expect("publish");
        assert!(published.is_ready(), "the unique keys serve");

        let (item, item_at) = write(&mut app, ITEM, HashMap::new()).await;
        let (other_item, _) = write(&mut app, ITEM, HashMap::new()).await;
        let (topic, topic_at) = write(
            &mut app,
            "CREATE (t:Topic {name: 'birds', revision: 7}) RETURN id(t) AS id",
            HashMap::new(),
        )
        .await;
        let (current, current_at) = write(
            &mut app,
            "CREATE (c:Current {topic: $key, revision: $revision}) RETURN id(c) AS id",
            params([("key", bytes(TOPIC)), ("revision", bytes(REVISION))]),
        )
        .await;
        write(
            &mut app,
            "CREATE (s:Statement {statement: $key}) RETURN id(s) AS id",
            params([("key", bytes(STATEMENT))]),
        )
        .await;
        let (question, question_at) = write(
            &mut app,
            "CREATE (q:Question {question: $key, revision: 7}) RETURN id(q) AS id",
            params([("key", bytes(QUESTION))]),
        )
        .await;
        let define = |key| params([("key", bytes(key)), ("body", bytes(BODY))]);
        let (definition, definition_at) = write(&mut app, DEFINITION, define(LINKED)).await;
        // The same fields; it defines the other item, not the one read.
        let (other_definition, _) = write(&mut app, DEFINITION, define(OTHER)).await;

        // The relationships are later commits, which change no node.
        let defines = |key, id| params([("key", bytes(key)), ("id", Value::Int(id))]);
        write(
            &mut app,
            "MATCH (s:Statement {statement: $statement}) MATCH (q:Question {question: $question}) \
             CREATE (s)-[:ASKS]->(q) RETURN id(q) AS id",
            params([
                ("statement", bytes(STATEMENT)),
                ("question", bytes(QUESTION)),
            ]),
        )
        .await;
        write(&mut app, DEFINES, defines(LINKED, item)).await;
        let (_, last) = write(&mut app, DEFINES, defines(OTHER, other_item)).await;

        for transport in [Transport::Session, Transport::Unary] {
            let mut app = client(&server, transport).await;

            let row =
                only(read_after(&mut app, BY_ID, params([("id", Value::Int(item))]), last).await);
            assert_eq!(row["state"], text("open"));
            assert_eq!(version(&row, "record_version"), item_at, "{transport:?}");

            let by_name = params([("key", text("birds"))]);
            let row = only(read_after(&mut app, BY_PROPERTY, by_name, last).await);
            assert_eq!((int(&row, "id"), int(&row, "revision")), (topic, 7));
            assert_eq!(version(&row, "record_version"), topic_at, "{transport:?}");

            let by_key = params([("key", bytes(TOPIC))]);
            let row = only(read_after(&mut app, BY_KEY, by_key, last).await);
            assert_eq!(int(&row, "id"), current);
            assert_eq!(row["revision"], bytes(REVISION));
            assert_eq!(version(&row, "record_version"), current_at, "{transport:?}");

            let by_question = params([("key", bytes(QUESTION))]);
            let row = only(read_after(&mut app, BY_NUMBERED_KEY, by_question, last).await);
            assert_eq!((int(&row, "id"), int(&row, "revision")), (question, 7));
            assert_eq!(
                version(&row, "record_version"),
                question_at,
                "{transport:?}"
            );

            let by_statement = params([("key", bytes(STATEMENT))]);
            let row = only(read_after(&mut app, BY_LINK, by_statement, last).await);
            assert_eq!((int(&row, "id"), int(&row, "revision")), (question, 7));
            assert_eq!(row["content"], bytes(QUESTION));
            assert_eq!(
                version(&row, "record_version"),
                question_at,
                "{transport:?}"
            );

            let row = only(read_after(&mut app, BY_JOIN, defines(LINKED, item), last).await);
            assert_eq!(int(&row, "id"), definition);
            assert_eq!(row["version"], bytes(LINKED));
            assert_eq!((int(&row, "from"), int(&row, "to")), (1, 9));
            assert_eq!(row["content"], bytes(BODY));
            assert_eq!(
                version(&row, "record_version"),
                definition_at,
                "{transport:?}"
            );
            assert_eq!(
                version(&row, "item_record_version"),
                item_at,
                "{transport:?}"
            );
            assert_ne!(item_at, definition_at);

            // The other definition is found for its own item and gives no row
            // for this one.
            let row = only(read_after(&mut app, BY_JOIN, defines(OTHER, other_item), last).await);
            assert_eq!(int(&row, "id"), other_definition);
            let missing = read_after(&mut app, BY_JOIN, defines(OTHER, item), last).await;
            assert!(missing.is_empty(), "{missing:?}");
        }
    }
    server.stop().await;
}

/// A transaction that opened its view before a concurrent save keeps
/// returning the old value with the old revision, never the old value with
/// the new one; a read after the save returns the new pair.
#[tokio::test]
async fn a_view_older_than_a_save_returns_the_old_value_with_its_own_revision() {
    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let mut other = client(&server, Transport::Session).await;
        let (item, first) = write(
            &mut app,
            "CREATE (n:Item {state: 'a'}) RETURN id(n) AS id",
            HashMap::new(),
        )
        .await;
        let of_item = || params([("id", Value::Int(item))]);
        // The other session sees the item before it saves it.
        only(read_after(&mut other, BY_ID, of_item(), first).await);

        let mut view = app.begin().await.expect("begin");
        let row = read_in(&mut view, BY_ID, of_item()).await;
        assert_eq!(
            (&row["state"], version(&row, "record_version")),
            (&text("a"), first)
        );

        let (_, second) = write(
            &mut other,
            "MATCH (n:Item) WHERE id(n) = $id SET n.state = 'b' RETURN id(n) AS id",
            of_item(),
        )
        .await;
        assert!(second > first);

        let row = read_in(&mut view, BY_ID, of_item()).await;
        assert_eq!(
            (&row["state"], version(&row, "record_version")),
            (&text("a"), first)
        );
        view.rollback().await.expect("rollback");

        let row = only(read_after(&mut other, BY_ID, of_item(), second).await);
        assert_eq!(
            (&row["state"], version(&row, "record_version")),
            (&text("b"), second)
        );
    }
    server.stop().await;
}

/// The revision a query returned guards a save: a save of the same value is a
/// new revision, so one guarded by the earlier revision is refused with
/// nothing applied, and one guarded by the current revision commits.
#[tokio::test]
async fn a_returned_revision_guards_a_save() {
    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let (item, created) = write(
            &mut app,
            "CREATE (n:Item {state: 'same'}) RETURN id(n) AS id",
            HashMap::new(),
        )
        .await;
        let of_item = || params([("id", Value::Int(item))]);
        let row = only(read_after(&mut app, BY_ID, of_item(), created).await);
        let stale = version(&row, "record_version");
        assert_eq!(stale, created);

        let again = save(&mut app, item, "same", stale)
            .await
            .expect("a save guarded by the revision read");
        assert_ne!(again, stale, "an equal value is a new revision");

        let refused = save(&mut app, item, "lost", stale)
            .await
            .expect_err("a stale revision");
        assert_eq!(
            refused.reason(),
            Some(Reason::RevisionMismatch),
            "{refused}"
        );

        let row = only(read_after(&mut app, BY_ID, of_item(), again).await);
        let current = version(&row, "record_version");
        assert_eq!((&row["state"], current), (&text("same"), again));
        let saved = save(&mut app, item, "saved", current)
            .await
            .expect("a save guarded by the current revision");
        let row = only(read_after(&mut app, BY_ID, of_item(), saved).await);
        assert_eq!(row["state"], text("saved"));
    }
    server.stop().await;
}

/// A node the transaction itself created or changed has no committed revision
/// for its new value: asking for one is refused typed, never answered with
/// the revision the node had before, and a refused statement leaves nothing.
#[tokio::test]
async fn an_uncommitted_value_has_no_revision() {
    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let (item, _) = write(
            &mut app,
            "CREATE (n:Item {state: 'a'}) RETURN id(n) AS id",
            HashMap::new(),
        )
        .await;
        let of_item = || params([("id", Value::Int(item))]);

        // Changed by an earlier statement of the transaction.
        let mut tx = app.begin().await.expect("begin");
        tx.execute_with_params(
            "MATCH (n:Item) WHERE id(n) = $id SET n.state = 'b'",
            of_item(),
        )
        .await
        .expect("set");
        let refused = tx
            .execute_with_params(BY_ID, of_item())
            .await
            .expect_err("an uncommitted value");
        assert_eq!(
            refused.reason(),
            Some(Reason::RevisionUnavailable),
            "{refused}"
        );
        tx.rollback().await.expect("rollback");

        // Changed or created by the same statement.
        for (query, params) in [
            (
                "MATCH (n:Item) WHERE id(n) = $id SET n.state = 'b' \
                 RETURN recordVersion(n) AS record_version",
                of_item(),
            ),
            (
                "MATCH (n:Item) WHERE id(n) = $id WITH n AS m SET m.state = 'b' \
                 RETURN recordVersion(m) AS record_version",
                of_item(),
            ),
            // The node is changed under one of its two names and asked for
            // under the other.
            (
                "MATCH (n:Item) WHERE id(n) = $id WITH n AS a, n AS b SET a.state = 'b' \
                 RETURN recordVersion(b) AS record_version",
                of_item(),
            ),
            (
                "CREATE (n:Item {state: 'c'}) RETURN recordVersion(n) AS record_version",
                HashMap::new(),
            ),
            // The name was a plain value until the node was made.
            (
                "UNWIND [1] AS n CREATE (n:Item {state: 'c'}) \
                 RETURN recordVersion(n) AS record_version",
                HashMap::new(),
            ),
        ] {
            let refused = app
                .execute_cypher_with_params(query, params)
                .await
                .expect_err(query);
            assert_eq!(
                refused.reason(),
                Some(Reason::RevisionUnavailable),
                "{query}: {refused}"
            );
        }

        // A commit after all of them: a read at or after it sees whatever a
        // refused statement had committed.
        let (_, last) = write(
            &mut app,
            "CREATE (n:Item {state: 'z'}) RETURN id(n) AS id",
            HashMap::new(),
        )
        .await;
        let rows = read_after(
            &mut app,
            "MATCH (n:Item) RETURN n.state AS state ORDER BY state",
            HashMap::new(),
            last,
        )
        .await;
        let states: Vec<&Value> = rows.iter().map(|row| &row["state"]).collect();
        assert_eq!(states, [&text("a"), &text("z")]);
    }
    server.stop().await;
}

/// Any name a statement can write is its own: a column named like an internal
/// one keeps its value and never stands for the node's revision, whichever of
/// the two the projection makes first. A write to one node takes nothing from
/// another node of the row.
#[tokio::test]
async fn a_name_of_the_statement_never_stands_for_a_revision() {
    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let (item, created) = write(
            &mut app,
            "CREATE (n:Item {state: 'a'}) RETURN id(n) AS id",
            HashMap::new(),
        )
        .await;
        for projected in [
            "n, 7 AS `.recordVersion:n`",
            "7 AS `.recordVersion:n`, n",
            "n, 7 AS `n.recordVersion`",
        ] {
            let name = if projected.contains(".recordVersion:n") {
                "`.recordVersion:n`"
            } else {
                "`n.recordVersion`"
            };
            let query = format!(
                "MATCH (n:Item) WITH {projected} RETURN recordVersion(n) AS record_version, {name} AS x"
            );
            let row = only(read_after(&mut app, &query, HashMap::new(), created).await);
            assert_eq!(version(&row, "record_version"), created, "{query}");
            assert_eq!(int(&row, "x"), 7, "{query}");
            assert_eq!(row.len(), 2, "only what the query returns: {row:?}");
        }

        // The name given to another value is no longer the node.
        let refused = app
            .execute_causal_read_with_params(
                "MATCH (n:Item) WITH id(n) AS n RETURN recordVersion(n) AS record_version",
                HashMap::new(),
                created.into(),
            )
            .await
            .expect_err("an id under the node's name");
        assert_eq!(
            refused.server().map(|e| e.code()),
            Some(tonic::Code::InvalidArgument),
            "{refused}"
        );

        write(
            &mut app,
            "CREATE (o:Other {state: 'o'}) RETURN id(o) AS id",
            HashMap::new(),
        )
        .await;
        let rows = app
            .execute_cypher_with_params(
                "MATCH (n:Item) WHERE id(n) = $id MATCH (o:Other) SET o.state = 'p' \
                 RETURN recordVersion(n) AS record_version",
                params([("id", Value::Int(item))]),
            )
            .await
            .expect("the item itself is not changed");
        assert_eq!(version(&only(rows), "record_version"), created);
    }
    server.stop().await;
}

/// A node's name bound again to a value is the value's: a number is refused as
/// no node, never answered with the revision of the node the name was before,
/// and null answers null.
#[tokio::test]
async fn a_name_bound_again_leaves_the_revision_of_its_node() {
    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let (_, created) = write(
            &mut app,
            "CREATE (n:Item {state: 'a'}) RETURN id(n) AS id",
            HashMap::new(),
        )
        .await;
        let (_, other) = write(
            &mut app,
            "CREATE (o:Other {state: 'o'}) RETURN id(o) AS id",
            HashMap::new(),
        )
        .await;

        for rebound in [
            "UNWIND [1] AS n RETURN recordVersion(n) AS v",
            "UNWIND [id(n)] AS n RETURN recordVersion(n) AS v",
            "UNWIND [1] AS n WITH n AS m RETURN recordVersion(m) AS v",
            "CALL { RETURN 1 AS n } RETURN recordVersion(n) AS v",
            "RETURN [n IN [1] | recordVersion(n)] AS v",
            "RETURN any(n IN [1] WHERE recordVersion(n) IS NOT NULL) AS v",
            "RETURN reduce(n = 1, x IN [1] | recordVersion(n)) AS v",
            "RETURN reduce(a = 1, n IN [1] | recordVersion(n)) AS v",
            "FOREACH (n IN [1] | CREATE (:Made {v: recordVersion(n)}))",
        ] {
            let query = format!("MATCH (n:Item) {rebound}");
            let refused = app
                .execute_cypher_with_params(query.as_str(), HashMap::new())
                .await
                .expect_err(&query);
            assert_eq!(
                refused.server().map(|e| e.code()),
                Some(tonic::Code::InvalidArgument),
                "{query}: {refused}"
            );
            assert!(
                refused.to_string().contains("recordVersion"),
                "{query}: {refused}"
            );
        }

        let query = "MATCH (n:Item) UNWIND [null] AS n RETURN recordVersion(n) AS v";
        let row = only(read_after(&mut app, query, HashMap::new(), other).await);
        assert_eq!(row["v"], Value::Null);

        // The node keeps its revision where only an inner scope reuses the
        // name, and each of two nodes its own beside an aggregate.
        let query = "MATCH (n:Item) MATCH (o:Other) \
                     RETURN recordVersion(n) AS v, recordVersion(o) AS w, \
                            [n IN [1] | n] AS inner, count(*) AS rows";
        let row = only(read_after(&mut app, query, HashMap::new(), other).await);
        assert_eq!(
            (version(&row, "v"), version(&row, "w")),
            (created, other),
            "{row:?}"
        );
    }
    server.stop().await;
}

/// A null binding answers null. What is not a bound node is refused, also a
/// map with the shape of one, a node's ID and a relationship.
#[tokio::test]
async fn only_a_bound_node_has_a_revision() {
    let server = CoordinodeProcess::start().await;
    {
        let mut app = client(&server, Transport::Session).await;
        let (_, created) = write(
            &mut app,
            "CREATE (a:Item {state: 'a'})-[:NEXT]->(b:Item {state: 'b'}) RETURN id(a) AS id",
            HashMap::new(),
        )
        .await;

        let row = only(
            read_after(
                &mut app,
                "MATCH (n:Item {state: 'a'}) OPTIONAL MATCH (n)-[:NONE]->(m:Item) \
                 RETURN recordVersion(m) AS record_version",
                HashMap::new(),
                created,
            )
            .await,
        );
        assert_eq!(row["record_version"], Value::Null);

        for argument in ["id(n)", "{state: n.state, id: id(n)}", "r", "n.state"] {
            let query = format!(
                "MATCH (n:Item {{state: 'a'}})-[r:NEXT]->(:Item) \
                 RETURN recordVersion({argument}) AS record_version"
            );
            let refused = app
                .execute_causal_read_with_params(query.as_str(), HashMap::new(), created.into())
                .await
                .expect_err("no bound node");
            assert_eq!(
                refused.server().map(|e| e.code()),
                Some(tonic::Code::InvalidArgument),
                "{query}: {refused}"
            );
            assert!(
                refused.to_string().contains("recordVersion"),
                "{query}: {refused}"
            );
        }

        // Another number of arguments is refused before anything is read,
        // beside a correct call and where no node matches alike.
        for query in [
            "MATCH (n:Item) RETURN recordVersion(n) AS v, recordVersion(n, 1) AS bad",
            "MATCH (n:Absent) RETURN recordVersion(n, 1) AS v",
            "MATCH (n:Absent) RETURN recordVersion() AS v",
        ] {
            let refused = app
                .execute_cypher_with_params(query, HashMap::new())
                .await
                .expect_err(query);
            assert_eq!(
                refused.server().map(|e| e.code()),
                Some(tonic::Code::InvalidArgument),
                "{query}: {refused}"
            );
            assert!(
                refused.to_string().contains("one argument"),
                "{query}: {refused}"
            );
        }

        // DISTINCT is about rows: of the answer it stays, of one call's
        // argument it says nothing.
        let query = "MATCH (n:Item) RETURN recordVersion(DISTINCT n) AS v";
        let refused = app
            .execute_cypher_with_params(query, HashMap::new())
            .await
            .expect_err(query);
        assert_eq!(
            refused.server().map(|e| e.code()),
            Some(tonic::Code::InvalidArgument),
            "{query}: {refused}"
        );
        assert!(
            refused.to_string().contains("DISTINCT"),
            "{query}: {refused}"
        );
        let row = only(
            read_after(
                &mut app,
                "MATCH (n:Item) RETURN DISTINCT recordVersion(n) AS record_version",
                HashMap::new(),
                created,
            )
            .await,
        );
        assert_ne!(
            row["record_version"],
            Value::Null,
            "both nodes were made by one commit"
        );
    }
    server.stop().await;
}

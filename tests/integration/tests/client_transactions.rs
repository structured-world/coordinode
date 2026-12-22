//! The Rust client's application surface against a real server: schema
//! publication, interactive transactions with conditional commits, operation
//! identity across a lost answer and a restart, and typed refusals.
//!
//! ## Running
//!
//! ```bash
//! cargo build -p coordinode-server
//! cargo nextest run -p coordinode-integration --test client_transactions
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use coordinode_client::schema::{
    self, ScalarType, SchemaMode, SchemaPackage, SchemaReadinessState,
};
use coordinode_client::{
    BeginOptions, CausalToken, ClientError, CommitOptions, CoordinodeClient, Expect, IssuerState,
    OperationOutcome, Reason, Value,
};
use coordinode_integration::harness::{CoordinodeProcess, NAMESPACE, NAMESPACE_HEADER};
use coordinode_integration::proto::query::ExplainCypherRequest;
use coordinode_integration::proto::v2::graph::{
    EdgeType, ListEdgeTypesRequest, property_type, schema_service_client::SchemaServiceClient,
};

async fn client_at(endpoint: String) -> CoordinodeClient {
    CoordinodeClient::builder(endpoint)
        .namespace(NAMESPACE)
        .build()
        .await
        .expect("connect coordinode-client")
}

async fn client(server: &CoordinodeProcess) -> CoordinodeClient {
    client_at(server.endpoint()).await
}

/// A fresh 16-byte issuer, distinct per test.
fn issuer_id(tag: u8) -> [u8; 16] {
    let mut id: [u8; 16] = rand_bytes();
    id[0] = tag;
    id
}

fn rand_bytes() -> [u8; 16] {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let mut id = [0u8; 16];
    id.copy_from_slice(&nanos.to_le_bytes());
    id
}

fn int(rows: &[HashMap<String, Value>], column: &str) -> i64 {
    match rows.first().and_then(|row| row.get(column)) {
        Some(Value::Int(v)) => *v,
        other => panic!("expected an integer {column}, got {other:?}"),
    }
}

/// A count read at or after `after`: an unbounded read may take an older
/// closed view, which would not show a write the test just committed.
async fn count(client: &mut CoordinodeClient, query: &str, after: CausalToken) -> i64 {
    let (rows, _) = client
        .execute_causal_read(query, after)
        .await
        .expect("count");
    int(&rows, "c")
}

/// A strict `label` and its uniqueness on `email`, named `<label>_email` in
/// lower case.
fn keyed(label: &str, ready_wait: Option<Duration>) -> SchemaPackage {
    SchemaPackage {
        labels: vec![schema::label(
            label,
            SchemaMode::Strict,
            vec![
                schema::property("email", ScalarType::String, true),
                schema::property("level", ScalarType::Int64, false),
            ],
        )],
        constraints: vec![schema::unique(
            format!("{}_email", label.to_lowercase()),
            label,
            ["email"],
        )],
        ready_wait,
        ..SchemaPackage::default()
    }
}

/// A strict `Account` label and its uniqueness `account_email`.
fn accounts(ready_wait: Option<Duration>) -> SchemaPackage {
    keyed("Account", ready_wait)
}

/// Publish `package` in one call: the only writer of the catalog here, so
/// nothing may refuse it as concurrent.
async fn publish(client: &mut CoordinodeClient, package: SchemaPackage) -> schema::Publication {
    client
        .publish_schema(package)
        .await
        .unwrap_or_else(|e| panic!("publish: {e}"))
}

/// The package a client publishes once, in one call that answers when both
/// objects are in force; nothing else is called before a transaction uses
/// them.
async fn publish_accounts(client: &mut CoordinodeClient) {
    let publication = publish(client, accounts(Some(Duration::from_secs(30)))).await;
    assert!(publication.committed, "{publication:?}");
    assert!(publication.is_ready(), "{publication:?}");
    assert!(publication.receipt.as_u64() > 0, "{publication:?}");
    let constraint = publication.object("account_email").expect("the constraint");
    assert_eq!(constraint.kind, schema::SchemaObjectKind::Constraint);
    assert_eq!(constraint.readiness, SchemaReadinessState::Ready);
}

/// An application's first publication in a namespace it just created, by a
/// client of its own, with no other writer: two strict labels and no
/// constraint, published in one call that answers committed and ready.
/// Before the namespace's label lookup was provisioned ahead of the
/// publication's own allocation, this lone call came back refused as a
/// transaction conflict.
#[tokio::test]
async fn a_first_publication_in_a_new_namespace_is_one_call() {
    const FIRST: &str = "app_first";
    const SECOND: &str = "app_second";
    let server = CoordinodeProcess::start().await;
    let mut admin = client(&server).await;
    for namespace in [FIRST, SECOND] {
        admin
            .execute_cypher(format!("CREATE NAMESPACE {namespace}"))
            .await
            .unwrap_or_else(|e| panic!("create namespace {namespace}: {e}"));
    }
    let mut app = CoordinodeClient::builder(server.endpoint())
        .namespace(SECOND)
        .build()
        .await
        .expect("connect coordinode-client");
    let package = SchemaPackage {
        labels: vec![
            schema::label(
                "SwEvent",
                SchemaMode::Strict,
                vec![
                    schema::property("event_id", ScalarType::Binary, false),
                    schema::property("structural_action", ScalarType::Binary, false),
                ],
            ),
            schema::label(
                "SwNode",
                SchemaMode::Strict,
                vec![schema::property("state", ScalarType::String, false)],
            ),
        ],
        ready_wait: Some(Duration::from_secs(30)),
        ..SchemaPackage::default()
    };
    let publication = app
        .publish_schema(package)
        .await
        .unwrap_or_else(|e| panic!("the lone publication was refused: {e}"));
    assert!(publication.committed, "{publication:?}");
    assert!(publication.is_ready(), "{publication:?}");
    // An answer naming no object is ready too: each label is looked up.
    for name in ["SwEvent", "SwNode"] {
        let object = publication
            .object(name)
            .unwrap_or_else(|| panic!("{name} in the answer: {publication:?}"));
        assert_eq!(object.kind, schema::SchemaObjectKind::Label, "{name}");
        assert_eq!(object.readiness, SchemaReadinessState::Ready, "{name}");
    }
    // A client keeps its session stream open while it lives, and a stopping
    // server lets open streams drain for longer than this stop waits: the
    // clients end with the scenario, before the stop.
    drop(app);
    drop(admin);
    server.stop().await;
}

/// An edge type identified by its own `fact_id`, declared `required` or not.
fn identified_by_fact(name: &str, temporal: bool, required: bool) -> schema::EdgeTypeDeclaration {
    schema::EdgeTypeDeclaration {
        name: name.into(),
        properties: vec![schema::property("fact_id", ScalarType::Binary, required)],
        temporal,
        discriminator: "fact_id".into(),
        expected_revision: None,
    }
}

/// The edge types the catalog of `namespace` lists.
async fn listed_edge_types(server: &CoordinodeProcess, namespace: &'static str) -> Vec<EdgeType> {
    let mut request = tonic::Request::new(ListEdgeTypesRequest {});
    request.metadata_mut().insert(
        NAMESPACE_HEADER,
        tonic::metadata::MetadataValue::from_static(namespace),
    );
    SchemaServiceClient::connect(server.endpoint())
        .await
        .expect("connect to the schema service")
        .list_edge_types(request)
        .await
        .expect("list edge types")
        .into_inner()
        .edge_types
}

/// An application declares edge types identified by bytes, a temporal one
/// and a plain one, in a namespace of its own: published in one call and in
/// force, kept by the same package again without a commit, and listed by the
/// catalog as declared. A package whose discriminator may be null or is not
/// declared is refused naming that field, and the valid edge type beside it
/// is not published.
#[tokio::test]
async fn edge_types_identified_by_bytes_are_published_whole_or_not_at_all() {
    const APP: &str = "app_facts";
    let server = CoordinodeProcess::start().await;
    let mut admin = client(&server).await;
    admin
        .execute_cypher(format!("CREATE NAMESPACE {APP}"))
        .await
        .expect("create the namespace");
    let mut app = CoordinodeClient::builder(server.endpoint())
        .namespace(APP)
        .build()
        .await
        .expect("connect coordinode-client");

    let package = SchemaPackage {
        edge_types: vec![
            identified_by_fact("ASSERTS", true, true),
            identified_by_fact("CITES", false, true),
        ],
        ready_wait: Some(Duration::from_secs(30)),
        ..SchemaPackage::default()
    };
    let first = publish(&mut app, package.clone()).await;
    assert!(first.committed, "{first:?}");
    for name in ["ASSERTS", "CITES"] {
        let object = first
            .object(name)
            .unwrap_or_else(|| panic!("{name} in the answer: {first:?}"));
        assert_eq!(object.kind, schema::SchemaObjectKind::EdgeType, "{name}");
        assert_eq!(
            object.disposition,
            schema::PublicationDisposition::Created,
            "{name}"
        );
        assert_eq!(object.readiness, SchemaReadinessState::Ready, "{name}");
    }
    let listed = listed_edge_types(&server, APP).await;
    assert_eq!(
        listed
            .iter()
            .map(|t| (t.name.as_str(), t.declared, t.temporal))
            .collect::<Vec<_>>(),
        [("ASSERTS", true, true), ("CITES", true, false)]
    );
    for edge_type in &listed {
        assert_eq!(edge_type.discriminator, "fact_id", "{edge_type:?}");
        let [fact_id] = edge_type.properties.as_slice() else {
            panic!("one declared property: {edge_type:?}");
        };
        assert_eq!(fact_id.name, "fact_id");
        assert!(fact_id.required, "{edge_type:?}");
        assert_eq!(
            fact_id.r#type.as_ref().and_then(|t| t.r#type.as_ref()),
            Some(&property_type::Type::Scalar(ScalarType::Binary as i32)),
            "{edge_type:?}"
        );
        let object = first.object(&edge_type.name).expect("published");
        assert_eq!(edge_type.schema_revision, object.revision, "{edge_type:?}");
    }

    let again = publish(&mut app, package).await;
    assert!(!again.committed, "{again:?}");
    assert!(again.is_ready(), "{again:?}");
    for (kept, created) in again.objects.iter().zip(&first.objects) {
        assert_eq!(kept.name, created.name);
        assert_eq!(kept.disposition, schema::PublicationDisposition::Retained);
        assert_eq!(kept.revision, created.revision, "{}", kept.name);
    }
    assert_eq!(again.objects.len(), first.objects.len());
    assert_eq!(listed_edge_types(&server, APP).await, listed);

    let mut undeclared = identified_by_fact("REFUSED", false, true);
    undeclared.discriminator = "missing".into();
    for refused in [
        identified_by_fact("REFUSED", false, false),
        identified_by_fact("REFUSED", true, false),
        undeclared,
    ] {
        let error = app
            .publish_schema(SchemaPackage {
                edge_types: vec![identified_by_fact("SIBLING", true, true), refused],
                ..SchemaPackage::default()
            })
            .await
            .expect_err("a discriminator that identifies nothing");
        assert_eq!(error.reason(), Some(Reason::InvalidField), "{error}");
        let ClientError::Server(refusal) = &error else {
            panic!("a server refusal: {error}");
        };
        assert_eq!(refusal.meta("field"), Some("edge_types[1].discriminator"));
        assert_eq!(
            listed_edge_types(&server, APP).await,
            listed,
            "neither the refused type nor its sibling is published"
        );
    }
    // The clients end before the stop, which would wait for their streams.
    drop(app);
    drop(admin);
    server.stop().await;
}

/// Two identifiers of 16 bytes that differ in the last one, with a zero byte
/// and bytes no text has.
const FIRST_FACT: [u8; 16] = [0x3a, 0, 0xff, 0xfe, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 1];
const SECOND_FACT: [u8; 16] = [0x3a, 0, 0xff, 0xfe, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 2];

const CITE: &str = "MATCH (a:Fact {n: $from}), (b:Fact {n: $to}) \
                    CREATE (a)-[:CITES {fact_id: $id}]->(b)";

/// The parameters of [`CITE`], `id` as given.
fn cite(from: &str, to: &str, id: Value) -> HashMap<String, Value> {
    HashMap::from([
        ("from".to_owned(), Value::String(from.into())),
        ("to".to_owned(), Value::String(to.into())),
        ("id".to_owned(), id),
    ])
}

fn fact(id: &[u8]) -> Value {
    Value::Bytes(id.to_vec())
}

fn by_id(id: &[u8]) -> HashMap<String, Value> {
    HashMap::from([("id".to_owned(), fact(id))])
}

/// The end nodes, identifier and weight of every `CITES` relationship, by a
/// match that names the type and one that ranges over every type alike.
async fn cited(client: &mut CoordinodeClient) -> Vec<(Value, Value, Value, Value)> {
    let mut found = Vec::new();
    for relationship in ["r:CITES", "r"] {
        let rows = client
            .execute_cypher(format!(
                "MATCH (a:Fact)-[{relationship}]->(b:Fact) \
                 RETURN a.n AS a, b.n AS b, r.fact_id AS id, r.weight AS weight"
            ))
            .await
            .expect("read the relationships");
        let mut rows: Vec<_> = rows
            .into_iter()
            .map(|mut row| {
                let mut column = |name: &str| row.remove(name).unwrap_or(Value::Null);
                (column("a"), column("b"), column("id"), column("weight"))
            })
            .collect();
        rows.sort_by_key(|row| format!("{row:?}"));
        found.push(rows);
    }
    let every_type = found.pop().unwrap();
    let named = found.pop().unwrap();
    assert_eq!(every_type, named, "a match of every type misses none");
    named
}

/// The identifiers along each path `query` returns as `p`, in a fixed order.
async fn facts_along(client: &mut CoordinodeClient, query: &str) -> Vec<Vec<Value>> {
    let rows = client.execute_cypher(query).await.expect("paths");
    let mut paths: Vec<Vec<Value>> = rows
        .iter()
        .map(|row| {
            let Some(Value::Path(path)) = row.get("p") else {
                panic!("a path: {row:?}");
            };
            assert_eq!(path.nodes.len(), path.rels.len() + 1, "{path:?}");
            path.rels
                .iter()
                .map(|rel| {
                    assert_eq!(rel.edge_type, "CITES");
                    rel.discriminator.clone().expect("an identified one")
                })
                .collect()
        })
        .collect();
    paths.sort_by_key(|path| format!("{path:?}"));
    paths
}

/// Relationships an application identifies by its own bytes, over the
/// network: two of one pair are created, one of them by an operation sent
/// again after it settled, and are read back whole. Paths over them are
/// told apart on every hop, also where one leads back to its start. What
/// does not identify one is refused and changes nothing. After a restart
/// each is changed and deleted alone, the pair staying adjacent until the
/// last, and a subscriber is told which one every change was.
#[tokio::test(flavor = "multi_thread")]
async fn relationships_identified_by_bytes_live_and_end_one_by_one() {
    use coordinode_client::{ChangeAction, ChangeTarget, SubscribeOptions};

    const THIRD_FACT: [u8; 16] = [9; 16];
    const BACK: [u8; 1] = [0];
    let server = CoordinodeProcess::start().await;
    let node = |n: &str| Value::String(n.into());
    // The scenario's clients end with it, before the server is stopped.
    let (stored, written) = {
        let mut app = client(&server).await;
        let mut cites = identified_by_fact("CITES", false, true);
        cites
            .properties
            .push(schema::property("weight", ScalarType::Int64, false));
        let package = SchemaPackage {
            edge_types: vec![cites],
            ready_wait: Some(Duration::from_secs(30)),
            ..SchemaPackage::default()
        };
        let publication = publish(&mut app, package).await;
        assert!(publication.is_ready(), "{publication:?}");
        app.execute_cypher("CREATE (:Fact {n: 'a'}), (:Fact {n: 'b'}), (:Fact {n: 'c'})")
            .await
            .expect("nodes");

        let issuer = app.enroll_issuer(issuer_id(5), None).await.expect("enroll");
        let op = issuer.allocate().unwrap();
        let first = cite("a", "b", fact(&FIRST_FACT));
        app.execute_operation(CITE, first.clone(), op)
            .await
            .expect("the first relationship");
        app.execute_cypher_with_params(CITE, cite("a", "b", fact(&SECOND_FACT)))
            .await
            .expect("the second of the pair");
        // Sent again, the operation is answered as settled and written once.
        let again = app
            .execute_operation(CITE, first.clone(), op)
            .await
            .expect_err("a settled operation");
        assert!(
            matches!(again, ClientError::OperationSettled { .. }),
            "{again}"
        );
        // The same creation as a new operation names the same relationship.
        app.execute_cypher_with_params(CITE, first)
            .await
            .expect("the first relationship again");
        app.execute_cypher_with_params(CITE, cite("b", "c", fact(&THIRD_FACT)))
            .await
            .expect("a relationship onward");
        let stored = vec![
            (node("a"), node("b"), fact(&FIRST_FACT), Value::Null),
            (node("a"), node("b"), fact(&SECOND_FACT), Value::Null),
            (node("b"), node("c"), fact(&THIRD_FACT), Value::Null),
        ];
        assert_eq!(cited(&mut app).await, stored);

        let to_c = "(a:Fact {n: 'a'})-[:CITES*2..3]->(c:Fact {n: 'c'})";
        assert_eq!(
            facts_along(&mut app, &format!("MATCH p = {to_c} RETURN DISTINCT p")).await,
            [
                [fact(&FIRST_FACT), fact(&THIRD_FACT)],
                [fact(&SECOND_FACT), fact(&THIRD_FACT)],
            ]
        );
        for (counted, expected) in [("*", 2), ("DISTINCT c", 1)] {
            let query = format!("MATCH {to_c} RETURN count({counted}) AS c");
            let written = app.causal_bookmark();
            let found = count(&mut app, &query, written).await;
            assert_eq!(found, expected, "{query}");
        }
        let one_hop = "MATCH p = (a:Fact {n: 'a'})-[:CITES*1..1]->(b:Fact) RETURN DISTINCT p";
        assert_eq!(
            facts_along(&mut app, one_hop).await,
            [[fact(&FIRST_FACT)], [fact(&SECOND_FACT)]]
        );

        // A way back makes paths that end where they start, never empty.
        app.execute_cypher_with_params(CITE, cite("c", "a", fact(&BACK)))
            .await
            .expect("a relationship back");
        let around = "MATCH p = (a:Fact {n: 'a'})-[:CITES*1..]->(z:Fact {n: 'a'}) RETURN p";
        assert_eq!(
            facts_along(&mut app, around).await,
            [
                [fact(&FIRST_FACT), fact(&THIRD_FACT), fact(&BACK)],
                [fact(&SECOND_FACT), fact(&THIRD_FACT), fact(&BACK)],
            ]
        );
        app.execute_cypher_with_params(
            "MATCH (:Fact)-[r:CITES]->(:Fact) WHERE r.fact_id = $id DELETE r",
            by_id(&BACK),
        )
        .await
        .expect("delete the way back");

        // What identifies no relationship creates none.
        for wrong in [
            Value::Null,
            Value::String("0123456789abcdef".into()),
            Value::Int(1),
        ] {
            let refused = app
                .execute_cypher_with_params(CITE, cite("a", "c", wrong.clone()))
                .await
                .expect_err("not an identifier");
            assert!(
                refused.to_string().contains("fact_id"),
                "{wrong:?}: {refused}"
            );
        }
        let refused = app
            .execute_cypher("CREATE (:Fact {n: 'x'})-[:CITES {weight: 1}]->(:Fact {n: 'y'})")
            .await
            .expect_err("no identifier");
        assert!(refused.to_string().contains("fact_id"), "{refused}");
        // Nor does what identifies one change.
        let refused = app
            .execute_cypher_with_params(
                "MATCH (:Fact {n: 'a'})-[r:CITES]->(:Fact) SET r.fact_id = $id",
                by_id(&THIRD_FACT),
            )
            .await
            .expect_err("the identifier is fixed");
        assert!(refused.to_string().contains("never changes"), "{refused}");
        assert_eq!(cited(&mut app).await, stored);
        let written = app.causal_bookmark();
        let nodes = "MATCH (f:Fact) RETURN count(f) AS c";
        assert_eq!(count(&mut app, nodes, written).await, 3);
        (stored, written)
    };

    let server = server.restart().await;
    {
        let mut app = client(&server).await;
        app.advance_causal_bookmark(written);
        assert_eq!(cited(&mut app).await, stored, "read after a restart");
        let mut feed = app
            .subscribe(SubscribeOptions::watch().edge_types(["CITES"]))
            .await
            .expect("subscribe");
        let from_a = "MATCH (:Fact {n: 'a'})-[r:CITES]->(:Fact) WHERE r.fact_id = $id";
        let neighbours = "MATCH (:Fact {n: 'b'})<-[:CITES]-(a:Fact) RETURN count(DISTINCT a) AS c";

        app.execute_cypher_with_params(format!("{from_a} SET r.weight = 7"), by_id(&FIRST_FACT))
            .await
            .expect("change one");
        let mut changed = stored.clone();
        changed[0].3 = Value::Int(7);
        assert_eq!(cited(&mut app).await, changed);

        for (deleted, left) in [(FIRST_FACT, 1), (SECOND_FACT, 0)] {
            app.execute_cypher_with_params(format!("{from_a} DELETE r"), by_id(&deleted))
                .await
                .expect("delete one");
            changed.remove(0);
            assert_eq!(cited(&mut app).await, changed);
            let written = app.causal_bookmark();
            assert_eq!(count(&mut app, neighbours, written).await, left);
        }

        // Each change names its relationship by the identifier, and the pair
        // ends once, with the last.
        let (mut instances, mut ended) = (Vec::new(), 0);
        while instances.len() < 3 || ended == 0 {
            let batch = tokio::time::timeout(Duration::from_secs(10), feed.next())
                .await
                .expect("the changes arrive")
                .expect("a batch")
                .expect("session open");
            for event in batch.units.into_iter().flat_map(|unit| unit.events) {
                match event.target {
                    Some(ChangeTarget::Instance { instance, .. }) => {
                        instances.push((event.action, instance));
                    }
                    Some(ChangeTarget::Relationship(_)) => {
                        assert_eq!(event.action, ChangeAction::Remove);
                        ended += 1;
                    }
                    other => panic!("a change of a relationship: {other:?}"),
                }
            }
        }
        assert_eq!(
            instances,
            [
                (ChangeAction::Put, FIRST_FACT.to_vec()),
                (ChangeAction::Remove, FIRST_FACT.to_vec()),
                (ChangeAction::Remove, SECOND_FACT.to_vec()),
            ]
        );
        assert_eq!(ended, 1);
    }
    server.stop().await;
}

/// Applications working at once, each in a namespace an administrator has
/// just created for it under a fresh name, as a storage contract suite runs
/// its scenarios: each enrolls an issuer, publishes a uniqueness constraint
/// waiting for it to be in force, creates an index on another property of
/// the same label, closes its client, and the administrator drops its
/// namespace. Every step of every application succeeds; a dropped namespace
/// is gone for later calls; the server keeps serving its other namespaces
/// and stops cleanly. Before, catalog work of a namespace ordered in the log
/// after its drop failed the state machine and the server exited.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn applications_in_fresh_namespaces_dropped_at_once_never_stop_the_server() {
    const APPS: u8 = 24;
    let server = CoordinodeProcess::start().await;
    let mut apps = tokio::task::JoinSet::new();
    for app in 0..APPS {
        let endpoint = server.endpoint();
        apps.spawn(async move {
            let name = format!("app_{app}");
            let mut admin = client_at(endpoint.clone()).await;
            admin
                .execute_cypher(format!("CREATE NAMESPACE {name}"))
                .await
                .unwrap_or_else(|e| panic!("create {name}: {e}"));
            {
                let mut client = CoordinodeClient::builder(endpoint)
                    .namespace(name.as_str())
                    .build()
                    .await
                    .unwrap_or_else(|e| panic!("connect in {name}: {e}"));
                client
                    .enroll_issuer(issuer_id(app), None)
                    .await
                    .unwrap_or_else(|e| panic!("enroll in {name}: {e}"));
                let publication = client
                    .publish_schema(SchemaPackage {
                        constraints: vec![schema::unique("account_id", "Account", ["id"])],
                        ready_wait: Some(Duration::from_secs(30)),
                        ..SchemaPackage::default()
                    })
                    .await
                    .unwrap_or_else(|e| panic!("publish in {name}: {e}"));
                assert!(publication.committed, "{name}: {publication:?}");
                let constraint = publication
                    .object("account_id")
                    .unwrap_or_else(|| panic!("{name}: no constraint in {publication:?}"));
                assert_eq!(
                    constraint.readiness,
                    SchemaReadinessState::Ready,
                    "{name}: {publication:?}"
                );
                client
                    .execute_cypher("CREATE INDEX account_status ON :Account(status)")
                    .await
                    .unwrap_or_else(|e| panic!("index in {name}: {e}"));
            }
            admin
                .execute_cypher(format!("DROP NAMESPACE {name}"))
                .await
                .unwrap_or_else(|e| panic!("drop {name}: {e}"));
            name
        });
    }
    let mut dropped = Vec::new();
    while let Some(done) = apps.join_next().await {
        dropped.push(done.unwrap());
    }
    {
        let mut neighbour = client(&server).await;
        neighbour
            .execute_cypher("CREATE (:Probe {i: 1})")
            .await
            .expect("the server still serves another namespace");
        for name in &dropped {
            let refused = match CoordinodeClient::builder(server.endpoint())
                .namespace(name.as_str())
                .build()
                .await
            {
                Ok(mut gone) => gone
                    .execute_cypher("MATCH (n) RETURN count(n) AS c")
                    .await
                    .expect_err("a dropped namespace answered"),
                Err(refused) => refused,
            };
            assert_eq!(
                refused.reason(),
                Some(Reason::UnknownNamespace),
                "{name} after its drop: {refused}"
            );
        }
    }
    server.stop().await;
}

/// The same package published again changes nothing, starts nothing, and
/// answers ready at once without being asked to wait.
#[tokio::test]
async fn an_identical_publication_is_ready_at_once() {
    let server = CoordinodeProcess::start().await;
    let mut client = client(&server).await;
    publish_accounts(&mut client).await;
    let again = publish(&mut client, accounts(None)).await;
    assert!(!again.committed, "{again:?}");
    assert!(
        again
            .objects
            .iter()
            .all(|o| o.disposition == schema::PublicationDisposition::Retained),
        "{again:?}"
    );
    assert!(again.is_ready(), "{again:?}");
    server.stop().await;
}

/// Publish a schema in one call, and in the transaction begun right after it
/// (no marker write, no wait, no bound passed) create under it: receive a
/// generated ID before the decision, roll it back, and prove the node absent.
#[tokio::test]
async fn a_generated_id_is_returned_before_an_explicit_rollback() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        publish_accounts(&mut client).await;

        let mut tx = client.begin().await.expect("begin");
        let rows = tx
            .execute("CREATE (a:Account {email: 'gone@x'}) RETURN id(a) AS id")
            .await
            .expect("create");
        let id = int(&rows, "id");
        // The transaction sees its own write.
        let seen = tx
            .execute_with_params(
                "MATCH (a:Account) WHERE id(a) = $id RETURN count(a) AS c",
                HashMap::from([("id".to_owned(), Value::Int(id))]),
            )
            .await
            .expect("own read");
        assert_eq!(int(&seen, "c"), 1);
        tx.rollback().await.expect("rollback");

        // Rolled back: absent, through a statement that waits its turn after the
        // rollback on the same session.
        let mut params = HashMap::new();
        params.insert("id".to_owned(), Value::Int(id));
        let rows = client
            .execute_cypher_with_params(
                "MATCH (a:Account) WHERE id(a) = $id RETURN count(a) AS c",
                params,
            )
            .await
            .expect("read");
        assert_eq!(int(&rows, "c"), 0);
        assert_eq!(
            client
                .node_version(u64::try_from(id).unwrap())
                .await
                .unwrap(),
            None
        );
    }
    server.stop().await;
}

/// A guarded transaction commits while the node is at the version read, and
/// a second one stated against that now stale version is refused with both
/// versions and applies nothing.
#[tokio::test]
async fn a_guarded_commit_succeeds_and_a_stale_one_is_refused() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        publish_accounts(&mut client).await;
        let rows = client
            .execute_cypher("CREATE (a:Account {email: 'g@x', level: 1}) RETURN id(a) AS id")
            .await
            .expect("create");
        let id = u64::try_from(int(&rows, "id")).unwrap();
        let read = client.node_version(id).await.unwrap().expect("a version");

        let issuer = client
            .enroll_issuer(issuer_id(1), None)
            .await
            .expect("enroll");
        let mut tx = client.begin().await.expect("begin");
        let set = |level: i64| {
            HashMap::from([
                ("id".to_owned(), Value::Int(i64::try_from(id).unwrap())),
                ("level".to_owned(), Value::Int(level)),
            ])
        };
        tx.execute_with_params("MATCH (a) WHERE id(a) = $id SET a.level = $level", set(2))
            .await
            .expect("set");
        let committed = tx
            .commit(CommitOptions {
                operation: Some(issuer.allocate().unwrap()),
                expect: vec![Expect::version(id, read)],
                ..CommitOptions::default()
            })
            .await
            .expect("a guarded commit at the read version");
        let now = client.node_version(id).await.unwrap().expect("a version");
        assert_eq!(
            now, committed.commit_ts,
            "the node is at the commit's version"
        );

        // Stated against the version read before that commit: refused.
        let mut stale = client.begin().await.expect("begin");
        stale
            .execute_with_params("MATCH (a) WHERE id(a) = $id SET a.level = $level", set(9))
            .await
            .expect("set");
        let refused = stale
            .commit(CommitOptions {
                operation: Some(issuer.allocate().unwrap()),
                expect: vec![Expect::version(id, read)],
                ..CommitOptions::default()
            })
            .await
            .expect_err("a stale version");
        let server_error = refused.server().expect("a refusal");
        assert_eq!(
            server_error.reason(),
            Some(Reason::RevisionMismatch),
            "{refused}"
        );
        assert_eq!(server_error.expected_version(), Some(read));
        assert_eq!(server_error.current_version(), Some(now));

        // Read at or after the successful commit: an unbounded read may take an
        // older closed view.
        let (rows, _) = client
            .execute_causal_read_with_params(
                "MATCH (a) WHERE id(a) = $id RETURN a.level AS level",
                HashMap::from([("id".to_owned(), Value::Int(i64::try_from(id).unwrap()))]),
                committed.token(),
            )
            .await
            .expect("read");
        assert_eq!(int(&rows, "level"), 2, "the refused commit applied nothing");
    }
    server.stop().await;
}

/// A duplicate of a unique key is refused naming the index, alone at once
/// and inside a transaction at its commit, which then applies nothing.
#[tokio::test]
async fn a_duplicate_key_is_refused_typed() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        publish_accounts(&mut client).await;
        let (_, written) = client
            .execute_causal_write("CREATE (:Account {email: 'dup@x'})")
            .await
            .expect("first");
        let refused = client
            .execute_cypher("CREATE (:Account {email: 'dup@x'})")
            .await
            .expect_err("a duplicate");
        assert_eq!(refused.reason(), Some(Reason::DuplicateKey), "{refused}");
        assert_eq!(refused.server().unwrap().index(), Some("account_email"));

        // A transaction bounded by the first write reads it.
        let issuer = client
            .enroll_issuer(issuer_id(4), None)
            .await
            .expect("enroll");
        let mut tx = client
            .begin_with(BeginOptions {
                after: Some(written),
                ..BeginOptions::default()
            })
            .await
            .expect("begin");
        let seen = tx
            .execute("MATCH (a:Account {email: 'dup@x'}) RETURN count(a) AS c")
            .await
            .expect("read");
        assert_eq!(int(&seen, "c"), 1, "the bounded view holds the first write");

        // The duplicate is refused, typed: by its statement when the statement
        // finds the key, and in any case by the commit, which admits the
        // transaction's writes. Nothing of the transaction is applied.
        tx.execute("CREATE (:Account {email: 'other@x'})")
            .await
            .expect("a fresh key");
        let refused = match tx.execute("CREATE (:Account {email: 'dup@x'})").await {
            Err(at_statement) => {
                tx.rollback().await.expect("rollback");
                at_statement
            }
            Ok(_) => tx
                .commit(CommitOptions {
                    operation: Some(issuer.allocate().unwrap()),
                    ..CommitOptions::default()
                })
                .await
                .expect_err("a duplicate at commit"),
        };
        assert_eq!(refused.reason(), Some(Reason::DuplicateKey), "{refused}");
        assert!(
            !refused.outcome_unknown(),
            "a refusal, not an unknown outcome"
        );
        assert_eq!(
            count(
                &mut client,
                "MATCH (a:Account {email: 'other@x'}) RETURN count(a) AS c",
                written,
            )
            .await,
            0,
            "the refused transaction applied nothing"
        );
        assert_eq!(
            count(
                &mut client,
                "MATCH (a:Account {email: 'dup@x'}) RETURN count(a) AS c",
                written,
            )
            .await,
            1
        );
    }
    server.stop().await;
}

/// Two transactions claim the same new key: the first commit takes it, and
/// the second, whose statement ran before the key existed, is refused at
/// its commit naming the index, with nothing of it applied.
#[tokio::test]
async fn a_key_claimed_meanwhile_refuses_the_commit() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        publish_accounts(&mut client).await;
        let mut other = client_at(server.endpoint()).await;

        // A write committed after the schema is in force: its receipt bounds
        // both transactions, so each reads a view holding the active constraint.
        let (_, settled) = client
            .execute_causal_write("CREATE (:Marker {settled: true})")
            .await
            .expect("a write after the schema settled");
        let after = BeginOptions {
            after: Some(settled),
            ..BeginOptions::default()
        };
        let mut first = client.begin_with(after.clone()).await.expect("begin");
        let mut second = other.begin_with(after).await.expect("begin");
        first
            .execute("CREATE (:Account {email: 'race@x'})")
            .await
            .expect("first claim");
        second
            .execute("CREATE (:Account {email: 'race@x', level: 2})")
            .await
            .expect("second claim, before the first commits");
        let taken = first
            .commit(CommitOptions::default())
            .await
            .expect("the first commit takes the key")
            .token();
        let refused = second
            .commit(CommitOptions::default())
            .await
            .expect_err("the key is taken");
        assert_eq!(refused.reason(), Some(Reason::DuplicateKey), "{refused}");
        assert_eq!(refused.server().unwrap().index(), Some("account_email"));
        assert_eq!(
            count(
                &mut client,
                "MATCH (a:Account {email: 'race@x'}) WHERE a.level IS NULL RETURN count(a) AS c",
                taken,
            )
            .await,
            1
        );
        assert_eq!(
            count(
                &mut client,
                "MATCH (a:Account {email: 'race@x'}) RETURN count(a) AS c",
                taken,
            )
            .await,
            1,
            "nothing of the refused transaction"
        );
    }
    server.stop().await;
}

/// An ordinary transaction, on a client with default settings, whose
/// session carries another client's receipt as its causal bound: its first
/// command, a `CREATE ... RETURN id`, runs with nothing for the application
/// to check or retry. The transaction reads its buffered node by that ID,
/// then commits or rolls back, and an outside read counts the node: 1 after
/// the commit, 0 after the rollback. That the first command is held for a
/// bound not yet met is covered by the service tests, which move the clock.
#[tokio::test]
async fn an_ordinary_transaction_runs_once_its_bound_is_met_then_commits_or_rolls_back() {
    let server = CoordinodeProcess::start().await;
    for commit in [true, false] {
        let mut writer = client(&server).await;
        let (_, receipt) = writer
            .execute_causal_write("CREATE (:Clock)")
            .await
            .expect("a write whose receipt the transaction depends on");
        let mut app = client(&server).await;
        app.advance_causal_bookmark(receipt);

        let mut tx = app.begin().await.expect("begin");
        let rows = tokio::time::timeout(
            Duration::from_secs(10),
            tx.execute("CREATE (o:Ordinary) RETURN id(o) AS id"),
        )
        .await
        .expect("the create runs once its bound is met")
        .expect("the create");
        let id = int(&rows, "id");
        let by_id = || HashMap::from([("id".to_owned(), Value::Int(id))]);
        let own = tx
            .execute_with_params(
                "MATCH (o:Ordinary) WHERE id(o) = $id RETURN count(o) AS c",
                by_id(),
            )
            .await
            .expect("read its own write");
        assert_eq!(
            int(&own, "c"),
            1,
            "commit={commit}: the buffered node by its ID"
        );
        if commit {
            tx.commit(CommitOptions::default()).await.expect("commit");
        } else {
            tx.rollback().await.expect("rollback");
        }

        let mut outside = client(&server).await;
        outside.advance_causal_bookmark(app.causal_bookmark());
        let rows = outside
            .execute_cypher_with_params(
                "MATCH (o:Ordinary) WHERE id(o) = $id RETURN count(o) AS c",
                by_id(),
            )
            .await
            .expect("an outside read");
        assert_eq!(int(&rows, "c"), i64::from(commit), "commit={commit}");
    }
    server.stop().await;
}

/// A failing statement ends its transaction on the server: the client
/// refuses later statements and the commit, and still sends a rollback.
#[tokio::test]
async fn a_failed_statement_ends_the_transaction() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        let mut tx = client.begin().await.expect("begin");
        tx.execute("CREATE (:Half {n: 1})").await.expect("create");
        let refused = tx
            .execute("MATCH (n RETURN n")
            .await
            .expect_err("a syntax error");
        assert_eq!(refused.reason(), Some(Reason::QuerySyntax), "{refused}");
        let after = tx
            .execute("RETURN 1 AS one")
            .await
            .expect_err("the transaction ended");
        assert!(matches!(after, ClientError::InvalidArgument(_)), "{after}");
        tx.rollback().await.expect("rollback is still accepted");
        assert_eq!(
            count(
                &mut client,
                "MATCH (h:Half) RETURN count(h) AS c",
                CausalToken::default()
            )
            .await,
            0
        );
    }
    server.stop().await;
}

/// A transaction dropped before its commit was sent asks for a rollback:
/// nothing of it is ever visible.
#[tokio::test]
async fn an_early_exit_before_submission_applies_nothing() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        {
            let mut tx = client.begin().await.expect("begin");
            tx.execute("CREATE (:Draft {n: 1})").await.expect("create");
            // Dropped here, as an early return or a `?` would.
        }
        assert_eq!(
            count(
                &mut client,
                "MATCH (d:Draft) RETURN count(d) AS c",
                CausalToken::default()
            )
            .await,
            0
        );
        // The session goes on serving transactions. A commit the server refuses
        // as a conflict (the names the dropped one registered may still be
        // committing) applied nothing and is retried whole, as it asks.
        let mut attempts = 0;
        let committed = loop {
            attempts += 1;
            let mut tx = client.begin().await.expect("begin");
            tx.execute("CREATE (:Draft {n: 2})").await.expect("create");
            match tx.commit(CommitOptions::default()).await {
                Ok(committed) => break committed,
                Err(e) if e.reason() == Some(Reason::TransactionConflict) && attempts < 20 => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                Err(e) => panic!("commit: {e}"),
            }
        };
        assert_eq!(
            count(
                &mut client,
                "MATCH (d:Draft) RETURN count(d) AS c",
                committed.token()
            )
            .await,
            1,
            "only the committed one"
        );
    }
    server.stop().await;
}

/// The outcomes an operation can have, through the client: a commit is
/// COMMITTED with its time, a number never sent is UNKNOWN until excluded
/// and then ABORTED, an acknowledged one RETIRED, and a retry of a committed
/// write is refused as settled without running again.
#[tokio::test]
async fn operation_outcomes_are_distinguished() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        let issuer = client
            .enroll_issuer(issuer_id(2), None)
            .await
            .expect("enroll");

        let op = issuer.allocate().unwrap();
        let (_, token) = client
            .execute_operation("CREATE (:Once {k: 1})", HashMap::new(), op)
            .await
            .expect("write");
        assert_eq!(
            client.resolve_operation(&op, false).await.unwrap(),
            OperationOutcome::Committed {
                commit_ts: token.as_u64()
            }
        );
        let retry = client
            .execute_operation("CREATE (:Once {k: 1})", HashMap::new(), op)
            .await
            .expect_err("a retry of a committed write");
        match retry {
            ClientError::OperationSettled {
                operation, outcome, ..
            } => {
                assert_eq!(operation, op);
                assert!(
                    matches!(outcome, OperationOutcome::Committed { .. }),
                    "{outcome:?}"
                );
            }
            other => panic!("expected a settled operation, got {other}"),
        }
        assert_eq!(
            count(&mut client, "MATCH (o:Once) RETURN count(o) AS c", token).await,
            1
        );

        let never_sent = issuer.allocate().unwrap();
        assert_eq!(
            client.resolve_operation(&never_sent, false).await.unwrap(),
            OperationOutcome::Unknown
        );
        assert_eq!(
            client.resolve_operation(&never_sent, true).await.unwrap(),
            OperationOutcome::Aborted
        );

        client
            .acknowledge_operations(&issuer.state(), &[op.sequence()])
            .await
            .expect("acknowledge");
        assert_eq!(
            client.resolve_operation(&op, false).await.unwrap(),
            OperationOutcome::Retired
        );
    }
    server.stop().await;
}

/// A relay in front of `upstream` that can swallow everything the server
/// sends from a moment on, then close both sides: a commit whose answer is
/// lost after the server received it.
struct LossyRelay {
    port: u16,
    swallow: Arc<AtomicBool>,
    /// Bumped to close every connection open through the relay; later ones
    /// are relayed as before.
    cut: tokio::sync::watch::Sender<u64>,
}

impl LossyRelay {
    async fn start(upstream: String) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let swallow = Arc::new(AtomicBool::new(false));
        let gate = Arc::clone(&swallow);
        let (cut, cuts) = tokio::sync::watch::channel(0u64);
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let outbound = tokio::net::TcpStream::connect(upstream.clone())
                    .await
                    .unwrap();
                let gate = Arc::clone(&gate);
                let mut cuts = cuts.clone();
                cuts.mark_unchanged();
                tokio::spawn(async move {
                    tokio::select! {
                        () = relay(inbound, outbound, gate) => {}
                        _ = cuts.changed() => {}
                    }
                });
            }
        });
        Self { port, swallow, cut }
    }

    /// Close every connection open through the relay now: the client's next
    /// call goes over a new one.
    fn sever(&self) {
        self.cut.send_modify(|epoch| *epoch += 1);
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// From now on, what the server sends is dropped, and the connection
    /// closes a moment after the server's next bytes.
    fn swallow_answers(&self) {
        self.swallow.store(true, Ordering::SeqCst);
    }
}

async fn relay(
    inbound: tokio::net::TcpStream,
    outbound: tokio::net::TcpStream,
    gate: Arc<AtomicBool>,
) {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let (mut client_read, mut client_write) = inbound.into_split();
    let (mut server_read, mut server_write) = outbound.into_split();
    let upward = tokio::spawn(async move {
        let mut buf = vec![0u8; 16 * 1024];
        while let Ok(n) = client_read.read(&mut buf).await {
            if n == 0 || server_write.write_all(&buf[..n]).await.is_err() {
                break;
            }
        }
    });
    let mut buf = vec![0u8; 16 * 1024];
    while let Ok(n) = server_read.read(&mut buf).await {
        if n == 0 {
            break;
        }
        if gate.load(Ordering::SeqCst) {
            // The server answered after the cut: let it finish the commit,
            // then drop the connection without passing the answer on.
            tokio::time::sleep(Duration::from_millis(500)).await;
            break;
        }
        if client_write.write_all(&buf[..n]).await.is_err() {
            break;
        }
    }
    upward.abort();
    drop(client_write);
}

/// A commit whose answer is lost fails with an unknown outcome carrying its
/// operation. After a restart of the server, a client resuming the issuer
/// from its persisted state resolves the operation to COMMITTED on a fresh
/// connection, and a retry of the same operation runs nothing.
#[tokio::test]
async fn a_lost_commit_answer_is_resolved_after_a_restart() {
    let server = CoordinodeProcess::start().await;
    // The clients before the restart end before it, those after before the
    // stop.
    let (saved_op, saved_issuer) = {
        let upstream = server.endpoint().trim_start_matches("http://").to_owned();
        let relay = LossyRelay::start(upstream).await;
        let mut through = client_at(relay.endpoint()).await;

        let issuer = through
            .enroll_issuer(issuer_id(3), None)
            .await
            .expect("enroll");
        let mut tx = through
            .begin_with(BeginOptions::default())
            .await
            .expect("begin");
        tx.execute("CREATE (:Ledger {entry: 1})")
            .await
            .expect("create");
        let op = issuer.allocate().unwrap();
        // What a crash-safe client persists before it sends the commit.
        let saved_op = op.to_bytes();
        let saved_issuer: IssuerState = issuer.state();

        relay.swallow_answers();
        let lost = tx
            .commit(CommitOptions {
                operation: Some(op),
                ..CommitOptions::default()
            })
            .await
            .expect_err("the answer is swallowed");
        match &lost {
            ClientError::OutcomeUnknown { operation, .. } => assert_eq!(*operation, op),
            other => panic!("expected an unknown outcome, got {other}"),
        }
        assert!(lost.outcome_unknown());
        (saved_op, saved_issuer)
    };

    let server = server.restart().await;
    {
        let mut fresh = client(&server).await;
        let op = coordinode_client::OperationRef::from_bytes(&saved_op).unwrap();
        let resumed = fresh
            .resume_issuer(saved_issuer, None)
            .await
            .expect("resume the incarnation");
        assert!(resumed.state().next_sequence > op.sequence());
        let outcome = fresh.resolve_operation(&op, true).await.expect("resolve");
        let OperationOutcome::Committed { commit_ts } = outcome else {
            panic!("expected the lost commit committed, got {outcome:?}");
        };
        assert!(commit_ts > 0);
        let retry = fresh
            .execute_operation("CREATE (:Ledger {entry: 1})", HashMap::new(), op)
            .await
            .expect_err("a retry of the committed operation");
        assert!(
            matches!(retry, ClientError::OperationSettled { .. }),
            "{retry}"
        );
        assert_eq!(
            count(
                &mut fresh,
                "MATCH (l:Ledger) RETURN count(l) AS c",
                CausalToken::from(commit_ts)
            )
            .await,
            1
        );
    }
    server.stop().await;
}

/// Statements of a transaction carry their parameters and return their rows
/// in order before the decision; the commit's token bounds a causal read.
#[tokio::test]
async fn statement_rows_arrive_before_the_decision() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        let mut tx = client.begin().await.expect("begin");
        for n in 1..=3 {
            tx.execute_with_params(
                "CREATE (:Step {n: $n})",
                HashMap::from([("n".to_owned(), Value::Int(n))]),
            )
            .await
            .expect("create");
        }
        let rows = tx
            .execute("MATCH (s:Step) RETURN sum(s.n) AS c")
            .await
            .expect("sum");
        assert_eq!(int(&rows, "c"), 6, "the transaction reads its own writes");
        let committed = tx.commit(CommitOptions::default()).await.expect("commit");
        let (rows, _) = client
            .execute_causal_read("MATCH (s:Step) RETURN count(s) AS c", committed.token())
            .await
            .expect("causal read");
        assert_eq!(int(&rows, "c"), 3);
    }
    server.stop().await;
}

/// One client is one causal session: after its commit, its connection is
/// replaced, and a plain transaction and a plain statement over the new one,
/// naming no timestamp, both read the committed row.
#[tokio::test]
async fn a_write_is_read_by_the_same_client_over_a_new_connection() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let upstream = server.endpoint().trim_start_matches("http://").to_owned();
        let relay = LossyRelay::start(upstream).await;
        let mut client = client_at(relay.endpoint()).await;

        let mut tx = client.begin().await.expect("begin");
        tx.execute("CREATE (:Visit {n: 1})").await.expect("create");
        let committed = tx.commit(CommitOptions::default()).await.expect("commit");
        assert_eq!(client.causal_bookmark(), committed.token());

        // Every connection the client had is gone; the next call opens another.
        relay.sever();
        tokio::time::sleep(Duration::from_millis(300)).await;

        let mut tx = client.begin().await.expect("begin on a new connection");
        let rows = tx
            .execute("MATCH (v:Visit) RETURN count(v) AS c")
            .await
            .expect("read in the transaction");
        assert_eq!(
            int(&rows, "c"),
            1,
            "the transaction sees the client's write"
        );
        tx.rollback().await.expect("rollback");
        let rows = client
            .execute_cypher("MATCH (v:Visit) RETURN count(v) AS c")
            .await
            .expect("plain read");
        assert_eq!(int(&rows, "c"), 1, "a plain statement sees it too");
    }
    server.stop().await;
}

/// Each writer reads its own commit with its next plain statement, naming no
/// timestamp, while other clients commit beside it in its namespace and in
/// another one: the read is answered on its first call, never refused as not
/// ready because of a commit still in flight in the other namespace.
#[tokio::test]
async fn a_writer_reads_its_commit_while_others_commit() {
    const WRITERS: usize = 8;
    const ROUNDS: usize = 40;
    const OTHER: &str = "other_writers";
    let server = CoordinodeProcess::start().await;
    {
        client(&server)
            .await
            .execute_cypher(format!("CREATE NAMESPACE {OTHER}"))
            .await
            .expect("create the other namespace");
        // The labels exist before the writers race, as a published schema's
        // do: their first use registers them, which is not what this checks.
        for namespace in [NAMESPACE, OTHER] {
            CoordinodeClient::builder(server.endpoint())
                .namespace(namespace)
                .build()
                .await
                .expect("connect coordinode-client")
                .execute_cypher(
                    "CREATE (:Written {writer: -1, round: -1}), (:Action {done: false})",
                )
                .await
                .expect("register the labels");
        }
        let mut writers = tokio::task::JoinSet::new();
        for writer in 0..WRITERS {
            let namespace = if writer % 2 == 0 { NAMESPACE } else { OTHER };
            let mut client = CoordinodeClient::builder(server.endpoint())
                .namespace(namespace)
                .build()
                .await
                .expect("connect coordinode-client");
            writers.spawn(async move {
                for round in 0..ROUNDS {
                    let mut tx = client.begin().await.expect("begin");
                    let rows = tx
                        .execute_with_params(
                            "CREATE (n:Written {writer: $writer, round: $round}) RETURN id(n) AS id",
                            HashMap::from([
                                ("writer".to_owned(), Value::Int(writer as i64)),
                                ("round".to_owned(), Value::Int(round as i64)),
                            ]),
                        )
                        .await
                        .expect("create");
                    let id = int(&rows, "id");
                    tx.execute("CREATE (:Action {done: true})")
                        .await
                        .expect("action");
                    tx.commit(CommitOptions::default()).await.expect("commit");
                    let rows = client
                        .execute_cypher_with_params(
                            "MATCH (n:Written) WHERE id(n) = $id \
                             RETURN n.writer AS writer, n.round AS round",
                            HashMap::from([("id".to_owned(), Value::Int(id))]),
                        )
                        .await
                        .unwrap_or_else(|e| {
                            panic!("writer {writer} round {round} reads its commit: {e:?}")
                        });
                    assert_eq!(rows.len(), 1, "one node under the issued id");
                    assert_eq!(int(&rows, "writer"), writer as i64, "the writer's own node");
                    assert_eq!(int(&rows, "round"), round as i64, "this round's node");
                }
            });
        }
        while let Some(joined) = writers.join_next().await {
            joined.expect("writer");
        }
    }
    server.stop().await;
}

/// Submit `package` once while its build is held, and check the answer: the
/// publication committed, its uniqueness `constraint` still being built and
/// named by its operation. Returns the operations and how long the call took.
async fn submit_held(
    client: &mut CoordinodeClient,
    package: SchemaPackage,
    constraint: &str,
) -> (Vec<u64>, Duration) {
    let started = std::time::Instant::now();
    let publication = publish(client, package).await;
    let took = started.elapsed();
    assert!(publication.committed, "{publication:?}");
    let object = publication.object(constraint).expect("the constraint");
    assert_eq!(
        object.readiness,
        SchemaReadinessState::Pending,
        "{publication:?}"
    );
    assert!(object.operation.is_some(), "{publication:?}");
    assert!(!publication.is_ready());
    (publication.operations(), took)
}

/// Background schema work outlives the call that started it. Uniqueness
/// builds wait behind an open transaction. One package is submitted with no
/// wait: the call answers at once. Another is submitted with a finite wait:
/// the call answers when the wait runs out. Both publications committed with
/// their builds named and still running. The submitting client goes away; a
/// fresh connection finds the builds running, and once the transaction ends,
/// a fresh connection finds them done, with nothing submitted again.
#[tokio::test]
async fn background_schema_work_is_followed_from_a_fresh_connection() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut holder = client(&server).await;
        // A transaction open before the indexes: their builds wait for it to end.
        let mut held = holder.begin().await.expect("begin");
        held.execute("MATCH (n) RETURN count(n) AS c")
            .await
            .expect("open the transaction's view");

        let ops = {
            let mut submitter = client(&server).await;
            let (mut ops, took) =
                submit_held(&mut submitter, accounts(None), "account_email").await;
            assert!(
                took < Duration::from_secs(5),
                "with no wait the call answers once published, took {took:?}"
            );
            let finite = Duration::from_millis(500);
            let (more, took) = submit_held(
                &mut submitter,
                keyed("Member", Some(finite)),
                "member_email",
            )
            .await;
            assert!(
                took >= finite && took < Duration::from_secs(10),
                "a finite wait answers when it runs out, took {took:?}"
            );
            ops.extend(more);
            ops
            // The submitting client and its connection end here.
        };

        let mut inspector = client(&server).await;
        let still = inspector
            .await_schema(&ops, Duration::ZERO)
            .await
            .expect("inspect");
        assert!(
            still
                .iter()
                .filter(|r| r.state == SchemaReadinessState::Pending)
                .count()
                >= 2,
            "both builds wait behind the open transaction: {still:?}"
        );

        held.rollback().await.expect("end the transaction");

        let mut later = client(&server).await;
        let done = later
            .await_schema(&ops, Duration::from_secs(30))
            .await
            .expect("inspect again");
        assert!(done.iter().all(|r| r.is_ready()), "{done:?}");
    }
    server.stop().await;
}

/// Background work that cannot put its object in force fails the call
/// typed: stored duplicates fail the uniqueness build, and the client
/// returns `SchemaFailed` carrying the publication, the constraint failed
/// with its build's reason, the label in force beside it. A fresh connection
/// inspecting the same operation finds it failed for the same cause, which
/// is not the answer for an operation the server knows nothing of.
#[tokio::test]
async fn failed_background_work_is_a_typed_refusal() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = client(&server).await;
        let mut tx = client.begin().await.expect("begin");
        tx.execute("CREATE (:Account {email: 'twice@x'}), (:Account {email: 'twice@x'})")
            .await
            .expect("seed duplicates");
        tx.commit(CommitOptions::default()).await.expect("commit");

        let error = client
            .publish_schema(accounts(Some(Duration::from_secs(30))))
            .await
            .expect_err("the build fails on the stored duplicates");
        let ClientError::SchemaFailed { publication } = error else {
            panic!("expected a failed schema, got {error}");
        };
        assert!(publication.committed, "{publication:?}");
        let constraint = publication.object("account_email").expect("the constraint");
        assert_eq!(
            constraint.readiness,
            SchemaReadinessState::Failed,
            "{publication:?}"
        );
        assert!(!constraint.failure.is_empty(), "{publication:?}");
        let label = publication.object("Account").expect("the label");
        assert_eq!(
            label.readiness,
            SchemaReadinessState::Ready,
            "{publication:?}"
        );
        let operation = constraint.operation.expect("the build");

        let mut fresh = client_at(server.endpoint()).await;
        let inspected = fresh
            .await_schema(&[operation], Duration::ZERO)
            .await
            .expect("inspect");
        assert_eq!(inspected[0].state, SchemaReadinessState::Failed);
        let unknown = fresh
            .await_schema(&[u64::MAX - 1], Duration::ZERO)
            .await
            .expect("inspect an unknown operation");
        assert_ne!(
            inspected[0].failure, unknown[0].failure,
            "the build's own failure, not an unknown operation's"
        );
    }
    server.stop().await;
}

/// The value of `column` in the only row of `rows`.
fn only(rows: &[HashMap<String, Value>], column: &str) -> Value {
    assert_eq!(rows.len(), 1, "{rows:?}");
    rows[0]
        .get(column)
        .unwrap_or_else(|| panic!("no column {column} in {rows:?}"))
        .clone()
}

/// A DOCUMENT survives a network read and a write back. Written through a
/// transaction with nested binary, an unsigned integer above `i64::MAX` and
/// an ordered array, it reads back after a restart as the same document; that
/// value written again as a property reads back whole and by field. The same
/// bytes sent as BINARY stay BINARY throughout. Before, a document read over
/// the network arrived as bytes and was written back as BINARY.
#[tokio::test]
async fn a_document_survives_a_read_and_a_write_back() {
    use coordinode_client::rmpv;

    let document = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("blob"),
            rmpv::Value::Binary(vec![0x92, 0x01, 0x02]),
        ),
        (rmpv::Value::from("big"), rmpv::Value::from(u64::MAX)),
        (
            rmpv::Value::from("seq"),
            rmpv::Value::Array(vec![3.into(), 1.into(), 2.into()]),
        ),
    ]);
    let mut encoded = Vec::new();
    rmpv::encode::write_value(&mut encoded, &document).expect("encode");

    let server = CoordinodeProcess::start().await;
    let mut writer = client(&server).await;
    let mut tx = writer.begin().await.expect("begin");
    tx.execute_with_params(
        "CREATE (:Doc {body: $body, raw: $raw})",
        HashMap::from([
            ("body".to_owned(), Value::Document(document.clone())),
            ("raw".to_owned(), Value::Bytes(encoded.clone())),
        ]),
    )
    .await
    .expect("write the document");
    let written = tx.commit(CommitOptions::default()).await.expect("commit");
    drop(writer);

    let server = server.restart().await;
    let mut reader = client(&server).await;
    let (rows, _) = reader
        .execute_causal_read(
            "MATCH (d:Doc) RETURN d.body AS body, d.raw AS raw",
            written.token(),
        )
        .await
        .expect("read after the restart");
    let body = only(&rows, "body");
    assert_eq!(body, Value::Document(document.clone()));
    assert_eq!(only(&rows, "raw"), Value::Bytes(encoded.clone()));

    let mut tx = reader.begin().await.expect("begin");
    tx.execute_with_params(
        "CREATE (:Copy {body: $body, raw: $raw})",
        HashMap::from([
            ("body".to_owned(), body),
            ("raw".to_owned(), only(&rows, "raw")),
        ]),
    )
    .await
    .expect("write the read value back");
    let copied = tx.commit(CommitOptions::default()).await.expect("commit");
    let (rows, _) = reader
        .execute_causal_read(
            "MATCH (c:Copy) RETURN c.body AS body, c.raw AS raw, \
             c.body.blob AS blob, c.body.big AS big, c.body.seq AS seq",
            copied.token(),
        )
        .await
        .expect("read the copy");
    assert_eq!(only(&rows, "body"), Value::Document(document));
    assert_eq!(only(&rows, "raw"), Value::Bytes(encoded));
    assert_eq!(only(&rows, "blob"), Value::Bytes(vec![0x92, 0x01, 0x02]));
    assert_eq!(
        only(&rows, "big"),
        Value::Document(rmpv::Value::from(u64::MAX))
    );
    assert_eq!(
        only(&rows, "seq"),
        Value::Document(rmpv::Value::Array(vec![3.into(), 1.into(), 2.into()]))
    );
    drop(reader);
    server.stop().await;
}

/// What another session does while a transaction reads A for update and
/// writes B from it.
#[derive(Debug, Clone, Copy)]
enum Meanwhile {
    Nothing,
    /// Updates A after the transaction's view, before its read.
    UpdateABeforeRead,
    /// Updates A after the read.
    UpdateAAfterRead,
    /// Deletes A after the read.
    DeleteAAfterRead,
    /// Updates only C.
    UpdateC,
}

/// How the statement reading A for update finds it.
#[derive(Debug, Clone, Copy)]
enum Lookup {
    /// By its id.
    Id,
    /// By its key, through a B-tree index on it.
    Index,
}

/// The plan the server explains for `query`.
async fn explained(server: &CoordinodeProcess, query: &str) -> String {
    server
        .cypher_client()
        .await
        .explain_cypher(ExplainCypherRequest {
            query: query.to_owned(),
            parameters: HashMap::new(),
        })
        .await
        .expect("explain")
        .into_inner()
        .plan
        .and_then(|plan| plan.details.get("explain").cloned())
        .expect("an explained plan")
}

/// Over a Session: seed A, B and C; begin; let `meanwhile` happen through
/// another client around a read of A for update (found as `find` says) and,
/// when `write_b`, a later write of B from it; commit. Returns the commit's
/// result and B's v as read afterwards.
async fn read_a_write_b(
    find: Lookup,
    meanwhile: Meanwhile,
    write_b: bool,
) -> (Result<(), ClientError>, i64) {
    let server = CoordinodeProcess::start().await;
    // Each scenario stops its own server, its clients gone first.
    let outcome = read_a_write_b_on(&server, find, meanwhile, write_b).await;
    server.stop().await;
    outcome
}

async fn read_a_write_b_on(
    server: &CoordinodeProcess,
    find: Lookup,
    meanwhile: Meanwhile,
    write_b: bool,
) -> (Result<(), ClientError>, i64) {
    let mut setup = client(server).await;
    if let Lookup::Index = find {
        setup
            .execute_cypher("CREATE INDEX acct_k ON :Acct(k)")
            .await
            .expect("index");
    }
    setup
        .execute_cypher(
            "CREATE (:Acct {k: 'a', v: 1}), (:Acct {k: 'b', v: 0}), (:Acct {k: 'c', v: 5})",
        )
        .await
        .expect("seed");
    let rows = setup
        .execute_cypher("MATCH (n:Acct {k: 'a'}) RETURN id(n) AS id")
        .await
        .expect("A's id");
    let a = int(&rows, "id");
    let (query, params) = match find {
        Lookup::Id => (
            "MATCH (n) WHERE id(n) = $a RETURN n.v AS v",
            HashMap::from([("a".to_owned(), Value::Int(a))]),
        ),
        Lookup::Index => ("MATCH (n:Acct {k: 'a'}) RETURN n.v AS v", HashMap::new()),
    };
    if let Lookup::Index = find {
        let plan = explained(server, query).await;
        assert!(plan.contains("IndexScan"), "{plan}");
    }
    let mut other = client(server).await;
    other.advance_causal_bookmark(setup.causal_bookmark());

    let mut owner = client(server).await;
    owner.advance_causal_bookmark(setup.causal_bookmark());
    let mut tx = owner.begin().await.expect("begin");
    // A statement fixes the transaction's view before the other session moves.
    tx.execute("MATCH (n:Acct {k: 'c'}) RETURN n.v AS v")
        .await
        .expect("a first statement");
    if let Meanwhile::UpdateABeforeRead = meanwhile {
        other
            .execute_cypher("MATCH (n:Acct {k: 'a'}) SET n.v = 7")
            .await
            .expect("update A");
    }
    let rows = tx
        .execute_for_update(query, params)
        .await
        .expect("read A for update");
    let seen = int(&rows, "v");
    assert_eq!(seen, 1, "the read sees A as of the transaction's view");
    let change = match meanwhile {
        Meanwhile::UpdateAAfterRead => Some("MATCH (n:Acct {k: 'a'}) SET n.v = 9"),
        Meanwhile::DeleteAAfterRead => Some("MATCH (n:Acct {k: 'a'}) DELETE n"),
        Meanwhile::UpdateC => Some("MATCH (n:Acct {k: 'c'}) SET n.v = 6"),
        Meanwhile::Nothing | Meanwhile::UpdateABeforeRead => None,
    };
    if let Some(change) = change {
        other
            .execute_cypher(change)
            .await
            .expect("the other session's change");
    }
    if write_b {
        tx.execute_with_params(
            "MATCH (n:Acct {k: 'b'}) SET n.v = $v",
            HashMap::from([("v".to_owned(), Value::Int(seen + 100))]),
        )
        .await
        .expect("write B from the read");
    }
    let committed = tx.commit(CommitOptions::default()).await.map(drop);
    other.advance_causal_bookmark(owner.causal_bookmark());
    let rows = other
        .execute_cypher("MATCH (n:Acct {k: 'b'}) RETURN n.v AS v")
        .await
        .expect("read B");
    (committed, int(&rows, "v"))
}

/// A transaction that reads A for update over a Session and writes B from
/// it does not commit over another session's change of A after its view,
/// before the read or after it, an update or a delete: the commit is a
/// typed conflict and B is left as it was. A change of another node only,
/// or none, lets it commit. The read alone states the protection, which
/// lasts past the statement that read it; the application needs no version,
/// timestamp or lookup before the transaction. A is protected whether the
/// read found it by id or through a B-tree index on its key.
#[tokio::test]
async fn a_read_for_update_refuses_a_commit_over_a_change_of_what_it_read() {
    for find in [Lookup::Id, Lookup::Index] {
        for meanwhile in [
            Meanwhile::UpdateABeforeRead,
            Meanwhile::UpdateAAfterRead,
            Meanwhile::DeleteAAfterRead,
        ] {
            let (committed, b) = read_a_write_b(find, meanwhile, true).await;
            assert_conflict(committed, find, meanwhile);
            assert_eq!(b, 0, "{find:?} {meanwhile:?}: B changed");
        }
        for meanwhile in [Meanwhile::Nothing, Meanwhile::UpdateC] {
            let (committed, b) = read_a_write_b(find, meanwhile, true).await;
            committed.unwrap_or_else(|e| panic!("{find:?} {meanwhile:?}: {e}"));
            assert_eq!(b, 101, "{find:?} {meanwhile:?}: B was not written");
        }
    }
}

/// A transaction that only reads A for update, writing nothing, still
/// commits as a typed conflict over another session's change of A; a change
/// of C only lets it commit.
#[tokio::test]
async fn a_read_only_transaction_reading_for_update_refuses_a_commit_over_a_change() {
    for find in [Lookup::Id, Lookup::Index] {
        let (committed, _) = read_a_write_b(find, Meanwhile::UpdateAAfterRead, false).await;
        assert_conflict(committed, find, Meanwhile::UpdateAAfterRead);
        let (committed, _) = read_a_write_b(find, Meanwhile::UpdateC, false).await;
        committed.unwrap_or_else(|e| panic!("{find:?} UpdateC: {e}"));
    }
}

/// `committed` is the typed conflict a change of what was read for update
/// gives.
fn assert_conflict(committed: Result<(), ClientError>, find: Lookup, meanwhile: Meanwhile) {
    match committed {
        Err(error) => assert_eq!(
            error.reason(),
            Some(Reason::TransactionConflict),
            "{find:?} {meanwhile:?}: {error}"
        ),
        Ok(()) => panic!("{find:?} {meanwhile:?}: committed over the change of A"),
    }
}

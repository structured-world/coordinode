//! An application on the official Rust client.
//!
//! It publishes a schema in one call, runs an interactive transaction
//! that returns a generated ID before its decision and rolls it back, commits
//! a change only while the node is still at the version it read, and runs a
//! write as an operation whose outcome it can resolve after a lost answer.
//!
//! ```bash
//! COORDINODE_ENDPOINT=http://localhost:7080 cargo run
//! ```

use std::collections::HashMap;
use std::time::Duration;

use coordinode_client::schema::{self, ScalarType, SchemaMode, SchemaPackage};
use coordinode_client::{
    ClientError, CommitOptions, CoordinodeClient, Expect, OperationOutcome, Reason, Value,
    record_version,
};

#[tokio::main]
async fn main() -> Result<(), ClientError> {
    let endpoint =
        std::env::var("COORDINODE_ENDPOINT").unwrap_or_else(|_| "http://localhost:7080".into());
    let mut client = CoordinodeClient::builder(endpoint)
        .namespace("default")
        .build()
        .await?;

    // Schema: one strict label and its uniqueness, in one call that waits up
    // to 30 s for them to be in force.
    let publication = client
        .publish_schema(SchemaPackage {
            labels: vec![schema::label(
                "Account",
                SchemaMode::Strict,
                vec![
                    schema::property("email", ScalarType::String, true),
                    schema::property("level", ScalarType::Int64, false),
                ],
            )],
            constraints: vec![schema::unique("account_email", "Account", ["email"])],
            ready_wait: Some(Duration::from_secs(30)),
            ..SchemaPackage::default()
        })
        .await?;
    if !publication.is_ready() {
        // The work goes on without this call; follow it from any connection.
        let operations = publication.operations();
        println!("schema still being put in force: {operations:?}");
        let readiness = client
            .await_schema(&operations, Duration::from_secs(300))
            .await?;
        println!("in force: {}", readiness.iter().all(|r| r.is_ready()));
    }

    // A generated ID before the decision, then an explicit rollback. The
    // transaction is in the client's causal session: it sees the schema the
    // publication reported ready, with nothing passed.
    let mut tx = client.begin().await?;
    let rows = tx
        .execute("CREATE (a:Account {email: 'draft@example.com'}) RETURN id(a) AS id")
        .await?;
    println!(
        "generated id inside the transaction: {:?}",
        rows[0].get("id")
    );
    tx.rollback().await?;

    // A logical client numbering its writes. A crash-safe application gives
    // it a store and keeps each reference before sending it.
    let issuer = client.enroll_issuer(*b"example-app-0001", None).await?;

    // A conditional commit: only while the node is at the version read. One
    // query returns the value the change is built on and its version.
    let rows = client
        .execute_cypher(
            "CREATE (a:Account {email: 'owner@example.com', level: 1}) RETURN id(a) AS id",
        )
        .await?;
    let Some(Value::Int(id)) = rows[0].get("id").cloned() else {
        unreachable!("CREATE ... RETURN id(a) returns an integer");
    };
    let node = u64::try_from(id).expect("node ids are not negative");
    let rows = client
        .execute_cypher_with_params(
            "MATCH (a:Account) WHERE id(a) = $id \
             RETURN a.level AS level, recordVersion(a) AS version",
            HashMap::from([("id".to_owned(), Value::Int(id))]),
        )
        .await?;
    let version = record_version(&rows[0], "version")?.expect("a matched node is not null");
    let Some(Value::Int(level)) = rows[0].get("level") else {
        unreachable!("the account was created with a level");
    };
    let mut tx = client.begin().await?;
    tx.execute_with_params(
        "MATCH (a:Account) WHERE id(a) = $id SET a.level = $level",
        HashMap::from([
            ("id".to_owned(), Value::Int(id)),
            ("level".to_owned(), Value::Int(level + 1)),
        ]),
    )
    .await?;
    match tx
        .commit(CommitOptions {
            operation: Some(issuer.allocate()?),
            expect: vec![Expect::version(node, version)],
            ..CommitOptions::default()
        })
        .await
    {
        Ok(committed) => println!("committed at {}", committed.commit_ts),
        Err(e) if e.reason() == Some(Reason::RevisionMismatch) => {
            let refusal = e.server().expect("a refusal");
            println!(
                "the node moved from {:?} to {:?}; nothing applied",
                refusal.expected_version(),
                refusal.current_version()
            );
        }
        Err(ClientError::OutcomeUnknown { operation, .. }) => {
            // The answer was lost: resolve, never commit again under a new
            // reference.
            let outcome = client.resolve_operation(&operation, true).await?;
            println!("resolved: {outcome:?}");
        }
        Err(e) => return Err(e),
    }

    // An autonomous write as an operation: a retry of it runs nothing.
    let op = issuer.allocate()?;
    client
        .execute_operation(
            "CREATE (:Account {email: 'once@example.com'})",
            HashMap::new(),
            op,
        )
        .await?;
    match client
        .execute_operation(
            "CREATE (:Account {email: 'once@example.com'})",
            HashMap::new(),
            op,
        )
        .await
    {
        Err(ClientError::OperationSettled { outcome, .. }) => {
            println!("the retry ran nothing: {outcome:?}");
        }
        other => println!("unexpected: {other:?}"),
    }
    let outcome = client.resolve_operation(&op, false).await?;
    assert!(matches!(outcome, OperationOutcome::Committed { .. }));
    Ok(())
}

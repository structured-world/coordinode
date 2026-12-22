//! A write sent to a follower reaches the leader anyway.
//!
//! Only the leader can replicate a write, but making every client discover
//! which node that is turns a leadership change into an application problem.
//! A node that knows who leads passes the request along instead, so a client
//! that opened one connection and never thinks about topology keeps working
//! across an election. The response says how many nodes handled it, for a
//! client that does care.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// Each test binary uses part of the shared members.
#[allow(dead_code)]
#[path = "support/members.rs"]
mod members;

use std::time::Duration;

use coordinode_server::proto::{operation, query};

use members::leader_and_follower;

#[tokio::test(flavor = "multi_thread")]
async fn a_write_sent_to_a_follower_is_carried_to_the_leader() {
    let ((n1, _p1), (_n2, p2)) = leader_and_follower().await;

    // The client talks to the FOLLOWER and never learns there is a leader.
    let mut client = query::cypher_service_client::CypherServiceClient::connect(format!(
        "http://127.0.0.1:{p2}"
    ))
    .await
    .unwrap();

    let response = client
        .execute_cypher(coordinode_test_fixtures::client::named(
            query::ExecuteCypherRequest {
                query: "CREATE (:Forwarded {tag: 'via-follower'})".to_string(),
                ..Default::default()
            },
        ))
        .await
        .expect("a write to a follower must reach the leader");

    assert_eq!(
        response
            .metadata()
            .get("x-coordinode-hops")
            .map(|v| v.to_str().unwrap_or_default()),
        Some("1"),
        "the response should say the write was carried one hop"
    );

    // It really landed, and on the leader: this is the state Raft replicated,
    // not something the follower accepted locally.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let rows = n1
        .db
        .write()
        .execute_cypher("MATCH (n:Forwarded) RETURN n.tag AS tag")
        .unwrap();
    assert_eq!(
        rows.len(),
        1,
        "the forwarded write is missing on the leader"
    );
    assert_eq!(
        rows[0].get("tag").and_then(|v| v.as_str()),
        Some("via-follower")
    );
}

/// A client that only knows a follower numbers its writes all the same: the
/// enrollment, a bound write and its retry, and an exclusion all reach the
/// leader, and the write takes effect once.
#[tokio::test(flavor = "multi_thread")]
async fn operation_identity_works_through_a_follower() {
    use tonic_types::StatusExt;

    let ((n1, p1), (_n2, p2)) = leader_and_follower().await;

    let follower = format!("http://127.0.0.1:{p2}");
    let mut operations =
        operation::operation_service_client::OperationServiceClient::connect(follower.clone())
            .await
            .unwrap();
    let mut cypher = query::cypher_service_client::CypherServiceClient::connect(follower)
        .await
        .unwrap();

    let enrolled = operations
        .enroll_issuer(operation::EnrollIssuerRequest {
            issuer: vec![0x52; 16],
        })
        .await
        .expect("an enrollment through a follower reaches the leader")
        .into_inner();
    let reference = |sequence| operation::OperationRef {
        issuer: vec![0x52; 16],
        incarnation: enrolled.incarnation,
        sequence,
        deployment: enrolled.deployment.clone(),
    };
    let write = |sequence| query::ExecuteCypherRequest {
        query: "CREATE (:Bound {k: 1})".to_string(),
        operation: Some(reference(sequence)),
        ..Default::default()
    };

    cypher
        .execute_cypher(coordinode_test_fixtures::client::named(write(
            enrolled.next_sequence,
        )))
        .await
        .expect("a bound write through a follower");
    let refused = cypher
        .execute_cypher(coordinode_test_fixtures::client::named(write(
            enrolled.next_sequence,
        )))
        .await
        .expect_err("its retry runs nothing");
    let info = refused.get_details_error_info().expect("ErrorInfo");
    assert_eq!(info.reason, "OPERATION_SETTLED");
    assert_eq!(info.metadata["outcome"], "COMMITTED");

    let excluded = operations
        .resolve_operation(operation::ResolveOperationRequest {
            operation: Some(reference(enrolled.next_sequence + 1)),
            exclude: true,
        })
        .await
        .expect("an exclusion through a follower reaches the leader")
        .into_inner();
    assert_eq!(excluded.state(), operation::OperationState::Aborted);

    // Releasing the committed outcome and retiring the numbers, also through
    // the follower, take effect at the leader: it answers the operation as
    // retired.
    operations
        .acknowledge_operations(operation::AcknowledgeOperationsRequest {
            issuer: vec![0x52; 16],
            incarnation: enrolled.incarnation,
            sequences: vec![enrolled.next_sequence],
            deployment: enrolled.deployment.clone(),
        })
        .await
        .expect("a release through a follower reaches the leader");
    operations
        .retire_operations(operation::RetireOperationsRequest {
            issuer: vec![0x52; 16],
            incarnation: enrolled.incarnation,
            below: enrolled.next_sequence + 2,
            deployment: enrolled.deployment.clone(),
        })
        .await
        .expect("a retirement through a follower reaches the leader");
    let at_leader = operation::operation_service_client::OperationServiceClient::connect(format!(
        "http://127.0.0.1:{p1}"
    ))
    .await
    .unwrap()
    .resolve_operation(operation::ResolveOperationRequest {
        operation: Some(reference(enrolled.next_sequence)),
        exclude: false,
    })
    .await
    .expect("a lookup at the leader")
    .into_inner();
    assert_eq!(at_leader.state(), operation::OperationState::Retired);

    tokio::time::sleep(Duration::from_millis(500)).await;
    let rows = n1
        .db
        .write()
        .execute_cypher("MATCH (n:Bound) RETURN n")
        .unwrap();
    assert_eq!(rows.len(), 1, "the write took effect once");
}

/// A publication routed to a member that does not lead is refused there,
/// even when the package is already in place in that member's catalog: only
/// the leader decides it, a package in place included. The same request at
/// the leader is answered, as a no-op the second time.
///
/// Bug prevented: a member that stopped leading while a publication waited
/// for it answered from its own catalog. A package already in place there
/// is decided without a proposal, so no commit refused it, and the caller
/// was told nothing changed while the leader's schema had moved on.
#[tokio::test(flavor = "multi_thread")]
async fn a_publication_reaching_a_member_that_does_not_lead_is_refused_there() {
    use coordinode_embed::DatabaseError;
    use coordinode_embed::replication::routing::{CommandExecutor, RoutedPublication};
    use coordinode_server::proto::v2::graph as schema;
    use coordinode_server::services::routing::ServerCommandExecutor;

    let ((n1, _p1), (n2, _p2)) = leader_and_follower().await;
    let request = prost::Message::encode_to_vec(&schema::PublishSchemaRequest {
        labels: vec![schema::LabelDeclaration {
            name: "Published".to_owned(),
            ..Default::default()
        }],
        ..Default::default()
    });
    let publish = |executor: ServerCommandExecutor| {
        let request = request.clone();
        tokio::task::spawn_blocking(move || {
            executor
                .publish_schema(
                    RoutedPublication {
                        namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
                        actor: coordinode_core::txn::command::ActingContext::Trusted,
                        request,
                        deadline: None,
                    },
                    &coordinode_core::budget::CancelFlag::new(),
                    None,
                )
                .map(|answer| {
                    <schema::PublishSchemaResponse as prost::Message>::decode(answer.as_slice())
                        .expect("an answer that decodes")
                })
        })
    };
    let committed = |answer: Result<schema::PublishSchemaResponse, DatabaseError>| {
        answer.expect("the leader answers").committed
    };

    // Published at the leader, and applied by the follower through the same
    // position: the follower's catalog holds the package exactly.
    let first = publish(ServerCommandExecutor::new(n1.executor.clone()))
        .await
        .expect("joined");
    assert!(committed(first), "the first publication changes the schema");
    let through = n1.raft.applied_through();
    let mut applied = n2.raft.subscribe_applied();
    while *applied.borrow_and_update() < through {
        applied.changed().await.expect("the follower applies");
    }
    assert!(
        n2.db
            .read()
            .label_schemas()
            .expect("the follower's catalog")
            .iter()
            .any(|label| label.name == "Published"),
        "the follower holds the package"
    );

    match publish(ServerCommandExecutor::new(n2.executor.clone()))
        .await
        .expect("joined")
    {
        Err(DatabaseError::NotLeader { leader_id: Some(1) }) => {}
        other => panic!("the follower decided a publication: {other:?}"),
    }
    let again = publish(ServerCommandExecutor::new(n1.executor.clone()))
        .await
        .expect("joined");
    assert!(!committed(again), "the leader finds the package in place");
}

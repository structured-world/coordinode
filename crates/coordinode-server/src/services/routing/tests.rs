use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::budget::CancelFlag;
use coordinode_core::group::DeploymentId;
use coordinode_core::txn::command::{ActingContext, TransactionId};
use coordinode_core::txn::operation::{IssuerId, OperationDescriptor, OperationId};
use coordinode_embed::DatabaseError;
use coordinode_embed::operation::Resolve;
use coordinode_embed::replication::routing::{
    AnswerWriter, CommandExecutor, CommandRouter, CommandRoutingHandler, MAX_ROUTED_MESSAGE,
    RoutedActors, RoutedBegin, RoutedCommit, RoutedOperationCall, RoutedRollback, RoutedSettings,
    RoutedStatement,
};
use tonic_types::StatusExt;

use super::ServerCommandExecutor;
use crate::services::cypher::db_error_to_status;
use crate::services::statement::tests::standalone;

/// The same executor twice: called on this member, and served to a router
/// over the routing service, as another member reaches it. The standalone
/// executor acts with full trust, as a deployment that chose it explicitly
/// does.
async fn both_ways() -> (Arc<ServerCommandExecutor>, CommandRouter, tempfile::TempDir) {
    both_ways_for(RoutedActors::TrustedAndPrincipals).await
}

/// [`both_ways`], the routing service running commands for `actors`.
async fn both_ways_for(
    actors: RoutedActors,
) -> (Arc<ServerCommandExecutor>, CommandRouter, tempfile::TempDir) {
    let (executor, dir) = standalone();
    let executor = Arc::new(ServerCommandExecutor::new(executor));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("address");
    let incoming = tonic::transport::server::TcpIncoming::from(listener);
    let served = Arc::clone(&executor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(
                CommandRoutingHandler::new(served)
                    .running_for(actors)
                    .into_service(MAX_ROUTED_MESSAGE),
            )
            .serve_with_incoming(incoming)
            .await
            .expect("serve");
    });
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    (executor, CommandRouter::new(1, channel), dir)
}

/// The namespace a fresh store opens with, which every routed command here
/// names.
const NAMESPACE: &str = coordinode_core::namespace::DEFAULT_NAMESPACE;

fn statement(query: &str) -> RoutedStatement {
    RoutedStatement {
        namespace: NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        query: query.to_owned(),
        params: HashMap::new(),
        settings: RoutedSettings::default(),
        transaction: None,
        operation: None,
        deadline: Some(Duration::from_secs(30)),
        source: None,
        start: None,
        for_update: false,
    }
}

/// Run `query` on the executor directly, as its own member does.
async fn locally(executor: &Arc<ServerCommandExecutor>, query: &str) -> DatabaseError {
    let executor = Arc::clone(executor);
    let statement = statement(query);
    let deadline = coordinode_embed::replication::executor::deadline_after(statement.deadline);
    tokio::task::spawn_blocking(move || {
        executor
            .execute(
                statement,
                &CancelFlag::new(),
                &mut AnswerWriter::unread(),
                deadline,
            )
            .expect_err("refused locally")
    })
    .await
    .expect("joined")
}

/// The error and the status a client of either member sees are the same.
fn assert_same(what: &str, local: DatabaseError, routed: DatabaseError) {
    assert_eq!(format!("{routed:?}"), format!("{local:?}"), "{what}");
    let (local, routed) = (db_error_to_status(local), db_error_to_status(routed));
    assert_eq!(routed.code(), local.code(), "{what}");
    assert_eq!(routed.message(), local.message(), "{what}");
    let info = |s: &tonic::Status| {
        s.get_error_details()
            .error_info()
            .map(|i| (i.reason.clone(), i.domain.clone(), i.metadata.clone()))
    };
    assert_eq!(info(&routed), info(&local), "{what}");
}

/// A statement refused by the engine reaches the ingress as the refusal the
/// executing member raised: the same variant and fields, and the same status
/// once projected for a client.
#[tokio::test(flavor = "multi_thread")]
async fn a_statement_fails_the_same_way_on_both_paths() {
    let (executor, router, _dir) = both_ways().await;
    let setup = [
        "CREATE CONSTRAINT u_k FOR (n:U) REQUIRE n.k IS UNIQUE",
        "CREATE (:U {k: 1})",
    ];
    for query in setup {
        router
            .execute(statement(query))
            .await
            .unwrap_or_else(|e| panic!("{query}: {e}"));
    }

    for query in [
        "RETURN 1/0",
        "RETURN 9223372036854775807 + 1",
        "RETURN lenght('x')",
        "MATC (n) RETURN n",
        "CALL db.nosuch()",
        "CREATE (:U {k: 1})",
        "CREATE CONSTRAINT u_k FOR (n:U) REQUIRE n.k IS UNIQUE",
        "SET vector_consistency = 'exact'",
    ] {
        let local = locally(&executor, query).await;
        let routed = router.execute(statement(query)).await.expect_err(query);
        assert_same(query, local, routed);
    }
}

/// A read that pages is answered page by page at the executing member, and
/// the ingress gets every row once, as the member's own client would: more
/// rows than one page holds, none lost or repeated at a page boundary.
#[tokio::test(flavor = "multi_thread")]
async fn a_paged_read_answers_every_row_across_pages() {
    let (executor, router, _dir) = both_ways().await;
    router
        .execute(statement(
            "UNWIND range(1, 2500) AS k CREATE (:Paged {k: k})",
        ))
        .await
        .expect("seeded");
    let query = "MATCH (n:Paged) RETURN n.k AS k";
    assert!(executor.executor.database().read().keyset_pageable(query));

    let answer = router.execute(statement(query)).await.expect("read");
    assert_eq!(answer.columns, ["k".to_string()]);
    let mut keys: Vec<i64> = answer
        .rows
        .iter()
        .map(|row| match row.as_slice() {
            [coordinode_core::graph::types::Value::Int(k)] => *k,
            other => panic!("unexpected row {other:?}"),
        })
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, (1..=2500).collect::<Vec<i64>>());
}

/// Transaction control refused by the executing member reaches the ingress
/// as the same refusal.
#[tokio::test(flavor = "multi_thread")]
async fn transaction_control_fails_the_same_way_on_both_paths() {
    let (executor, router, _dir) = both_ways().await;
    let id = TransactionId::from_raw([0x5a; 16]);
    let begin = || RoutedBegin {
        namespace: NAMESPACE.to_owned(),
        transaction: id,
        actor: ActingContext::Trusted,
        read_concern: None,
        write_concern: None,
        timeout_outcome: None,
        operation: None,
        after_ts: None,
        readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
        deadline: None,
    };
    router.begin(begin()).await.expect("begun");

    let blocking = |f: Box<dyn FnOnce() -> DatabaseError + Send>| async move {
        tokio::task::spawn_blocking(f).await.expect("joined")
    };

    let local = {
        let executor = Arc::clone(&executor);
        let begin = begin();
        blocking(Box::new(move || {
            executor
                .begin(begin, &CancelFlag::new())
                .expect_err("taken")
        }))
        .await
    };
    let routed = router.begin(begin()).await.expect_err("taken");
    assert!(matches!(routed, DatabaseError::TransactionIdInUse(t) if t == id));
    assert_same("begin under a taken id", local, routed);

    let unknown = TransactionId::from_raw([0x77; 16]);
    let commit = || RoutedCommit {
        namespace: NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        transaction: unknown,
        operation: None,
        deadline: None,
        expect: Vec::new(),
        overlap_wait: None,
    };
    let local = {
        let executor = Arc::clone(&executor);
        let commit = commit();
        blocking(Box::new(move || {
            executor
                .commit(commit, &coordinode_core::budget::CancelFlag::new(), None)
                .expect_err("unknown")
        }))
        .await
    };
    let routed = router.commit(commit()).await.expect_err("unknown");
    assert!(matches!(routed, DatabaseError::UnknownTransaction(t) if t == unknown));
    assert_same("commit of an unknown transaction", local, routed);

    let rollback = || RoutedRollback {
        namespace: NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        transaction: unknown,
    };
    let local = {
        let executor = Arc::clone(&executor);
        let rollback = rollback();
        blocking(Box::new(move || {
            executor.rollback(rollback).expect_err("unknown")
        }))
        .await
    };
    let routed = router.rollback(rollback()).await.expect_err("unknown");
    assert_same("rollback of an unknown transaction", local, routed);
}

/// A call on operation records refused by the executing member reaches the
/// ingress as the same refusal, with the deployment it names.
#[tokio::test(flavor = "multi_thread")]
async fn an_operation_call_fails_the_same_way_on_both_paths() {
    let (executor, router, _dir) = both_ways().await;
    let foreign = OperationDescriptor {
        op: OperationId {
            issuer: IssuerId([3; 16]),
            incarnation: 1,
            sequence: 1,
        },
        deployment: DeploymentId([0xee; 16]),
    };
    let call = || RoutedOperationCall::Resolve(foreign, Resolve::Lookup);
    let local = {
        let executor = Arc::clone(&executor);
        let call = call();
        tokio::task::spawn_blocking(move || {
            executor
                .operation(ActingContext::Trusted, call)
                .expect_err("foreign")
        })
        .await
        .expect("joined")
    };
    let routed = router
        .operation(&ActingContext::Trusted, call())
        .await
        .expect_err("foreign");
    assert!(
        matches!(routed, DatabaseError::ForeignOperation { descriptor } if descriptor == foreign.deployment),
        "{routed:?}"
    );
    assert_same("resolution under another deployment", local, routed);
}

/// A member still running trusted forwards an operation call acting with
/// full trust to a member that serves principals: the receiving server
/// refuses it before its executor runs it, as its own client access
/// decides, and the forwarding member serves nothing routed (`NotServing`).
/// The issuer was not enrolled: enrolled here afterwards, its first
/// incarnation is the first one.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_serving_principals_runs_no_forwarded_trusted_operation() {
    // Chosen as `serve` chooses it: principals over client TLS verifying
    // client certificates.
    let principals = crate::client_access::ClientAccess::from_config(
        Some(crate::config::ClientAccessSetting::Principals),
        &[],
        true,
        true,
    )
    .expect("principals in force");
    let (executor, router, _dir) = both_ways_for(principals.routed_actors()).await;
    let issuer = IssuerId([7; 16]);

    let refused = router
        .operation(&ActingContext::Trusted, RoutedOperationCall::Enroll(issuer))
        .await
        .expect_err("full trust is refused");
    assert!(matches!(refused, DatabaseError::NotServing), "{refused:?}");

    let first = tokio::task::spawn_blocking(move || {
        executor.operation(ActingContext::Trusted, RoutedOperationCall::Enroll(issuer))
    })
    .await
    .expect("joined")
    .expect("enrolled here");
    assert!(
        matches!(
            first,
            coordinode_embed::replication::routing::RoutedOperationAnswer::Enrolled {
                incarnation: 1,
                ..
            }
        ),
        "the refused enrollment never ran: {first:?}"
    );
}

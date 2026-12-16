use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::txn::command::{ActingContext, TransactionId};
use coordinode_core::txn::read_concern::Readiness;
use parking_lot::RwLock;

use super::MemberCommandExecutor;
use crate::replication::admission::Admitter;
use crate::replication::routing::{
    AnswerWriter, CommandExecutor, RoutedSettings, RoutedStatement, TransactionStart,
};
use crate::{Database, DatabaseError};

/// A routed read answered page by page under a causal bound its view has not
/// reached is refused as not ready before any page: never answered from the
/// view below the bound as if nothing were there.
#[test]
fn a_paged_routed_read_below_its_bound_is_refused_before_any_page() {
    use coordinode_core::txn::read_concern::ReadConcern;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = RwLock::new(Database::open(dir.path()).expect("open"));
    database
        .write()
        .execute_cypher("CREATE (:Paged {k: 1})")
        .expect("a node");
    let query = "MATCH (n:Paged) RETURN n.k AS k";
    assert!(database.read().keyset_pageable(query), "a paged read");
    // A commit time an hour past the clock: past anything this store holds.
    let now_us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("after the epoch")
        .as_micros();
    let bound = u64::try_from(now_us).expect("fits") + 3_600_000_000;
    let admitted = super::super::admission::Admitted {
        read_concern: ReadConcern {
            after_ts: Some(bound),
            ..ReadConcern::default()
        },
        write_concern: None,
        vector_consistency: None,
        vector_build_wait: None,
        query_memory_limit: None,
        deadline: None,
        cancel: None,
        operation: None,
        writes: false,
        index_point_shape: false,
        applied_index: 0,
        history: None,
        served_by_leader: true,
        read_as_of_ts: 0,
    };
    let mut answer = AnswerWriter::unread();
    let read = super::write_paged(
        &database,
        &ActingContext::Trusted,
        query,
        None,
        None,
        &admitted,
        &mut answer,
    );
    assert!(
        matches!(read, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == bound),
        "refused as not ready: {read:?}"
    );
}

/// A routed read answered page by page runs each page under its statement's
/// own memory limit, as the same read run in one call does: with a limit one
/// page of the read cannot fit in, it is refused for memory, not read under
/// the database's larger default.
#[test]
fn a_paged_routed_read_runs_its_pages_under_its_own_memory_limit() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::read_concern::ReadConcern;

    const LIMIT: u64 = 1 << 20;
    let dir = tempfile::tempdir().expect("tempdir");
    let database = RwLock::new(Database::open(dir.path()).expect("open"));
    database
        .write()
        .execute_cypher_with_params(
            "UNWIND range(1, 2048) AS i CREATE (:Big {i: i, p: $p})",
            HashMap::from([("p".to_string(), Value::String("x".repeat(2048)))]),
        )
        .expect("nodes two pages wide, each page past the limit");
    let query = "MATCH (n:Big) RETURN n.p AS p";
    assert!(database.read().keyset_pageable(query), "a paged read");

    let single = database.read().execute_cypher_shared_with(
        query,
        None,
        None,
        &crate::db::StatementOptions {
            query_memory_limit: Some(LIMIT),
            ..crate::db::StatementOptions::default()
        },
    );
    assert!(
        matches!(
            single,
            Err(DatabaseError::Budget(BudgetStop::Memory {
                limit: LIMIT,
                ..
            }))
        ),
        "the read in one call is refused for memory: {single:?}"
    );

    let admitted = super::super::admission::Admitted {
        read_concern: ReadConcern::default(),
        write_concern: None,
        vector_consistency: None,
        vector_build_wait: None,
        query_memory_limit: Some(LIMIT),
        deadline: None,
        cancel: None,
        operation: None,
        writes: false,
        index_point_shape: false,
        applied_index: 0,
        history: None,
        served_by_leader: true,
        read_as_of_ts: 0,
    };
    let mut answer = AnswerWriter::unread();
    let read = super::write_paged(
        &database,
        &ActingContext::Trusted,
        query,
        None,
        None,
        &admitted,
        &mut answer,
    );
    assert!(
        matches!(
            read,
            Err(DatabaseError::Budget(BudgetStop::Memory {
                limit: LIMIT,
                ..
            }))
        ),
        "the paged read is refused for memory under its own limit: {read:?}"
    );
}

/// A routed transaction's first statement runs every stage on its member by
/// the one end the member fixed when it arrived, never by the time the wire
/// carried taken afresh. Here that end has already passed while the wire
/// still names half a minute: the start has no bound to wait for, and the
/// begin and the statement end with the deadline, so nothing of the
/// statement is written. Before, the begin and the statement each turned the
/// time sent into a new end of their own, and the statement ran.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routed_first_statement_ends_by_its_one_deadline_on_the_member() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(Database::open(dir.path()).expect("open")));
    let executor = Arc::new(MemberCommandExecutor::new(
        Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let statement = RoutedStatement {
        namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        query: "CREATE (:Late) RETURN 1 AS one".to_owned(),
        params: HashMap::new(),
        settings: RoutedSettings::default(),
        transaction: Some(TransactionId::from_raw([0x42; 16])),
        operation: None,
        // What crossed the wire: far more than is left.
        deadline: Some(Duration::from_secs(30)),
        source: None,
        start: Some(TransactionStart {
            readiness: Readiness::Await,
            ..TransactionStart::default()
        }),
        for_update: false,
    };
    // The end the member fixed when it arrived, passed since.
    let arrived = Instant::now();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let deadline = Some(arrived);
    let ran = {
        let executor = Arc::clone(&executor);
        tokio::task::spawn_blocking(move || {
            executor.execute(
                statement,
                &CancelFlag::new(),
                &mut AnswerWriter::unread(),
                deadline,
            )
        })
        .await
        .expect("joined")
    };
    assert!(
        matches!(ran, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "the statement ends with its member's deadline, not the time sent: {ran:?}"
    );
}

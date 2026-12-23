//! A group formed around a store that already held data, whose forming left
//! no purge on record: a member added after a reopen still receives the data
//! and the namespaces the log never carried.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use super::{Enrollment, RaftNode, RaftNodeError};
use crate::limited_store::{give_room_back, limited_config, take_all_room};
use crate::storage::BUILD_GATE;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::metadata;
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{TestPki, alloc_port, member_engine_at};

const WAIT: Duration = Duration::from_secs(20);
const KEY: &[u8] = b"node:1:existing";

/// The store at `path` in its first namespace, as a member serving several
/// opens it.
fn open_store(path: &Path) -> Arc<StorageEngine> {
    let deployment = coordinode_storage::engine::core::Deployment::open(&limited_config(path))
        .expect("open the store");
    Arc::new(deployment.anchored_store().expect("its first namespace"))
}

/// A store holding a row and a namespace no log carries.
fn store_with_data(path: &Path) -> Arc<StorageEngine> {
    let engine = open_store(path);
    engine
        .put(Partition::Node, KEY, b"v")
        .expect("existing data");
    engine
        .create_namespace("existing")
        .expect("existing namespace");
    engine
}

async fn form(
    engine: &Arc<StorageEngine>,
    pki: &TestPki,
    port: u16,
) -> Result<RaftNode, RaftNodeError> {
    RaftNode::open_cluster(
        1,
        Arc::clone(engine),
        format!("127.0.0.1:{port}").parse().expect("addr"),
        format!("http://127.0.0.1:{port}"),
        pki.connections(1),
    )
    .await
}

/// Let go of `engine` once nothing of the node that ran on it holds it, so
/// the directory opens again.
async fn close(engine: Arc<StorageEngine>) {
    let alone = async {
        while Arc::strong_count(&engine) > 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(WAIT, alone)
        .await
        .expect("the node let the store go");
}

/// Reopen the founder on `path`, add an empty member, and see it receive
/// what the store held before the group.
async fn a_new_member_receives_the_data(path: &Path, pki: &TestPki) {
    let engine = open_store(path);
    let port = alloc_port();
    let founder = form(&engine, pki, port).await.expect("reopen the founder");
    founder
        .raft()
        .wait(Some(WAIT))
        .metrics(|m| m.current_leader == Some(1), "the founder leads")
        .await
        .expect("leader");

    let dir = tempfile::tempdir().expect("tempdir");
    let joined = member_engine_at(dir.path());
    let joined_port = alloc_port();
    let member = RaftNode::open_joining(
        2,
        Arc::clone(&joined),
        format!("127.0.0.1:{joined_port}").parse().expect("addr"),
        pki.connections(2),
        Enrollment {
            deployment: founder.deployment().expect("its deployment"),
            authorities: vec![pki.target(1, format!("127.0.0.1:{port}"))],
        },
    )
    .await
    .expect("open the new member");
    founder
        .add_node(
            2,
            format!("http://127.0.0.1:{joined_port}"),
            pki.identity(2),
        )
        .await
        .expect("add the new member");
    let through = founder.applied_index();
    member
        .raft()
        .wait(Some(WAIT))
        .metrics(
            |m| m.last_applied.is_some_and(|id| id.index >= through),
            "the new member caught up",
        )
        .await
        .expect("caught up");

    assert_eq!(
        joined.get(Partition::Node, KEY).expect("read").as_deref(),
        Some(b"v".as_slice()),
        "the row held before the group"
    );
    let named = metadata::namespaces(&joined).expect("namespaces");
    assert!(
        named.iter().any(|(_, record)| record.name == "existing"),
        "the namespace held before the group"
    );
    member.shutdown().await.expect("shutdown the member");
    founder.shutdown().await.expect("shutdown the founder");
}

/// The purge that ends the forming succeeds and records nothing while a
/// checkpoint still needs the first entry, as it does on a store without
/// room for the record.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_added_after_a_purge_kept_everything_receives_the_data() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pki = TestPki::new();
    let engine = store_with_data(dir.path());
    engine.set_raft_log_keep_from(0);
    let founder = form(&engine, &pki, alloc_port()).await.expect("form");
    founder.shutdown().await.expect("shutdown");
    drop(founder);
    close(engine).await;

    a_new_member_receives_the_data(dir.path(), &pki).await;
}

/// The store runs out of room while its data is being published: the open
/// that forms the group fails. The membership is in the log by then, so the
/// next open, with room again, does not form the group anew and still has to
/// publish the data.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_added_after_forming_ran_out_of_room_receives_the_data() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pki = TestPki::new();
    let engine = store_with_data(dir.path());
    let scratch = dir.path().join("scratch");
    let held = BUILD_GATE.hold();
    let fill = async {
        while BUILD_GATE.reached() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let taken = take_all_room(&engine, &scratch);
        drop(held);
        taken
    };
    let (formed, taken) = tokio::time::timeout(WAIT, async {
        tokio::join!(form(&engine, &pki, alloc_port()), fill)
    })
    .await
    .expect("the open answers");
    let refused = formed.err().expect("the data could not be published");
    assert!(
        matches!(&refused, RaftNodeError::Init(why) if why.contains("no room")),
        "{refused}"
    );
    give_room_back(&engine, &scratch, taken);
    close(engine).await;

    a_new_member_receives_the_data(dir.path(), &pki).await;
}

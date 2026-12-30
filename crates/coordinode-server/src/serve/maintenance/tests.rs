use coordinode_core::graph::types::Value;
use coordinode_embed::replication::{MemberOptions, ReplicatedDatabase};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::rebuild::CHECKPOINT_PREFIX;

use super::*;

/// How long a step of the consensus may take before the test gives up.
const PATIENCE: Duration = Duration::from_secs(30);

/// Have the store hold everything applied through `index`.
async fn snapshot_through(node: &RaftNode, index: u64) {
    node.checkpoint().await.unwrap();
    node.raft()
        .wait(Some(PATIENCE))
        .metrics(
            |m| m.snapshot.is_some_and(|id| id.index >= index),
            "the store holds what is applied",
        )
        .await
        .unwrap();
}

/// The first entry the log still has on disk.
fn oldest_segment(engine: &StorageEngine) -> u64 {
    coordinode_raft::storage::raft_oplog_dirs(engine, 0)
        .unwrap()
        .all
        .iter()
        .flat_map(|dir| std::fs::read_dir(dir).unwrap())
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().into_string().unwrap();
            let index = name.strip_prefix("oplog-")?.strip_suffix(".bin")?;
            Some(index.parse::<u64>().unwrap())
        })
        .min()
        .expect("the log has a segment")
}

/// The clock steps back between two periodic checkpoints and one is kept: the
/// one that stays is the later, from which and the log left for it the nodes
/// come back whole.
///
/// Bug prevented: a checkpoint was named by the clock. The later one took the
/// lower name and moved the log's floor on, then was dropped as the oldest;
/// the one left lacked what the log had already given up.
#[tokio::test(flavor = "multi_thread")]
async fn a_clock_set_back_leaves_the_later_checkpoint_as_the_base() {
    let dir = tempfile::tempdir().unwrap();
    // An entry a segment, so what a purge gives up leaves the disk.
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.oplog_segment_max_entries = 1;
    let member = ReplicatedDatabase::open(&config, MemberOptions::new(1), None)
        .await
        .unwrap();
    let run = |query: &str| member.database().write().execute_cypher(query).unwrap();
    let engine = Arc::clone(member.member().engine());
    let root = engine.checkpoint_root();
    let checkpoints = Checkpoints {
        engine: Arc::clone(&engine),
        keep: 1,
        interval: Duration::from_secs(3600),
    };

    run("CREATE (:Person {name: 'a'})");
    checkpoints.write().await;
    let [(_, first)] = &checkpoint_dirs(&root).unwrap()[..] else {
        unreachable!("one checkpoint is written");
    };
    // It was written a day ahead of what the clock says now.
    let ahead = SystemTime::now().duration_since(UNIX_EPOCH).unwrap() + Duration::from_secs(86_400);
    let named = format!("{CHECKPOINT_PREFIX}{:020}", ahead.as_secs());
    std::fs::rename(first, root.join(named)).unwrap();
    run("CREATE (:Person {name: 'b'})");
    let node = member.member().node();
    let written = node.applied_index();
    // The later checkpoint holds 'b' and needs it from no log.
    snapshot_through(node, written).await;
    checkpoints.write().await;

    let through = node.applied_index();
    // Behind the last entry given up, so its segment is sealed.
    run("CREATE (:Later)");
    run("CREATE (:Later)");
    snapshot_through(node, through).await;
    node.raft().trigger().purge_log(through).await.unwrap();
    node.raft()
        .wait(Some(PATIENCE))
        .metrics(
            |m| m.purged.is_some_and(|id| id.index >= through),
            "the log is given back",
        )
        .await
        .unwrap();
    let from = oldest_segment(&engine);
    assert!(from > written, "the log still has 'b': {from} of {written}");

    let kept = checkpoint_dirs(&root).unwrap();
    let [(_, base)] = &kept[..] else {
        unreachable!("one checkpoint is kept, not {kept:?}");
    };
    let (rebuilder, base) = (Arc::clone(node), base.clone());
    let nodes = engine.tree_id(Partition::Node);
    tokio::task::spawn_blocking(move || rebuilder.rebuild_tree_from_checkpoint(&base, nodes))
        .await
        .unwrap()
        .expect("the log holds what the kept checkpoint lacks");
    let names: Vec<_> = run("MATCH (p:Person) RETURN p.name AS name ORDER BY name")
        .iter()
        .filter_map(|row| row.get("name").cloned())
        .collect();
    assert_eq!(names, ["a", "b"].map(|name| Value::String(name.into())));
    drop((checkpoints, engine));
    member.shutdown().await.unwrap();
}

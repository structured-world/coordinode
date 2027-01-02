//! A replicated embedded database, through the entry point a host opens:
//! growth in place, refusals, leadership, failover and election preference.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::budget::CancelFlag;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::{ActingContext, TransactionId};
use coordinode_core::txn::read_concern::Readiness;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_embed::backup::restore::{RestoreError, RestoreOptions};
use coordinode_embed::backup::{BackupFormat, export};
use coordinode_embed::db::draw_transaction_id;
use coordinode_embed::replication::admission::Requested;
use coordinode_embed::replication::ingress::{Placement, Routed, Statement};
use coordinode_embed::replication::routing::{
    RoutedAnswer, RoutedBegin, RoutedCommit, RoutedStatement,
};
use coordinode_embed::replication::{
    ElectionPreference, Founding, MemberOptions, PeerTimeouts, Peering, ReplicatedDatabase,
    ReplicationError,
};
use coordinode_embed::{Database, DatabaseError};
use coordinode_raft::cluster::nemesis;
use coordinode_raft::read_fence::ReadPreference;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::scope::store_tree;
use coordinode_test_fixtures::alloc_port;

/// The CA the members of these tests are issued their identities by.
static PKI: std::sync::LazyLock<coordinode_test_fixtures::TestPki> =
    std::sync::LazyLock::new(coordinode_test_fixtures::TestPki::new);

const TEST_TIMEOUT: Duration = Duration::from_secs(180);

fn storage(dir: &Path) -> StorageConfig {
    storage_limited(dir, 0)
}

/// [`storage`] with every file of the member under `dir` held to
/// `hard_limit` bytes; `0` for no limit.
fn storage_limited(dir: &Path, hard_limit: u64) -> StorageConfig {
    StorageConfig::with_endpoints(vec![
        EndpointConfig::new("default", dir, Media::Hdd, Durability::Durable, Tier::Warm)
            .with_hard_limit_bytes(hard_limit),
    ])
}

fn addr(port: u16) -> String {
    format!("127.0.0.1:{port}")
}

/// Open member `id` over `dir`, serving its peers on `port`.
async fn open(
    id: u64,
    dir: &Path,
    port: u16,
    founding: Founding,
    preference: ElectionPreference,
) -> Result<ReplicatedDatabase, ReplicationError> {
    open_under(id, dir, port, founding, preference, PKI.context(id)).await
}

/// [`open`] proving the identity and trusting the peers `security` says.
async fn open_under(
    id: u64,
    dir: &Path,
    port: u16,
    founding: Founding,
    preference: ElectionPreference,
    security: Arc<coordinode_embed::replication::SecurityContext>,
) -> Result<ReplicatedDatabase, ReplicationError> {
    open_over(&storage(dir), id, port, founding, preference, security).await
}

/// Open member `id` over the store `storage` describes, serving its peers on
/// `port`.
async fn open_over(
    storage: &StorageConfig,
    id: u64,
    port: u16,
    founding: Founding,
    preference: ElectionPreference,
    security: Arc<coordinode_embed::replication::SecurityContext>,
) -> Result<ReplicatedDatabase, ReplicationError> {
    let mut options = MemberOptions::new(id);
    options.preference = preference;
    options.peering = Some(Peering {
        security,
        advertise: addr(port),
        founding,
        timeouts: PeerTimeouts::default(),
    });
    ReplicatedDatabase::open(storage, options, Some(addr(port).parse().unwrap())).await
}

async fn wait_until(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting: {what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// How many nodes with `label` `db` holds.
fn count(db: &ReplicatedDatabase, label: &str) -> usize {
    db.database()
        .write()
        .execute_cypher(&format!("MATCH (n:{label}) RETURN n"))
        .map(|rows| rows.len())
        .unwrap_or(0)
}

/// A group of members `1..=n` over `dirs`, member 1 forming it and the others
/// joining empty and promoted to voters; `last` stands for election last.
async fn group(
    dirs: &[tempfile::TempDir],
    last: Option<u64>,
) -> (Vec<ReplicatedDatabase>, Vec<u16>) {
    group_limited(dirs, last, 0).await
}

/// [`group`] with every member's files held to `hard_limit` bytes; `0` for
/// no limit.
async fn group_limited(
    dirs: &[tempfile::TempDir],
    last: Option<u64>,
    hard_limit: u64,
) -> (Vec<ReplicatedDatabase>, Vec<u16>) {
    let ports: Vec<u16> = dirs.iter().map(|_| alloc_port()).collect();
    let preference = |id: u64| {
        if last == Some(id) {
            ElectionPreference::Last
        } else {
            ElectionPreference::Ordinary
        }
    };
    let founder = open_over(
        &storage_limited(dirs[0].path(), hard_limit),
        1,
        ports[0],
        Founding::Form { deployment: None },
        preference(1),
        PKI.context(1),
    )
    .await
    .unwrap();
    let enrollment = founder.enrollment(addr(ports[0])).expect("enrollment");
    let mut members = vec![founder];
    for (i, dir) in dirs.iter().enumerate().skip(1) {
        let id = i as u64 + 1;
        // A joiner's open returns once it serves, which the leader's adding
        // it brings about.
        let storage = storage_limited(dir.path(), hard_limit);
        let (joined, added) = tokio::join!(
            open_over(
                &storage,
                id,
                ports[i],
                Founding::Join(enrollment.clone()),
                preference(id),
                PKI.context(id),
            ),
            members[0].add_learner(id, addr(ports[i]), PKI.identity(id)),
        );
        added.unwrap();
        members.push(joined.unwrap());
        members[0].promote(id).await.unwrap();
    }
    (members, ports)
}

/// A member's copy of a unique index was proved when it was built, then lost
/// an entry, and the record of that went with the Raft tree and the
/// member-local journal. The old proof is not believed: after an open cut
/// short before the consensus log started, and after a full one, the value is
/// found and is not taken twice.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_proved_before_the_members_records_were_lost_is_not_believed() {
    use coordinode_core::index::encoding::{encode_tuple, entry_value_prefix};
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let port = alloc_port();
        let form = || Founding::Form { deployment: None };
        let ordinary = ElectionPreference::Ordinary;
        let member = open(1, dir.path(), port, form(), ordinary).await.unwrap();
        for statement in [
            "CREATE UNIQUE INDEX u_email ON :U(email)",
            "CREATE (:U {email: 'a@x'})",
        ] {
            member
                .database()
                .write()
                .execute_cypher(statement)
                .expect(statement);
        }
        {
            let engine = member.member().engine();
            let store = LocalIndexStore::new(engine);
            let id = store.resolve_name("u_email").unwrap().expect("the index");
            let index = store.load_definition(id).unwrap().expect("its definition");
            assert!(
                store
                    .list_qualified_here()
                    .unwrap()
                    .iter()
                    .any(|(generation, _)| *generation == index.generation),
                "the build proved the copy"
            );
            let tuple = encode_tuple(&[Value::String("a@x".into())]).unwrap();
            let keys: Vec<Vec<u8>> = engine
                .prefix_scan(
                    Partition::Idx,
                    &entry_value_prefix(index.generation, &tuple),
                )
                .unwrap()
                .map(|guard| guard.into_inner().unwrap().0.to_vec())
                .collect();
            assert_eq!(keys.len(), 1, "the value's entry");
            for key in keys {
                engine.delete(Partition::Idx, &key).unwrap();
            }
        }
        member.shutdown().await.unwrap();
        std::fs::remove_dir_all(dir.path().join(store_tree(Partition::Raft).dir())).unwrap();
        std::fs::remove_dir_all(dir.path().join("local-journal")).unwrap();

        // The first open after the loss ends before the consensus log starts.
        let cut = coordinode_storage::engine::core::StorageEngine::open(&storage(dir.path()));
        assert!(cut.expect("open over the loss").member_records_lost());

        let member = open(1, dir.path(), port, form(), ordinary).await.unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while !member.is_leader().await {
            assert!(Instant::now() < deadline, "the sole voter leads");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let lookup = "MATCH (u:U {email: 'a@x'}) RETURN u.email AS email";
        let rows = member
            .database()
            .write()
            .execute_cypher(lookup)
            .expect("lookup");
        assert_eq!(rows.len(), 1, "the value is found");
        let taken = member
            .database()
            .write()
            .execute_cypher("CREATE (:U {email: 'a@x'})");
        assert!(
            matches!(&taken, Err(DatabaseError::UniqueViolation { index, .. }) if index == "u_email"),
            "the value is held: {taken:?}"
        );
        assert_eq!(count(&member, "U"), 1);
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Text of `len` bytes no codec shrinks, distinct per `seed`.
fn incompressible_text(seed: u64, len: usize) -> String {
    use std::fmt::Write;
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = String::with_capacity(len + 8);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        write!(&mut out, "{:08x}", state as u32).unwrap();
    }
    out
}

/// Bytes of the files under `path`.
fn file_bytes(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return std::fs::metadata(path).map_or(0, |m| m.len());
    };
    entries.flatten().map(|e| file_bytes(&e.path())).sum()
}

/// Where a member of a full group stands: what it holds of `Full`, its place
/// in the log, its room and what takes it.
async fn standing(member: &ReplicatedDatabase, dir: &Path) -> String {
    let node = member.member().node();
    // What the member has now: any state satisfies the wait. `running` tells
    // a stopped consensus from one that lags or installs a snapshot.
    let raft = node
        .raft()
        .wait(Some(Duration::from_secs(1)))
        .metrics(|_| true, "the member's metrics")
        .await
        .map(|m| {
            format!(
                "running={:?} log through={:?} committed={:?} applied={:?} snapshot={:?} \
                 purged={:?}",
                m.running_state,
                m.last_log_index,
                m.local_committed.map(|id| id.index),
                m.last_applied.map(|id| id.index),
                m.snapshot.map(|id| id.index),
                m.purged.map(|id| id.index),
            )
        });
    let engine = member.member().engine();
    let footprint = engine.footprints().get("default").expect("a limit");
    let mut files: Vec<(String, u64)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (name, file_bytes(&e.path()))
        })
        .collect();
    files.sort_by_key(|(_, bytes)| std::cmp::Reverse(*bytes));
    format!(
        "count={} raft: {raft:?} applied={} snapshots built={} room: charged={} admitted={} \
         client ceiling={} limit={} enforced={}; files: {files:?}",
        label_count(member, "Full"),
        node.applied_index(),
        node.snapshot_builds(),
        footprint.charged(),
        footprint.admitted(),
        footprint.client_ceiling(),
        footprint.limit(),
        footprint.enforced_limit(),
    )
}

/// How every member stands, and whom it takes for the leader.
async fn standing_of_all(members: &[ReplicatedDatabase], dirs: &[tempfile::TempDir]) -> String {
    let mut found = String::new();
    for (member, dir) in members.iter().zip(dirs) {
        let standing = standing(member, dir.path()).await;
        found += &format!("\nknows leader {:?}, {standing}", member.leader());
    }
    found
}

/// Wait until the member at `follower` applied the `accepted` writes. One
/// that does not is described with the leader, and with what the leader
/// knows it to hold.
async fn holds_accepted(
    members: &[ReplicatedDatabase],
    dirs: &[tempfile::TempDir],
    follower: usize,
    accepted: u64,
    phase: &str,
) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while label_count(&members[follower], "Full") != accepted {
        if Instant::now() >= deadline {
            let known: Vec<String> = members[0]
                .member()
                .node()
                .replication_status()
                .into_iter()
                .flatten()
                .map(|s| {
                    format!(
                        "{}: matched={:?} lag={} heard {:?} ms ago",
                        s.node_id, s.matched_index, s.lag_entries, s.last_heartbeat_ago_ms
                    )
                })
                .collect();
            panic!(
                "{phase}, member {} does not hold the {accepted} accepted writes\n\
                 member: {}\nleader: {}\nas the leader knows them: {known:?}",
                follower + 1,
                standing(&members[follower], dirs[follower].path()).await,
                standing(&members[0], dirs[0].path()).await,
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// What the smallest supported limit leaves client writes.
const MIN_LEAVES_CLIENTS: u64 = coordinode_storage::engine::config::MIN_HARD_LIMIT_BYTES
    - coordinode_storage::engine::footprint::OVER_LIMIT_ALLOWANCE;

/// A group whose members' files are held to a hard limit refuses writes
/// once the limit is reached, typed, with its consensus running; under a
/// limit lowered below what the members hold, every write is refused
/// through the leader and through a follower alike, nothing is deleted, and
/// every member keeps answering reads: from the leader, from a follower's
/// own copy, and at read concern majority. A raised limit admits writes at
/// once.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_group_refuses_writes_and_keeps_serving_reads() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;
    // Twice the smallest supported limit, so the members can be lowered to
    // the minimum below what they hold.
    const LIMIT: u64 = 2 * coordinode_storage::engine::config::MIN_HARD_LIMIT_BYTES;
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group_limited(&dirs, None, LIMIT).await;
        followers_reach_the_leader(&members).await;

        // A refusal starts the reclaim of the log, so a limit lowered below
        // what a member holds with its log keeps nothing full: the next write
        // may find the room the first one's refusal gave back. The leader
        // decides every write below, so a file nothing reclaims stands on
        // its endpoint through all of them: larger alone than what the
        // lowered limit leaves client writes. It is there before the group
        // fills, as how much of a full member is reclaimed is not fixed.
        let leader = members[0].member().engine();
        let scratch = dirs[0].path().join("scratch");
        let kept = leader.footprints().file(&scratch).expect("a limit");
        kept.grow_to(MIN_LEAVES_CLIENTS + 4096)
            .expect("room for the file in an empty group");

        let mut accepted = 0i64;
        let mut refused = None;
        for key in 0..1024u64 {
            let statement = format!(
                "CREATE (:Full {{key: {key}, payload: '{}'}})",
                incompressible_text(key, 32 * 1024)
            );
            match members[0].execute(Statement::new(&statement)).await {
                Ok(_) => accepted += 1,
                Err(e) => {
                    refused = Some(e);
                    break;
                }
            }
        }
        let refused = refused.expect("the group never refused a write past its limit");
        if !matches!(refused, DatabaseError::CapacityExhausted { .. }) {
            let found = standing_of_all(&members, &dirs).await;
            panic!("the refusal is typed, the leader's consensus untouched: {refused:?}{found}");
        }
        assert!(accepted > 0, "the group took writes before it filled");
        // Every member holds what was accepted before the limit drops: a
        // follower's log is held to the limit too, so one still behind when
        // it falls below what it holds stays behind, as a full member should.
        for follower in 1..members.len() {
            let phase = "before the limit is lowered";
            holds_accepted(&members, &dirs, follower, accepted as u64, phase).await;
        }

        for member in &members {
            member
                .database()
                .read()
                .set_hard_limit(
                    "default",
                    coordinode_storage::engine::config::MIN_HARD_LIMIT_BYTES,
                    None,
                )
                .expect("lower the limit");
        }
        let ceiling = leader
            .footprints()
            .get("default")
            .expect("a limit")
            .client_ceiling();
        assert!(
            kept.bytes() > ceiling,
            "the scenario needs a lasting shortage: kept {}, client ceiling {ceiling}",
            kept.bytes()
        );
        for (member, path) in [(&members[0], "the leader"), (&members[1], "a follower")] {
            let refused = member
                .execute(Statement::new("CREATE (:Full {key: -1})"))
                .await;
            assert!(
                matches!(refused, Err(DatabaseError::CapacityExhausted { .. })),
                "a write through {path} is refused, typed: {refused:?}"
            );
        }

        let rows = |answer: Routed<RoutedAnswer>| match answer.value.rows.as_slice() {
            [row] => match row.as_slice() {
                [Value::Int(n)] => *n,
                other => panic!("count row {other:?}"),
            },
            other => panic!("count rows {other:?}"),
        };
        let count_query = "MATCH (n:Full) RETURN count(n) AS n";
        let from_leader = members[0]
            .execute(Statement::new(count_query))
            .await
            .expect("the leader answers a read when full");
        assert_eq!(rows(from_leader), accepted);
        for (follower, concern) in [(1, None), (2, Some(ReadConcernLevel::Majority))] {
            let phase = "under the lowered limit";
            holds_accepted(&members, &dirs, follower, accepted as u64, phase).await;
            let answer = members[follower]
                .execute(Statement {
                    requested: Requested {
                        read_concern: concern,
                        read_preference: Some(ReadPreference::Nearest),
                        ..Requested::default()
                    },
                    ..Statement::new(count_query)
                })
                .await
                .expect("a full follower answers a read from its own copy");
            assert_eq!(answer.forwarded_to, None, "served by the follower");
            assert_eq!(rows(answer), accepted);
        }

        // A raised limit admits writes again, at once, with nothing lost and
        // with the file still there.
        for member in &members {
            member
                .database()
                .read()
                .set_hard_limit("default", 2 * LIMIT, None)
                .expect("raise the limit");
        }
        if let Err(refused) = members[0]
            .execute(Statement::new("CREATE (:Full {key: 2000000})"))
            .await
        {
            let found = standing_of_all(&members, &dirs).await;
            panic!("a raised limit admits writes: {refused:?}{found}");
        }
        let after = members[0]
            .execute(Statement::new(count_query))
            .await
            .expect("read after the limit was raised");
        assert_eq!(rows(after), accepted + 1);

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A store written by the embedded library without replication opens as the
/// member a group is formed around, and what it held reaches a member that
/// joins it empty: growth on the same directory, no export or import. Its
/// columnar tables come under the trees they had, the one without a row
/// included, and take rows from the group. A member that holds data of its own
/// is refused as a joiner.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_written_without_replication_grows_into_a_group_in_place() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let trees = {
            let mut alone = Database::open(dirs[0].path()).unwrap();
            for statement in [
                "CREATE (:Before {k: 1}), (:Before {k: 2})",
                "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
                "CREATE TABLE Quote (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
                "CREATE (:Trade {id: 1, qty: 10}), (:Trade {id: 2, qty: 11})",
            ] {
                alone.execute_cypher(statement).expect(statement);
            }
            ["Trade", "Quote"].map(|table| alone.engine().table_tree_id(table).unwrap())
        };
        // The third directory holds data of its own.
        {
            let mut other = Database::open(dirs[2].path()).unwrap();
            other.execute_cypher("CREATE (:Elsewhere {k: 1})").unwrap();
        }

        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let founder = open(
            1,
            dirs[0].path(),
            p1,
            Founding::Form { deployment: None },
            ElectionPreference::Ordinary,
        )
        .await
        .unwrap();
        assert_eq!(count(&founder, "Before"), 2, "the store keeps its data");
        assert_eq!(quantities(&founder, "Trade"), [10, 11]);
        assert!(quantities(&founder, "Quote").is_empty());
        let enrollment = founder.enrollment(addr(p1)).expect("enrollment");

        let (joiner, added) = tokio::join!(
            open(
                2,
                dirs[1].path(),
                p2,
                Founding::Join(enrollment.clone()),
                ElectionPreference::Ordinary,
            ),
            founder.add_learner(2, addr(p2), PKI.identity(2)),
        );
        added.unwrap();
        let joiner = joiner.unwrap();
        founder.promote(2).await.unwrap();
        wait_until("the joiner holds the founder's data", || {
            count(&joiner, "Before") == 2
        })
        .await;

        founder
            .database()
            .write()
            .execute_cypher("CREATE (:After {k: 1})")
            .unwrap();
        wait_until("a write after the growth reaches the joiner", || {
            count(&joiner, "After") == 1
        })
        .await;
        founder
            .database()
            .write()
            .execute_cypher("CREATE (:Quote {id: 7, qty: 70})")
            .unwrap();
        applied_as(&joiner, &founder).await;
        for member in [&founder, &joiner] {
            assert_eq!(quantities(member, "Trade"), [10, 11]);
            assert_eq!(quantities(member, "Quote"), [70]);
            let engine = member.member().engine();
            let held = ["Trade", "Quote"].map(|table| engine.table_tree_id(table).unwrap());
            assert_eq!(held, trees, "the trees they had before the growth");
        }

        let refused = open(
            3,
            dirs[2].path(),
            p3,
            Founding::Join(enrollment),
            ElectionPreference::Ordinary,
        )
        .await;
        assert!(
            matches!(refused, Err(ReplicationError::Consensus(_))),
            "a joiner holding data is refused, got {:?}",
            refused.as_ref().err()
        );

        joiner.shutdown().await.unwrap();
        founder.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member that is not the leader never applies a caller's write, whatever
/// the write concern: a w:0 write on a follower is refused naming the leader
/// and lands on no member.
#[tokio::test(flavor = "multi_thread")]
async fn a_fire_and_forget_write_on_a_follower_lands_nowhere() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        wait_until("member 2 knows the leader", || {
            members[1].leader() == Some(1)
        })
        .await;

        for concern in [WriteConcern::w0(), WriteConcern::majority()] {
            let mut follower = members[1].database().write();
            follower.set_write_concern(concern);
            let refused = follower.execute_cypher("CREATE (:Stray {k: 1})");
            // A statement is refused by its executor, a transaction's commit
            // by the database: either names the leader.
            assert!(
                matches!(
                    refused,
                    Err(DatabaseError::NotLeader { leader_id: Some(1) })
                ),
                "{concern} on a follower is refused naming the leader, got {:?}",
                refused.as_ref().err()
            );
        }
        // Any entry would have reached both members by now.
        members[0]
            .database()
            .write()
            .execute_cypher("CREATE (:Marker {k: 1})")
            .unwrap();
        wait_until("the marker reaches the follower", || {
            count(&members[1], "Marker") == 1
        })
        .await;
        for m in &members {
            assert_eq!(count(m, "Stray"), 0, "no member holds the refused write");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The host hands leadership to a named member, as a laptop about to sleep
/// would; the call returns once that member leads and serves writes, and the
/// leadership stream reports the change.
#[tokio::test(flavor = "multi_thread")]
async fn leadership_moves_to_a_named_member_and_the_stream_reports_it() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        let mut changes = members[1].leadership();
        let first = changes.next().await;
        assert_eq!(
            first.leader,
            Some(1),
            "the stream starts at the current leader"
        );

        members[0].transfer_leadership(2).await.unwrap();
        let moved = changes.next().await;
        assert_eq!(moved.leader, Some(2));
        assert!(moved.term > first.term);
        assert!(members[1].is_leader().await);
        members[1]
            .database()
            .write()
            .execute_cypher("CREATE (:OnTheNewLeader {k: 1})")
            .unwrap();

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// An open transaction belongs to the lead it was begun in. A follower opens
/// none and names the leader instead; once the lead moves, the old leader
/// drops its transaction and neither it nor the new leader knows it any
/// more, nothing of it lands anywhere, and only the new leader opens
/// transactions.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_ends_with_the_lead_it_was_begun_in() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        wait_until("member 2 knows the leader", || {
            members[1].leader() == Some(1)
        })
        .await;
        wait_until("member 2 refuses BEGIN naming the leader", || {
            matches!(
                members[1].database().read().begin_transaction(),
                Err(DatabaseError::NotLeader { leader_id: Some(1) })
            )
        })
        .await;

        let handle = {
            let leader = members[0].database().read();
            let handle = leader.begin_transaction().expect("the leader begins");
            leader
                .execute_in_transaction(handle, "CREATE (:OldLead {k: 1})", None)
                .expect("statement");
            handle
        };

        members[0].transfer_leadership(2).await.unwrap();
        // The tenure follows the leadership asynchronously; until it moves a
        // statement still runs on the context.
        wait_until("the old leader drops its transaction", || {
            matches!(
                members[0].database().read().execute_in_transaction(
                    handle,
                    "RETURN 1 AS one",
                    None
                ),
                Err(DatabaseError::UnknownTransaction(_))
            )
        })
        .await;
        assert!(matches!(
            members[0].database().read().commit_transaction(handle),
            Err(DatabaseError::UnknownTransaction(h)) if h == handle
        ));
        assert!(
            matches!(
                members[1].database().read().commit_transaction(handle),
                Err(DatabaseError::UnknownTransaction(h)) if h == handle
            ),
            "the new leader never held it"
        );
        assert!(matches!(
            members[0].database().read().begin_transaction(),
            Err(DatabaseError::NotLeader { leader_id: Some(2) })
        ));

        {
            let new_leader = members[1].database().read();
            let fresh = new_leader
                .begin_transaction()
                .expect("the new leader begins");
            new_leader
                .execute_in_transaction(fresh, "CREATE (:NewLead {k: 1})", None)
                .expect("statement");
            new_leader.commit_transaction(fresh).expect("commit");
        }
        wait_until("the new leader's write reaches member 1", || {
            count(&members[0], "NewLead") == 1
        })
        .await;
        for m in &members {
            assert_eq!(
                count(m, "OldLead"),
                0,
                "the aborted transaction applied nothing"
            );
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A leader cut off from its group is replaced, the group keeps taking
/// writes, and the old leader returns as a follower holding what was written
/// without it. A follower stopped and reopened on its directory catches up.
#[tokio::test(flavor = "multi_thread")]
async fn a_group_fails_over_and_its_members_rejoin() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (mut members, ports) = group(&dirs, None).await;
        members[0]
            .database()
            .write()
            .execute_cypher("CREATE (:Before {k: 1})")
            .unwrap();

        nemesis::isolate(1, &[2, 3]);
        wait_until("another member leads", || {
            matches!(members[1].leader(), Some(2 | 3))
        })
        .await;
        let new = (members[1].leader().unwrap() - 1) as usize;
        members[new]
            .database()
            .write()
            .execute_cypher("CREATE (:During {k: 1})")
            .unwrap();
        nemesis::heal();
        wait_until("the old leader holds the write made without it", || {
            count(&members[0], "During") == 1
        })
        .await;
        assert_ne!(members[0].leader(), Some(1), "it returns as a follower");

        // A follower stops, misses a write, and is reopened on its directory.
        let follower = (0..3).find(|&i| i != new).unwrap();
        let stopped = members.remove(follower);
        stopped.shutdown().await.unwrap();
        let leader = members
            .iter()
            .find(|m| m.leader() == Some(m.node_id()))
            .expect("a leader");
        leader
            .database()
            .write()
            .execute_cypher("CREATE (:Missed {k: 1})")
            .unwrap();
        let id = follower as u64 + 1;
        let founding = if id == 1 {
            Founding::Form { deployment: None }
        } else {
            Founding::Join(
                leader
                    .enrollment(addr(ports[(leader.node_id() - 1) as usize]))
                    .unwrap(),
            )
        };
        let reopened = open(
            id,
            dirs[follower].path(),
            ports[follower],
            founding,
            ElectionPreference::Ordinary,
        )
        .await
        .unwrap();
        wait_until("the reopened member catches up", || {
            count(&reopened, "Missed") == 1
        })
        .await;

        reopened.shutdown().await.unwrap();
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The quantities in the columnar table `table` as `member` holds it, which has
/// the table declared and its tree there, in order.
fn quantities(member: &ReplicatedDatabase, table: &str) -> Vec<i64> {
    let engine = member.member().engine();
    let tree = engine.table_tree_id(table).expect("the tree's id");
    assert!(
        engine.columnar_table_tree(&tree).is_some(),
        "member {} has no tree for {table}",
        member.node_id()
    );
    let rows = member
        .database()
        .write()
        .execute_cypher(&format!("MATCH (t:{table}) RETURN t.qty AS qty"))
        .expect("read the table");
    let mut held: Vec<i64> = rows
        .iter()
        .map(|row| match row.get("qty") {
            Some(Value::Int(qty)) => *qty,
            other => panic!("a quantity: {other:?}"),
        })
        .collect();
    held.sort_unstable();
    held
}

/// Wait until `member` has applied what `of` has, and until a read on either
/// sees all of it: a read with no bound of its own takes the view the group's
/// log closed, which reaches a member after the entries do, the one that
/// wrote them included.
async fn applied_as(member: &ReplicatedDatabase, of: &ReplicatedDatabase) {
    let through = of.member().node().applied_index();
    let receipt = of.database().read().causal_receipt();
    wait_until("the member applies the leader's entries", || {
        member.member().node().applied_index() >= through
    })
    .await;
    for reader in [member, of] {
        let engine = reader.member().engine();
        let whole = engine
            .pending_commits()
            .whole_above(receipt, engine.view_scope());
        let served = tokio::time::timeout(Duration::from_secs(30), whole).await;
        assert!(
            served.is_ok(),
            "member {} serves {:?}, not {receipt}",
            reader.node_id(),
            engine.settled_view()
        );
    }
}

/// A columnar table dropped and declared again in commits of its own is a new
/// table on every member: empty on the one that only applied the commits,
/// taking its first row there once that member leads, and the same for a
/// member that got it, and an empty table beside it, by a snapshot, reopened
/// included. Bug prevented: the applying member had no tree for a table
/// without rows.
#[tokio::test(flavor = "multi_thread")]
async fn a_columnar_table_made_again_is_a_new_one_on_every_member() {
    const DECLARED: &str = "(id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (mut members, ports) = group(&dirs[..2], None).await;
        let run = |member: &ReplicatedDatabase, statement: &str| {
            let done = member.database().write().execute_cypher(statement);
            done.unwrap_or_else(|e| panic!("{statement}: {e}"));
        };
        run(&members[0], &format!("CREATE TABLE Trade {DECLARED}"));
        run(
            &members[0],
            "CREATE (:Trade {id: 1, qty: 10}), (:Trade {id: 2, qty: 11})",
        );
        applied_as(&members[1], &members[0]).await;
        assert_eq!(quantities(&members[1], "Trade"), [10, 11]);

        run(&members[0], "DROP TABLE Trade");
        run(&members[0], &format!("CREATE TABLE Trade {DECLARED}"));
        run(&members[0], &format!("CREATE TABLE Quote {DECLARED}"));
        applied_as(&members[1], &members[0]).await;
        for member in &members {
            assert!(quantities(member, "Trade").is_empty(), "a new table");
            assert!(quantities(member, "Quote").is_empty());
        }

        members[0].transfer_leadership(2).await.unwrap();
        run(&members[1], "CREATE (:Trade {id: 1, qty: 20})");
        applied_as(&members[0], &members[1]).await;
        for member in &members {
            assert_eq!(quantities(member, "Trade"), [20]);
        }

        // The log's beginning goes, so the next member starts from a snapshot.
        let through = members[1].member().node().applied_index();
        let raft = Arc::clone(members[1].member().node().raft());
        let patience = Some(Duration::from_secs(30));
        members[1].member().node().checkpoint().await.unwrap();
        let built = raft
            .wait(patience)
            .metrics(
                |m| m.snapshot.is_some_and(|id| id.index >= through),
                "a snapshot of the tables",
            )
            .await
            .unwrap();
        let covered = built.snapshot.expect("built").index;
        raft.trigger().purge_log(covered).await.unwrap();
        raft.wait(patience)
            .metrics(
                |m| m.purged.is_some_and(|id| id.index >= covered),
                "the log through the snapshot is given back",
            )
            .await
            .unwrap();
        let join = || {
            let at = addr(ports[1]);
            Founding::Join(members[1].enrollment(at).expect("enrollment"))
        };
        let port = alloc_port();
        let ordinary = ElectionPreference::Ordinary;
        let (joined, added) = tokio::join!(
            open(3, dirs[2].path(), port, join(), ordinary),
            members[1].add_learner(3, addr(port), PKI.identity(3)),
        );
        added.unwrap();
        let joined = joined.unwrap();
        applied_as(&joined, &members[1]).await;
        assert_eq!(quantities(&joined, "Trade"), [20]);
        assert!(quantities(&joined, "Quote").is_empty());

        joined.shutdown().await.unwrap();
        run(&members[1], "CREATE (:Quote {id: 7, qty: 70})");
        let joined = open(3, dirs[2].path(), port, join(), ordinary)
            .await
            .unwrap();
        applied_as(&joined, &members[1]).await;
        assert_eq!(quantities(&joined, "Trade"), [20]);
        assert_eq!(quantities(&joined, "Quote"), [70]);

        members.push(joined);
        for member in members.into_iter().rev() {
            member.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Every file under `dir` with its bytes, sorted by path.
fn listing(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in std::fs::read_dir(&at).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                all.push((path, bytes));
            }
        }
    }
    all.sort();
    all
}

/// A member that lost every copy of its vote does not open through the host
/// entry point: the open fails with the typed refusal.
/// The leader replaces it through the handle with a new member under a new
/// node id on its own directory; a repeated call changes nothing, the old
/// identity cannot come back, and the old member's directory stays as it
/// was for whoever inspects it.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_without_its_vote_is_refused_and_replaced_through_the_handle() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (mut members, ports) = group(&dirs, None).await;
        members[0]
            .database()
            .write()
            .execute_cypher("CREATE (:Before {k: 1})")
            .unwrap();
        wait_until("member 3 holds the write", || {
            count(&members[2], "Before") == 1
        })
        .await;

        let lost = members.remove(2);
        lost.shutdown().await.unwrap();
        let dir = dirs[2].path();
        std::fs::remove_dir_all(dir.join(store_tree(Partition::Raft).dir())).unwrap();
        std::fs::remove_dir_all(dir.join("local-journal")).unwrap();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("consensus-vote"))
            {
                std::fs::remove_file(path).unwrap();
            }
        }
        let leader = &members[0];
        let refused = open(
            3,
            dir,
            ports[2],
            Founding::Join(leader.enrollment(addr(ports[0])).unwrap()),
            ElectionPreference::Ordinary,
        )
        .await;
        assert!(
            matches!(
                refused,
                Err(ReplicationError::Consensus(
                    coordinode_raft::cluster::RaftNodeError::PromiseUnqualified(_)
                ))
            ),
            "a member whose vote no copy proves must not open: {:?}",
            refused.err()
        );
        // The store as the refusal left it (its trees opened, so their
        // manifests were rewritten): nothing after this may touch it.
        let damaged = listing(dir);

        let new_dir = tempfile::tempdir().unwrap();
        let new_port = alloc_port();
        // The same identity is never let back.
        let same = leader.replace(3, 3, addr(ports[2]), PKI.identity(3)).await;
        assert!(
            matches!(same, Err(ReplicationError::Consensus(_))),
            "a member is not replaced by itself: {same:?}"
        );
        // The replacement's open returns once it serves, which the
        // replacement brings about.
        let (replacement, replaced) = tokio::join!(
            open(
                4,
                new_dir.path(),
                new_port,
                Founding::Join(leader.enrollment(addr(ports[0])).unwrap()),
                ElectionPreference::Ordinary,
            ),
            leader.replace(3, 4, addr(new_port), PKI.identity(4)),
        );
        replaced.expect("the replacement completes");
        let replacement = replacement.unwrap();
        leader
            .replace(3, 4, addr(new_port), PKI.identity(4))
            .await
            .expect("a repeated replacement changes nothing");
        wait_until("member 4 holds the history", || {
            count(&replacement, "Before") == 1
        })
        .await;
        leader
            .database()
            .write()
            .execute_cypher("CREATE (:After {k: 1})")
            .unwrap();
        wait_until("member 4 takes new writes", || {
            count(&replacement, "After") == 1
        })
        .await;
        let back = leader.add_learner(3, addr(ports[2]), PKI.identity(3)).await;
        assert!(
            matches!(back, Err(ReplicationError::Consensus(_))),
            "the old identity is retired: {back:?}"
        );
        assert!(
            listing(dir) == damaged,
            "the replacement left the old directory as it was"
        );

        replacement.shutdown().await.unwrap();
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A bound write's outcome survives the replacement of a member: after a
/// member that lost its vote is replaced, the new member, holding only the
/// history it received, leads, reports the commit made before the
/// replacement, answers a retry without running it and excludes a number
/// handed out but never used; every member left reports the same outcomes
/// and the write took effect once.
#[tokio::test(flavor = "multi_thread")]
async fn an_operation_keeps_its_outcome_across_a_replacement() {
    use coordinode_embed::db::StatementOptions;
    use coordinode_embed::operation::{IssuerId, OperationDescriptor, OperationOutcome, Resolve};

    fn run(db: &Database, op: &OperationDescriptor) -> Result<(), DatabaseError> {
        db.execute_cypher_shared_with(
            "CREATE (:Bound {k: 1})",
            None,
            None,
            &StatementOptions {
                operation: Some(*op),
                ..StatementOptions::default()
            },
        )
        .map(drop)
    }

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (mut members, ports) = group(&dirs, None).await;
        let (done, unused) = {
            let leader = members[0].database().write();
            let issuer = leader.enroll_issuer(IssuerId([0x18; 16])).unwrap();
            let done = issuer.next().unwrap();
            let unused = issuer.next().unwrap();
            run(&leader, &done).unwrap();
            (done, unused)
        };
        wait_until("member 3 holds the write", || {
            count(&members[2], "Bound") == 1
        })
        .await;

        // Member 3 loses every copy of its vote and is replaced by member 4.
        let lost = members.remove(2);
        lost.shutdown().await.unwrap();
        let dir = dirs[2].path();
        std::fs::remove_dir_all(dir.join(store_tree(Partition::Raft).dir())).unwrap();
        std::fs::remove_dir_all(dir.join("local-journal")).unwrap();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("consensus-vote"))
            {
                std::fs::remove_file(path).unwrap();
            }
        }
        let new_dir = tempfile::tempdir().unwrap();
        let new_port = alloc_port();
        // The replacement's open returns once it serves, which the
        // replacement brings about.
        let (replacement, replaced) = tokio::join!(
            open(
                4,
                new_dir.path(),
                new_port,
                Founding::Join(members[0].enrollment(addr(ports[0])).unwrap()),
                ElectionPreference::Ordinary,
            ),
            members[0].replace(3, 4, addr(new_port), PKI.identity(4)),
        );
        replaced.expect("the replacement completes");
        members.push(replacement.unwrap());

        // The new member leads and answers from the history it received.
        members[0].transfer_leadership(4).await.unwrap();
        assert!(members[2].is_leader().await, "member 4 leads");
        {
            let new_leader = members[2].database().write();
            assert!(matches!(
                new_leader
                    .resolve_operation(&done, Resolve::Lookup)
                    .unwrap(),
                OperationOutcome::Committed { .. }
            ));
            assert!(matches!(
                run(&new_leader, &done),
                Err(DatabaseError::OperationSettled {
                    outcome: OperationOutcome::Committed { .. },
                    intent_differs: false,
                    ..
                })
            ));
            assert_eq!(
                new_leader
                    .resolve_operation(&unused, Resolve::Exclude)
                    .unwrap(),
                OperationOutcome::Aborted
            );
            assert!(matches!(
                run(&new_leader, &unused),
                Err(DatabaseError::OperationSettled {
                    outcome: OperationOutcome::Aborted,
                    ..
                })
            ));
        }

        for m in &members {
            wait_until("every member holds the exclusion", || {
                m.database()
                    .write()
                    .resolve_operation(&unused, Resolve::Lookup)
                    .is_ok_and(|o| o == OperationOutcome::Aborted)
            })
            .await;
            assert!(matches!(
                m.database()
                    .write()
                    .resolve_operation(&done, Resolve::Lookup)
                    .unwrap(),
                OperationOutcome::Committed { .. }
            ));
            assert_eq!(count(m, "Bound"), 1, "the write took effect once");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A dump in `format` of a database holding two `:U` nodes under a unique
/// index and an edge with a property between them.
fn dump(format: BackupFormat) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(dir.path()).unwrap();
    source
        .execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .unwrap();
    source
        .execute_cypher("CREATE (:U {email: 'a@x'})-[:KNOWS {since: 1}]->(:U {email: 'b@x'})")
        .unwrap();
    let interner = source.interner().unwrap();
    let snapshot = source.engine().snapshot();
    let mut buf = Vec::new();
    match format {
        BackupFormat::Json => {
            export::export_json(source.engine(), &interner, 1, &snapshot, &mut buf)
        }
        _ => export::export_binary(source.engine(), &interner, 1, &snapshot, &mut buf),
    }
    .unwrap();
    buf
}

/// The index entries `db` holds.
fn index_entries(db: &ReplicatedDatabase) -> usize {
    db.member()
        .engine()
        .prefix_scan(Partition::Idx, b"")
        .unwrap()
        .count()
}

/// A restore on a follower is refused naming the leader and writes nothing;
/// on the leader it reaches every member: the records, the edge and the
/// entries of the index built over them, so a member that leads later
/// enforces the index over the restored values.
#[tokio::test(flavor = "multi_thread")]
async fn a_restore_reaches_every_member_and_is_refused_on_a_follower() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        for format in [BackupFormat::Binary, BackupFormat::Json] {
            let dump = dump(format);
            let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
            let (members, _ports) = group(&dirs, None).await;
            wait_until("member 2 knows the leader", || {
                members[1].leader() == Some(1)
            })
            .await;

            let refused =
                members[1]
                    .database()
                    .write()
                    .restore(format, &dump, &RestoreOptions::default());
            assert!(
                matches!(refused, Err(RestoreError::NotLeader { leader_id: Some(1) })),
                "{format:?}: a restore on a follower is refused naming the leader, got {:?}",
                refused.as_ref().err()
            );

            members[0]
                .database()
                .write()
                .restore(format, &dump, &RestoreOptions::default())
                .unwrap_or_else(|e| panic!("{format:?}: restore on the leader: {e}"));
            let edges = |db: &ReplicatedDatabase| {
                db.database()
                    .write()
                    .execute_cypher("MATCH (:U)-[r:KNOWS]->(:U) RETURN r.since")
                    .map(|rows| rows.len())
                    .unwrap_or(0)
            };
            wait_until("the restored graph reaches the follower", || {
                count(&members[1], "U") == 2 && edges(&members[1]) == 1
            })
            .await;
            let held = index_entries(&members[0]);
            assert!(held > 0, "{format:?}: the leader holds index entries");
            wait_until("the index entries reach the follower", || {
                index_entries(&members[1]) == held
            })
            .await;

            members[0].transfer_leadership(2).await.unwrap();
            let duplicate = members[1]
                .database()
                .write()
                .execute_cypher("CREATE (:U {email: 'b@x'})");
            assert!(
                duplicate.is_err(),
                "{format:?}: the new leader's index holds a restored value"
            );

            for m in members.into_iter().rev() {
                m.shutdown().await.unwrap();
            }
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member that stands last does not win an election while another member
/// can. When the only other live member lags, it wins (it holds the most
/// complete log), replicates to the lagging member, and hands leadership to
/// it once it has caught up.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_stands_last_leads_only_when_no_other_can() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, Some(3)).await;

        // The leader goes away: of the two left, the ordinary one wins.
        nemesis::isolate(1, &[2, 3]);
        wait_until("a new leader", || {
            members[1].leader().is_some_and(|l| l != 1)
        })
        .await;
        assert_eq!(members[1].leader(), Some(2), "the ordinary member wins");
        nemesis::heal();
        wait_until("member 1 follows 2", || members[0].leader() == Some(2)).await;

        // Member 1 falls behind while 2 and 3 commit without it.
        nemesis::isolate(1, &[2, 3]);
        for k in 0..5 {
            members[1]
                .database()
                .write()
                .execute_cypher(&format!("CREATE (:Missed {{k: {k}}})"))
                .unwrap();
        }
        // Then the leader goes away and 1 returns: 1 cannot win with its
        // shorter log, so 3 stands at last and wins.
        let mut seen_by_3 = members[2].leadership();
        nemesis::heal();
        nemesis::isolate(2, &[1, 3]);
        let mut three_led = false;
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            let change = tokio::time::timeout(
                deadline.saturating_duration_since(Instant::now()),
                seen_by_3.next(),
            )
            .await
            .expect("leadership settles on member 1");
            three_led |= change.leader == Some(3);
            if change.leader == Some(1) {
                break;
            }
        }
        assert!(three_led, "member 3 led while member 1 lagged");
        wait_until("member 1 holds every write", || {
            count(&members[0], "Missed") == 5
        })
        .await;
        nemesis::heal();

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// Growing a standalone store into a group keeps its operations: the group
/// keeps the store's domain, so a descriptor issued before the growth still
/// resolves, its retry runs nothing, an unused number of the same open
/// incarnation still writes once, and a member that joins holds the same
/// outcomes.
#[tokio::test(flavor = "multi_thread")]
async fn descriptors_issued_standalone_stay_valid_in_the_grown_group() {
    use coordinode_embed::db::StatementOptions;
    use coordinode_embed::operation::{IssuerId, OperationDescriptor, OperationOutcome, Resolve};

    fn run(db: &Database, op: &OperationDescriptor, query: &str) -> Result<(), DatabaseError> {
        db.execute_cypher_shared_with(
            query,
            None,
            None,
            &StatementOptions {
                operation: Some(*op),
                ..StatementOptions::default()
            },
        )
        .map(drop)
    }

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (done, later) = {
            let alone = Database::open(dirs[0].path()).unwrap();
            let issuer = alone.enroll_issuer(IssuerId([0x29; 16])).unwrap();
            let done = issuer.next().unwrap();
            let later = issuer.next().unwrap();
            run(&alone, &done, "CREATE (:Early {k: 1})").unwrap();
            (done, later)
        };

        let (p1, p2) = (alloc_port(), alloc_port());
        let founder = open(
            1,
            dirs[0].path(),
            p1,
            Founding::Form { deployment: None },
            ElectionPreference::Ordinary,
        )
        .await
        .unwrap();
        let enrollment = founder.enrollment(addr(p1)).expect("enrollment");
        let (joiner, added) = tokio::join!(
            open(
                2,
                dirs[1].path(),
                p2,
                Founding::Join(enrollment),
                ElectionPreference::Ordinary,
            ),
            founder.add_learner(2, addr(p2), PKI.identity(2)),
        );
        added.unwrap();
        let joiner = joiner.unwrap();
        founder.promote(2).await.unwrap();

        {
            let leader = founder.database().write();
            assert!(matches!(
                leader.resolve_operation(&done, Resolve::Lookup).unwrap(),
                OperationOutcome::Committed { .. }
            ));
            assert!(matches!(
                run(&leader, &done, "CREATE (:Early {k: 1})"),
                Err(DatabaseError::OperationSettled { .. })
            ));
            run(&leader, &later, "CREATE (:Later {k: 1})").unwrap();
        }
        wait_until("the joiner holds the later write", || {
            count(&joiner, "Later") == 1
        })
        .await;
        for m in [&founder, &joiner] {
            let db = m.database().write();
            for op in [&done, &later] {
                assert!(matches!(
                    db.resolve_operation(op, Resolve::Lookup).unwrap(),
                    OperationOutcome::Committed { .. }
                ));
            }
            drop(db);
            assert_eq!(count(m, "Early"), 1);
        }

        joiner.shutdown().await.unwrap();
        founder.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A host's append-only journal writer, as a host retries it: each entry is
/// one record written in an interactive transaction under the entry's
/// operation. A commit that fails or goes unanswered is never written again
/// blindly: the writer resolves the same operation at whoever leads, and
/// writes the entry again, under a new number, only once the first is proven
/// never to take effect. Driven through the faults that leave a commit's
/// outcome unknown (its leader cut off mid-commit, a lost reply, a change of
/// leader before the retry), every entry is in the history exactly once.
#[tokio::test(flavor = "multi_thread")]
async fn a_journal_writer_resolves_an_unknown_commit_instead_of_writing_again() {
    use coordinode_embed::operation::{
        IssuerId, OperationDescriptor, OperationIssuer, OperationOutcome, Resolve,
    };

    /// Write entry `k` under `op` at `member`: begin, create, commit.
    fn write(
        member: &ReplicatedDatabase,
        k: i64,
        op: &OperationDescriptor,
    ) -> Result<(), DatabaseError> {
        let db = member.database().write();
        let txn = db.begin_transaction()?;
        db.execute_in_transaction(txn, &format!("CREATE (:Entry {{k: {k}}})"), None)?;
        db.commit_transaction_as(txn, op).map(drop)
    }

    /// The member that leads now, once one does.
    async fn leading(members: &[ReplicatedDatabase]) -> &ReplicatedDatabase {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(m) = members.iter().find(|m| m.leader() == Some(m.node_id())) {
                return m;
            }
            assert!(Instant::now() < deadline, "no member leads");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// The writer's retry after a failed commit of entry `k` under `op`:
    /// resolve the operation at the leader; write again under a new number
    /// only when it is proven aborted.
    async fn recover(
        members: &[ReplicatedDatabase],
        issuer: &OperationIssuer,
        k: i64,
        op: OperationDescriptor,
    ) {
        let mut op = op;
        loop {
            let leader = leading(members).await;
            let resolved = leader
                .database()
                .write()
                .resolve_operation(&op, Resolve::Exclude);
            match resolved {
                Ok(OperationOutcome::Committed { .. }) => return,
                Ok(OperationOutcome::Aborted) => {
                    op = issuer.next().unwrap();
                    match write(leader, k, &op) {
                        Ok(()) => return,
                        // Lost to a change of leader: resolve that one too.
                        Err(_) => continue,
                    }
                }
                Ok(other) => panic!("an exclusion answers finally, got {other:?}"),
                // The leader moved under the call: ask the next one.
                Err(_) => tokio::time::sleep(Duration::from_millis(50)).await,
            }
        }
    }

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        let issuer = members[0]
            .database()
            .write()
            .enroll_issuer(IssuerId([0x6a; 16]))
            .unwrap();
        // A bounded wait, so a commit its leader cannot get acknowledged
        // fails instead of hanging; the write may still commit afterwards.
        for m in &members {
            m.database()
                .write()
                .set_write_concern(WriteConcern::majority_with_timeout(2000));
        }

        // Entry 1: the leader is cut off while it commits. The outcome is
        // unknown to the writer; it resolves instead of writing again.
        let op = issuer.next().unwrap();
        nemesis::isolate(1, &[2, 3]);
        let failed = write(&members[0], 1, &op);
        nemesis::heal();
        assert!(
            failed.is_err(),
            "a leader cut off from its group cannot have a commit acknowledged"
        );
        recover(&members, &issuer, 1, op).await;

        // Entry 2: committed, but the reply is lost. The writer runs the
        // whole write again under the same operation: nothing runs, and the
        // answer is the commit the first attempt made.
        let leader = leading(&members).await;
        let op = issuer.next().unwrap();
        write(leader, 2, &op).unwrap();
        match write(leader, 2, &op) {
            Err(DatabaseError::OperationSettled {
                outcome: OperationOutcome::Committed { .. },
                intent_differs: false,
                ..
            }) => {}
            other => panic!("a retry of a committed entry runs nothing, got {other:?}"),
        }

        // Entry 3: committed, then leadership moves before the retry, which
        // reaches the new leader under the same operation.
        let leader = leading(&members).await;
        let op = issuer.next().unwrap();
        write(leader, 3, &op).unwrap();
        let next = members
            .iter()
            .map(|m| m.node_id())
            .find(|&id| id != leader.node_id())
            .unwrap();
        leader.transfer_leadership(next).await.unwrap();
        let leader = leading(&members).await;
        assert!(matches!(
            write(leader, 3, &op),
            Err(DatabaseError::OperationSettled {
                outcome: OperationOutcome::Committed { .. },
                ..
            })
        ));

        for m in &members {
            for k in 1..=3 {
                wait_until("every member holds each entry", || {
                    m.database()
                        .write()
                        .execute_cypher(&format!("MATCH (e:Entry {{k: {k}}}) RETURN e"))
                        .map(|rows| rows.len())
                        .unwrap_or(0)
                        >= 1
                })
                .await;
            }
            assert_eq!(count(m, "Entry"), 3, "each entry is in the history once");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// How many `label` nodes `db`'s label counts hold: an additive operand, so
/// it shows a second application.
fn label_count(db: &ReplicatedDatabase, label: &str) -> u64 {
    db.database()
        .read()
        .label_counts()
        .unwrap()
        .get(label)
        .copied()
        .unwrap_or(0)
}

/// A schema package published on the leader is proved there and reaches
/// every member through the group's log: the label in force STRICT, its
/// uniqueness active. Publishing it again changes nothing. A follower
/// refuses a publication as not the leader, and nothing of it lands.
#[tokio::test(flavor = "multi_thread")]
async fn a_schema_package_is_published_through_the_group() {
    use coordinode_core::schema::definition::{
        ConstraintKind, ConstraintState, LabelSchema, PropertyDef, PropertyType, SchemaMode,
    };
    use coordinode_embed::{Intent, LabelDeclaration, PackageConstraint, SchemaPackage};

    let package = || {
        let mut user = LabelSchema::new_node_id("User");
        user.set_mode(SchemaMode::Strict);
        user.add_property(PropertyDef::new("email", PropertyType::String));
        SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: user,
                intent: Intent::Ensure,
            }],
            constraints: vec![PackageConstraint {
                name: Some("user_email".into()),
                label: "User".into(),
                properties: vec!["email".into()],
                kind: ConstraintKind::Unique,
                scope: None,
                on_duplicate_rename: None,
            }],
            ..SchemaPackage::default()
        }
    };
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        members[0]
            .database()
            .write()
            .execute_cypher("CREATE (:User {email: 'a@x'})")
            .unwrap();

        let refused = members[1].database().read().publish_schema(package());
        assert!(
            matches!(
                refused,
                Err(DatabaseError::NotLeader { leader_id: Some(1) })
            ),
            "{refused:?}"
        );

        {
            let leader = members[0].database().read();
            let published = leader.publish_schema(package()).unwrap();
            assert!(published.committed);
            let ready = leader
                .await_schema(&published, Duration::from_secs(60))
                .unwrap();
            assert!(ready.all_ready(), "{ready:?}");
            assert!(!leader.publish_schema(package()).unwrap().committed);
        }
        let in_force = |m: &ReplicatedDatabase| {
            let db = m.database().read();
            let strict = db.label_schemas().unwrap().iter().any(|s| {
                s.name == "User" && s.mode == SchemaMode::Strict && s.candidate().is_none()
            });
            let active = db.constraints().unwrap().iter().any(|c| {
                c.constraint.name == "user_email" && c.constraint.state == ConstraintState::Active
            });
            strict && active
        };
        for m in &members {
            wait_until("the schema is in force on the member", || in_force(m)).await;
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A lone writer's first catalog change in a namespace it just created is
/// never refused: the namespace's own catalog work (its label lookup, whose
/// identities come from the allocator a STRICT label's proof takes from too)
/// is done before the namespace serves the change, not beside it. Each round
/// creates a fresh namespace and publishes two STRICT labels into it at once.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_lone_writers_first_publication_in_a_fresh_namespace_is_not_refused() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    use coordinode_embed::{Intent, LabelDeclaration, SchemaPackage};

    let strict = |name: &str, property: &str| {
        let mut schema = LabelSchema::new_node_id(name);
        schema.set_mode(SchemaMode::Strict);
        schema.add_property(PropertyDef::new(property, PropertyType::String));
        LabelDeclaration {
            schema,
            intent: Intent::Ensure,
        }
    };
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let host = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
            .await
            .unwrap();
        for round in 0..20 {
            let name = format!("fresh{round}");
            host.database().read().create_namespace(&name).unwrap();
            let session = host.member().served_database().in_namespace(&name).unwrap();
            // Its own catalog work is done before it serves: nothing of it
            // is left to land beside the publication.
            assert!(
                session.read().has_label_lookup(),
                "round {round}: the namespace serves before its label lookup is in place"
            );
            let published = session
                .read()
                .publish_schema(SchemaPackage {
                    labels: vec![strict("SwEvent", "event_id"), strict("SwNode", "state")],
                    ..SchemaPackage::default()
                })
                .unwrap_or_else(|e| panic!("round {round}: {e}"));
            assert!(published.committed, "round {round}");
        }
        host.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// In a group the namespace's label lookup is given by the member that
/// leads: a session opened on a follower provisions nothing and fails
/// nothing, the leader's first publication in the fresh namespace is not
/// refused, and every member ends with the one lookup the leader made.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_fresh_namespaces_label_lookup_comes_from_the_leader_alone() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    use coordinode_embed::{Intent, LabelDeclaration, SchemaPackage};
    use coordinode_modality::index::{IndexStore as _, LocalIndexStore};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        members[0]
            .database()
            .read()
            .create_namespace("fresh")
            .unwrap();
        // Opened on a follower first: it does not lead, so it leaves the
        // lookup to the leader.
        wait_until("the namespace serves on the follower", || {
            members[1]
                .member()
                .served_database()
                .in_namespace("fresh")
                .is_ok()
        })
        .await;
        let leader = members[0]
            .member()
            .served_database()
            .in_namespace("fresh")
            .unwrap();
        let mut schema = LabelSchema::new_node_id("SwEvent");
        schema.set_mode(SchemaMode::Strict);
        schema.add_property(PropertyDef::new("event_id", PropertyType::String));
        let published = leader
            .read()
            .publish_schema(SchemaPackage {
                labels: vec![LabelDeclaration {
                    schema,
                    intent: Intent::Ensure,
                }],
                ..SchemaPackage::default()
            })
            .expect("the leader's first publication");
        assert!(published.committed);
        let made = LocalIndexStore::new(leader.read().engine())
            .label_lookup()
            .unwrap()
            .map(|def| (def.id, def.generation))
            .expect("the leader made the lookup");
        for m in &members {
            wait_until("the member holds the leader's lookup", || {
                m.member()
                    .served_database()
                    .in_namespace("fresh")
                    .ok()
                    .and_then(|db| {
                        LocalIndexStore::new(db.read().engine())
                            .label_lookup()
                            .ok()
                            .flatten()
                    })
                    .is_some_and(|def| (def.id, def.generation) == made)
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A namespace created on the leader is in every member's catalog once the
/// group applies it: a session of it opens on a follower and reads what was
/// written in it on the leader, and nothing of the members' own namespace.
/// A follower refuses the creation, naming the leader; a drop on the leader
/// takes the namespace from every member.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_namespace_created_on_the_leader_serves_on_every_member() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        assert!(matches!(
            members[1].database().read().create_namespace("tenant"),
            Err(DatabaseError::NotLeader { leader_id: Some(1) })
        ));
        members[0]
            .database()
            .read()
            .create_namespace("tenant")
            .unwrap();
        members[0]
            .member()
            .served_database()
            .in_namespace("tenant")
            .unwrap()
            .write()
            .execute_cypher("CREATE (:InTenant {v: 1})")
            .unwrap();
        members[0]
            .database()
            .write()
            .execute_cypher("CREATE (:InOwn {v: 2})")
            .unwrap();
        for m in &members {
            wait_until("the namespace serves on the member", || {
                m.member()
                    .served_database()
                    .in_namespace("tenant")
                    .ok()
                    .and_then(|db| {
                        db.write()
                            .execute_cypher("MATCH (n:InTenant) RETURN n")
                            .ok()
                    })
                    .is_some_and(|rows| rows.len() == 1)
            })
            .await;
            let tenant = m.member().served_database().in_namespace("tenant").unwrap();
            assert!(
                tenant
                    .write()
                    .execute_cypher("MATCH (n:InOwn) RETURN n")
                    .unwrap()
                    .is_empty(),
                "the tenant namespace sees the members' own namespace"
            );
        }

        // The leader is cut off: the member that leads next serves the
        // namespace and takes writes into it, and the old leader holds them
        // once it is back.
        nemesis::isolate(1, &[2, 3]);
        wait_until("another member leads", || {
            matches!(members[1].leader(), Some(2 | 3))
        })
        .await;
        let new = (members[1].leader().unwrap() - 1) as usize;
        members[new]
            .member()
            .served_database()
            .in_namespace("tenant")
            .unwrap()
            .write()
            .execute_cypher("CREATE (:InTenant {v: 2})")
            .unwrap();
        nemesis::heal();
        wait_until(
            "the old leader holds the tenant's write made without it",
            || {
                members[0]
                    .member()
                    .served_database()
                    .in_namespace("tenant")
                    .ok()
                    .and_then(|db| {
                        db.write()
                            .execute_cypher("MATCH (n:InTenant) RETURN n")
                            .ok()
                    })
                    .is_some_and(|rows| rows.len() == 2)
            },
        )
        .await;

        members[new]
            .database()
            .read()
            .drop_namespace("tenant")
            .unwrap();
        for m in &members {
            wait_until("the namespace is gone from the member", || {
                matches!(
                    m.member().served_database().in_namespace("tenant"),
                    Err(DatabaseError::UnknownNamespace(_))
                )
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A namespace's storage settings travel through the group's log: set on
/// the leader at creation and changed there, every member's catalog holds
/// the merged settings; a follower refuses the change, naming the leader.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_namespaces_storage_settings_reach_every_member() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        members[0]
            .database()
            .read()
            .create_namespace_with(
                "archive",
                NamespaceStorage {
                    cold_compression: Some(BlockCodec::Zstd(9)),
                    ..NamespaceStorage::default()
                },
            )
            .unwrap();
        let change = NamespaceStorage {
            compression: Some(BlockCodec::Lz4),
            ..NamespaceStorage::default()
        };
        // The follower names the namespace once it has applied the creation.
        wait_until("the follower holds the namespace", || {
            members[1]
                .database()
                .read()
                .namespaces()
                .is_ok_and(|all| all.iter().any(|n| n.name == "archive"))
        })
        .await;
        let refused = members[1]
            .database()
            .read()
            .set_namespace_storage("archive", change);
        assert!(
            matches!(
                refused,
                Err(DatabaseError::NotLeader { leader_id: Some(1) })
            ),
            "{refused:?}"
        );
        members[0]
            .database()
            .read()
            .set_namespace_storage("archive", change)
            .unwrap();
        let expected = NamespaceStorage {
            compression: Some(BlockCodec::Lz4),
            cold_compression: Some(BlockCodec::Zstd(9)),
            dictionaries: None,
        };
        for m in &members {
            wait_until("the member's catalog holds the settings", || {
                m.database().read().namespaces().is_ok_and(|all| {
                    all.iter()
                        .any(|n| n.name == "archive" && n.storage == expected)
                })
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A j:memory write on the leader is answered once the leader's log holds
/// it, and goes through the group's log like any write: it reaches every
/// member exactly once, its label count included.
#[tokio::test(flavor = "multi_thread")]
async fn a_memory_write_reaches_every_member_once() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        {
            let mut leader = members[0].database().write();
            leader.set_write_concern(WriteConcern::memory());
            leader.execute_cypher("CREATE (:Volatile {k: 1})").unwrap();
        }
        for m in &members {
            wait_until("the write reaches the member", || count(m, "Volatile") == 1).await;
            assert_eq!(label_count(m, "Volatile"), 1);
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The leader loses the group right after it answered a j:memory write of a
/// client operation, which no majority may hold yet. If the write is lost
/// with that leadership, as the concern allows, the operation is resolved,
/// not re-run: the new leader excludes it, and then no member ever holds its
/// effect. If a majority got it first, the operation resolves committed and
/// every member holds the effect once.
#[tokio::test(flavor = "multi_thread")]
async fn a_memory_write_lost_with_its_leader_is_excluded_not_rerun() {
    use coordinode_embed::db::StatementOptions;
    use coordinode_embed::operation::{IssuerId, OperationOutcome, Resolve};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        let op = {
            let leader = members[0].database().write();
            let op = leader
                .enroll_issuer(IssuerId([0x5c; 16]))
                .unwrap()
                .next()
                .unwrap();
            leader
                .execute_cypher_shared_with(
                    "CREATE (:Orphan {k: 1})",
                    None,
                    None,
                    &StatementOptions {
                        operation: Some(op),
                        write_concern: Some(WriteConcern::memory()),
                        ..StatementOptions::default()
                    },
                )
                .unwrap();
            op
        };
        nemesis::isolate(1, &[2, 3]);
        let survivors = &members[1..];
        let deadline = Instant::now() + Duration::from_secs(60);
        let leader = loop {
            if let Some(m) = survivors.iter().find(|m| m.leader() == Some(m.node_id())) {
                break m;
            }
            assert!(Instant::now() < deadline, "no survivor leads");
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        let outcome = leader
            .database()
            .write()
            .resolve_operation(&op, Resolve::Exclude)
            .unwrap();
        nemesis::heal();
        let expected = match outcome {
            OperationOutcome::Aborted => 0,
            OperationOutcome::Committed { .. } => 1,
            other => panic!("an exclusion answers finally, got {other:?}"),
        };
        // A marker written after the exclusion reaches every member last, so
        // the old leader's entry, had it survived, would have landed before it.
        leader
            .database()
            .write()
            .execute_cypher("CREATE (:After {k: 1})")
            .unwrap();
        for m in &members {
            wait_until("the marker reaches the member", || count(m, "After") == 1).await;
            assert_eq!(count(m, "Orphan"), expected, "{outcome:?}");
            assert_eq!(label_count(m, "Orphan"), expected as u64, "{outcome:?}");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// A bound write's outcome lives in the group's history, not with the member
/// that led when it ran: after leadership moves, the new leader reports the
/// commit, answers a retry without running it, and excludes a number the old
/// leader handed out but never used. Exclusion is the log's decision, so a
/// follower refuses it, and every member reports the same outcomes.
#[tokio::test(flavor = "multi_thread")]
async fn an_operation_keeps_its_outcome_across_a_leader_change() {
    use coordinode_embed::db::StatementOptions;
    use coordinode_embed::operation::{IssuerId, OperationDescriptor, OperationOutcome, Resolve};

    fn run(db: &Database, op: &OperationDescriptor) -> Result<(), DatabaseError> {
        db.execute_cypher_shared_with(
            "CREATE (:Bound {k: 1})",
            None,
            None,
            &StatementOptions {
                operation: Some(*op),
                ..StatementOptions::default()
            },
        )
        .map(drop)
    }

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        let (done, unused) = {
            let leader = members[0].database().write();
            let issuer = leader.enroll_issuer(IssuerId([0x17; 16])).unwrap();
            let done = issuer.next().unwrap();
            let unused = issuer.next().unwrap();
            run(&leader, &done).unwrap();
            (done, unused)
        };

        members[0].transfer_leadership(2).await.unwrap();
        assert!(members[1].is_leader().await);
        {
            let new_leader = members[1].database().write();
            assert!(matches!(
                new_leader
                    .resolve_operation(&done, Resolve::Lookup)
                    .unwrap(),
                OperationOutcome::Committed { .. }
            ));
            assert!(matches!(
                run(&new_leader, &done),
                Err(DatabaseError::OperationSettled {
                    outcome: OperationOutcome::Committed { .. },
                    intent_differs: false,
                    ..
                })
            ));
        }
        wait_until("member 1 follows 2", || members[0].leader() == Some(2)).await;
        assert!(matches!(
            members[0]
                .database()
                .write()
                .resolve_operation(&unused, Resolve::Exclude),
            Err(DatabaseError::NotLeader { .. })
        ));
        assert_eq!(
            members[1]
                .database()
                .write()
                .resolve_operation(&unused, Resolve::Exclude)
                .unwrap(),
            OperationOutcome::Aborted
        );
        assert!(matches!(
            run(&members[1].database().write(), &unused),
            Err(DatabaseError::OperationSettled {
                outcome: OperationOutcome::Aborted,
                ..
            })
        ));

        for m in &members {
            wait_until("every member holds the exclusion", || {
                m.database()
                    .write()
                    .resolve_operation(&unused, Resolve::Lookup)
                    .is_ok_and(|o| o == OperationOutcome::Aborted)
            })
            .await;
            assert!(matches!(
                m.database()
                    .write()
                    .resolve_operation(&done, Resolve::Lookup)
                    .unwrap(),
                OperationOutcome::Committed { .. }
            ));
            assert_eq!(count(m, "Bound"), 1, "the write took effect once");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Open `dir` without replication and write to it; the refusal it meets.
async fn open_outside_the_group(dir: &Path) -> Option<DatabaseError> {
    let path = dir.to_path_buf();
    tokio::task::spawn_blocking(move || {
        Database::open(&path)
            .and_then(|mut db| db.execute_cypher("CREATE (:Outside {k: 1})"))
            .err()
    })
    .await
    .unwrap()
}

/// A served database over a store holding namespaces `default`, `a`, `b`.
#[cfg(feature = "tenancy")]
fn served_over_three(dir: &std::path::Path) -> coordinode_embed::replication::ServedDatabase {
    let database = coordinode_embed::Database::open(dir).unwrap();
    database.create_namespace("a").unwrap();
    database.create_namespace("b").unwrap();
    let served = coordinode_embed::replication::ServedDatabase::default();
    assert!(
        served
            .set(Arc::new(parking_lot::RwLock::new(database)))
            .is_ok()
    );
    served
}

/// Past the open bound a session of another namespace takes the place of
/// the one idle longest: the bound holds, and the closed namespace reopens
/// on its next command with its data. While every open session is in use,
/// a session of another namespace is refused as a busy member's command.
#[cfg(feature = "tenancy")]
#[test]
fn the_open_session_bound_closes_the_idlest_and_refuses_when_all_are_in_use() {
    use coordinode_embed::replication::SessionLimits;

    let dir = tempfile::tempdir().unwrap();
    let served = served_over_three(dir.path());
    served.set_session_limits(SessionLimits {
        idle_close: Duration::from_secs(3600),
        max_open: 1,
    });
    served
        .in_namespace("a")
        .unwrap()
        .write()
        .execute_cypher("CREATE (:Kept {v: 1})")
        .unwrap();
    let a = Arc::downgrade(&served.in_namespace("a").unwrap());
    let b = served.in_namespace("b").unwrap();
    assert!(a.upgrade().is_none(), "the idlest session closed for room");
    assert_eq!(served.all().len(), 2, "the member's own and one session");

    // `b` is held by a command in flight: `a` finds no room.
    assert!(matches!(
        served.in_namespace("a"),
        Err(DatabaseError::MemberBusy)
    ));
    drop(b);
    let rows = served
        .in_namespace("a")
        .unwrap()
        .write()
        .execute_cypher("MATCH (n:Kept) RETURN n.v AS v")
        .unwrap();
    assert_eq!(rows.len(), 1, "a reopened namespace keeps its data");
}

/// An open session of a namespace dropped since is not served again: the
/// next command naming it is refused by name and the session closes, and a
/// namespace created again under the name gets a session of its own.
#[cfg(feature = "tenancy")]
#[test]
fn a_session_of_a_dropped_namespace_is_not_served() {
    let dir = tempfile::tempdir().unwrap();
    let served = served_over_three(dir.path());
    served
        .in_namespace("a")
        .unwrap()
        .write()
        .execute_cypher("CREATE (:Gone {v: 1})")
        .unwrap();
    let a = Arc::downgrade(&served.in_namespace("a").unwrap());
    let own = Arc::clone(served.get().unwrap());
    own.read().drop_namespace("a").unwrap();
    assert!(matches!(
        served.in_namespace("a"),
        Err(DatabaseError::UnknownNamespace(_))
    ));
    assert!(
        a.upgrade().is_none(),
        "the dropped namespace's session closed"
    );

    own.read().create_namespace("a").unwrap();
    assert!(
        served
            .in_namespace("a")
            .unwrap()
            .write()
            .execute_cypher("MATCH (n:Gone) RETURN n")
            .unwrap()
            .is_empty(),
        "the namespace created again starts empty"
    );
}

/// A session no command reached for the idle bound closes; one holding an
/// open transaction stays open, so its client does not lose it.
#[cfg(feature = "tenancy")]
#[test]
fn an_idle_session_closes_unless_it_holds_a_transaction() {
    use coordinode_embed::replication::SessionLimits;

    let dir = tempfile::tempdir().unwrap();
    let served = served_over_three(dir.path());
    served.set_session_limits(SessionLimits {
        idle_close: Duration::ZERO,
        max_open: 8,
    });
    let a = Arc::downgrade(&served.in_namespace("a").unwrap());
    let b = served.in_namespace("b").unwrap();
    b.read().begin_transaction().unwrap();
    drop(b);
    let b = Arc::downgrade(&served.in_namespace("b").unwrap());
    // Every idle session is looked at again under the bound just set.
    served.set_session_limits(SessionLimits {
        idle_close: Duration::ZERO,
        max_open: 8,
    });
    // The next command naming a session's namespace looks for idle ones.
    drop(served.in_namespace("b").unwrap());
    assert!(a.upgrade().is_none(), "an idle session closed");
    assert!(
        b.upgrade().is_some(),
        "a session holding an open transaction stays open"
    );
}

/// A store holding two namespaces opens as a member that serves both: its own
/// database works in the anchor namespace, a session of the other opens by
/// name, and each holds its own rows. An embedding host's handle reopens the
/// same store the same way, its other namespace reached by name.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_member_serves_every_namespace_its_store_holds() {
    use coordinode_embed::replication::Member;

    let dir = tempfile::tempdir().unwrap();
    {
        let deployment = coordinode_storage::engine::core::Deployment::open_embedded(
            &storage(dir.path()),
            Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new()),
        )
        .unwrap();
        deployment.single_store().unwrap();
        deployment.create_namespace("other").unwrap();
    }

    let mut member = Member::open(&storage(dir.path()), MemberOptions::new(1))
        .await
        .unwrap();
    let own = Arc::clone(member.serve().await.unwrap());
    assert_eq!(own.read().namespace(), NAMESPACE, "anchored at the first");
    let other = member.served_database().in_namespace("other").unwrap();
    own.write()
        .execute_cypher("CREATE (:Shared {v: 1})")
        .unwrap();
    other
        .write()
        .execute_cypher("CREATE (:Shared {v: 2})")
        .unwrap();
    for (database, value) in [(&own, 1), (&other, 2)] {
        let rows = database
            .write()
            .execute_cypher("MATCH (n:Shared) RETURN n.v AS v")
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].get("v"),
            Some(&coordinode_core::graph::types::Value::Int(value))
        );
    }
    assert!(matches!(
        member.served_database().in_namespace("nowhere"),
        Err(DatabaseError::UnknownNamespace(_))
    ));
    member.stop_background().await;
    member.node().shutdown().await.unwrap();
    drop((own, other, member));

    let host = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .expect("a host's handle of a store of two namespaces");
    assert_eq!(host.database().read().namespace(), NAMESPACE);
    let rows = host
        .member()
        .served_database()
        .in_namespace("other")
        .unwrap()
        .write()
        .execute_cypher("MATCH (n:Shared) RETURN n.v AS v")
        .unwrap();
    assert_eq!(
        rows[0].get("v"),
        Some(&coordinode_core::graph::types::Value::Int(2)),
        "the other namespace kept its row through the reopen"
    );
    host.shutdown().await.unwrap();
}

/// A store whose history is a group's log is opened only as a member: the
/// non-replicated open refuses it, naming why, and writes nothing, so no
/// write lands outside the log and the member reopens with everything it
/// held. The trees alone show it when the member-local journal is gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_store_is_refused_by_the_non_replicated_open() {
    use coordinode_storage::error::StorageError;

    let dir = tempfile::tempdir().unwrap();
    let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    member
        .database()
        .write()
        .execute_cypher("CREATE (:InTheLog {k: 1})")
        .unwrap();
    member.shutdown().await.unwrap();

    let refused = open_outside_the_group(dir.path()).await;
    assert!(
        matches!(
            refused.as_ref().and_then(DatabaseError::storage_cause),
            Some(StorageError::GroupMemberStore {
                evidence: "its log is bound to a consensus group",
                ..
            })
        ),
        "a member's store opened without its group, got {refused:?}"
    );
    std::fs::remove_file(dir.path().join("consensus-log")).unwrap();
    let refused = open_outside_the_group(dir.path()).await;
    assert!(
        matches!(
            refused.as_ref().and_then(DatabaseError::storage_cause),
            Some(StorageError::GroupMemberStore {
                evidence: "its trees hold entries of a group's log",
                ..
            })
        ),
        "a member's store without its marker, got {refused:?}"
    );

    let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    assert_eq!(
        count(&member, "InTheLog"),
        1,
        "the member keeps its history"
    );
    assert_eq!(
        count(&member, "Outside"),
        0,
        "no write landed outside the log"
    );
    member
        .database()
        .write()
        .execute_cypher("CREATE (:Later {k: 1})")
        .unwrap();
    member.shutdown().await.unwrap();
}

/// Wait until every follower knows member 1 leads and where it is: a member
/// that has heard the leader's heartbeat before applying the membership that
/// names its address has nowhere to send a command yet, and says so.
async fn followers_reach_the_leader(members: &[ReplicatedDatabase]) {
    for m in &members[1..] {
        wait_until("the follower knows the leader and its address", || {
            m.leader() == Some(1) && m.member().node().member_target(1).is_some()
        })
        .await;
    }
}

/// Move the lead to member `to`. A transfer an election overtook is asked for
/// again, of the member the whole group now follows: on a loaded machine the
/// group may elect another one before the chosen one stands.
async fn hand_over(members: &[ReplicatedDatabase], to: u64) {
    let followed = || {
        let leader = members[0].leader()?;
        members
            .iter()
            .all(|m| m.leader() == Some(leader))
            .then_some(leader)
    };
    loop {
        wait_until("the group follows one leader", || followed().is_some()).await;
        // Asked again: the lead may have moved since the wait ended.
        let Some(leader) = followed() else { continue };
        if leader == to {
            return;
        }
        let leading = members.iter().find(|m| m.node_id() == leader).unwrap();
        match leading.transfer_leadership(to).await {
            Ok(())
            | Err(ReplicationError::Consensus(
                coordinode_raft::cluster::RaftNodeError::TransferSuperseded { .. },
            )) => {}
            Err(other) => panic!("handing over from {leader} to {to}: {other}"),
        }
    }
}

/// The namespace every member of these groups serves: the one the founder's
/// single store created.
const NAMESPACE: &str = coordinode_core::namespace::DEFAULT_NAMESPACE;

/// A transaction command a host sends through `ingress`.
fn in_transaction(id: TransactionId, query: &str) -> RoutedStatement {
    RoutedStatement {
        namespace: NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        query: query.to_owned(),
        params: Default::default(),
        settings: Default::default(),
        transaction: Some(id),
        operation: None,
        deadline: None,
        source: None,
        start: None,
        for_update: false,
    }
}

fn begin_of(id: TransactionId) -> RoutedBegin {
    RoutedBegin {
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
    }
}

fn commit_of(id: TransactionId) -> RoutedCommit {
    RoutedCommit {
        namespace: NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        transaction: id,
        operation: None,
        deadline: None,
        expect: Vec::new(),
        overlap_wait: None,
    }
}

/// Run `query` in transaction `id` through `member`'s ingress.
async fn run_in(
    member: &ReplicatedDatabase,
    id: TransactionId,
    query: &str,
) -> Result<Routed<RoutedAnswer>, DatabaseError> {
    member
        .ingress()
        .execute_in_transaction(
            in_transaction(id, query),
            &CancelFlag::new(),
            Placement::Anywhere,
        )
        .await
}

/// A host works through whichever member it opened: a write on a follower
/// runs at the leader and lands on every member, a read the follower may not
/// serve is answered by the leader, and the answer is the one the leader
/// gave. A leader-local write is never routed: off the leader it is refused
/// naming the leader and lands nowhere.
#[tokio::test(flavor = "multi_thread")]
async fn a_host_works_through_any_member() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;

        let written = members[1]
            .execute(Statement::new("CREATE (:ViaFollower {k: 7})"))
            .await
            .expect("a follower's write runs at the leader");
        assert_eq!(written.value.stats.nodes_created, 1);
        assert!(
            written.value.stats.commit_ts > 0,
            "the leader's commit is reported"
        );
        // The answer says it was forwarded and names the leader.
        assert_eq!(written.forwarded_to, Some(1));
        assert_eq!(written.leader, Some(1));
        for m in &members {
            wait_until("the routed write reaches every member", || {
                count(m, "ViaFollower") == 1
            })
            .await;
        }

        // The default preference reads from the leader: the follower routes.
        // The read depends on the write, so it carries the write's commit as
        // its causal bound: a view chosen complete may otherwise still be
        // below a commit the leader is closing.
        let mut dependent = Statement::new("MATCH (n:ViaFollower) RETURN n.k AS k");
        dependent.requested.read_concern =
            Some(coordinode_core::txn::read_concern::ReadConcernLevel::Majority);
        dependent.requested.after_ts = written.value.stats.commit_ts;
        dependent.requested.readiness = coordinode_core::txn::read_concern::Readiness::Await;
        let read = members[2]
            .execute(dependent)
            .await
            .expect("a follower's read is answered");
        assert_eq!(read.value.columns, vec!["k".to_owned()]);
        assert_eq!(read.value.rows, vec![vec![Value::Int(7)]]);
        assert_eq!(read.forwarded_to, Some(1));

        // A read this member may serve is served here, and says so.
        let near = members[2]
            .execute(Statement {
                requested: Requested {
                    read_preference: Some(ReadPreference::Nearest),
                    ..Requested::default()
                },
                ..Statement::new("MATCH (n:ViaFollower) RETURN n.k AS k")
            })
            .await
            .expect("a nearest read on a follower");
        assert_eq!(near.forwarded_to, None, "served by the member reached");
        assert_eq!(near.leader, Some(1), "still names the leader");
        assert_eq!(near.value.rows, vec![vec![Value::Int(7)]]);

        let refused = members[1]
            .execute(Statement {
                placement: Placement::LeaderLocal,
                ..Statement::new("CREATE (:Stray {k: 1})")
            })
            .await;
        assert!(
            matches!(
                refused,
                Err(DatabaseError::NotLeader { leader_id: Some(1) })
            ),
            "a leader-local write off the leader, got {refused:?}"
        );
        members[0]
            .execute(Statement {
                placement: Placement::LeaderLocal,
                ..Statement::new("CREATE (:OnTheLeader {k: 1})")
            })
            .await
            .expect("a leader-local write on the leader");
        for m in &members {
            wait_until("the leader-local write reaches every member", || {
                count(m, "OnTheLeader") == 1
            })
            .await;
            assert_eq!(count(m, "Stray"), 0, "the refused write landed nowhere");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member that has just joined may know who leads before it learns where
/// the leader is; a command it could not send then goes again once it can,
/// within a bounded series, so the host need not wait for the membership to
/// settle. A command that may have run is never sent twice: one write lands
/// once.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_just_joined_sends_once_it_knows_where_the_leader_is() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        // Only the leader's id, not its address: the command may find the
        // address unknown and has to go again.
        wait_until("member 3 knows who leads", || {
            members[2].leader() == Some(1)
        })
        .await;

        let written = members[2]
            .execute(Statement::new("CREATE (:JustJoined {k: 1})"))
            .await
            .expect("sent once the leader's address is known");
        assert_eq!(written.forwarded_to, Some(1));
        let begun = members[2]
            .ingress()
            .begin(begin_of(draw_transaction_id()), Placement::Anywhere)
            .await
            .expect("a transaction through the new member");
        assert_eq!(begun.forwarded_to, Some(1));
        for m in &members {
            wait_until("the write reaches every member", || {
                count(m, "JustJoined") == 1
            })
            .await;
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member executes commands other members route to it only while the
/// membership it installed seats it: a joining member already serves its
/// peers, yet refuses a routed command for its admission until the group adds
/// it, and runs the same command once it is a member. The refusal is the
/// executing member's admission, not a transport failure.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_runs_routed_commands_only_once_the_group_has_added_it() {
    use coordinode_embed::replication::routing::CommandRouter;
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (d1, d2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (p1, p2) = (alloc_port(), alloc_port());
        let founder = open(
            1,
            d1.path(),
            p1,
            Founding::Form { deployment: None },
            ElectionPreference::Ordinary,
        )
        .await
        .unwrap();
        let enrollment = founder.enrollment(addr(p1)).expect("enrollment");
        let joiner_dir = d2.path().to_owned();
        let joining = tokio::spawn(async move {
            open(
                2,
                &joiner_dir,
                p2,
                Founding::Join(enrollment),
                ElectionPreference::Ordinary,
            )
            .await
        });
        // A read a learner may serve itself, so only the admission tells the
        // two phases apart.
        let statement = || RoutedStatement {
            transaction: None,
            settings: coordinode_embed::replication::routing::RoutedSettings {
                read_preference: Some(ReadPreference::Nearest),
                read_concern: Some(coordinode_core::txn::read_concern::ReadConcernLevel::Local),
                ..Default::default()
            },
            ..in_transaction(draw_transaction_id(), "RETURN 1")
        };
        // Routed as the founder routes: its sessions name its deployment.
        let founder_admission = Arc::clone(
            founder
                .member()
                .node()
                .admission()
                .expect("the founder admits peers"),
        );
        let router = || {
            CommandRouter::stamped_by(
                2,
                PKI.connections(1)
                    .channel(&PKI.target(2, addr(p2)))
                    .expect("a node channel"),
                Arc::clone(&founder_admission),
            )
        };

        // Not added yet: the joiner serves its peers but runs nothing they
        // route. Only a session that did not open while the joiner binds is
        // tried again; the executor's own refusal is the verdict.
        let deadline = Instant::now() + Duration::from_secs(60);
        let refusal = loop {
            match router().execute(statement()).await {
                Err(DatabaseError::PeerUnreachable { message, .. })
                    if message.starts_with("executor:") =>
                {
                    break message;
                }
                Err(DatabaseError::PeerUnreachable { message, .. }) => {
                    assert!(Instant::now() < deadline, "never connected: {message}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                Ok(answer) => panic!("a joiner ran a routed command: {answer:?}"),
                Err(other) => panic!("refused otherwise than for its admission: {other:?}"),
            }
        };
        assert!(refusal.contains("no member"), "{refusal}");

        founder
            .add_learner(2, addr(p2), PKI.identity(2))
            .await
            .unwrap();
        let joined = joining.await.expect("task").expect("joined");
        wait_until("the joiner installed the membership seating it", || {
            joined
                .member()
                .node()
                .admission()
                .is_some_and(|admission| admission.seated())
        })
        .await;
        let answer = router()
            .execute(statement())
            .await
            .expect("a member runs the routed command");
        assert_eq!(answer.rows, vec![vec![Value::Int(1)]]);

        joined.shutdown().await.unwrap();
        founder.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member runs the commands another node routes only for a sender of its
/// own deployment whose identity the membership it installed binds: a valid
/// node certificate the group never added, or a session naming no
/// deployment, is refused as the sender's, before any command is read. The
/// sending node learns it serves nothing routed (`NotServing`), not that
/// another member might run the command; the same command from a bound
/// member of the deployment runs.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_runs_routed_commands_only_for_a_sender_its_membership_binds() {
    use coordinode_embed::replication::routing::CommandRouter;
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let port = alloc_port();
        let founder = open(
            1,
            dir.path(),
            port,
            Founding::Form { deployment: None },
            ElectionPreference::Ordinary,
        )
        .await
        .unwrap();
        let admission = Arc::clone(
            founder
                .member()
                .node()
                .admission()
                .expect("the founder admits peers"),
        );
        let statement = || RoutedStatement {
            transaction: None,
            settings: coordinode_embed::replication::routing::RoutedSettings {
                read_preference: Some(ReadPreference::Nearest),
                read_concern: Some(coordinode_core::txn::read_concern::ReadConcernLevel::Local),
                ..Default::default()
            },
            ..in_transaction(draw_transaction_id(), "RETURN 1")
        };
        // A node the deployment's CA certified, which the group never added.
        let stranger = CommandRouter::stamped_by(
            1,
            PKI.connections(3)
                .channel(&PKI.target(1, addr(port)))
                .expect("a node channel"),
            Arc::clone(&admission),
        );
        let refused = stranger
            .execute(statement())
            .await
            .expect_err("an unbound node routes nothing here");
        assert!(matches!(refused, DatabaseError::NotServing), "{refused:?}");

        // The founder's own identity, bound by its membership, naming no
        // deployment on the session.
        let unnamed = CommandRouter::new(
            1,
            PKI.connections(1)
                .channel(&PKI.target(1, addr(port)))
                .expect("a node channel"),
        );
        let refused = unnamed
            .execute(statement())
            .await
            .expect_err("a session must name the deployment");
        assert!(matches!(refused, DatabaseError::NotServing), "{refused:?}");

        // The same identity naming its deployment is admitted and served.
        let bound = CommandRouter::stamped_by(
            1,
            PKI.connections(1)
                .channel(&PKI.target(1, addr(port)))
                .expect("a node channel"),
            admission,
        );
        let answer = bound
            .execute(statement())
            .await
            .expect("a bound member of the deployment routes here");
        assert_eq!(answer.rows, vec![vec![Value::Int(1)]]);

        founder.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A write through a follower's ingress whose answer the host never heard,
/// with the lead moving meanwhile, takes effect once: sent again under its
/// operation it is answered with the outcome, never run twice; any member
/// resolves it; an operation never sent is excluded and then refused. A
/// command that reaches the old leader directly is refused before it is
/// admitted, naming the new leader, and runs nowhere.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_write_takes_effect_once_across_a_leader_change() {
    use coordinode_embed::operation::{
        IssuerId, OperationDescriptor, OperationId, OperationOutcome, Resolve,
    };
    use coordinode_embed::replication::routing::{RoutedOperationAnswer, RoutedOperationCall};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let ingress = members[2].ingress();

        let issuer = IssuerId([0x2b; 16]);
        let enrolled = ingress
            .operation(
                ActingContext::Trusted,
                RoutedOperationCall::Enroll(issuer),
                Placement::Anywhere,
            )
            .await
            .expect("enrolled through a follower");
        let RoutedOperationAnswer::Enrolled {
            incarnation,
            next_sequence,
            deployment,
        } = enrolled.value
        else {
            panic!("an enrollment answers with its incarnation: {enrolled:?}");
        };
        let descriptor = |sequence| OperationDescriptor {
            op: OperationId {
                issuer,
                incarnation,
                sequence,
            },
            deployment,
        };
        let (sent, unsent) = (descriptor(next_sequence), descriptor(next_sequence + 1));
        let write = |op| Statement {
            requested: Requested {
                operation: Some(op),
                ..Requested::default()
            },
            ..Statement::new("CREATE (:Once {k: 1})")
        };

        ingress.execute(write(sent)).await.expect("the write");
        // The host never heard the answer, and the lead moves.
        members[0].transfer_leadership(2).await.unwrap();
        wait_until("every member follows 2", || {
            members.iter().all(|m| m.leader() == Some(2))
                && members[2].member().node().member_target(2).is_some()
        })
        .await;

        let again = ingress.execute(write(sent)).await;
        assert!(
            matches!(
                again,
                Err(DatabaseError::OperationSettled {
                    outcome: OperationOutcome::Committed { .. },
                    intent_differs: false,
                    ..
                })
            ),
            "sent again, the write answers its outcome: {again:?}"
        );
        let resolved = members[0]
            .ingress()
            .operation(
                ActingContext::Trusted,
                RoutedOperationCall::Resolve(sent, Resolve::Lookup),
                Placement::Anywhere,
            )
            .await
            .expect("resolved through the old leader");
        assert!(matches!(
            resolved.value,
            RoutedOperationAnswer::Outcome(OperationOutcome::Committed { .. })
        ));
        assert_eq!(resolved.forwarded_to, Some(2));

        let excluded = ingress
            .operation(
                ActingContext::Trusted,
                RoutedOperationCall::Resolve(unsent, Resolve::Exclude),
                Placement::Anywhere,
            )
            .await
            .expect("excluded");
        assert_eq!(
            excluded.value,
            RoutedOperationAnswer::Outcome(OperationOutcome::Aborted)
        );
        assert!(matches!(
            ingress.execute(write(unsent)).await,
            Err(DatabaseError::OperationSettled {
                outcome: OperationOutcome::Aborted,
                ..
            })
        ));
        // An operation of another deployment is refused before it runs.
        let foreign = OperationDescriptor {
            deployment: coordinode_core::group::DeploymentId([0xee; 16]),
            ..descriptor(next_sequence + 2)
        };
        let refused = ingress.execute(write(foreign)).await;
        assert!(
            matches!(refused, Err(DatabaseError::ForeignOperation { .. })),
            "another deployment's operation: {refused:?}"
        );

        // Straight to the member that stopped leading: refused before it is
        // admitted, naming the leader, and never passed on.
        let stale = ingress
            .admitter()
            .router(1)
            .expect("a router to member 1")
            .execute(RoutedStatement {
                namespace: NAMESPACE.to_owned(),
                actor: ActingContext::Trusted,
                query: "CREATE (:Stale {k: 1})".into(),
                params: Default::default(),
                settings: Default::default(),
                transaction: None,
                operation: None,
                deadline: None,
                source: None,
                start: None,
                for_update: false,
            })
            .await;
        assert!(
            matches!(stale, Err(DatabaseError::NotLeader { leader_id: Some(2) })),
            "a stale target names the leader: {stale:?}"
        );

        members[1]
            .execute(Statement::new("CREATE (:Marker {k: 1})"))
            .await
            .expect("a marker on the new leader");
        for m in &members {
            wait_until("the marker reaches every member", || {
                count(m, "Marker") == 1
            })
            .await;
            assert_eq!(count(m, "Once"), 1, "the write took effect once");
            assert_eq!(count(m, "Stale"), 0, "the stale command ran nowhere");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A write routed from a follower is authorized where the leader's log
/// applies it: once the principal's right is lowered to reader in the log,
/// its next write through the follower is refused with the typed refusal
/// naming it and the writer role it lacked, and changes nothing on any
/// member. Once every right is revoked, its read through the follower is
/// refused too.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_revocation_refuses_the_next_write_routed_from_a_follower() {
    use coordinode_core::txn::command::Principal;
    use coordinode_embed::{AccessChange, GranteeName, MissingRight, NamespaceRole, PrincipalId};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let bob_id = PrincipalId::new("bob", "idp").expect("principal");
        let bob = ActingContext::Principal(Principal {
            subject: "bob".into(),
            trust_scope: "idp".into(),
            namespace: "default".into(),
        });
        let change = |change: AccessChange| {
            members[0]
                .database()
                .read()
                .change_access(&ActingContext::Trusted, change)
        };
        let write = |n: i64| Statement {
            actor: bob.clone(),
            ..Statement::new(format!("CREATE (:Routed {{n: {n}}})"))
        };

        change(AccessChange::Grant {
            namespace: "default".into(),
            grantee: GranteeName::Principal(bob_id.clone()),
            role: NamespaceRole::Writer,
        })
        .expect("grant bob writer");
        members[1]
            .ingress()
            .execute(write(1))
            .await
            .expect("bob writes through follower 2");

        // Lowered to reader: still admitted, and the write is refused where
        // the leader applies it.
        change(AccessChange::Grant {
            namespace: "default".into(),
            grantee: GranteeName::Principal(bob_id.clone()),
            role: NamespaceRole::Reader,
        })
        .expect("lower bob to reader");
        match members[1].ingress().execute(write(2)).await {
            Err(DatabaseError::AccessRefused(refusal)) => {
                assert_eq!(refusal.principal, bob_id);
                assert!(
                    matches!(
                        refusal.missing,
                        MissingRight::Namespace {
                            role: NamespaceRole::Writer,
                            ..
                        }
                    ),
                    "{refusal:?}"
                );
            }
            other => panic!("expected bob's write refused as a reader, got {other:?}"),
        }
        change(AccessChange::Revoke {
            namespaces: vec!["default".into()],
            grantee: GranteeName::Principal(bob_id.clone()),
        })
        .expect("revoke bob");
        // A read through the follower reads nothing either once the
        // revocation reached it: with every right gone, bob is not admitted
        // to the namespace at all.
        let read = Statement {
            actor: bob.clone(),
            ..Statement::new("MATCH (r:Routed) RETURN r.n")
        };
        // The follower serves the read once the revocation is applied there;
        // until then it may still answer, which is not what is checked.
        let mut answer = members[1].ingress().execute(read.clone()).await;
        for _ in 0..500 {
            if answer.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
            answer = members[1].ingress().execute(read.clone()).await;
        }
        match answer {
            Err(DatabaseError::AccessRefused(refusal)) => {
                assert_eq!(refusal.principal, bob_id);
                assert!(
                    matches!(
                        refusal.missing,
                        MissingRight::Namespace {
                            role: NamespaceRole::Reader,
                            ..
                        }
                    ),
                    "{refusal:?}"
                );
            }
            other => panic!("expected bob's read refused after the revocation, got {other:?}"),
        }

        for m in &members {
            wait_until("the first write reaches every member", || {
                count(m, "Routed") == 1
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// `subject` of trust scope `idp`, acting in the default namespace.
#[cfg(feature = "tenancy")]
fn acting_as(subject: &str) -> ActingContext {
    ActingContext::Principal(coordinode_core::txn::command::Principal {
        subject: subject.into(),
        trust_scope: "idp".into(),
        namespace: "default".into(),
    })
}

/// The grant catalog is the group's, not the leader's: after leadership
/// moves, a principal revoked under the old leader is refused through the
/// new leader and through its followers, and a principal still granted
/// writes through them as before.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_revocation_holds_across_a_leader_change() {
    use coordinode_embed::{AccessChange, GranteeName, NamespaceRole, PrincipalId};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let principal = |s: &str| PrincipalId::new(s, "idp").expect("principal");
        {
            let leader = members[0].database().read();
            for subject in ["bob", "carol"] {
                leader
                    .change_access(
                        &ActingContext::Trusted,
                        AccessChange::Grant {
                            namespace: "default".into(),
                            grantee: GranteeName::Principal(principal(subject)),
                            role: NamespaceRole::Writer,
                        },
                    )
                    .expect("grant writer");
            }
            leader
                .change_access(
                    &ActingContext::Trusted,
                    AccessChange::Revoke {
                        namespaces: vec!["default".into()],
                        grantee: GranteeName::Principal(principal("bob")),
                    },
                )
                .expect("revoke bob");
        }

        members[0].transfer_leadership(2).await.unwrap();
        assert!(members[1].is_leader().await);
        for m in [&members[0], &members[2]] {
            wait_until("the member follows 2", || m.leader() == Some(2)).await;
        }
        let write = |subject: &str, n: i64| Statement {
            actor: acting_as(subject),
            ..Statement::new(format!("CREATE (:AfterMove {{n: {n}}})"))
        };
        for m in [&members[1], &members[2]] {
            match m.ingress().execute(write("bob", 1)).await {
                Err(DatabaseError::AccessRefused(refusal)) => {
                    assert_eq!(refusal.principal, principal("bob"));
                }
                other => panic!("expected bob refused after the move, got {other:?}"),
            }
        }
        members[2]
            .ingress()
            .execute(write("carol", 2))
            .await
            .expect("carol writes through a follower of the new leader");

        for m in &members {
            wait_until("carol's write, and only it, reaches every member", || {
                count(m, "AfterMove") == 1
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Two members race to take one exclusive role, each for its own principal,
/// through different members of the group: the log orders the two
/// transfers, exactly one takes effect, the other finds its condition gone
/// and writes nothing, and every member ends with the same single holder.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn two_members_race_for_an_exclusive_role_and_one_wins() {
    use coordinode_embed::PrincipalId;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        members[0]
            .database()
            .write()
            .execute_cypher(
                "CREATE ROLE coordinator IN NAMESPACE default \
                 EXCLUSIVE AMONG (PRINCIPAL 'm1' IN 'idp', PRINCIPAL 'm2' IN 'idp', \
                 PRINCIPAL 'm3' IN 'idp') HELD BY PRINCIPAL 'm1' IN 'idp'",
            )
            .expect("the host creates the role");
        let take = |subject: &str| Statement {
            actor: acting_as(subject),
            ..Statement::new(format!(
                "TRANSFER ROLE coordinator IN NAMESPACE default \
                 FROM PRINCIPAL 'm1' IN 'idp' TO PRINCIPAL '{subject}' IN 'idp'"
            ))
        };
        let (second, third) = tokio::join!(
            members[1].ingress().execute(take("m2")),
            members[2].ingress().execute(take("m3")),
        );
        second.expect("m2's transfer is answered");
        third.expect("m3's transfer is answered");

        let holders = |m: &ReplicatedDatabase| {
            m.database()
                .read()
                .role(&ActingContext::Trusted, "default", "coordinator")
                .ok()
                .flatten()
                .map(|role| role.holders)
        };
        let winner = holders(&members[0]).expect("the role");
        assert_eq!(winner.len(), 1, "one holder: {winner:?}");
        assert!(
            [
                PrincipalId::new("m2", "idp").unwrap(),
                PrincipalId::new("m3", "idp").unwrap()
            ]
            .contains(&winner[0]),
            "a racer won: {winner:?}"
        );
        // The loser's transfer names m1 as the source, which no longer holds
        // the role: run again through its member, it writes nothing.
        let (loser, through) = if &*winner[0].subject == "m2" {
            ("m3", &members[2])
        } else {
            ("m2", &members[1])
        };
        through
            .ingress()
            .execute(take(loser))
            .await
            .expect("the loser's repeat is answered");
        for m in &members {
            wait_until("every member holds the same single holder", || {
                holders(m).as_ref() == Some(&winner)
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A singleton role carrying the right to write moves from the machine that
/// held it to another: from that log position the old holder is refused
/// and the new one writes, through every member, and both stay so after
/// leadership moves.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_role_taken_by_another_machine_holds_across_a_leader_change() {
    use coordinode_embed::PrincipalId;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        {
            let mut leader = members[0].database().write();
            for statement in [
                "CREATE ROLE coordinator IN NAMESPACE default \
                 EXCLUSIVE AMONG (PRINCIPAL 'm1' IN 'idp', PRINCIPAL 'm2' IN 'idp') \
                 HELD BY PRINCIPAL 'm1' IN 'idp'",
                "GRANT writer ON NAMESPACE default TO ROLE coordinator IN NAMESPACE default",
            ] {
                leader.execute_cypher(statement).expect(statement);
            }
        }
        let write = |subject: &str, n: i64| Statement {
            actor: acting_as(subject),
            ..Statement::new(format!("CREATE (:Coordinated {{n: {n}}})"))
        };
        members[1]
            .ingress()
            .execute(write("m1", 1))
            .await
            .expect("the holder on machine 1 writes");
        // Machine 2's candidate takes the role through its own member.
        members[2]
            .ingress()
            .execute(Statement {
                actor: acting_as("m2"),
                ..Statement::new(
                    "TRANSFER ROLE coordinator IN NAMESPACE default \
                     FROM PRINCIPAL 'm1' IN 'idp' TO PRINCIPAL 'm2' IN 'idp'",
                )
            })
            .await
            .expect("m2 takes the role");

        members[0].transfer_leadership(2).await.unwrap();
        assert!(members[1].is_leader().await);
        for m in [&members[0], &members[2]] {
            wait_until("the member follows 2", || m.leader() == Some(2)).await;
        }
        for m in &members {
            match m.ingress().execute(write("m1", 2)).await {
                Err(DatabaseError::AccessRefused(refusal)) => {
                    assert_eq!(refusal.principal, PrincipalId::new("m1", "idp").unwrap());
                }
                other => panic!("expected the old holder refused, got {other:?}"),
            }
        }
        members[2]
            .ingress()
            .execute(write("m2", 3))
            .await
            .expect("the new holder writes on machine 2");

        for m in &members {
            wait_until("only the holders' writes reach every member", || {
                count(m, "Coordinated") == 2
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A commit applied on the leader that still waits for a third member to
/// hold it (`w:3`, the third cut off) holds no later commit back: a majority
/// write after it is answered, and is readable at its own commit timestamp,
/// before the third member returns. Once it does, the first commit is
/// answered too. Bug prevented: one write waiting for an extra
/// acknowledgement kept every later write's effects unreadable on the
/// leader until that acknowledgement came.
#[tokio::test(flavor = "multi_thread")]
async fn a_commit_waiting_for_more_acks_holds_no_later_commit_back() {
    use coordinode_core::txn::read_concern::{ReadConcernLevel, Readiness};
    use coordinode_core::txn::write_concern::WriteConcern;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        nemesis::isolate(3, &[1, 2]);

        {
        let slow = members[0].ingress().execute(Statement {
            requested: Requested {
                write_concern: Some(WriteConcern::acks(3)),
                ..Requested::default()
            },
            ..Statement::new("CREATE (:Slow {k: 1})")
        });
        tokio::pin!(slow);
        // Applied by the majority, the leader included, still unanswered.
        tokio::select! {
            answered = &mut slow => panic!("w:3 answered with the third member cut off: {answered:?}"),
            () = wait_until("member 2 applies the w:3 write", || count(&members[1], "Slow") == 1) => {}
        }

        let quick = tokio::select! {
            answered = &mut slow => panic!("w:3 answered with the third member cut off: {answered:?}"),
            written = members[0].ingress().execute(Statement::new("CREATE (:Quick {k: 1})")) => {
                written.expect("the majority write is answered")
            }
        };
        let quick_ts = quick.value.stats.commit_ts;
        assert!(quick_ts > 0, "the majority write's commit timestamp");
        let read = Statement {
            requested: Requested {
                read_concern: Some(ReadConcernLevel::Majority),
                after_ts: quick_ts,
                readiness: Readiness::Await,
                read_preference: Some(ReadPreference::Primary),
                deadline: Some(Instant::now() + Duration::from_secs(10)),
                ..Requested::default()
            },
            ..Statement::new("MATCH (n:Quick) RETURN n.k AS k")
        };
        let seen = tokio::select! {
            answered = &mut slow => panic!("w:3 answered with the third member cut off: {answered:?}"),
            seen = members[0].ingress().execute(read) => {
                seen.expect("the majority write is readable at its own timestamp")
            }
        };
        assert_eq!(seen.value.rows.len(), 1, "the read sees the majority write");

        nemesis::heal();
        slow.await
            .expect("the w:3 write is answered once the third member holds it");
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// A read only the leader may serve, reaching the leader while the leader
/// itself is still below the read's bound, waits there within the
/// command's time: it is never sent to a follower, which may not serve it.
/// Bug prevented: the leader sent such a read to a follower, which refused
/// it naming the leader, and the caller got a not-leader refusal from the
/// leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_leader_behind_a_primary_reads_bound_waits_for_it_there() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::txn::read_concern::{ReadConcernLevel, Readiness};
    use coordinode_storage::engine::partition::Partition;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let outcome = {
            // A commit in flight on the leader that never lands holds its
            // closed bound below every later write.
            let engine = members[0].database().read().engine_shared();
            let oracle = engine.oracle().expect("an oracle");
            let (_, held) = engine
                .pending_commits()
                .admit_allocated(
                    || oracle.next().as_raw(),
                    vec![(engine.tree_id(Partition::Node), b"held".to_vec())],
                    Vec::new(),
                    None,
                )
                .expect("a commit in flight");
            let written = members[0]
                .ingress()
                .execute(Statement::new("CREATE (:Later {k: 1})"))
                .await
                .expect("a later write");
            let read = Statement {
                requested: Requested {
                    read_concern: Some(ReadConcernLevel::Majority),
                    after_ts: written.value.stats.commit_ts,
                    readiness: Readiness::Await,
                    read_preference: Some(ReadPreference::Primary),
                    deadline: Some(Instant::now() + Duration::from_secs(1)),
                    ..Requested::default()
                },
                ..Statement::new("MATCH (n:Later) RETURN n.k AS k")
            };
            let outcome = members[0].ingress().execute(read).await;
            drop(held);
            outcome
        };
        assert!(
            matches!(outcome, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "the leader waits for its own bound: {outcome:?}"
        );
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Reports that a statement waits for its leader's term to apply, or, refused
/// for a commit its view does not hold, for a view that does.
struct WaitsForTerm(tokio::sync::mpsc::UnboundedSender<()>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for WaitsForTerm {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let fields = event.metadata().fields();
        if event.metadata().target() == "coordinode_embed::db"
            && (fields.field("term").is_some() || fields.field("attempt").is_some())
        {
            // Each statement that waits is given a test's receiver that
            // outlives it.
            self.0.send(()).expect("the test listens");
        }
    }
}

/// A write sent to a member just elected, whose applies have not reached its
/// own term, waits there for what the leader before it committed and builds
/// on it: the increment lands once, over a write the member had not applied
/// when the statement came. While that is held back, the statement ends with
/// its own deadline or cancellation and writes nothing.
/// Bug prevented: the statement ran again at once until its runs were spent,
/// each on the same stale view, and was refused as a conflict nobody caused.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_on_a_leader_yet_to_apply_its_term_waits_for_it() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::db::StatementOptions;
    use tracing_subscriber::layer::SubscriberExt as _;

    const INCREMENT: &str = "MATCH (n:Item {k: 1}) SET n.v = n.v + 1";
    let value = |member: &ReplicatedDatabase| {
        member
            .database()
            .read()
            .execute_cypher_shared(
                "MATCH (n:Item {k: 1}) RETURN n.v AS v",
                None,
                None,
                None,
                None,
            )
            .ok()
            .and_then(|read| read.rows.first().and_then(|row| row.get("v").cloned()))
    };
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        members[0]
            .execute(Statement::new("CREATE (:Item {k: 1, v: 1})"))
            .await
            .expect("the node");
        for member in &members {
            wait_until("every member holds the node", || {
                value(member) == Some(Value::Int(1))
            })
            .await;
        }

        // Stopped at an entry of the present leader, so none of the next
        // term's applies there. Both writes commit on the other two.
        let next = &members[1];
        let node = next.member().node();
        let (reached, release) = node.pause_apply_at(node.applied_index() + 1);
        for write in [
            "MATCH (n:Item {k: 1}) SET n.v = 4",
            "MATCH (n:Item {k: 1}) SET n.v = 5",
        ] {
            members[0]
                .execute(Statement::new(write))
                .await
                .expect("a write of the first leader");
        }
        reached.await.expect("the applies stopped");
        members[0]
            .transfer_leadership(2)
            .await
            .expect("hand the lead over");
        wait_until("the next member leads", || next.leader() == Some(2)).await;
        let pending = Arc::clone(next.member().engine().pending_commits());
        assert!(
            pending.applied_term() < node.current_term(),
            "nothing of the new term applied there"
        );

        // Runs the increment there; the receiver hears once it waits.
        let increment = |options: StatementOptions| {
            let database = Arc::clone(next.database());
            let (waits, waiting) = tokio::sync::mpsc::unbounded_channel();
            let running = tokio::task::spawn_blocking(move || {
                let subscriber = tracing_subscriber::registry().with(WaitsForTerm(waits));
                tracing::subscriber::with_default(subscriber, || {
                    database
                        .read()
                        .execute_cypher_shared_with(INCREMENT, None, None, &options)
                        .map(drop)
                })
            });
            (running, waiting)
        };

        let (timed, _waiting) = increment(StatementOptions {
            deadline: Some(Instant::now() + Duration::from_secs(1)),
            ..StatementOptions::default()
        });
        let timed = timed.await.expect("join");
        assert!(
            matches!(timed, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "the statement ends with its own deadline: {timed:?}"
        );

        let cancel = CancelFlag::new();
        let (cancelled, mut waiting) = increment(StatementOptions {
            cancel: Some(cancel.clone()),
            ..StatementOptions::default()
        });
        waiting.recv().await.expect("the statement waits");
        cancel.cancel();
        let cancelled = cancelled.await.expect("join");
        assert!(
            matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "the statement ends with its cancellation: {cancelled:?}"
        );

        let (landed, mut waiting) = increment(StatementOptions::default());
        waiting.recv().await.expect("the statement waits");
        assert!(!landed.is_finished(), "nothing it waits for has come");
        drop(release);
        landed
            .await
            .expect("join")
            .expect("the statement runs once the term applies");
        for member in &members {
            wait_until("one increment over the last write, everywhere", || {
                value(member) == Some(Value::Int(6))
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A command entering through a member just elected, whose applies are held
/// at the leader before it, waits without keeping the database. It ends with
/// its own deadline or cancellation. Once the member leads no more, with its
/// applies still held, a command free to run anywhere runs at the new leader,
/// once, or is refused having run nowhere when no leader is known yet, and
/// one kept to this member is refused.
/// Bug prevented: the command waited with the database locked for an apply
/// that a member without the lead never reaches.
#[tokio::test(flavor = "multi_thread")]
async fn a_command_waiting_on_a_new_leader_is_routed_once_it_leads_no_more() {
    use coordinode_core::budget::BudgetStop;

    const INCREMENT: &str = "MATCH (n:Item {k: 1}) SET n.v = n.v + 1";
    let value = |member: &ReplicatedDatabase| {
        member
            .database()
            .read()
            .execute_cypher_shared(
                "MATCH (n:Item {k: 1}) RETURN n.v AS v",
                None,
                None,
                None,
                None,
            )
            .ok()
            .and_then(|read| read.rows.first().and_then(|row| row.get("v").cloned()))
    };
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        members[0]
            .execute(Statement::new("CREATE (:Item {k: 1, v: 1})"))
            .await
            .expect("the node");
        for member in &members {
            wait_until("every member holds the node", || {
                value(member) == Some(Value::Int(1))
            })
            .await;
        }
        let next = &members[1];
        let node = next.member().node();
        let (reached, release) = node.pause_apply_at(node.applied_index() + 1);
        for write in [
            "MATCH (n:Item {k: 1}) SET n.v = 4",
            "MATCH (n:Item {k: 1}) SET n.v = 5",
        ] {
            members[0]
                .execute(Statement::new(write))
                .await
                .expect("a write of the first leader");
        }
        reached.await.expect("the applies stopped");
        members[0]
            .transfer_leadership(2)
            .await
            .expect("hand the lead over");
        wait_until("the next member leads", || next.leader() == Some(2)).await;

        let timed = next
            .execute(Statement {
                requested: Requested {
                    deadline: Some(Instant::now() + Duration::from_millis(500)),
                    ..Requested::default()
                },
                ..Statement::new(INCREMENT)
            })
            .await;
        assert!(
            matches!(timed, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "the command ends with its own deadline: {timed:?}"
        );

        let cancel = CancelFlag::new();
        let cancelled = next.execute(Statement {
            requested: Requested {
                cancel: Some(cancel.clone()),
                ..Requested::default()
            },
            ..Statement::new(INCREMENT)
        });
        let anywhere = next.execute(Statement::new(INCREMENT));
        let kept_here = next.execute(Statement {
            placement: Placement::LeaderLocal,
            ..Statement::new(INCREMENT)
        });
        // Boxed, so awaiting each to its end gives the members back.
        let mut cancelled = Box::pin(cancelled);
        let mut commands = Box::pin(async { tokio::join!(anywhere, kept_here) });
        let early = tokio::time::timeout(Duration::from_millis(500), async {
            tokio::select! {
                _ = cancelled.as_mut() => "the one to be cancelled",
                _ = commands.as_mut() => "the others",
            }
        })
        .await;
        assert!(early.is_err(), "nothing they wait for has come: {early:?}");
        wait_until("the database is free while they wait", || {
            next.database().try_write().is_some()
        })
        .await;

        cancel.cancel();
        let cancelled = cancelled.await;
        assert!(
            matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "the command ends with its cancellation: {cancelled:?}"
        );

        let handed_back = async {
            node.raft()
                .trigger()
                .transfer_leader(1)
                .await
                .expect("hand the lead back");
        };
        let ((), (anywhere, kept_here)) = tokio::join!(handed_back, commands);
        assert!(
            matches!(kept_here, Err(DatabaseError::NotLeader { leader_id } ) if leader_id != Some(2)),
            "refused before it ran: {kept_here:?}"
        );
        match anywhere {
            // The member knew the new leader: this command ran there, and is
            // the one increment counted below.
            Ok(routed) => assert_eq!(routed.forwarded_to, Some(1)),
            // Between two leaderships the member knew no leader, and no
            // command waits for an election: this one ran nowhere. A command
            // of its own, given once a leader is known, is the one increment.
            Err(DatabaseError::NotLeader { leader_id: None }) => {
                wait_until("the first member leads again", || next.leader() == Some(1)).await;
                assert_eq!(
                    value(&members[0]),
                    Some(Value::Int(5)),
                    "the refused command ran nowhere"
                );
                let later = next
                    .execute(Statement::new(INCREMENT))
                    .await
                    .expect("a later command runs at the new leader");
                assert_eq!(later.forwarded_to, Some(1));
            }
            other => panic!("neither run at the new leader nor refused: {other:?}"),
        }
        drop(release);
        for member in &members {
            wait_until("one increment over the last write, everywhere", || {
                value(member) == Some(Value::Int(6))
            })
            .await;
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// While one namespace is held on the leader (a commit in flight in it that
/// never lands, and the opening of its trees) and a member is cut off,
/// another namespace of the same group works as usual before the member
/// returns: its ordinary commands, an index built in it and chosen by its
/// reads, a namespace created and opened beside it, its storage settings
/// changed, and a namespace the cut-off member knew dropped. Once the member
/// is back, it holds every one of those effects itself. Bug prevented: one
/// namespace's commit in flight or slow open held every other namespace's
/// reads, index builds and catalog changes on the member, the drop's apply
/// included.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_held_namespace_holds_back_no_other_namespaces_work() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner};
    use coordinode_storage::engine::scope::TreeId;

    // The read of `code` both checks below run: its plan and its rows.
    fn read_of(code: &str) -> String {
        format!("MATCH (n:Item) WHERE n.code = '{code}' RETURN n.code AS code")
    }
    // Whether `db`'s read of `code` goes through the index.
    fn index_scan(db: &parking_lot::RwLock<Database>, code: &str) -> bool {
        db.read()
            .explain_cypher(&read_of(code))
            .is_ok_and(|plan| plan.contains("IndexScan(n:Item ON item_code(code))"))
    }
    // How many `Item` nodes `db` holds.
    fn items(db: &parking_lot::RwLock<Database>) -> usize {
        db.write()
            .execute_cypher("MATCH (n:Item) RETURN n")
            .map(|rows| rows.len())
            .unwrap_or(0)
    }
    // The codes the read `index_scan` checks returns for `code`; a refused
    // read is its error, never an empty answer.
    fn found(db: &parking_lot::RwLock<Database>, code: &str) -> Result<Vec<Value>, String> {
        db.write()
            .execute_cypher(&read_of(code))
            .map(|rows| rows.iter().map(|row| row["code"].clone()).collect())
            .map_err(|e| e.to_string())
    }
    let code = |code: &str| Ok(vec![Value::String(code.into())]);
    let none: Result<Vec<Value>, String> = Ok(Vec::new());
    let unknown = |served: Result<Arc<parking_lot::RwLock<Database>>, DatabaseError>| {
        matches!(served, Err(DatabaseError::UnknownNamespace(_)))
    };
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let served =
            |m: usize, name: &str| members[m].member().served_database().in_namespace(name);
        for name in ["a", "b", "gone"] {
            members[0].database().read().create_namespace(name).unwrap();
        }
        served(0, "b")
            .unwrap()
            .write()
            .execute_cypher("CREATE (:Item {code: 'x0'})")
            .unwrap();
        wait_until("member 3 holds b's row and the namespace to drop", || {
            served(2, "gone").is_ok() && served(2, "b").is_ok_and(|db| items(&db) == 1)
        })
        .await;
        nemesis::isolate(3, &[1, 2]);

        let engine = members[0].database().read().engine_shared();
        let deployment = Arc::clone(engine.deployment());
        let pending = Arc::clone(engine.pending_commits());
        let oracle = engine.oracle().expect("an oracle");
        let a = deployment.namespace_id("a").unwrap();
        assert!(!deployment.namespace_is_open(a), "a was never used");
        // A commit in flight in a that never lands, and a's trees held
        // mid-open: both stay until the member is back.
        let (_, in_flight) = pending
            .admit(
                || oracle.next().as_raw(),
                vec![(TreeId::namespace(a, Partition::Node), b"held".to_vec())],
                Vec::new(),
                (
                    EffectOwner::Namespace(a),
                    coordinode_storage::engine::pending::Footprint::Unknown,
                ),
                AdmissionWait::Refuse,
                None,
            )
            .expect("a commit in flight in a");
        let opening = deployment.hold_namespace_opening(a);

        let b = served(0, "b").unwrap();
        b.write()
            .execute_cypher("CREATE (:Item {code: 'x1'})")
            .expect("an ordinary write in b");
        assert_eq!(items(&b), 2, "b reads its own writes");
        b.write()
            .execute_cypher("CREATE INDEX item_code ON :Item(code)")
            .expect("CREATE INDEX in b");
        wait_until("b's reads go through its new index", || {
            index_scan(&b, "x1")
        })
        .await;
        assert_eq!(
            found(&b, "x1"),
            code("x1"),
            "the index finds the row written before it"
        );
        assert_eq!(
            found(&b, "x0"),
            code("x0"),
            "the index holds the earlier row"
        );

        let lz4 = NamespaceStorage {
            compression: Some(BlockCodec::Lz4),
            ..NamespaceStorage::default()
        };
        let database = members[0].database();
        database.read().create_namespace("fresh").unwrap();
        // The new namespace's first use opens its trees: off the runtime, so
        // an open waiting for a's is seen while a is still held, and a is let
        // go before the open is waited for.
        let primary = Arc::clone(database);
        let mut first_use = tokio::task::spawn_blocking(move || -> Result<(), DatabaseError> {
            let mut fresh = primary.read().session("fresh")?;
            fresh.execute_cypher("CREATE (:Item {code: 'f0'})")?;
            Ok(())
        });
        let while_held = tokio::time::timeout(Duration::from_secs(10), &mut first_use).await;
        let Ok(first_use) = while_held else {
            drop(opening);
            drop(in_flight);
            let _ = first_use.await;
            panic!("the new namespace's first use waited for a's held open");
        };
        first_use
            .expect("the first use ran")
            .expect("a write in the new namespace");
        database.read().set_namespace_storage("b", lz4).unwrap();
        database.read().drop_namespace("gone").unwrap();
        assert!(
            unknown(served(0, "gone")),
            "the leader serves the dropped namespace"
        );

        // Member 3 itself still shows what it held before the cut.
        let cut_off = served(2, "b").expect("b on member 3");
        assert_eq!(found(&cut_off, "x0"), code("x0"));
        assert_eq!(
            found(&cut_off, "x1"),
            none,
            "member 3 answers its read of b's later row, and without the row"
        );
        assert!(
            served(2, "gone").is_ok(),
            "member 3 lost the namespace before the drop reached it"
        );
        assert!(
            unknown(served(2, "fresh")),
            "member 3 has the new namespace"
        );
        drop(cut_off);

        nemesis::heal();
        drop(opening);
        drop(in_flight);
        wait_until("member 3 finds b's rows through its index", || {
            served(2, "b").is_ok_and(|db| {
                index_scan(&db, "x1")
                    && found(&db, "x1") == code("x1")
                    && found(&db, "x0") == code("x0")
            })
        })
        .await;
        wait_until("member 3 holds the catalog changes", || {
            let catalog = members[2]
                .database()
                .read()
                .namespaces()
                .unwrap_or_default();
            let storage = |name: &str| {
                catalog
                    .iter()
                    .find(|info| info.name == name && !info.dropping)
                    .map(|info| info.storage)
            };
            storage("b") == Some(lz4)
                && storage("fresh").is_some()
                && storage("gone").is_none()
                && served(2, "fresh").is_ok_and(|db| found(&db, "f0") == code("f0"))
        })
        .await;
        assert!(
            unknown(served(2, "gone")),
            "member 3 still serves the dropped namespace"
        );
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// A causal read reaching a member held below its bound is sent once,
/// before it runs, to a member its preference permits, and served there in
/// one call: to the leader for a read anyone may serve, with no wait at all;
/// to the other follower for a read only a follower may serve, never to the
/// leader. The target never sends it on.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_behind_its_bound_goes_once_to_a_member_that_can_serve_it() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        // Member 3 hears nothing of consensus from here on; the members'
        // command channel still reaches it.
        nemesis::isolate(3, &[1, 2]);
        let written = members[0]
            .ingress()
            .execute(Statement::new("CREATE (:Fresh {k: 1})"))
            .await
            .expect("the leader writes C");
        let c = written.value.stats.commit_ts;
        assert!(c > 0, "the write's commit timestamp");
        wait_until("member 2 applies C", || count(&members[1], "Fresh") == 1).await;
        assert_eq!(count(&members[2], "Fresh"), 0, "member 3 is held below C");

        // An immediate read refuses at once; an ordinary one waits.
        let read = |preference: ReadPreference, readiness| Statement {
            requested: Requested {
                read_concern: Some(ReadConcernLevel::Majority),
                after_ts: c,
                readiness,
                read_preference: Some(preference),
                ..Requested::default()
            },
            ..Statement::new("MATCH (n:Fresh) RETURN n.k AS k")
        };
        // The leader serves C at once from here on: a zero wait is then
        // about member 3 alone.
        let deadline = Instant::now() + Duration::from_secs(30);
        while members[0]
            .ingress()
            .execute(read(
                ReadPreference::Primary,
                coordinode_core::txn::read_concern::Readiness::Immediate,
            ))
            .await
            .is_err()
        {
            assert!(Instant::now() < deadline, "the leader serves C");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Anyone may serve it: the leader does, though the read allows no
        // wait.
        let nearest = members[2]
            .ingress()
            .execute(read(
                ReadPreference::Nearest,
                coordinode_core::txn::read_concern::Readiness::Immediate,
            ))
            .await
            .expect("served after one hop");
        assert_eq!(nearest.forwarded_to, Some(1));
        assert_eq!(nearest.value.rows.len(), 1, "the read sees C");

        // Only a follower may serve it: the other follower does.
        let strict = members[2]
            .ingress()
            .execute(read(
                ReadPreference::Secondary,
                coordinode_core::txn::read_concern::Readiness::Await,
            ))
            .await
            .expect("served by the other follower");
        assert_eq!(strict.forwarded_to, Some(2), "never the leader");
        assert_eq!(strict.value.rows.len(), 1);

        nemesis::heal();
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// A transaction belongs to the caller that opened it, whichever member a
/// command comes through: a command acting for another subject, issuer or
/// namespace under the same ID is refused as if no such transaction were
/// open, before it reads or writes anything, and the owner's transaction
/// carries on untouched. Knowing an ID grants nothing.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_answers_only_the_caller_that_opened_it() {
    use coordinode_core::txn::command::Principal;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let acting = |subject: &str, trust_scope: &str, namespace: &str| {
            ActingContext::Principal(Principal {
                subject: subject.into(),
                trust_scope: trust_scope.into(),
                namespace: namespace.into(),
            })
        };
        let alice = acting("alice", "idp", "default");
        // alice writes with the right a write needs; what is checked here is
        // that her transaction answers nobody else.
        members[0]
            .database()
            .read()
            .change_access(
                &ActingContext::Trusted,
                coordinode_embed::AccessChange::Grant {
                    namespace: "default".into(),
                    grantee: coordinode_embed::GranteeName::Principal(
                        coordinode_embed::PrincipalId::new("alice", "idp").expect("principal"),
                    ),
                    role: coordinode_embed::NamespaceRole::Writer,
                },
            )
            .expect("grant alice writer");
        let id = draw_transaction_id();
        let as_actor = |actor: &ActingContext, query: &str| RoutedStatement {
            actor: actor.clone(),
            ..in_transaction(id, query)
        };
        let run = |member: &ReplicatedDatabase, statement: RoutedStatement| {
            let ingress = member.ingress().clone();
            async move {
                ingress
                    .execute_in_transaction(statement, &CancelFlag::new(), Placement::Anywhere)
                    .await
            }
        };

        members[1]
            .ingress()
            .begin(
                RoutedBegin {
                    actor: alice.clone(),
                    ..begin_of(id)
                },
                Placement::Anywhere,
            )
            .await
            .expect("alice begins through follower 2");
        run(&members[1], as_actor(&alice, "CREATE (:Owned {k: 1})"))
            .await
            .expect("alice writes");

        for intruder in [
            acting("mallory", "idp", "default"),
            acting("alice", "other-idp", "default"),
            acting("alice", "idp", "other-app"),
            ActingContext::Trusted,
        ] {
            let read = run(
                &members[2],
                as_actor(&intruder, "MATCH (n:Owned) RETURN count(n) AS c"),
            )
            .await;
            assert!(
                matches!(read, Err(DatabaseError::UnknownTransaction(t)) if t == id),
                "{intruder:?} reads nothing of it: {read:?}"
            );
            let commit = members[2]
                .ingress()
                .commit(
                    RoutedCommit {
                        actor: intruder.clone(),
                        ..commit_of(id)
                    },
                    Placement::Anywhere,
                )
                .await;
            assert!(
                matches!(commit, Err(DatabaseError::UnknownTransaction(t)) if t == id),
                "{intruder:?} commits nothing: {commit:?}"
            );
        }

        let own = run(
            &members[2],
            as_actor(&alice, "MATCH (n:Owned) RETURN count(n) AS c"),
        )
        .await
        .expect("alice carries on through another member");
        assert_eq!(own.value.rows, vec![vec![Value::Int(1)]]);
        members[2]
            .ingress()
            .commit(
                RoutedCommit {
                    actor: alice.clone(),
                    ..commit_of(id)
                },
                Placement::Anywhere,
            )
            .await
            .expect("alice commits");
        for m in &members {
            wait_until("the owner's write reaches every member", || {
                count(m, "Owned") == 1
            })
            .await;
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A transaction moves between members after each successful answer: each
/// command goes through the other follower once the one before it answered,
/// and sees exactly the commands sent before it.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_moves_between_members_after_each_answer() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let id = draw_transaction_id();
        members[1]
            .ingress()
            .begin(begin_of(id), Placement::Anywhere)
            .await
            .expect("begun");

        for k in 0..12_i64 {
            let mut statement = in_transaction(
                id,
                "MATCH (n:Seq) WITH count(n) AS i CREATE (:Seq {i: i, k: $k})",
            );
            statement.params.insert("k".into(), Value::Int(k));
            members[1 + (k as usize % 2)]
                .ingress()
                .execute_in_transaction(statement, &CancelFlag::new(), Placement::Anywhere)
                .await
                .expect("each command ran");
        }
        let order = run_in(
            &members[2],
            id,
            "MATCH (n:Seq) WHERE n.i <> n.k RETURN count(n) AS out_of_order",
        )
        .await
        .expect("read back");
        assert_eq!(
            order.value.rows,
            vec![vec![Value::Int(0)]],
            "every command saw exactly the ones sent before it"
        );
        members[1]
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await
            .expect("committed");
        for m in &members {
            wait_until("the pipeline's writes reach every member", || {
                count(m, "Seq") == 12
            })
            .await;
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// One transaction through two followers: begun through one, written and
/// read back through the other, committed through the first. Its writes are
/// its own until the commit, then land on every member once. A start naming
/// the open ID is refused, a second commit finds nothing, and a leader-local
/// start off the leader is refused naming the leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_runs_through_two_followers() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let id = draw_transaction_id();

        members[1]
            .ingress()
            .begin(begin_of(id), Placement::Anywhere)
            .await
            .expect("begun through follower 2");
        run_in(&members[2], id, "CREATE (:InTxn {k: 1})")
            .await
            .expect("written through follower 3");
        let own = run_in(&members[2], id, "MATCH (n:InTxn) RETURN count(n) AS c")
            .await
            .expect("read back through follower 3");
        assert_eq!(
            own.value.rows,
            vec![vec![Value::Int(1)]],
            "it reads its own write"
        );
        assert_eq!(own.forwarded_to, Some(1), "run at the leader that holds it");
        assert_eq!(
            count(&members[0], "InTxn"),
            0,
            "nothing applied before commit"
        );

        let taken = members[2]
            .ingress()
            .begin(begin_of(id), Placement::Anywhere)
            .await;
        assert!(
            matches!(taken, Err(DatabaseError::TransactionIdInUse(t)) if t == id),
            "a start naming an open ID, got {taken:?}"
        );

        let receipt = members[1]
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await
            .expect("committed through follower 2");
        assert!(receipt.value.commit_ts.as_raw() > 0);
        assert_eq!(receipt.forwarded_to, Some(1));
        assert_eq!(receipt.leader, Some(1));
        for m in &members {
            wait_until("the transaction reaches every member", || {
                count(m, "InTxn") == 1
            })
            .await;
        }
        let again = members[2]
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await;
        assert!(
            matches!(again, Err(DatabaseError::UnknownTransaction(t)) if t == id),
            "a committed transaction is gone, got {again:?}"
        );

        let local = members[1]
            .ingress()
            .begin(begin_of(draw_transaction_id()), Placement::LeaderLocal)
            .await;
        assert!(
            matches!(local, Err(DatabaseError::NotLeader { leader_id: Some(1) })),
            "a leader-local start off the leader, got {local:?}"
        );

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A transaction does not outlive the lead it was begun in, whichever member
/// the host reaches it through: after the lead moves the new leader answers
/// that it knows no such transaction, the old leader leading again does not
/// revive it, and nothing of it lands anywhere.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_transaction_ends_with_its_lead_and_stays_ended() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let id = draw_transaction_id();
        members[1]
            .ingress()
            .begin(begin_of(id), Placement::Anywhere)
            .await
            .expect("begun through follower 2");
        run_in(&members[1], id, "CREATE (:LostWithItsLead {k: 1})")
            .await
            .expect("written through follower 2");

        hand_over(&members, 3).await;
        let gone = run_in(&members[1], id, "RETURN 1 AS one").await;
        assert!(
            matches!(gone, Err(DatabaseError::UnknownTransaction(t)) if t == id),
            "the new leader never held it, got {gone:?}"
        );

        hand_over(&members, 1).await;
        let still = members[1]
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await;
        assert!(
            matches!(still, Err(DatabaseError::UnknownTransaction(t)) if t == id),
            "leading again does not revive it, got {still:?}"
        );
        members[0]
            .execute(Statement::new("CREATE (:Marker {k: 1})"))
            .await
            .expect("a marker through the leader");
        for m in &members {
            wait_until("the marker reaches every member", || {
                count(m, "Marker") == 1
            })
            .await;
            assert_eq!(count(m, "LostWithItsLead"), 0, "nothing of it landed");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A transaction a host opened through a follower and then left idle ends at
/// the leader with its timeout outcome, without any further command: one
/// begun to roll back leaves nothing and answers a late commit as expired;
/// one begun to commit at expiry lands on every member exactly once, and its
/// operation resolves to that commit through any member.
#[tokio::test(flavor = "multi_thread")]
async fn an_idle_routed_transaction_ends_with_its_timeout_outcome() {
    use coordinode_core::txn::command::TimeoutOutcome;
    use coordinode_embed::TransactionEnd;
    use coordinode_embed::operation::{
        IssuerId, OperationDescriptor, OperationId, OperationOutcome, Resolve,
    };
    use coordinode_embed::replication::routing::{RoutedOperationAnswer, RoutedOperationCall};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        for m in &members {
            m.database()
                .write()
                .set_interactive_idle_timeout(Duration::from_millis(300));
        }
        let ingress = members[1].ingress();

        let issuer = IssuerId([0x3c; 16]);
        let enrolled = ingress
            .operation(
                ActingContext::Trusted,
                RoutedOperationCall::Enroll(issuer),
                Placement::Anywhere,
            )
            .await
            .expect("enrolled through a follower");
        let RoutedOperationAnswer::Enrolled {
            incarnation,
            next_sequence,
            deployment,
        } = enrolled.value
        else {
            panic!("an enrollment answers with its incarnation: {enrolled:?}");
        };
        let op = OperationDescriptor {
            op: OperationId {
                issuer,
                incarnation,
                sequence: next_sequence,
            },
            deployment,
        };

        let rolled = draw_transaction_id();
        ingress
            .begin(begin_of(rolled), Placement::Anywhere)
            .await
            .expect("begun to roll back");
        run_in(&members[1], rolled, "CREATE (:RolledAtExpiry {k: 1})")
            .await
            .expect("written");
        let committed = draw_transaction_id();
        ingress
            .begin(
                RoutedBegin {
                    timeout_outcome: Some(TimeoutOutcome::Commit),
                    operation: Some(op),
                    ..begin_of(committed)
                },
                Placement::Anywhere,
            )
            .await
            .expect("begun to commit at expiry");
        run_in(&members[1], committed, "CREATE (:CommittedAtExpiry {k: 1})")
            .await
            .expect("written");

        // Nothing more is sent: the leader's reaper ends both.
        for m in &members {
            wait_until("the transaction committed at expiry lands", || {
                count(m, "CommittedAtExpiry") == 1
            })
            .await;
        }
        let late = ingress.commit(commit_of(rolled), Placement::Anywhere).await;
        assert!(
            matches!(
                late,
                Err(DatabaseError::TransactionAborted {
                    end: TransactionEnd::IdleExpired,
                    ..
                })
            ),
            "a late commit of the rolled-back one, got {late:?}"
        );
        let resolved = members[2]
            .ingress()
            .operation(
                ActingContext::Trusted,
                RoutedOperationCall::Resolve(op, Resolve::Lookup),
                Placement::Anywhere,
            )
            .await
            .expect("resolved through another follower");
        assert!(
            matches!(
                resolved.value,
                RoutedOperationAnswer::Outcome(OperationOutcome::Committed { .. })
            ),
            "the operation resolves to the commit at expiry: {resolved:?}"
        );

        members[0]
            .execute(Statement::new("CREATE (:Marker {k: 1})"))
            .await
            .expect("a marker through the leader");
        for m in &members {
            wait_until("the marker reaches every member", || {
                count(m, "Marker") == 1
            })
            .await;
            assert_eq!(
                count(m, "RolledAtExpiry"),
                0,
                "the rolled-back one left nothing"
            );
            assert_eq!(count(m, "CommittedAtExpiry"), 1, "committed once");
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Node `id`'s security context under an embedding host's profile, which
/// identifies peers as `adapter` says.
fn host_context(
    id: u64,
    adapter: &Arc<coordinode_test_fixtures::pki::UriAdapter>,
) -> Arc<coordinode_embed::replication::SecurityContext> {
    let (chain, key) = PKI.node_credentials(id);
    Arc::new(
        coordinode_embed::replication::SecurityContext::new(
            PKI.crypto_provider(),
            chain,
            key,
            PKI.host_profile(Arc::clone(adapter)),
        )
        .expect("a node security context"),
    )
}

/// A group of members `1..=dirs.len()` under the host profile of `adapter`.
async fn host_group(
    dirs: &[tempfile::TempDir],
    adapter: &Arc<coordinode_test_fixtures::pki::UriAdapter>,
) -> Vec<ReplicatedDatabase> {
    let ports: Vec<u16> = dirs.iter().map(|_| alloc_port()).collect();
    let founder = open_under(
        1,
        dirs[0].path(),
        ports[0],
        Founding::Form { deployment: None },
        ElectionPreference::Ordinary,
        host_context(1, adapter),
    )
    .await
    .unwrap();
    let enrollment = founder.enrollment(addr(ports[0])).expect("enrollment");
    let mut members = vec![founder];
    for (i, dir) in dirs.iter().enumerate().skip(1) {
        let id = i as u64 + 1;
        // A joiner's open returns once it serves, which the leader's adding
        // it brings about.
        let (joined, added) = tokio::join!(
            open_under(
                id,
                dir.path(),
                ports[i],
                Founding::Join(enrollment.clone()),
                ElectionPreference::Ordinary,
                host_context(id, adapter),
            ),
            members[0].add_learner(id, addr(ports[i]), PKI.host_identity(id, adapter)),
        );
        added.unwrap();
        members.push(joined.unwrap());
        members[0].promote(id).await.unwrap();
    }
    members
}

/// The credentials a routed transaction travels under change while it is
/// open. A member renewing its certificate keeps sending the transaction's
/// commands; once the host revokes a member, the leader stops taking its
/// commands on the connection already made, so a statement sent through it
/// runs nowhere, and the transaction carries on through another member
/// with nothing of that statement in it.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_transaction_outlives_a_renewal_and_a_revoked_member() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let adapter = coordinode_test_fixtures::pki::UriAdapter::new("host-routing");
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let members = host_group(&dirs, &adapter).await;
        followers_reach_the_leader(&members).await;
        let id = draw_transaction_id();
        members[1]
            .ingress()
            .begin(begin_of(id), Placement::Anywhere)
            .await
            .expect("begun through follower 2");
        run_in(&members[1], id, "CREATE (:Credentials {step: 'before'})")
            .await
            .expect("written before the renewal");

        let (chain, key) = PKI.node_credentials(2);
        members[1]
            .security()
            .expect("peers")
            .update_credentials(chain, key)
            .expect("a renewal keeping the identity");
        run_in(&members[1], id, "CREATE (:Credentials {step: 'renewed'})")
            .await
            .expect("written after the renewal");

        adapter.revoke(&PKI.spiffe_id(2));
        members[0].security().expect("peers").reverify_peers();
        let refused = run_in(&members[1], id, "CREATE (:Credentials {step: 'revoked'})").await;
        assert!(
            matches!(
                refused,
                Err(DatabaseError::PeerUnreachable { .. }
                    | DatabaseError::PeerOutcomeUnknown { .. })
            ),
            "a revoked member's command, got {refused:?}"
        );

        let receipt = members[2]
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await
            .expect("committed through follower 3");
        assert_eq!(receipt.forwarded_to, Some(1));
        let rows = members[0]
            .database()
            .write()
            .execute_cypher("MATCH (n:Credentials) RETURN n.step AS step ORDER BY step")
            .unwrap();
        let steps: Vec<_> = rows.iter().map(|row| row.get("step").cloned()).collect();
        assert_eq!(
            steps,
            vec![
                Some(Value::String("before".into())),
                Some(Value::String("renewed".into())),
            ],
            "the revoked member's statement ran nowhere"
        );

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A write that reaches a follower goes to the leader before anything of it
/// runs there: the follower's admission names the leader for it, while a
/// read the follower may serve runs where it is. Running it first and
/// learning from consensus that it cannot be taken would cost the whole
/// statement twice.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_on_a_follower_is_sent_to_the_leader_before_it_runs() {
    use coordinode_embed::replication::admission::{Admission, Requested};

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let admitter = members[1].ingress().admitter().clone();
        // A session that reads from the nearest member sends its writes with
        // the same settings.
        let nearest = Requested {
            read_preference: Some(ReadPreference::Nearest),
            ..Requested::default()
        };

        for write in [
            "CREATE (:Forwarded {k: 1})",
            "MATCH (n:Forwarded) SET n.k = 2",
            "CALL { CREATE (:Forwarded {k: 3}) }",
        ] {
            let admitted = admitter
                .admit(write, &nearest, false)
                .await
                .expect("admitted");
            assert!(
                matches!(admitted, Admission::Forward(1)),
                "{write}: {admitted:?}"
            );
        }
        let read = admitter
            .admit("MATCH (n:Forwarded) RETURN n", &nearest, false)
            .await
            .expect("admitted");
        assert!(matches!(read, Admission::Run(_)), "{read:?}");

        // Routed once already, a write the member cannot take is refused
        // naming the leader, never routed on.
        let routed = admitter
            .admit("CREATE (:Forwarded {k: 4})", &nearest, true)
            .await;
        assert!(
            matches!(routed, Err(DatabaseError::NotLeader { leader_id: Some(1) })),
            "{routed:?}"
        );

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A read that reaches a follower with no complete view is sent on at once,
/// ordinary and immediate, causal or not: to the leader, which its preference
/// permits, and the leader answers it. It is sent once: arriving already
/// routed it waits here, or is refused when it may not wait. So does a read
/// with nowhere to go, a follower-only one in a group of two: it ends with
/// its deadline or its cancel, and runs here once the view is there.
/// Bug prevented: the follower spent the read's whole time waiting for its
/// own view beside a leader ready to answer; and one installing a snapshot
/// reported the deadline as passed the moment the read arrived.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_on_a_follower_with_no_view_goes_to_the_leader_before_it_waits() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::txn::read_concern::{ReadConcernLevel, Readiness};
    use coordinode_embed::db::ReadFenceFailure;
    use coordinode_embed::replication::admission::Admission;

    const READ: &str = "MATCH (n:Kept) RETURN n.k AS k";
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let (leader, follower) = (&members[0], &members[1]);
        let written = leader
            .execute(Statement::new("CREATE (:Kept {k: 1})"))
            .await
            .expect("write");
        let receipt = written.value.stats.commit_ts;
        let engine = follower.database().read().engine_shared();
        wait_until("the follower settles the write", || {
            engine.settled_view().is_some_and(|view| view > receipt)
        })
        .await;
        let admitter = follower.ingress().admitter().clone();
        let admitted = |preference, readiness, deadline: Option<Duration>| Requested {
            read_preference: Some(preference),
            readiness,
            deadline: deadline.map(|left| Instant::now() + left),
            ..Requested::default()
        };
        let (nearest, secondary) = (ReadPreference::Nearest, ReadPreference::Secondary);

        // First while a snapshot is being installed, then with a tree that
        // stands ahead of the applies: no view either way.
        for installing in [true, false] {
            if installing {
                engine.deployment().begin_install();
            } else {
                let store = Arc::clone(&engine);
                tokio::task::spawn_blocking(move || {
                    let mut copy = store.copy_partition(Partition::Counter).expect("copy");
                    // Further than this group's log goes in the test.
                    copy.position.as_mut().expect("a log position").next += 1_000_000;
                    store
                        .install_partition(Partition::Counter, &copy, true)
                        .expect("install ahead");
                })
                .await
                .unwrap();
            }
            assert_eq!(engine.settled_view(), None, "installing: {installing}");

            for readiness in [Readiness::Await, Readiness::Immediate] {
                for after_ts in [0, receipt] {
                    let case = format!("installing {installing}, {readiness:?}, after {after_ts}");
                    let mut requested = admitted(nearest, readiness, None);
                    requested.after_ts = after_ts;
                    if after_ts > 0 {
                        requested.read_concern = Some(ReadConcernLevel::Majority);
                    }
                    let sent = admitter.admit(READ, &requested, false).await;
                    assert!(
                        matches!(
                            &sent,
                            Ok(Admission::ForwardRead(forward))
                                if forward.to == 1
                                    && forward.preference == nearest
                                    && forward.readiness == readiness
                        ),
                        "{case}: {sent:?}"
                    );
                    // The answer is the leader's: a view of its own is there.
                    let answer = follower
                        .execute(Statement {
                            requested,
                            ..Statement::new(READ)
                        })
                        .await
                        .unwrap_or_else(|e| panic!("{case}: {e:?}"));
                    assert_eq!(answer.forwarded_to, Some(1), "{case}");
                    assert_eq!(answer.value.rows, vec![vec![Value::Int(1)]], "{case}");
                }
            }

            // Routed here already, or with no other member to serve it.
            for (preference, routed) in [(nearest, true), (secondary, false)] {
                let case = format!("installing {installing}, {preference:?}, routed {routed}");
                let at_once = admitted(preference, Readiness::Immediate, None);
                let refused = admitter.admit(READ, &at_once, routed).await;
                assert!(
                    matches!(
                        refused,
                        Err(DatabaseError::ReadNotReady { .. }
                            | DatabaseError::ReadFence {
                                kind: ReadFenceFailure::NotReady,
                                ..
                            })
                    ),
                    "{case}: {refused:?}"
                );

                let left = Duration::from_millis(200);
                let short = admitted(preference, Readiness::Await, Some(left));
                let began = Instant::now();
                let ended = admitter.admit(READ, &short, routed).await;
                assert!(
                    matches!(ended, Err(DatabaseError::Budget(BudgetStop::Deadline))),
                    "{case}: {ended:?}"
                );
                assert!(
                    Some(Instant::now()) >= short.deadline,
                    "{case}: out of time after {:?}",
                    began.elapsed()
                );

                let cancel = CancelFlag::new();
                let mut cancellable = admitted(preference, Readiness::Await, None);
                cancellable.cancel = Some(cancel.clone());
                let mut waiting = std::pin::pin!(admitter.admit(READ, &cancellable, routed));
                // Polled once, it has run to where it waits.
                let first =
                    std::future::poll_fn(|cx| std::task::Poll::Ready(waiting.as_mut().poll(cx)))
                        .await;
                assert!(first.is_pending(), "{case}: {first:?}");
                cancel.cancel();
                let ended = waiting.await;
                assert!(
                    matches!(ended, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
                    "{case}: {ended:?}"
                );
            }

            if installing {
                let ordinary = admitted(secondary, Readiness::Await, None);
                let mut waiting = std::pin::pin!(admitter.admit(READ, &ordinary, false));
                let first =
                    std::future::poll_fn(|cx| std::task::Poll::Ready(waiting.as_mut().poll(cx)))
                        .await;
                assert!(first.is_pending(), "{first:?}");
                engine.deployment().finish_install();
                let here = waiting.await;
                assert!(matches!(here, Ok(Admission::Run(_))), "{here:?}");
            }
        }
        drop(engine);
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A read by a log position the follower has applied but whose commits the
/// group has not closed yet goes to the leader as one behind a timestamp
/// does: the follower has a view, and it does not hold the position. With
/// nowhere to go, or routed once already, it waits here for them to close.
/// Bug prevented: an applied position passed for a met one, so the read
/// stayed on the follower and waited, or was refused, beside the leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_by_a_position_applied_and_not_closed_goes_to_the_leader() {
    use coordinode_core::txn::read_concern::{HistoryPosition, ReadConcernLevel, Readiness};
    use coordinode_embed::replication::admission::Admission;

    const READ: &str = "MATCH (n:Open) RETURN n.k AS k";
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let (leader, follower) = (&members[0], &members[1]);
        let settled = follower.database().read().engine_shared();
        wait_until("the follower has a view", || {
            settled.settled_view().is_some()
        })
        .await;

        // Holds the group's closed bound below every commit after it.
        let engine = leader.database().read().engine_shared();
        let oracle = engine.oracle().expect("an oracle");
        let (low, held) = engine
            .pending_commits()
            .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
            .expect("hold a commit in flight");
        let written = leader
            .execute(Statement::new("CREATE (:Open {k: 1})"))
            .await
            .expect("write");
        let receipt = written.value.stats.commit_ts;
        assert!(low < receipt, "{low} is held below {receipt}");
        let ran_at = leader.member().node().read_fence();
        let position = HistoryPosition {
            history: ran_at.history().expect("a formed group"),
            index: ran_at.applied_index(),
        };
        wait_until("the follower applies the position", || {
            follower.member().node().read_fence().applied_index() >= position.index
        })
        .await;
        assert!(
            settled.settled_view().is_some_and(|view| view <= receipt),
            "the follower has a view, below the write"
        );

        let admitter = follower.ingress().admitter().clone();
        let by_position = |preference, readiness| Requested {
            read_concern: Some(ReadConcernLevel::Majority),
            read_preference: Some(preference),
            after_position: Some(position),
            readiness,
            ..Requested::default()
        };
        for readiness in [Readiness::Await, Readiness::Immediate] {
            let requested = by_position(ReadPreference::Nearest, readiness);
            let sent = admitter.admit(READ, &requested, false).await;
            assert!(
                matches!(
                    &sent,
                    Ok(Admission::ForwardRead(forward))
                        if forward.to == 1 && forward.readiness == readiness
                ),
                "{readiness:?}: {sent:?}"
            );
        }

        let nearest = by_position(ReadPreference::Nearest, Readiness::Await);
        let secondary = by_position(ReadPreference::Secondary, Readiness::Await);
        let mut routed = std::pin::pin!(admitter.admit(READ, &nearest, true));
        let mut unroutable = std::pin::pin!(admitter.admit(READ, &secondary, false));
        // Polled once, each has run to where it waits.
        let first = std::future::poll_fn(|cx| {
            std::task::Poll::Ready((routed.as_mut().poll(cx), unroutable.as_mut().poll(cx)))
        })
        .await;
        assert!(first.0.is_pending() && first.1.is_pending(), "{first:?}");
        drop(held);
        for admitted in [routed.await, unroutable.await] {
            match admitted {
                Ok(Admission::Run(admitted)) => assert!(
                    admitted.read_concern.after_ts >= Some(receipt),
                    "the view must hold the position: {admitted:?}"
                ),
                other => panic!("not served here: {other:?}"),
            }
        }
        drop((engine, settled));
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A linearizable read on the leader is answered once a commit of its
/// barrier's prefix, applied but still registered by its writer, lands; it is
/// never refused as not ready for the bound the member chose for it, with no
/// wait asked by the client. The registration stands for the moment between
/// a commit's apply and its writer's withdrawal.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_read_waits_out_a_commit_of_its_prefix_in_flight() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;
    use coordinode_embed::replication::admission::Admission;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..1).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        let leader = &members[0];
        leader
            .database()
            .write()
            .execute_cypher("CREATE (:Fenced {k: 1})")
            .unwrap();
        let pending = Arc::clone(leader.database().read().engine().pending_commits());
        let held = Duration::from_millis(100);
        // Set just before the commit lands: a read answered while it is still
        // unset was answered with the commit in flight. Judged by this rather
        // than by the time the read took, which a late wakeup of this thread
        // after the registration shortens below `held`.
        let landing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (registered, is_registered) = std::sync::mpsc::channel();
        let release = std::thread::spawn({
            let landing = Arc::clone(&landing);
            move || {
                // At the bottom of the clock, so within every bound a barrier
                // gives.
                let (_, admission) = pending
                    .admit_allocated(|| 1, Vec::new(), Vec::new(), None)
                    .expect("register a commit in flight");
                registered.send(()).unwrap();
                std::thread::sleep(held);
                landing.store(true, std::sync::atomic::Ordering::Release);
                drop(admission);
            }
        });
        is_registered.recv().unwrap();
        let linearizable = Requested {
            read_concern: Some(ReadConcernLevel::Linearizable),
            read_preference: Some(ReadPreference::Primary),
            ..Requested::default()
        };
        let admitted = match leader
            .ingress()
            .admitter()
            .admit("MATCH (n:Fenced) RETURN n.k", &linearizable, false)
            .await
            .expect("admitted")
        {
            Admission::Run(admitted) => admitted,
            other => panic!("the leader sent its own read away: {other:?}"),
        };
        let rows = leader
            .database()
            .read()
            .execute_cypher_shared(
                "MATCH (n:Fenced) RETURN n.k",
                None,
                None,
                Some(&admitted.read_concern),
                admitted.write_concern.as_ref(),
            )
            .expect("answered at the bound once its commit landed");
        assert_eq!(rows.rows.len(), 1);
        assert!(
            landing.load(std::sync::atomic::Ordering::Acquire),
            "answered before the commit landed"
        );
        release.join().unwrap();

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A transaction opened through a follower opens with its first statement:
/// the statement carries the start, and the leader opens the transaction and
/// runs the statement in it in one call, with no begin before it. A second
/// start under the same ID is refused before its statement runs, and the
/// transaction it names carries on untouched.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_opens_with_its_first_statement() {
    use coordinode_embed::replication::routing::TransactionStart;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let id = draw_transaction_id();
        let starting = |query: &str| RoutedStatement {
            start: Some(TransactionStart::default()),
            ..in_transaction(id, query)
        };
        let ingress = members[1].ingress();

        let first = ingress
            .execute_in_transaction(
                starting("CREATE (:Started {k: 1})"),
                &CancelFlag::new(),
                Placement::Anywhere,
            )
            .await
            .expect("opened by its first statement");
        assert_eq!(first.forwarded_to, Some(1));

        let again = ingress
            .execute_in_transaction(
                starting("CREATE (:Started {k: 2})"),
                &CancelFlag::new(),
                Placement::Anywhere,
            )
            .await;
        assert!(
            matches!(again, Err(DatabaseError::TransactionIdInUse(t)) if t == id),
            "a second start under an open ID, got {again:?}"
        );

        let own = run_in(&members[2], id, "MATCH (n:Started) RETURN count(n) AS c")
            .await
            .expect("read back through another follower");
        assert_eq!(own.value.rows, vec![vec![Value::Int(1)]]);
        members[2]
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await
            .expect("committed");
        for m in &members {
            wait_until("the transaction reaches every member", || {
                count(m, "Started") == 1
            })
            .await;
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A linearizable read on a leader no quorum answers waits for as long as its
/// statement does: one with a deadline ends at it, as that deadline, and one
/// without a limit, as an embedded statement that names none is, waits on
/// until it is cancelled.
/// Bug prevented: the fence's own 10 s bound refused both before their time.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_read_waits_for_a_quorum_as_long_as_its_statement() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::txn::read_concern::{ReadConcernLevel, Readiness};
    use coordinode_raft::read_fence::READ_FENCE_TIMEOUT;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;

        nemesis::isolate(1, &[2, 3]);
        // The others elect only once the leader's lease has run out.
        wait_until("the others elect another leader", || {
            matches!(members[1].leader(), Some(2 | 3))
        })
        .await;

        let read = |deadline, cancel| Statement {
            requested: Requested {
                read_concern: Some(ReadConcernLevel::Linearizable),
                readiness: Readiness::Await,
                deadline,
                cancel,
                ..Requested::default()
            },
            ..Statement::new("MATCH (n:Any) RETURN n.k AS k")
        };
        let allowed = READ_FENCE_TIMEOUT + Duration::from_secs(1);
        let asked = Instant::now();
        let cancel = CancelFlag::new();
        {
            let limited = members[0].execute(read(Some(asked + allowed), None));
            let unlimited = members[0].execute(read(None, Some(cancel.clone())));
            let mut unlimited = std::pin::pin!(unlimited);
            tokio::select! {
                ended = limited => {
                    assert!(
                        matches!(ended, Err(DatabaseError::Budget(BudgetStop::Deadline))),
                        "ended by its deadline, got {ended:?}"
                    );
                    assert!(asked.elapsed() >= allowed, "ended after {:?}", asked.elapsed());
                }
                ended = &mut unlimited => panic!("a read without a limit ended: {ended:?}"),
            }
            cancel.cancel();
            let ended = unlimited.await;
            assert!(
                matches!(ended, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
                "ended by its cancellation, got {ended:?}"
            );
        }

        nemesis::heal();
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A leader cut off from its group, once the others elected another, takes
/// nothing more: a write, a transaction's statement and its commit through
/// it are refused, none applies there, and none reaches the group when the
/// link returns. A read it may serve itself is still answered, without
/// waiting for a leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_leader_cut_off_from_its_group_takes_nothing_more() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        members[0]
            .execute(Statement::new("CREATE (:BeforeTheSplit {k: 1})"))
            .await
            .expect("written while the group stands");
        let id = draw_transaction_id();
        members[0]
            .ingress()
            .begin(begin_of(id), Placement::Anywhere)
            .await
            .expect("begun on the leader before the split");

        nemesis::isolate(1, &[2, 3]);
        wait_until("the others elect another leader", || {
            matches!(members[1].leader(), Some(2 | 3))
        })
        .await;
        let cut_off = &members[0];

        // Refused as off the leader, typed, so the host knows it ran nothing.
        let write = cut_off
            .execute(Statement::new("CREATE (:CutOff {k: 1})"))
            .await;
        assert!(
            matches!(write, Err(DatabaseError::NotLeader { .. })),
            "the cut-off leader takes no write: {write:?}"
        );
        let statement = run_in(cut_off, id, "CREATE (:CutOff {k: 2})").await;
        assert!(
            matches!(statement, Err(DatabaseError::NotLeader { .. })),
            "nor a transaction's statement: {statement:?}"
        );
        // The refused statement ended its transaction: nothing commits.
        let commit = cut_off
            .ingress()
            .commit(commit_of(id), Placement::Anywhere)
            .await;
        assert!(
            matches!(
                commit,
                Err(DatabaseError::TransactionAborted { .. } | DatabaseError::UnknownTransaction(_))
            ),
            "a transaction begun before the split does not commit there: {commit:?}"
        );

        let near = cut_off
            .execute(Statement {
                requested: Requested {
                    read_preference: Some(ReadPreference::Nearest),
                    ..Requested::default()
                },
                ..Statement::new("MATCH (n:BeforeTheSplit) RETURN n.k AS k")
            })
            .await
            .expect("a read the member serves itself");
        assert_eq!(near.forwarded_to, None);
        assert_eq!(near.value.rows, vec![vec![Value::Int(1)]]);

        nemesis::heal();
        let leader = members[1].leader().expect("the group leads");
        members[(leader - 1) as usize]
            .execute(Statement::new("CREATE (:Marker {k: 1})"))
            .await
            .expect("a marker on the new leader");
        for m in &members {
            wait_until("the marker reaches every member", || {
                count(m, "Marker") == 1
            })
            .await;
            assert_eq!(
                count(m, "CutOff"),
                0,
                "nothing of the cut-off leader landed"
            );
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

/// Every `Cont` node.
const EVERY_CONT: &str = "MATCH (n:Cont) RETURN n.k AS k ORDER BY k";

/// The rows `member` answers `query` with itself, at timestamp `at` or, for
/// `0`, in the latest state, each with its values in the order of `columns`,
/// which are all an answer with rows has: a header names its columns in an
/// order of its own.
async fn answered(
    member: &ReplicatedDatabase,
    (query, columns): (&str, &[&str]),
    at: u64,
) -> Vec<Vec<Value>> {
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    let mut statement = Statement::new(query);
    statement.requested = Requested {
        read_concern: (at > 0).then_some(ReadConcernLevel::Snapshot),
        at_timestamp: at,
        read_preference: Some(ReadPreference::Nearest),
        ..Requested::default()
    };
    let answer = member
        .execute(statement)
        .await
        .unwrap_or_else(|e| panic!("{query} at {at}: {e:?}"));
    assert_eq!(answer.forwarded_to, None, "{query}: served here");
    if at > 0 {
        assert_eq!(answer.value.stats.read_ts, at, "{query}: read at T");
    }
    let header = &answer.value.columns;
    // The header is made of the first row: an answer of none names no column.
    if answer.value.rows.is_empty() {
        assert!(header.is_empty(), "{query}: {header:?}");
        return Vec::new();
    }
    assert_eq!(header.len(), columns.len(), "{query}: {header:?}");
    let places: Vec<usize> = columns
        .iter()
        .map(|column| {
            let place = header.iter().position(|named| named == column);
            place.unwrap_or_else(|| panic!("{query}: no column {column} in {header:?}"))
        })
        .collect();
    let rows = answer.value.rows.iter().map(|row| {
        assert_eq!(row.len(), header.len(), "{query}: {row:?}");
        places.iter().map(|place| row[*place].clone()).collect()
    });
    rows.collect()
}

/// The `Cont` nodes `member` finds by the word `alpha`, by `beta`, and by
/// distance with that distance, as [`answered`].
async fn searched(member: &ReplicatedDatabase, at: u64) -> [Vec<Vec<Value>>; 3] {
    [
        answered(
            member,
            (
                "MATCH (n:Cont) WHERE text_match(n.body, 'alpha') RETURN n.k AS k ORDER BY k",
                &["k"],
            ),
            at,
        )
        .await,
        answered(
            member,
            (
                "MATCH (n:Cont) WHERE text_match(n.body, 'beta') RETURN n.k AS k ORDER BY k",
                &["k"],
            ),
            at,
        )
        .await,
        answered(
            member,
            (
                "MATCH (n:Cont) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                 ORDER BY d LIMIT 3 RETURN n.k AS k, d",
                &["k", "d"],
            ),
            at,
        )
        .await,
    ]
}

/// Wait until `member` serves a read past the commit `after_ts` itself (one
/// still behind it passes the read on) and its indexes hold every commit.
/// The rows of that read of [`EVERY_CONT`] and the timestamp it read at.
async fn caught_up(member: &ReplicatedDatabase, after_ts: u64) -> (Vec<Vec<Value>>, u64) {
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    assert!(after_ts > 0, "the write names its commit");
    let deadline = Instant::now() + Duration::from_secs(60);
    let served = loop {
        let mut statement = Statement::new(EVERY_CONT);
        statement.requested = Requested {
            read_concern: Some(ReadConcernLevel::Majority),
            after_ts,
            read_preference: Some(ReadPreference::Nearest),
            ..Requested::default()
        };
        let served = member.execute(statement).await.expect("a replica's read");
        if served.forwarded_to.is_none() {
            break served.value;
        }
        assert!(Instant::now() < deadline, "the replica meets the write");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    wait_until("the replica's indexes hold every commit", || {
        let db = member.database();
        let db = db.read();
        let (texts, vectors) = (db.text_index_registry(), db.vector_index_registry());
        texts.has_index("Cont", "body")
            && texts.coverage().is_some_and(|c| c.delta(1).is_empty())
            && vectors.has_index("Cont", "vec")
            && vectors.running_builds().is_empty()
            && vectors.delta(1).is_empty()
    })
    .await;
    (served.rows, served.stats.read_ts)
}

/// A read served by a replica that is then lost continues at the same T on
/// another: the replacement answers exactly what the lost replica answered
/// at T, by property, text and vector, a write committed after T included
/// nowhere in it, and the later writes are there for a read that does not
/// name T.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_continues_at_its_timestamp_on_a_replacement_replica() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (mut members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let ks =
            |ks: &[i64]| -> Vec<Vec<Value>> { ks.iter().map(|k| vec![Value::Int(*k)]).collect() };
        let near = |hits: &[(i64, f64)]| -> Vec<Vec<Value>> {
            hits.iter()
                .map(|(k, d)| vec![Value::Int(*k), Value::Float(*d)])
                .collect()
        };
        for index in [
            "CREATE TEXT INDEX cont_body ON :Cont(body)",
            r#"CREATE VECTOR INDEX cont_vec ON :Cont(vec) OPTIONS {metric: "l2"}"#,
        ] {
            members[0]
                .execute(Statement::new(index))
                .await
                .expect("an index");
        }
        let at_t = [ks(&[1, 2]), ks(&[]), near(&[(1, 1.0), (2, 3.0)])];

        let written = members[0]
            .execute(Statement::new(
                "CREATE (:Cont {k: 1, body: 'alpha note', vec: [1.0, 1.0, 0.0]}), \
                 (:Cont {k: 2, body: 'alpha note', vec: [1.0, 3.0, 0.0]})",
            ))
            .await
            .expect("the first write");
        let (rows, at) = caught_up(&members[1], written.value.stats.commit_ts).await;
        assert_eq!(rows, ks(&[1, 2]));
        assert!(at > 0, "the read names the timestamp it read at");
        assert_eq!(searched(&members[1], at).await, at_t);

        let mut last = 0;
        for later in [
            "MATCH (n:Cont {k: 1}) SET n.body = 'beta note', n.vec = [1.0, 9.0, 0.0]",
            "CREATE (:Cont {k: 3, body: 'alpha note', vec: [1.0, 2.0, 0.0]})",
        ] {
            let written = members[0]
                .execute(Statement::new(later))
                .await
                .expect("a write after the read");
            last = written.value.stats.commit_ts;
        }
        let (rows, _) = caught_up(&members[2], last).await;
        assert_eq!(rows, ks(&[1, 2, 3]), "the replacement holds the writes");
        members
            .remove(1)
            .shutdown()
            .await
            .expect("the serving replica is lost");

        assert_eq!(
            answered(&members[1], (EVERY_CONT, &["k"]), at).await,
            ks(&[1, 2]),
            "the same answer at T, without the write after it"
        );
        assert_eq!(searched(&members[1], at).await, at_t, "found at the same T");

        assert_eq!(
            answered(&members[1], (EVERY_CONT, &["k"]), 0).await,
            ks(&[1, 2, 3]),
            "the latest state"
        );
        assert_eq!(
            searched(&members[1], 0).await,
            [ks(&[2, 3]), ks(&[1]), near(&[(3, 2.0), (2, 3.0), (1, 9.0)]),],
            "the later writes found in the latest state"
        );

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A causal wait lasts no longer than its operation: a read waiting for a
/// bound no commit here reaches ends with the deadline's own outcome when its
/// deadline passes, and with the cancel's when its statement is cancelled
/// while it waits. Neither is answered below the bound.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_wait_ends_at_its_deadline_or_cancel() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs = vec![tempfile::tempdir().unwrap()];
        let (members, _ports) = group(&dirs, None).await;
        wait_until("the member leads", || members[0].leader() == Some(1)).await;
        // Far past any commit this member makes during the test.
        let unmet = |requested: Requested| Statement {
            requested: Requested {
                read_concern: Some(ReadConcernLevel::Majority),
                after_ts: u64::MAX / 2,
                readiness: coordinode_core::txn::read_concern::Readiness::Await,
                ..requested
            },
            ..Statement::new("MATCH (n) RETURN count(n) AS c")
        };
        let well_inside_the_wait = Duration::from_secs(20);

        let started = Instant::now();
        let timed = members[0]
            .execute(unmet(Requested {
                deadline: Some(Instant::now() + Duration::from_millis(300)),
                ..Requested::default()
            }))
            .await;
        assert!(
            matches!(timed, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "the deadline ends the wait, got {timed:?}"
        );
        assert!(
            started.elapsed() < well_inside_the_wait,
            "ended by the deadline, not by the requested wait: {:?}",
            started.elapsed()
        );

        let cancel = CancelFlag::new();
        let thrower = {
            let cancel = cancel.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(300)).await;
                cancel.cancel();
            })
        };
        let started = Instant::now();
        let cancelled = members[0]
            .execute(unmet(Requested {
                cancel: Some(cancel),
                ..Requested::default()
            }))
            .await;
        thrower.await.unwrap();
        assert!(
            matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "the cancel ends the wait, got {cancelled:?}"
        );
        assert!(
            started.elapsed() < well_inside_the_wait,
            "ended by the cancel, not by the requested wait: {:?}",
            started.elapsed()
        );

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member rebuilds a counter through a state cut of its group's log, with
/// commits before the cut and one landing while the view is copied: the
/// view and the units the continuation hands over give the member's value
/// with every increment counted once, through the public cut surface.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_rebuilds_a_counter_through_a_state_cut() {
    use coordinode_core::txn::proposal::{
        Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline as _, RaftProposal,
    };
    use coordinode_embed::consumer::CutScope;
    use coordinode_storage::engine::merge::{decode_counter, encode_counter_delta};
    const KEY: &[u8] = b"counter:degree:9";

    let dir = tempfile::tempdir().unwrap();
    let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    wait_until("the member leads", || member.leader() == Some(1)).await;
    let pipeline = member.member().node().pipeline();
    let clock = member
        .database()
        .read()
        .engine()
        .oracle()
        .expect("the member's clock");
    let ids = ProposalIdGenerator::new();
    let add = |delta: i64| {
        let ts = clock.next();
        pipeline
            .propose_and_wait(&RaftProposal {
                id: ids.next(),
                mutations: coordinode_storage::engine::scope::store_unit([Mutation::Merge {
                    partition: PartitionId::Counter,
                    key: KEY.to_vec(),
                    operand: encode_counter_delta(delta),
                }]),
                commit_ts: ts,
                start_ts: ts,
                bypass_rate_limiter: false,
            })
            .expect("propose");
    };
    add(1);
    add(10);
    let database = Arc::clone(member.database());
    let mut cut = tokio::task::spawn_blocking(move || {
        let scope = CutScope::rows(Partition::Counter, b"counter:".to_vec()).unwrap();
        database.read().state_cut(scope, Duration::from_secs(10))
    })
    .await
    .unwrap()
    .expect("cut");
    add(100);

    {
        let db = member.database().read();
        let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
        let view = db.state_cut_scan(&cut, None, 16, &budget).expect("page");
        let mut rebuilt = view
            .rows()
            .iter()
            .find(|(key, _)| *key == KEY)
            .map_or(0, |(_, value)| decode_counter(value).expect("counter"));
        assert_eq!(rebuilt, 11, "the view holds the commits before the cut");
        let resume = loop {
            let before = cut.next();
            let batch = db.state_cut_tail(&mut cut, 4, &budget).expect("tail");
            for unit in batch.units() {
                for m in &unit.mutations {
                    if let Mutation::Merge { operand, .. } = m {
                        rebuilt += decode_counter(operand).expect("delta");
                    }
                }
            }
            if let Some(resume) = batch.joined()
                && cut.next() == before
            {
                break resume.clone();
            }
        };
        // The position is of the group's history, not of a journal.
        assert_eq!(
            resume.history(),
            coordinode_embed::consumer::CutHistory::Group(
                member.member().node().history().unwrap()
            )
        );
        let scope = CutScope::rows(Partition::Counter, b"counter:".to_vec()).unwrap();
        assert_eq!(db.resume_position(&resume, &scope).unwrap(), cut.next());
        let source = db
            .engine()
            .get(Partition::Counter, KEY)
            .expect("source")
            .map_or(0, |value| decode_counter(&value).expect("counter"));
        assert_eq!(source, 111);
        assert_eq!(rebuilt, source, "every increment counted once");
    }
    drop(cut);
    member.shutdown().await.unwrap();
}

/// A member rebuilds a projection of :Person nodes through a node cut of its
/// group's log: the view selects the :Person nodes below the group's closed
/// bound, the continuation is the group's change feed under the labels the
/// cut bound, and the projection after the join is the member's :Person
/// nodes, a RETYPE out and a delete after the cut included.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_rebuilds_nodes_by_label_through_a_node_cut() {
    use coordinode_embed::changes::{Action, ChangeInterest, Delivery, OwnedTarget};
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    wait_until("the member leads", || member.leader() == Some(1)).await;
    for query in [
        "CREATE NODE TYPE Person WITH (name: STRING)",
        "CREATE NODE TYPE Org WITH (name: STRING)",
        "CREATE (:Person {name: 'a'}), (:Person {name: 'b'}), (:Org {name: 'o'})",
    ] {
        member.database().write().execute_cypher(query).unwrap();
    }
    let database = Arc::clone(member.database());
    let mut cut = tokio::task::spawn_blocking(move || {
        database
            .read()
            .node_cut(Some(&["Person".to_string()]), Duration::from_secs(10))
    })
    .await
    .unwrap()
    .expect("cut");
    for query in [
        "MATCH (n:Person {name: 'a'}) RETYPE NODE n TO Org",
        "MATCH (n:Person {name: 'b'}) DETACH DELETE n",
        "CREATE (:Person {name: 'c'})",
    ] {
        member.database().write().execute_cypher(query).unwrap();
    }

    // Read through and released before the member shuts down.
    {
        let db = member.database().read();
        let budget = coordinode_core::budget::QueryBudget::new(1 << 24);
        let mut nodes: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let mut after: Option<Vec<u8>> = None;
        loop {
            let page = db
                .node_cut_scan(&cut, after.as_deref(), 1, &budget)
                .expect("page");
            let Some(next) = page.next_after() else { break };
            after = Some(next.to_vec());
            nodes.extend(page.rows().iter().map(|(k, v)| (k.to_vec(), v.to_vec())));
        }
        assert_eq!(nodes.len(), 2, "the two :Person nodes of the view");
        let end = db
            .change_cursor(&ChangeInterest::default())
            .expect("end")
            .position();
        let joined = loop {
            let batch = db.node_cut_tail(&mut cut, 4, &budget, None).expect("tail");
            for event in batch.units().iter().flat_map(|u| u.events.iter()) {
                let OwnedTarget::Node(key) = &event.target else {
                    continue;
                };
                match (event.action, event.delivery) {
                    (Action::Put, Delivery::Enter | Delivery::Apply) => {
                        nodes.insert(key.clone(), event.payload.clone().expect("record"));
                    }
                    (_, Delivery::Leave) | (Action::Remove, _) => {
                        nodes.remove(key);
                    }
                    other => panic!("{other:?}"),
                }
            }
            if let Some(joined) = batch.joined()
                && joined.position() >= end
            {
                break joined.clone();
            }
        };
        assert_eq!(
            joined.history(),
            cut.cursor().history(),
            "the group's history"
        );
        let person = joined.interest().labels().expect("labels")[0];
        let source: BTreeMap<Vec<u8>, Vec<u8>> = db
            .engine()
            .snapshot_prefix_scan(&db.engine().snapshot(), Partition::Node, b"node:")
            .expect("scan")
            .into_iter()
            .filter(|(_, value)| {
                coordinode_core::graph::node::NodeRecord::labels_from_msgpack(value)
                    .expect("labels")
                    .contains(&person)
            })
            .map(|(key, value)| (key, value.to_vec()))
            .collect();
        assert_eq!(nodes, source, "the member's :Person nodes");
        assert_eq!(nodes.len(), 1, "only c is left");
    }
    member.shutdown().await.unwrap();
}

/// A member alone registers a strict consumer with its database, which
/// serves it from the group's log, acknowledges progress, and reopens over
/// the same directory: the registration is taken up again, not refused, and
/// the same incarnation resumes at the acknowledged position.
#[tokio::test(flavor = "multi_thread")]
async fn a_members_consumer_registration_survives_a_reopen() {
    use coordinode_embed::consumer::{
        ConsumerKind, ConsumerRegistration, ConsumerRetentionPolicy, InitialSeqno, TopologyScope,
    };

    let dir = tempfile::tempdir().unwrap();
    let (incarnation, acknowledged) = {
        let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
            .await
            .unwrap();
        wait_until("the member leads", || member.leader() == Some(1)).await;
        member
            .database()
            .write()
            .execute_cypher("CREATE (:Item {n: 1})")
            .unwrap();
        let registered = {
            let db = member.database().read();
            let handle = db
                .register_consumer(ConsumerRegistration {
                    consumer_id: "durable".to_string(),
                    kind: ConsumerKind::OplogEvents,
                    scope: TopologyScope::Shard(0),
                    initial_seqno: InitialSeqno::FromNow,
                    retention: ConsumerRetentionPolicy::Strict,
                })
                .expect("a member's database serves consumers");
            let position = db.consumer_position(&handle).expect("position");
            db.acknowledge_consumer(&handle, position).expect("ack");
            (handle.incarnation(), position)
        };
        member.shutdown().await.unwrap();
        registered
    };

    let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .expect("the reopen takes the registration up again");
    wait_until("the member leads", || member.leader() == Some(1)).await;
    {
        let db = member.database().read();
        let handle = db
            .resume_consumer("durable", incarnation)
            .expect("the same incarnation resumes");
        assert_eq!(
            db.consumer_position(&handle).expect("position"),
            acknowledged,
            "where it acknowledged"
        );
    }
    member.shutdown().await.unwrap();
}

/// The names of the :Person nodes a read that waits for nothing is answered
/// with by `member` itself.
async fn people(member: &ReplicatedDatabase) -> Result<Vec<Vec<Value>>, DatabaseError> {
    people_when(member, Readiness::Immediate).await
}

/// [`people`], with the member's state not ready handled as `readiness` says.
async fn people_when(
    member: &ReplicatedDatabase,
    readiness: Readiness,
) -> Result<Vec<Vec<Value>>, DatabaseError> {
    let read = Statement {
        requested: Requested {
            readiness,
            read_preference: Some(ReadPreference::Nearest),
            deadline: Some(Instant::now() + Duration::from_secs(60)),
            ..Requested::default()
        },
        ..Statement::new("MATCH (p:Person) RETURN p.name AS name ORDER BY name")
    };
    let answered = member.ingress().execute(read).await?;
    Ok(answered.value.rows)
}

/// `member`, repaired, answers an ordinary read with both nodes, and from then
/// on one that waits for nothing. That one may be refused before: the end of a
/// repair does not say that the log has closed past the last commit applied,
/// and the repaired tree serves no earlier cut.
async fn serves_both(member: &ReplicatedDatabase) {
    let read = people_when(member, Readiness::Await).await;
    assert_eq!(read.expect("served in time"), both());
    assert!(
        member.member().engine().settled_view().is_some(),
        "the log closed a bound the trees serve"
    );
    assert_eq!(people(member).await.expect("served at once"), both());
}

/// Have `member`, alone in its group, apply two entries more, none of them a
/// node's: what the apply of the first settles is settled once the second is
/// answered.
fn apply_two_more(member: &ReplicatedDatabase) {
    use coordinode_core::txn::proposal::{
        Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline as _, RaftProposal,
    };

    let clock = member.member().engine().oracle().expect("the clock");
    let pipeline = member.member().node().pipeline();
    for _ in 0..2 {
        let ts = clock.next();
        pipeline
            .propose_and_wait(&RaftProposal {
                id: ProposalIdGenerator::with_base(ts.as_raw()).next(),
                mutations: coordinode_storage::engine::scope::store_unit([Mutation::Merge {
                    partition: PartitionId::Counter,
                    key: b"counter:degree:9".to_vec(),
                    operand: coordinode_storage::engine::merge::encode_counter_delta(1),
                }]),
                commit_ts: ts,
                start_ts: ts,
                bypass_rate_limiter: false,
            })
            .expect("propose");
    }
}

/// A member alone in its group, over `dir`, whose repair of the nodes from
/// its checkpoint stopped once the checkpoint's rows were in place and before
/// the log's tail was replayed: they lack 'b', a confirmed node written after
/// the checkpoint and served until then. With it, the checkpoint and the tree.
async fn with_a_repair_cut_short(
    dir: &Path,
) -> (
    ReplicatedDatabase,
    std::path::PathBuf,
    coordinode_storage::engine::scope::TreeId,
) {
    let member = ReplicatedDatabase::open(&storage(dir), MemberOptions::new(1), None)
        .await
        .unwrap();
    wait_until("the member leads", || member.leader() == Some(1)).await;
    let checkpoint = write_around_a_checkpoint(&member).await;
    let nodes = cut_a_repair_short(&member, &checkpoint).await;
    (member, checkpoint, nodes)
}

/// Have `member`, which leads, confirm 'a', write a checkpoint and confirm
/// 'b'. Returns the checkpoint.
async fn write_around_a_checkpoint(member: &ReplicatedDatabase) -> std::path::PathBuf {
    let write = |query: &str| member.database().write().execute_cypher(query).unwrap();
    write("CREATE NODE TYPE Person WITH (name: STRING)");
    write("CREATE (:Person {name: 'a'})");
    let database = Arc::clone(member.database());
    let checkpoint = tokio::task::spawn_blocking(move || database.read().checkpoint(1))
        .await
        .unwrap()
        .expect("checkpoint");
    write("CREATE (:Person {name: 'b'})");
    checkpoint
}

/// Stop a repair of `member`'s nodes from `checkpoint` once the checkpoint's
/// rows are in place, 'b' not among them. Returns the tree.
async fn cut_a_repair_short(
    member: &ReplicatedDatabase,
    checkpoint: &Path,
) -> coordinode_storage::engine::scope::TreeId {
    let engine = member.database().read().engine_handle();
    assert!(
        engine.settled_view().is_some(),
        "the group's log closed a bound"
    );
    assert_eq!(people(member).await.expect("served"), both());

    let nodes = engine.tree_id(Partition::Node);
    let from = checkpoint.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let (rows, _) = engine
            .checkpoint_raft_partition(&from, Partition::Node)
            .expect("the checkpoint's copy");
        drop(
            engine
                .begin_partition_rebuild(Partition::Node, &rows)
                .expect("the rows go in"),
        );
        assert_eq!(engine.pending_rebuilds().expect("intents"), [nodes]);
    })
    .await
    .unwrap();
    nodes
}

/// The names of both nodes [`with_a_repair_cut_short`] confirmed.
fn both() -> Vec<Vec<Value>> {
    ["a", "b"]
        .map(|name| vec![Value::String(name.into())])
        .to_vec()
}

/// `member` answers no read while the repair is owed, and every confirmed
/// node once it is made.
async fn refuses_until_repaired(
    member: &ReplicatedDatabase,
    checkpoint: std::path::PathBuf,
    nodes: coordinode_storage::engine::scope::TreeId,
) {
    for entries in ["none", "two"] {
        if entries == "two" {
            apply_two_more(member);
        }
        assert_eq!(
            member.member().engine().pending_rebuilds().unwrap(),
            [nodes],
            "the repair is owed"
        );
        let refused = people(member).await;
        assert!(
            matches!(refused, Err(DatabaseError::ReadNotReady { .. })),
            "{entries} applied since: {refused:?}"
        );
    }

    let node = Arc::clone(member.member().node());
    tokio::task::spawn_blocking(move || node.rebuild_tree_from_checkpoint(&checkpoint, nodes))
        .await
        .unwrap()
        .expect("the log holds what the checkpoint lacks");
    assert!(
        member
            .member()
            .engine()
            .pending_rebuilds()
            .unwrap()
            .is_empty()
    );
    serves_both(member).await;
}

/// A repaired tree serves no cut below the last commit applied here, so a
/// read after the repair needs the log to close past that commit. While an
/// earlier commit in flight keeps it from closing, a read that waits for
/// nothing is told so, though no repair is owed; an ordinary one waits, and is
/// answered once the log has closed, with no further write.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_after_a_repair_waits_for_the_log_to_close_past_it() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let (member, checkpoint, _) = with_a_repair_cut_short(dir.path()).await;
        let in_flight = {
            let engine = member.member().engine();
            let clock = engine.oracle().expect("the clock");
            let (_, held) = engine.pending_commits().obligate(|| clock.next().as_raw());
            held
        };
        apply_two_more(&member);
        rebuild_nodes(&member, &checkpoint).await;
        assert!(
            member
                .member()
                .engine()
                .pending_rebuilds()
                .unwrap()
                .is_empty()
        );
        let refused = people(&member).await;
        assert!(
            matches!(refused, Err(DatabaseError::ReadNotReady { .. })),
            "nothing closed yet: {refused:?}"
        );

        let closes = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            drop(in_flight);
        };
        tokio::join!(serves_both(&member), closes);
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Bug prevented: the next applied entry took the checkpoint's rows for the
/// whole tree, and reads were answered without a node confirmed before.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_serves_no_read_from_nodes_a_failed_repair_left() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let (member, checkpoint, nodes) = with_a_repair_cut_short(dir.path()).await;
        refuses_until_repaired(&member, checkpoint, nodes).await;
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The same across an ordinary stop and start. Bug prevented: the stop
/// recorded the applied prefix in the tree that lacks part of it, and the
/// start served it, or replayed nothing into it.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_reopened_serves_no_read_from_nodes_a_cut_repair_left() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let (member, checkpoint, nodes) = with_a_repair_cut_short(dir.path()).await;
        member.shutdown().await.unwrap();

        let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
            .await
            .expect("a member owed a repair starts");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        refuses_until_repaired(&member, checkpoint, nodes).await;
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The index of the first entry `member`'s log holds on disk.
fn oldest_segment(member: &ReplicatedDatabase) -> u64 {
    coordinode_raft::storage::raft_oplog_dirs(member.member().engine(), 0)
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

/// Have `member` compact its log and give back all it may of what is applied.
async fn give_the_log_back(member: &ReplicatedDatabase) {
    let node = member.member().node();
    let through = node.applied_index();
    // Behind the last entry given up, so its segment is sealed.
    apply_two_more(member);
    node.checkpoint().await.unwrap();
    let patience = Some(Duration::from_secs(30));
    node.raft()
        .wait(patience)
        .metrics(
            |m| m.snapshot.is_some_and(|id| id.index >= through),
            "the store holds what is applied",
        )
        .await
        .unwrap();
    node.raft().trigger().purge_log(through).await.unwrap();
    node.raft()
        .wait(patience)
        .metrics(
            |m| m.purged.is_some_and(|id| id.index >= through),
            "the log is given back",
        )
        .await
        .unwrap();
}

/// Rebuild the nodes of `member` from `checkpoint` and the log it kept.
async fn rebuild_nodes(member: &ReplicatedDatabase, checkpoint: &Path) {
    let node = Arc::clone(member.member().node());
    let nodes = member
        .database()
        .read()
        .engine_handle()
        .tree_id(Partition::Node);
    let from = checkpoint.to_path_buf();
    tokio::task::spawn_blocking(move || node.rebuild_tree_from_checkpoint(&from, nodes))
        .await
        .unwrap()
        .expect("the log holds what the checkpoint lacks");
}

/// A leader owed a repair of its nodes, asked for a snapshot by a member that
/// joins, sends none and goes on leading and committing; once it is repaired
/// the same catch-up ends with every confirmed node on both.
///
/// Bug prevented: the snapshot went out as the leader's whole state without
/// the nodes its repair had not brought back, and the joined member held the
/// loss for good.
#[tokio::test(flavor = "multi_thread")]
async fn a_leader_owed_a_repair_sends_its_state_once_it_is_whole() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (mut members, ports) = group(&dirs[..1], None).await;
        let leader = members.pop().unwrap();
        wait_until("the member leads", || leader.leader() == Some(1)).await;
        let checkpoint = write_around_a_checkpoint(&leader).await;
        // What a joining member needs is in no log entry any more.
        give_the_log_back(&leader).await;
        cut_a_repair_short(&leader, &checkpoint).await;

        let tried = leader.member().node().next_snapshot_to(2);
        let repaired_under_way = async {
            let with_the_store = tried.await.expect("the leader tries to send one");
            assert!(!with_the_store, "a state without 'b' was sent");
            apply_two_more(&leader);
            assert_eq!(leader.leader(), Some(1), "it leads on");
            rebuild_nodes(&leader, &checkpoint).await;
        };
        let at = Founding::Join(leader.enrollment(addr(ports[0])).expect("enrollment"));
        let port = alloc_port();
        let (joined, added, ()) = tokio::join!(
            open(2, dirs[1].path(), port, at, ElectionPreference::Ordinary),
            leader.add_learner(2, addr(port), PKI.identity(2)),
            repaired_under_way,
        );
        added.unwrap();
        let joined = joined.unwrap();
        applied_as(&joined, &leader).await;
        for member in [&joined, &leader] {
            serves_both(member).await;
        }
        joined.shutdown().await.unwrap();
        leader.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A host that keeps its member's checkpoints elsewhere finds the one it took
/// through the database there after a restart, with the log it lacks.
///
/// Bug prevented: the checkpoint was written under the data directory, which
/// a member told of another place never looked in, so the log was given back
/// with the only copy of what followed it.
#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_kept_elsewhere_is_the_base_after_a_restart() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        // An entry a segment, so what a purge gives up leaves the disk.
        let mut config = storage(dir.path());
        config.oplog_segment_max_entries = 1;
        let options = || {
            let mut options = MemberOptions::new(1);
            options.checkpoints = Some(elsewhere.path().to_path_buf());
            options
        };
        let member = ReplicatedDatabase::open(&config, options(), None)
            .await
            .unwrap();
        wait_until("the member leads", || member.leader() == Some(1)).await;
        let checkpoint = write_around_a_checkpoint(&member).await;
        member.shutdown().await.unwrap();

        let member = ReplicatedDatabase::open(&config, options(), None)
            .await
            .expect("reopen");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        give_the_log_back(&member).await;
        cut_a_repair_short(&member, &checkpoint).await;
        rebuild_nodes(&member, &checkpoint).await;
        assert_eq!(people(&member).await.expect("served again"), both());
        assert_eq!(checkpoint.parent(), Some(elsewhere.path()));
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member alone has no peer to repair from: its log keeps what the newest
/// checkpoint lacks across a restart, in files and not in memory alone, and
/// lets it go once a newer whole checkpoint stands in its place.
///
/// Bug prevented: a reopened member kept its log for no checkpoint until the
/// next one was written, so the first compaction removed the only copy of
/// what a rebuild from the checkpoint had to replay.
#[tokio::test(flavor = "multi_thread")]
async fn a_reopened_member_keeps_the_log_its_checkpoint_needs() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        // An entry a segment, so what a purge gives up leaves the disk.
        let mut config = storage(dir.path());
        config.oplog_segment_max_entries = 1;
        // `behind`: the last entry before those that wrote 'b'.
        let (member, checkpoint, behind) = {
            let member = ReplicatedDatabase::open(&config, MemberOptions::new(1), None)
                .await
                .unwrap();
            wait_until("the member leads", || member.leader() == Some(1)).await;
            let write = |query: &str| member.database().write().execute_cypher(query).unwrap();
            write("CREATE NODE TYPE Person WITH (name: STRING)");
            write("CREATE (:Person {name: 'a'})");
            let database = Arc::clone(member.database());
            let checkpoint = tokio::task::spawn_blocking(move || database.read().checkpoint(1))
                .await
                .unwrap()
                .expect("checkpoint");
            let behind = member.member().node().applied_index();
            write("CREATE (:Person {name: 'b'})");
            (member, checkpoint, behind)
        };
        let first = oldest_segment(&member);
        assert!(first < behind, "the log holds what the checkpoint does");
        member.shutdown().await.unwrap();

        let member = ReplicatedDatabase::open(&config, MemberOptions::new(1), None)
            .await
            .expect("reopen");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        give_the_log_back(&member).await;
        let oldest = oldest_segment(&member);
        assert!(
            oldest <= behind + 1,
            "the log on disk starts at {oldest}: 'b', written after entry {behind}, is gone from \
             it, and the checkpoint lacks it"
        );
        assert!(oldest > first, "what the checkpoint holds is given back");

        // The repair is cut short once the checkpoint's rows are in place.
        let engine = member.database().read().engine_handle();
        let from = checkpoint.clone();
        tokio::task::spawn_blocking(move || {
            let (rows, _) = engine
                .checkpoint_raft_partition(&from, Partition::Node)
                .expect("the checkpoint's copy");
            drop(
                engine
                    .begin_partition_rebuild(Partition::Node, &rows)
                    .expect("the rows go in"),
            );
        })
        .await
        .unwrap();
        member.shutdown().await.unwrap();

        let member = ReplicatedDatabase::open(&config, MemberOptions::new(1), None)
            .await
            .expect("a member owed a repair starts");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        rebuild_nodes(&member, &checkpoint).await;
        assert_eq!(people(&member).await.expect("served again"), both());
        member.shutdown().await.unwrap();

        let member = ReplicatedDatabase::open(&config, MemberOptions::new(1), None)
            .await
            .expect("reopen");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        assert_eq!(people(&member).await.expect("served"), both());

        // A newer checkpoint takes the older one's place, and the log's
        // entries between them go.
        let database = Arc::clone(member.database());
        let newer = tokio::task::spawn_blocking(move || database.read().checkpoint(1))
            .await
            .unwrap()
            .expect("a newer checkpoint");
        assert!(!checkpoint.exists(), "the older one is pruned");
        let behind_c = member.member().node().applied_index();
        member
            .database()
            .write()
            .execute_cypher("CREATE (:Person {name: 'c'})")
            .unwrap();
        give_the_log_back(&member).await;
        let oldest = oldest_segment(&member);
        assert!(
            (behind + 2..=behind_c + 1).contains(&oldest),
            "the log on disk starts at {oldest}: 'b' follows entry {behind}, 'c' {behind_c}"
        );
        rebuild_nodes(&member, &newer).await;
        let three = ["a", "b", "c"].map(|name| vec![Value::String(name.into())]);
        assert_eq!(people(&member).await.expect("served"), three);
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Bug prevented: a member whose open salvaged a damaged tree with a loss
/// answered reads from what was left of it, as if it were whole.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_serves_no_read_from_nodes_its_open_salvaged_with_a_loss() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().unwrap();
        let (checkpoint, nodes) = {
            let member =
                ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
                    .await
                    .unwrap();
            wait_until("the member leads", || member.leader() == Some(1)).await;
            let write = |query: &str| member.database().write().execute_cypher(query).unwrap();
            write("CREATE NODE TYPE Person WITH (name: STRING)");
            write("CREATE (:Person {name: 'a'})");
            let database = Arc::clone(member.database());
            let checkpoint = tokio::task::spawn_blocking(move || database.read().checkpoint(1))
                .await
                .unwrap()
                .expect("checkpoint");
            write("CREATE (:Person {name: 'b'})");
            let nodes = member
                .database()
                .read()
                .engine_handle()
                .tree_id(Partition::Node);
            member.shutdown().await.unwrap();
            (checkpoint, nodes)
        };

        // The manifest is lost, and with it half of every table.
        let tree = dir.path().join(nodes.dir());
        for entry in std::fs::read_dir(&tree).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let manifest = name
                .strip_prefix('v')
                .or_else(|| name.strip_prefix("edits-"))
                .is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()));
            if manifest {
                std::fs::remove_file(&path).unwrap();
            }
        }
        for entry in std::fs::read_dir(tree.join("tables")).unwrap() {
            let path = entry.unwrap().path();
            let whole = std::fs::read(&path).unwrap();
            // A new file: the checkpoint links the old one.
            std::fs::remove_file(&path).unwrap();
            std::fs::write(&path, &whole[..whole.len() / 2]).unwrap();
        }

        let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
            .await
            .expect("a member owed a repair starts");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        let owed = |member: &ReplicatedDatabase| -> Vec<_> {
            let engine = member.member().engine();
            engine.owed_open_repairs().iter().map(|r| r.tree).collect()
        };
        assert_eq!(owed(&member), [nodes], "the open reports the loss");
        for entries in ["none", "two"] {
            if entries == "two" {
                apply_two_more(&member);
            }
            let refused = people(&member).await;
            assert!(
                matches!(refused, Err(DatabaseError::ReadNotReady { .. })),
                "{entries} applied since: {refused:?}"
            );
        }

        rebuild_nodes(&member, &checkpoint).await;
        assert!(owed(&member).is_empty(), "nothing is owed any more");
        serves_both(&member).await;
        member.shutdown().await.unwrap();

        let member = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
            .await
            .expect("reopen");
        wait_until("the member leads", || member.leader() == Some(1)).await;
        assert!(owed(&member).is_empty(), "nor after a restart");
        serves_both(&member).await;
        member.shutdown().await.unwrap();
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The schema key of index `name` in `db`'s catalog.
fn definition_key(db: &ReplicatedDatabase, name: &str) -> Vec<u8> {
    let engine = db.database().read().engine_handle();
    coordinode_query::index::ops::list_index_definitions(&engine)
        .unwrap()
        .into_iter()
        .find(|def| def.name.as_deref() == Some(name))
        .expect("the index is defined")
        .schema_key()
}

/// The commit of the definition at `key` as `db` knows it: `None` when its
/// commit is not known there. Panics when it is not there.
fn definition_commit(db: &ReplicatedDatabase, key: &[u8]) -> Option<u64> {
    let engine = db.database().read().engine_handle();
    match engine.record_version(Partition::Schema, key) {
        Ok(Some(commit)) => Some(commit),
        Ok(None) => panic!("the definition is gone"),
        Err(coordinode_storage::error::StorageError::RevisionUnavailable { .. }) => None,
        Err(e) => panic!("reading the definition's version: {e}"),
    }
}

/// Leave `db`'s copy of the definition at `key` with no known commit, as the
/// step from a release that kept none leaves one its evidence does not prove,
/// and register it so.
fn forget_definition_commit(db: &ReplicatedDatabase, key: &[u8]) {
    let database = db.database();
    let database = database.read();
    assert!(
        database
            .engine_handle()
            .forget_revision(Partition::Schema, key)
            .unwrap()
    );
    database.refresh_btree_indexes().unwrap();
}

/// A unique email: a held one is refused, a new one taken, through `db`.
#[track_caller]
fn unique_email_holds(db: &ReplicatedDatabase, held: &str, new: &str) {
    let mut database = db.database().write();
    let refused = database.execute_cypher(&format!("CREATE (:U {{email: '{held}'}})"));
    assert!(
        matches!(refused, Err(DatabaseError::UniqueViolation { .. })),
        "{held} is held: {refused:?}"
    );
    let taken = database.execute_cypher(&format!("CREATE (:U {{email: '{new}'}})"));
    assert!(taken.is_ok(), "{new} is free: {taken:?}");
}

/// A group with a unique index whose definition every member knows at one
/// commit: the members, the definition's key and that commit.
async fn group_with_unique_index(
    dirs: &[tempfile::TempDir],
) -> (Vec<ReplicatedDatabase>, Vec<u8>, u64) {
    let (members, _ports) = group(dirs, None).await;
    wait_until("every member knows the leader", || {
        members.iter().all(|m| m.leader() == Some(1))
    })
    .await;
    members[0]
        .database()
        .write()
        .execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .unwrap();
    members[0]
        .database()
        .write()
        .execute_cypher("CREATE (:U {email: 'a@x'})")
        .unwrap();
    let key = definition_key(&members[0], "u_email");
    let commit = definition_commit(&members[0], &key).expect("written here");
    wait_until("every member holds the definition at its commit", || {
        members.iter().all(|m| {
            m.database()
                .read()
                .engine_handle()
                .record_version(Partition::Schema, &key)
                .ok()
                == Some(Some(commit))
        })
    })
    .await;
    (members, key, commit)
}

/// Members whose evidence differs: the leader proves the definition's commit,
/// its followers do not. Each follower takes the leader's catalog, so the
/// group ends with the definition at its original commit on every member,
/// none written again; after the lead moves the unique index holds and its
/// writers are not refused.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_cannot_date_a_definition_takes_the_leaders_commit() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, key, commit) = group_with_unique_index(&dirs).await;
        for follower in &members[1..] {
            forget_definition_commit(follower, &key);
            assert_eq!(definition_commit(follower, &key), None);
        }
        // An applied entry wakes the followers' work.
        members[0]
            .database()
            .write()
            .execute_cypher("CREATE (:Wake)")
            .unwrap();
        wait_until("every member holds the leader's commit", || {
            members
                .iter()
                .all(|m| definition_commit(m, &key) == Some(commit))
        })
        .await;

        members[0].transfer_leadership(2).await.unwrap();
        wait_until("member 2 leads", || members[1].leader() == Some(2)).await;
        unique_email_holds(&members[1], "a@x", "b@x");
        wait_until("the write reaches every member", || {
            members.iter().all(|m| count(m, "U") == 2)
        })
        .await;
        for m in &members {
            assert_eq!(
                definition_commit(m, &key),
                Some(commit),
                "no member wrote the definition again"
            );
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// No member proves the definition's commit. The member that leads next
/// writes it again as it stands, once, and every member applies that one
/// commit; moving the lead back writes nothing more. Until then a writer of
/// the index is admitted against the definition as it stands, and the unique
/// index holds throughout.
#[tokio::test(flavor = "multi_thread")]
async fn a_definition_no_member_can_date_gets_one_commit_across_leader_changes() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, key, commit) = group_with_unique_index(&dirs).await;
        for member in &members {
            forget_definition_commit(member, &key);
        }
        unique_email_holds(&members[0], "a@x", "b@x");

        members[0].transfer_leadership(2).await.unwrap();
        wait_until("member 2 leads", || members[1].leader() == Some(2)).await;
        wait_until("every member holds one new commit", || {
            let commits: Vec<_> = members.iter().map(|m| definition_commit(m, &key)).collect();
            commits[0].is_some() && commits.iter().all(|c| *c == commits[0])
        })
        .await;
        let given = definition_commit(&members[1], &key).unwrap();
        assert!(
            given > commit,
            "the definition is written at a commit of its own"
        );

        members[1].transfer_leadership(1).await.unwrap();
        wait_until("member 1 leads again", || members[0].leader() == Some(1)).await;
        unique_email_holds(&members[0], "b@x", "c@x");
        wait_until("the write reaches every member", || {
            members.iter().all(|m| count(m, "U") == 3)
        })
        .await;
        for m in &members {
            assert_eq!(
                definition_commit(m, &key),
                Some(given),
                "a later lead writes no second commit"
            );
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The leader cannot date the definition and a follower can: the leader,
/// once another member leads, takes that member's catalog and holds the
/// original commit, as every member does.
#[tokio::test(flavor = "multi_thread")]
async fn a_leader_that_cannot_date_a_definition_takes_the_next_leaders_commit() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, key, commit) = group_with_unique_index(&dirs).await;
        forget_definition_commit(&members[0], &key);

        members[0].transfer_leadership(2).await.unwrap();
        wait_until("member 2 leads", || members[1].leader() == Some(2)).await;
        members[1]
            .database()
            .write()
            .execute_cypher("CREATE (:Wake)")
            .unwrap();
        wait_until("member 1 holds the original commit", || {
            definition_commit(&members[0], &key) == Some(commit)
        })
        .await;
        for m in &members {
            assert_eq!(definition_commit(m, &key), Some(commit));
        }
        unique_email_holds(&members[1], "a@x", "b@x");
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A definition no member can date is dropped and created again before any
/// member writes it: the new definition, which has its commit, is what every
/// member holds, nothing writes the dropped one back, and the next leader
/// writes nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_definition_changed_before_it_is_dated_is_not_written_over() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, key, _commit) = group_with_unique_index(&dirs).await;
        for member in &members {
            forget_definition_commit(member, &key);
        }
        {
            let mut leader = members[0].database().write();
            leader.execute_cypher("DROP CONSTRAINT u_email").unwrap();
            leader
                .execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
                .unwrap();
        }
        let recreated = definition_key(&members[0], "u_email");
        assert_ne!(recreated, key, "a new definition");
        let created = definition_commit(&members[0], &recreated).expect("dated");
        wait_until("every member holds the new definition", || {
            members.iter().all(|m| {
                m.database()
                    .read()
                    .engine_handle()
                    .record_version(Partition::Schema, &recreated)
                    .ok()
                    == Some(Some(created))
            })
        })
        .await;

        members[0].transfer_leadership(3).await.unwrap();
        wait_until("member 3 leads", || members[2].leader() == Some(3)).await;
        unique_email_holds(&members[2], "a@x", "b@x");
        wait_until("the write reaches every member", || {
            members.iter().all(|m| count(m, "U") == 2)
        })
        .await;
        for m in &members {
            assert_eq!(definition_commit(m, &recreated), Some(created));
            assert_eq!(
                m.database()
                    .read()
                    .engine_handle()
                    .record_version(Partition::Schema, &key)
                    .unwrap(),
                None,
                "the dropped definition stays dropped"
            );
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The last write of a group that then goes quiet is read by its own
/// receipt, on its leader and on a follower, with no later write to close it:
/// neither when its entry closed it, nor when a commit stamped below it was
/// still held in flight on the leader and went without an entry of its own.
/// Bug prevented: a read waiting for a bound that only a next write brings.
#[tokio::test(flavor = "multi_thread")]
async fn the_last_write_of_a_quiet_group_is_read_by_its_receipt() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let leader = &members[0];
        let engine = leader.database().read().engine_shared();
        let oracle = engine.oracle().expect("an oracle");
        for (k, held_below) in [(1, false), (2, true)] {
            let held = held_below.then(|| {
                engine
                    .pending_commits()
                    .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                    .expect("hold a commit in flight")
            });
            let written = leader
                .execute(Statement::new(format!("CREATE (:Last {{k: {k}}})")))
                .await
                .expect("the last write");
            let receipt = written.value.stats.commit_ts;
            assert!(receipt > 0, "the write names its commit");
            if let Some((low, _)) = &held {
                assert!(*low < receipt, "{low} held below {receipt}");
                assert!(engine.closure_frontier() <= *low, "not closed over it");
            }
            drop(held);
            // A follower behind the receipt would send the read on, so it is
            // asked once it holds it, which no later write brings.
            let follower = members[1].database().read().engine_shared();
            wait_until("the follower holds the last write", || {
                follower.settled_view().is_some_and(|view| view > receipt)
            })
            .await;
            drop(follower);
            for (member, preference) in [
                (leader, ReadPreference::Primary),
                (&members[1], ReadPreference::Secondary),
            ] {
                let mut read = Statement::new(format!("MATCH (n:Last {{k: {k}}}) RETURN n.k AS k"));
                read.requested.after_ts = receipt;
                read.requested.read_concern =
                    Some(coordinode_core::txn::read_concern::ReadConcernLevel::Majority);
                read.requested.readiness = coordinode_core::txn::read_concern::Readiness::Await;
                read.requested.read_preference = Some(preference);
                read.requested.deadline = Some(Instant::now() + Duration::from_secs(30));
                let read = member.execute(read).await.expect("the bound is reached");
                assert_eq!(
                    (read.forwarded_to, read.value.rows),
                    (None, vec![vec![Value::Int(k)]]),
                    "write {k}, {preference:?}: read by the member asked"
                );
            }
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A read at a time after the last write of a quiet group, named by its read
/// concern or by `AS OF TIMESTAMP`, is answered at that time with no write
/// after it: by the leader, which closes its log past the time for the read,
/// and through a follower, which sends the read there when its preference
/// permits, the leader being the one that can.
/// Bug prevented: the read was refused until somebody wrote.
#[tokio::test(flavor = "multi_thread")]
async fn a_time_after_a_quiet_groups_last_write_is_read_without_another() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let leader = &members[0];
        let written = leader
            .execute(Statement::new("CREATE (:Quiet {k: 1})"))
            .await
            .expect("the last write")
            .value
            .stats
            .commit_ts;
        let engine = leader.database().read().engine_shared();
        let oracle = engine.oracle().expect("an oracle");
        // Closed past the write, the group owes no entry of its own.
        wait_until("the write is closed past", || {
            engine.closure_frontier() > written
        })
        .await;
        for (member, forwarded) in [(leader, None), (&members[1], Some(1))] {
            for by_clause in [false, true] {
                let at = oracle.next().as_raw();
                assert!(written < at && engine.closure_frontier() <= at);
                let mut read = Statement::new(if by_clause {
                    format!("MATCH (n:Quiet) RETURN n.k AS k AS OF TIMESTAMP {at}")
                } else {
                    "MATCH (n:Quiet) RETURN n.k AS k".to_owned()
                });
                if !by_clause {
                    read.requested.read_concern = Some(ReadConcernLevel::Snapshot);
                    read.requested.at_timestamp = at;
                }
                read.requested.read_preference = Some(ReadPreference::Nearest);
                read.requested.deadline = Some(Instant::now() + Duration::from_secs(30));
                let read = member.execute(read).await.expect("the time is reached");
                assert_eq!(
                    (read.forwarded_to, read.value.rows),
                    (forwarded, vec![vec![Value::Int(1)]]),
                    "by clause {by_clause}, at {at}"
                );
            }
        }
        drop(engine);
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The time of `AS OF TIMESTAMP $t` is each call's own, though the calls share
/// one text: a follower answers at a time it holds, sends a time it cannot
/// prove yet to the leader, as it would one written in the text, and answers
/// at the first again.
/// Bug prevented: a time given as a parameter was not known when the read was
/// admitted, so the follower kept the read and waited for a write.
#[tokio::test(flavor = "multi_thread")]
async fn a_time_given_as_a_parameter_is_routed_by_its_value() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let (leader, follower) = (&members[0], &members[1]);
        let mut written = [0_u64; 2];
        for (k, at) in written.iter_mut().enumerate() {
            *at = leader
                .execute(Statement::new(format!("CREATE (:Timed {{k: {k}}})")))
                .await
                .expect("write")
                .value
                .stats
                .commit_ts;
        }
        let engine = leader.database().read().engine_shared();
        wait_until("the last write is closed past", || {
            engine.closure_frontier() > written[1]
        })
        .await;
        let held = follower.database().read().engine_shared();
        wait_until("the follower holds both writes", || {
            held.settled_view().is_some_and(|view| view > written[1])
        })
        .await;
        let coming = engine.oracle().expect("an oracle").next().as_raw();
        assert!(held.settled_view() <= Some(coming), "not proven there yet");

        for (at, forwarded, rows) in [
            (written[0], None, 1),
            (coming, Some(1), 2),
            (written[0], None, 1),
        ] {
            let mut read = Statement::new("MATCH (n:Timed) RETURN n.k AS k AS OF TIMESTAMP $t");
            read.params
                .insert("t".into(), Value::Int(i64::try_from(at).expect("a time")));
            read.requested.read_preference = Some(ReadPreference::Nearest);
            read.requested.deadline = Some(Instant::now() + Duration::from_secs(30));
            let read = follower.execute(read).await.expect("the time is reached");
            assert_eq!(
                (read.forwarded_to, read.value.rows.len()),
                (forwarded, rows),
                "at {at} of {written:?} and {coming}"
            );
        }
        drop((engine, held));
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A member with no view at all judges a time no wait brings before it waits
/// for one ([`reads_at_times_no_wait_brings`]).
/// Bugs prevented: the member waited for a view first, the read's whole time;
/// and it refused as gone a read the leader answers.
#[tokio::test(flavor = "multi_thread")]
async fn a_time_no_wait_brings_is_refused_before_a_member_waits_for_a_view() {
    reads_at_times_no_wait_brings(true).await;
}

/// A follower whose view covers a time it has collected the history of sends
/// the read to the leader ([`reads_at_times_no_wait_brings`]).
/// Bug prevented: complete through the time, the follower kept the read, and
/// refused as gone what the leader answers.
#[tokio::test(flavor = "multi_thread")]
async fn a_time_collected_on_a_follower_alone_is_answered_by_the_leader() {
    reads_at_times_no_wait_brings(false).await;
}

/// Reads through a follower, without a view while it is `installing`, at a
/// time whose history it alone collected and at one the clock has not
/// reached. Kept there, each is refused at once, whichever way it names the
/// time: as gone, and as not ready. One the leader may serve goes to it: it
/// still holds the history, and refuses the time ahead itself.
async fn reads_at_times_no_wait_brings(installing: bool) {
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    // An edge is read from the row versions alone, which are collected.
    const EDGES: &str = "MATCH (:Aged)-[:CITES]->(n:Aged) RETURN n.k AS k";
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let mut commits = [0_u64; 2];
        for (at, write) in commits.iter_mut().zip([
            "CREATE (:Aged {k: 0})-[:CITES]->(:Aged {k: 1})",
            "CREATE (:Aged {k: 2})",
        ]) {
            *at = members[0]
                .execute(Statement::new(write))
                .await
                .expect("write")
                .value
                .stats
                .commit_ts;
        }
        let [written, later] = commits;
        let follower = &members[1];
        let engine = follower.database().read().engine_shared();
        wait_until("the follower settles both writes", || {
            engine.settled_view().is_some_and(|view| view > later)
        })
        .await;
        // With no window kept, all below its view is given up to collection.
        wait_until("the follower gives up the first write's time", || {
            engine.set_retention_window(Duration::ZERO);
            engine.oldest_readable_seqno() > written + 1
        })
        .await;
        if installing {
            engine.deployment().begin_install();
            assert_eq!(engine.settled_view(), None, "no view while installing");
        } else {
            assert!(engine.settled_view() > Some(later), "complete past both");
        }
        let now = engine.oracle().expect("an oracle").next().as_raw();
        let ahead = now + 3_600_000_000;

        let read = |at: u64, by_clause: bool, preference| {
            let mut read = Statement::new(if by_clause {
                format!("{EDGES} AS OF TIMESTAMP {at}")
            } else {
                EDGES.to_owned()
            });
            if !by_clause {
                read.requested.read_concern = Some(ReadConcernLevel::Snapshot);
                read.requested.at_timestamp = at;
            }
            read.requested.read_preference = Some(preference);
            // A read that waits ends with the deadline, whose outcome is
            // another.
            read.requested.deadline = Some(Instant::now() + Duration::from_millis(500));
            follower.execute(read)
        };
        for by_clause in [false, true] {
            let case = format!("by clause {by_clause}");
            let refused = read(written, by_clause, ReadPreference::Secondary).await;
            assert!(
                matches!(refused, Err(DatabaseError::OutsideRetention { requested, .. }) if requested == written),
                "{case}: {refused:?}"
            );
            let refused = read(ahead, by_clause, ReadPreference::Secondary).await;
            assert!(
                matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == ahead),
                "{case}: {refused:?}"
            );
            let answered = read(written, by_clause, ReadPreference::Nearest)
                .await
                .expect("the leader holds the time");
            assert_eq!(answered.forwarded_to, Some(1), "{case}");
            assert_eq!(answered.value.rows, vec![vec![Value::Int(1)]], "{case}");
            let refused = read(ahead, by_clause, ReadPreference::Nearest).await;
            assert!(
                matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == ahead),
                "{case}: {refused:?}"
            );
        }
        if installing {
            engine.deployment().finish_install();
        }
        drop(engine);
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A view a leader proved of one namespace, past a commit it holds in flight
/// in another, stays whole when it stops leading: read again at the same time
/// after the next leader wrote and those writes applied here, it gives the
/// same rows, and a read begun then sees the new ones.
/// Bug prevented: a view chosen as the leader and read as a follower took in
/// the next leader's writes part by part.
#[cfg(feature = "tenancy")]
#[tokio::test(flavor = "multi_thread")]
async fn a_leaders_view_of_a_namespace_outlives_its_leadership() {
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};

    const ITEMS: &str = "MATCH (n:Item) RETURN n.k AS k";
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        for name in ["a", "b"] {
            members[0].database().read().create_namespace(name).unwrap();
        }
        let served = |m: usize| members[m].member().served_database().in_namespace("b");
        let engine = members[0].database().read().engine_shared();
        let oracle = engine.oracle().expect("an oracle");
        let a = engine.deployment().namespace_id("a").unwrap();
        let (low, held) = engine
            .pending_commits()
            .admit(
                || oracle.next().as_raw(),
                Vec::new(),
                Vec::new(),
                (EffectOwner::Namespace(a), Footprint::Unknown),
                AdmissionWait::Refuse,
                None,
            )
            .expect("a commit in flight in a");
        let b = served(0).unwrap();
        b.write()
            .execute_cypher("CREATE (:Item {k: 1})")
            .expect("a write in b");
        // An interactive transaction ends with the lead; a cursor's view does
        // not.
        let page = |read_ts| {
            let page = b
                .read()
                .execute_cypher_paged_as(None, ITEMS, None, read_ts, None, None, 10, None)
                .expect("read");
            (page.rows.len(), page.read_ts)
        };
        let (rows, view) = page(None);
        assert_eq!(rows, 1, "past a's commit in flight at {low}");
        assert!(view > low, "{view} is a view past {low}");
        assert!(engine.closure_frontier() <= low, "which holds the bound");

        members[0].transfer_leadership(2).await.expect("hand over");
        wait_until("member 2 leads", || members[1].leader() == Some(2)).await;
        wait_until("member 2 takes a write in b", || {
            served(1).is_ok_and(|b| b.write().execute_cypher("MERGE (:Item {k: 2})").is_ok())
        })
        .await;
        wait_until("member 1 reads it", || {
            b.read()
                .execute_cypher_shared(ITEMS, None, None, None, None)
                .is_ok_and(|read| read.rows.len() == 2)
        })
        .await;
        assert_eq!(
            page(Some(view)),
            (1, view),
            "the cursor's view is the one it opened on"
        );
        drop((b, held));
        drop(engine);
        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Which types imply a label is the same on every member: on one that joined
/// after the types were declared and got them as stored state, and on one that
/// applied their change from the log. Either refuses, once it leads, a
/// definition such a type does not fit, and accepts one it does.
#[tokio::test(flavor = "multi_thread")]
async fn every_member_knows_which_types_imply_a_label() {
    use coordinode_core::schema::label_id::IMPLIED_BY_KEY_PREFIX;

    fn implied(db: &ReplicatedDatabase) -> Vec<(Vec<u8>, Vec<u8>)> {
        db.member()
            .engine()
            .prefix_scan(Partition::Schema, IMPLIED_BY_KEY_PREFIX)
            .unwrap()
            .map(|guard| {
                let (key, value) = guard.into_inner().unwrap();
                (key.to_vec(), value.to_vec())
            })
            .collect()
    }

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        {
            let mut alone = Database::open(dirs[0].path()).unwrap();
            for ddl in [
                "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)",
                "CREATE NODE TYPE Chore WITH (title: STRING)",
            ] {
                alone.execute_cypher(ddl).unwrap();
            }
        }
        let (members, _ports) = group(&dirs, None).await;
        let declared = implied(&members[0]);
        assert_eq!(declared.len(), 1);
        wait_until("the joiner holds what was declared before it", || {
            implied(&members[1]) == declared
        })
        .await;

        for ddl in [
            "ALTER NODE TYPE Chore SET IMPLIES (Thing)",
            "ALTER NODE TYPE Task SET IMPLIES (Matter)",
        ] {
            members[0]
                .database()
                .write()
                .execute_cypher(ddl)
                .unwrap_or_else(|e| panic!("{ddl}: {e}"));
        }
        let changed = implied(&members[0]);
        assert_eq!(changed.len(), 2);
        assert_ne!(changed, declared);
        wait_until("the joiner applies the change", || {
            implied(&members[1]) == changed
        })
        .await;

        members[0].transfer_leadership(2).await.unwrap();
        {
            let mut leader = members[1].database().write();
            for (label, implying) in [("Thing", "Chore"), ("Matter", "Task")] {
                let unfit =
                    leader.execute_cypher(&format!("CREATE NODE TYPE {label} WITH (due: INT)"));
                assert!(
                    matches!(&unfit, Err(DatabaseError::CatalogRefused(why))
                        if why.contains(implying)),
                    "{unfit:?}"
                );
            }
            leader
                .execute_cypher("CREATE NODE TYPE Thing WITH (title: STRING)")
                .unwrap();
        }

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A count answered by a follower counts each carrier once while the fold
/// that settles the label's counter applies there in the middle of it.
/// Bug prevented: the follower read at its clock, past a commit its log had
/// still to bring it, and added what the change left pending to a counter
/// that already held it.
#[tokio::test(flavor = "multi_thread")]
async fn a_follower_count_a_fold_applies_in_counts_every_carrier_once() {
    use std::sync::mpsc::channel;

    const WITHIN: Duration = Duration::from_secs(30);
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
        let (members, _ports) = group(&dirs, None).await;
        followers_reach_the_leader(&members).await;
        let (leader, follower) = (&members[0], &members[1]);
        for setup in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "CREATE NODE TYPE Task WITH (title: STRING)",
            "CREATE (:Task {title: 'x'}), (:Task {title: 'y'}), (:Thing {title: 'z'})",
        ] {
            leader.execute(Statement::new(setup)).await.expect(setup);
        }

        // The fold stops after its first step, which has room for the two
        // entries the change brings and the part that held them: the next one
        // settles the counter.
        {
            let database = leader.database().read();
            database.set_index_build_config(coordinode_query::index::IndexBuildConfig {
                fold_page: 3,
                ..database.index_build_config()
            });
        }
        let (stepped, steps) = channel();
        let (go_on, goes_on) = channel::<()>();
        let mut waits = true;
        *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = Some(Box::new(move |_| {
            stepped.send(()).unwrap_or_default();
            if std::mem::take(&mut waits) {
                goes_on.recv().unwrap_or_default();
            }
            false
        }));
        leader
            .execute(Statement::new("ALTER NODE TYPE Task SET IMPLIES (Thing)"))
            .await
            .expect("the change");
        tokio::task::block_in_place(|| steps.recv_timeout(WITHIN)).expect("the first step");
        // The entry after the step carries the bound that closes it.
        leader
            .execute(Statement::new("CREATE (:Marker)"))
            .await
            .expect("a write");
        let stepped = leader.member().node().applied_index();
        let node = follower.member().node();
        wait_until("the follower applied the first step", || {
            node.applied_index() >= stepped
        })
        .await;

        // The follower stops applying; the fold's next step commits on the
        // other two and waits in its log.
        let (reached, release) = node.pause_apply_at(node.applied_index() + 1);
        leader
            .execute(Statement::new("CREATE (:Marker)"))
            .await
            .expect("a write");
        reached.await.expect("the applies stopped");
        go_on.send(()).expect("the fold waits");
        tokio::task::block_in_place(|| steps.recv_timeout(WITHIN)).expect("the next step");
        let settled = leader.member().node().applied_index();

        let (reading, reads) = channel();
        let (land, landed) = channel::<()>();
        *coordinode_query::index::lifecycle::AFTER_PENDING_COUNT.lock() =
            Some(Box::new(move || {
                reading.send(()).unwrap_or_default();
                landed.recv().unwrap_or_default();
            }));
        let database = Arc::clone(follower.database());
        let counted = tokio::task::spawn_blocking(move || {
            database.read().execute_cypher_shared(
                "MATCH (n:Thing) RETURN count(n) AS c",
                None,
                None,
                None,
                None,
            )
        });
        tokio::task::block_in_place(|| reads.recv_timeout(WITHIN)).expect("the count under way");
        drop(release);
        wait_until("the step applies on the follower", || {
            node.applied_index() >= settled
        })
        .await;
        land.send(()).expect("the count waits");
        let counted = counted.await.expect("join").expect("the count");
        assert_eq!(counted.rows[0].get("c"), Some(&Value::Int(3)));

        for m in members.into_iter().rev() {
            m.shutdown().await.unwrap();
        }
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

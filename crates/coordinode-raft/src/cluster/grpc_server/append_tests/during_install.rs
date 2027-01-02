//! The room of entries on their way to the log while a snapshot of the
//! leader, which grows the same endpoint, is installed.

use std::io::Read as _;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalError, ProposalId, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::footprint::FileCharge;
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{TestPki, alloc_port, member_engine, member_engine_at};
use futures_util::StreamExt as _;
use openraft::async_runtime::watch::WatchReceiver as _;
use openraft::entry::RaftEntry as _;
use openraft::storage::RaftStateMachine as _;

use super::{HANGS, Member, TERM, log_end};
use crate::cluster::catch_up::CatchUp;
use crate::cluster::grpc_server::{
    AppendBoundary, RaftInstance, SnapshotIntake, append_each, append_one, reserve_entries,
};
use crate::cluster::{ElectionTiming, Enrollment, NodeOptions, RaftNode};
use crate::limited_store::{LIMIT, give_room_back, limited_config, limited_engine, take_all_room};
use crate::proto::replication::raft_service_server::RaftServiceServer;
use crate::snapshot::{BEFORE_NAMESPACE, InstallWait, Receiving, SnapshotData};
use crate::storage::{
    CommittedLeaderId, CoordinodeStateMachine, Entry, LogId, Membership, Request as LogRequest,
    Snapshot, TypeConfig, Vote,
};

/// The row the snapshot brings, and the bytes of it no codec shrinks.
const BROUGHT: &[u8] = b"node:1:brought";
const BROUGHT_BYTES: usize = 2 << 20;
/// The value of the entry after the snapshot. The log takes about twice as
/// much for it, its segment being charged that far ahead.
const LATER: usize = 3 << 20;
/// What is free beside the room the entry is promised: less than the install
/// takes, so an install that gets by took of the promise.
const BESIDE: u64 = 3 << 19;

fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.truncate(len);
    out
}

fn put(id: u64, key: &[u8], value: Vec<u8>, bypass_rate_limiter: bool) -> RaftProposal {
    RaftProposal {
        id: ProposalId::from_raw(id),
        mutations: coordinode_storage::engine::scope::store_unit([Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value,
        }]),
        commit_ts: Timestamp::from_raw(0),
        start_ts: Timestamp::from_raw(0),
        bypass_rate_limiter,
    }
}

/// The snapshot a leader holding [`BROUGHT`] sends `engine`'s member: it
/// stands at `last`, the entry of `membership`.
async fn snapshot_at(engine: &StorageEngine, last: LogId, membership: Membership) -> Snapshot {
    assert!(last.index > 1, "an entry before the last brings the row");
    let (_dir, sender) = limited_engine(u32::MAX);
    let mut sending = CoordinodeStateMachine::new(sender).unwrap();
    let mut entries: Vec<Entry> = (1..last.index)
        .map(|index| {
            let value = if index == 1 {
                noise(BROUGHT_BYTES)
            } else {
                vec![7u8; 8]
            };
            let key = if index == 1 { BROUGHT } else { b"node:1:small" };
            Entry::new_normal(
                LogId::new(*last.committed_leader_id(), index),
                LogRequest::single(put((78 << 48) + index, key, value, false)),
            )
        })
        .collect();
    entries.push(Entry::new_membership(last, membership));
    let entries = entries.into_iter().map(|entry| Ok((entry, None)));
    sending
        .apply(futures_util::stream::iter(entries))
        .await
        .unwrap();
    let pinned = sending.get_current_snapshot().await.unwrap().unwrap();
    received(engine, pinned)
}

/// `pinned` as `engine`'s member holds it once it has received it.
fn received(engine: &StorageEngine, pinned: Snapshot) -> Snapshot {
    let SnapshotData::Pinned { mut transfer, .. } = pinned.snapshot else {
        panic!("a snapshot to send is the pinned store");
    };
    let mut bytes = Vec::new();
    transfer.read_to_end(&mut bytes).unwrap();
    let target = crate::snapshot::receive_target(&crate::snapshot::snapshot_dir(engine));
    let store = coordinode_storage::engine::store_transfer::receive_store(
        &mut bytes.as_slice(),
        &target,
        || false,
    )
    .unwrap();
    Snapshot {
        meta: pinned.meta,
        snapshot: SnapshotData::Received(store),
    }
}

fn membership_of(raft: &RaftInstance) -> Membership {
    let metrics = raft.metrics();
    let metrics = metrics.borrow_watched();
    metrics.membership_config.membership().clone()
}

/// What `node` takes its leader's snapshots through.
fn intake(node: &RaftNode, engine: &Arc<StorageEngine>) -> SnapshotIntake {
    SnapshotIntake {
        dir: crate::snapshot::snapshot_dir(engine),
        room: InstallWait::new(engine, node.engine_work.clone(), None),
        publication: node.compaction.publication(),
        receiving: Receiving::default(),
        appends: AppendBoundary::default(),
    }
}

/// A member about to install its leader's snapshot, and the entry after it,
/// which needs all the room there is but [`BESIDE`].
struct Installing {
    member: Member,
    intake: SnapshotIntake,
    snapshot: Snapshot,
    /// The entry the snapshot ends with.
    end: LogId,
    taken: Arc<FileCharge>,
}

impl Installing {
    async fn open() -> Self {
        let member = Member::open().await;
        let leader = CommittedLeaderId {
            term: TERM,
            node_id: 2,
        };
        let end = LogId::new(leader, member.last.index + 3);
        let membership = membership_of(member.node.raft());
        let snapshot = snapshot_at(&member.engine, end, membership).await;
        let intake = intake(&member.node, &member.engine);

        let promise = reserve_entries(member.engine.space(), &intake.appends, &later(end)).unwrap();
        let promised = member.footprint.admitted();
        assert!(promised >= LATER as u64, "{promised} for {LATER}");
        drop(promise);
        let taken = take_all_room(&member.engine, &member.dir.path().join("scratch"));
        taken.truncate_to(taken.bytes() - promised - BESIDE);
        Self {
            member,
            intake,
            snapshot,
            end,
            taken,
        }
    }
}

/// The request with the entry after `end`, as its leader sends it each time.
fn later(end: LogId) -> openraft::raft::AppendEntriesRequest<TypeConfig> {
    openraft::raft::AppendEntriesRequest {
        vote: Vote::new_committed(TERM, 2),
        prev_log_id: Some(end),
        entries: vec![Entry::new_normal(
            LogId::new(*end.committed_leader_id(), end.index + 1),
            LogRequest::single(put(79 << 48, b"node:1:later", vec![7u8; LATER], true)),
        )],
        leader_commit: None,
    }
}

fn room_waits() -> u64 {
    crate::snapshot::ROOM_WAITS.load(core::sync::atomic::Ordering::SeqCst)
}

/// The answer to `entry`, which the consensus was handed beside an install.
///
/// The two may stand in each other's way for good: the install grew into the
/// room the entry was promised and waits for the entry to give it back, while
/// the consensus, which took the entry, answers it only after the install.
/// Both are told by events, so that ends the test at once: the consensus
/// answers for its state after it looked at the entry, and an install counts
/// itself before it waits for room.
async fn answered<T>(
    member: &Member,
    waits_before: u64,
    mut entry: std::pin::Pin<&mut impl Future<Output = T>>,
) -> T {
    let answer = async {
        if let std::task::Poll::Ready(answer) = futures_util::poll!(entry.as_mut()) {
            return answer;
        }
        let last = log_end(member.node.raft()).await;
        loop {
            // Only between two looks: the wait for room has no waker here.
            let step = tokio::time::timeout(Duration::from_millis(10), entry.as_mut()).await;
            if let Ok(answer) = step {
                return answer;
            }
            assert!(
                room_waits() <= waits_before,
                "the install waits for the room of an entry that waits for it: \
                 {} charged, {} promised, limit {}, the consensus' log ends at {last}",
                member.footprint.charged(),
                member.footprint.admitted(),
                member.footprint.enforced_limit(),
            );
        }
    };
    tokio::time::timeout(HANGS, answer)
        .await
        .expect("the entry is neither answered nor stands behind a waiting install")
}

/// The member holds the snapshot, and takes the entry after `end` from the
/// leader sending it again: refused while there is no room for it, written
/// once there is.
async fn takes_it_when_sent_again(
    member: Member,
    intake: &SnapshotIntake,
    end: LogId,
    taken: Arc<FileCharge>,
) {
    let row = member.engine.get(Partition::Node, BROUGHT).unwrap();
    assert!(
        row.as_deref() == Some(&noise(BROUGHT_BYTES)[..]),
        "installed"
    );
    let send = || async {
        append_one(
            member.node.raft(),
            member.engine.space(),
            &intake.appends,
            &CatchUp::new(None),
            later(end),
        )
        .await
    };
    let refused = send().await.expect_err("the install took room");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused}");
    give_room_back(&member.engine, &member.dir.path().join("scratch"), taken);
    let answer = send().await.expect("there is room");
    assert!(answer.is_ok(), "{answer:?}");
    member.ends_at(Member::written_after(end)).await;
}

/// An entry let in before an install, and not in the consensus' queue yet, is
/// answered before the install begins; one that comes while the install waits
/// for that answer is refused.
/// Bug prevented: the install came to the consensus first, grew into the room
/// the entry had reserved and waited for it to come back; the consensus took
/// the entry and kept its answer, and its room, until the install was over.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entry_let_in_before_an_install_is_answered_before_it() {
    let Installing {
        member,
        intake,
        snapshot,
        end,
        taken,
    } = Installing::open().await;
    let raft = member.node.raft();
    let space = member.engine.space();
    let reserved = reserve_entries(space, &intake.appends, &later(end)).unwrap();

    let mut installing = Box::pin(async {
        let (turn, closed) = intake.install_turn().await;
        let vote = Vote::new_committed(TERM, 2);
        turn.install(raft, vote, snapshot, closed).await
    });
    // Either the way is closed, with the install waiting for the entry, or
    // the install does not wait and goes as far as it can: to its end, or to
    // where it lacks room.
    let waits_before = room_waits();
    let ahead = tokio::time::timeout(HANGS, async {
        loop {
            let step = tokio::time::timeout(Duration::from_millis(10), installing.as_mut());
            if step.await.is_ok() || room_waits() > waits_before {
                return true;
            }
            if intake.appends.pass().is_none() {
                return false;
            }
        }
    })
    .await
    .expect("the install neither waits nor ends");
    let meanwhile = reserve_entries(space, &intake.appends, &later(end)).err();

    let answer = {
        let entry = std::pin::pin!(raft.append_entries(later(end)));
        answered(&member, waits_before, entry).await
    };
    drop(reserved);
    let answer = answer.expect("the entry's write met the limit within the room it was promised");
    assert!(!ahead, "the install did not wait for the entry");
    let meanwhile = meanwhile.expect("an entry was let in while an install waits");
    assert_eq!(meanwhile.code(), tonic::Code::Unavailable, "{meanwhile}");
    // The snapshot it follows was not there.
    assert!(
        matches!(answer, Err(openraft::raft::AppendError::Conflict { .. })),
        "{answer:?}"
    );
    tokio::time::timeout(HANGS, installing)
        .await
        .expect("the answer lets the install go on")
        .expect("installed");
    takes_it_when_sent_again(member, &intake, end, taken).await;
}

/// An install waits for the entries of a stream until the consensus has
/// answered them, and no longer: whether the leader that sent them reads the
/// answers does not matter to it.
/// Bug prevented: a deposed leader whose stream stayed open, its answers
/// unread, kept the snapshot of the new leader from being installed, and
/// every entry refused meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_install_does_not_wait_for_the_reader_of_the_answers() {
    let member = Member::open().await;
    let intake = intake(&member.node, &member.engine);
    let raft = member.node.raft();
    let end = Member::written_after(member.last);
    let open = member.gate().await;
    let handed = Arc::new(tokio::sync::Notify::new());
    let told = Arc::clone(&handed);
    let request = member.request(TERM, member.last);
    let input =
        futures_util::stream::iter([request]).chain(futures_util::stream::poll_fn(move |_| {
            told.notify_one();
            std::task::Poll::Pending
        }));
    let mut answers = Box::pin(append_each(
        raft,
        Arc::clone(member.engine.space()),
        intake.appends.clone(),
        CatchUp::new(None),
        input,
        Arc::default(),
    ));
    tokio::time::timeout(HANGS, async {
        tokio::select! {
            answer = answers.next() => panic!("answered: {:?}", answer.map(|a| a.is_ok())),
            () = handed.notified() => {}
        }
    })
    .await
    .expect("never handed over");

    // The consensus has not looked at the entry yet. Nobody reads from here.
    let mut turn = Box::pin(intake.install_turn());
    assert!(
        futures_util::poll!(turn.as_mut()).is_pending(),
        "the install goes ahead of an entry on its way to the log"
    );
    drop(open);
    assert_eq!(log_end(raft).await, end, "the entry is in the log");
    let turn = tokio::time::timeout(HANGS, turn)
        .await
        .expect("the install waits for the reader of the answers");
    drop(turn);

    let answer = answers.next().await.unwrap().unwrap();
    assert!(answer.is_ok(), "{answer:?}");
    drop(answers);
    member.ends_at(end).await;
}

/// An entry that comes while a snapshot is being installed is refused until
/// the install is over, though the call that brought the snapshot is gone,
/// and a heartbeat is not.
/// Bug prevented: the entry reserved its room, the install grew into it and
/// waited for it to come back, and the consensus kept the entry's answer, and
/// its room, until the install was over: neither ever ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entry_that_comes_during_an_install_is_refused_until_it_is_over() {
    let Installing {
        member,
        intake,
        snapshot,
        end,
        taken,
    } = Installing::open().await;
    let raft = member.node.raft();
    let send = |request| {
        let space = member.engine.space();
        let appends = &intake.appends;
        async move { append_one(raft, space, appends, &CatchUp::new(None), request).await }
    };

    // Held before the namespace whose rows take the room.
    let begun = Arc::new(tokio::sync::Notify::new());
    let (go_on, held) = std::sync::mpsc::channel::<()>();
    *BEFORE_NAMESPACE.lock() = Some(Box::new({
        let begun = Arc::clone(&begun);
        move |_| {
            begun.notify_one();
            // Ends when the sender is dropped.
            held.recv().unwrap_or_default();
            Ok(())
        }
    }));
    let mut installing = Box::pin(async {
        let (turn, closed) = intake.install_turn().await;
        let vote = Vote::new_committed(TERM, 2);
        turn.install(raft, vote, snapshot, closed).await
    });
    tokio::time::timeout(HANGS, async {
        tokio::select! {
            answer = installing.as_mut() => panic!("not held: {:?}", answer.is_ok()),
            () = begun.notified() => {}
        }
    })
    .await
    .expect("no install came to the namespace");
    drop(installing);

    let mut entry = Box::pin(send(later(end)));
    let at_once = futures_util::poll!(entry.as_mut());
    let mut heartbeat = Box::pin(send(openraft::raft::AppendEntriesRequest {
        entries: Vec::new(),
        ..later(end)
    }));
    let beaten = futures_util::poll!(heartbeat.as_mut());
    let waits_before = room_waits();
    drop(go_on);

    let refused = match at_once {
        std::task::Poll::Ready(answer) => answer,
        std::task::Poll::Pending => answered(&member, waits_before, entry.as_mut()).await,
    };
    let refused = refused.expect_err("an entry was let in during an install");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused}");
    let beaten = match beaten {
        std::task::Poll::Ready(answer) => answer,
        std::task::Poll::Pending => tokio::time::timeout(HANGS, heartbeat.as_mut())
            .await
            .expect("a heartbeat is answered once the install is over"),
    };
    let beaten = beaten.expect("a heartbeat is taken");
    assert!(beaten.is_ok(), "{beaten:?}");
    drop((entry, heartbeat));

    // The turn comes back once the install is over.
    drop(
        tokio::time::timeout(HANGS, intake.install_turn())
            .await
            .expect("the install ends"),
    );
    *BEFORE_NAMESPACE.lock() = None;
    takes_it_when_sent_again(member, &intake, end, taken).await;
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    let waiting = async {
        while !holds() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(HANGS, waiting).await.expect(what);
}

/// The second voter of `leader`'s group on the store at `path`, and the way
/// of entries to its log: closed, it answers heartbeats, so the leader keeps
/// its lease, and takes no entry, so nothing more commits.
async fn second_voter(
    leader: &RaftNode,
    (leader_port, path): (u16, &std::path::Path),
    pki: &TestPki,
) -> (RaftNode, AppendBoundary, tokio::task::JoinHandle<()>) {
    let connections = pki.connections(2);
    let enrollment = Enrollment {
        deployment: leader.deployment().unwrap(),
        authorities: vec![pki.target(1, format!("127.0.0.1:{leader_port}"))],
    };
    // Only a log on a limited endpoint has its entries let in by the way.
    let store = member_engine(&limited_config(path));
    let (member, handler) =
        RaftNode::open_joining_embedded(2, store, Arc::clone(&connections), enrollment)
            .await
            .unwrap();
    // It never stands, however long the leader is quiet.
    member.raft().runtime_config().elect(false);
    let way = {
        let replicas = handler.groups.replicas.read();
        replicas.values().next().unwrap().snapshots.appends.clone()
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    let accept = coordinode_wire::peer::Accept {
        clients: None,
        handshake_timeout: connections.timeouts().handshake,
        keepalive: connections.timeouts().keepalive,
    };
    let incoming =
        coordinode_wire::peer::incoming(listener, Some(connections.context()), accept).unwrap();
    let server = tonic::transport::Server::builder()
        .add_service(handler.handshake_service())
        .add_service(RaftServiceServer::new(handler.clone()));
    let serving = tokio::spawn(async move { server.serve_with_incoming(incoming).await.unwrap() });

    leader.add_node(2, addr, pki.identity(2)).await.unwrap();
    leader.promote_to_voter(2).await.unwrap();
    (member, way, serving)
}

/// A write a deposed leader took past the end of the new leader's snapshot
/// keeps its room on the data endpoint until it is applied, which is after
/// the install, though its writer was told that the leadership is lost. The
/// install does not wait for it, and takes the room there is.
/// Bug prevented: an install that leaves admitted writes their room waits for
/// a write that waits for the install.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_install_does_not_wait_for_a_write_applied_after_it() {
    // An install that waits names in the log what refused it.
    crate::limited_store::log_steps();
    let dir = tempfile::tempdir().unwrap();
    // The log's segments go to the first, the trees' new files to the hot one.
    let endpoint = |id: &str, media, tier| {
        EndpointConfig::new(id, dir.path().join(id), media, Durability::Durable, tier)
            .with_hard_limit_bytes(LIMIT)
    };
    let mut config = StorageConfig::with_endpoints(vec![
        endpoint("log", Media::Ssd, Tier::Warm),
        endpoint("default", Media::Nvme, Tier::Hot),
    ]);
    config.oplog_segment_max_entries = u32::MAX;
    let engine = Arc::new(StorageEngine::open(&config).unwrap());
    let (pki, port) = (TestPki::new(), alloc_port());
    // Nobody stands here, and the leader has to keep its lease however slow
    // the host is: past the rack's 600 ms it takes no write.
    let options = NodeOptions {
        timing: ElectionTiming::default().at_least(HANGS, 2 * HANGS),
        connections: Some(pki.connections(1)),
        ..NodeOptions::default()
    };
    let node = RaftNode::open_cluster_with_options(
        1,
        Arc::clone(&engine),
        format!("127.0.0.1:{port}").parse().unwrap(),
        format!("http://127.0.0.1:{port}"),
        options,
    )
    .await
    .unwrap();
    let raft = Arc::clone(node.raft());
    raft.runtime_config().elect(false);
    let data = Arc::clone(engine.footprints().get("default").unwrap());
    let (member, way, serving) = second_voter(&node, (port, &dir.path().join("2")), &pki).await;
    let before = log_end(&raft).await;
    until("both members applied the log", || {
        node.applied_index() >= before.index && member.applied_index() >= before.index
    })
    .await;

    // Nothing commits from here on.
    let no_entries = way.close().await;
    let base = raft.get_snapshot().await.unwrap().unwrap();
    assert_eq!(base.meta.last_log_id, Some(before), "all is applied");

    // The entry the new leader's snapshot ends with, large, so that the
    // install takes room. Both members have the same one.
    let brought = LogRequest::single(put(78 << 48, BROUGHT, noise(BROUGHT_BYTES), false));
    let last = tokio::spawn({
        let (raft, brought) = (Arc::clone(&raft), brought.clone());
        async move { raft.client_write(brought).await }
    });
    raft.wait(Some(HANGS))
        .metrics(|m| m.last_log_index > Some(before.index), "appended")
        .await
        .unwrap();
    let end = log_end(&raft).await;
    assert_eq!(end.index, before.index + 1);

    // The other voter took it, leads, and compacted its log there.
    let sender = member_engine_at(&dir.path().join("sender"));
    let mut sending = CoordinodeStateMachine::new(Arc::clone(&sender)).unwrap();
    let base = received(&sender, base);
    sending
        .install_snapshot(&base.meta, base.snapshot)
        .await
        .unwrap();
    let brings = Entry::new_normal(end, brought);
    sending
        .apply(futures_util::stream::iter([Ok((brings, None))]))
        .await
        .unwrap();
    let pinned = sending.get_current_snapshot().await.unwrap().unwrap();
    let snapshot = received(&engine, pinned);

    assert_eq!(data.admitted(), 0, "only the write below is promised room");
    let pipeline = node.pipeline();
    let waiting = tokio::task::spawn_blocking(move || {
        use coordinode_core::txn::proposal::ProposalPipeline as _;
        let write = put(80 << 48, b"node:1:later", noise(LATER), false);
        pipeline.propose_and_wait(&write)
    });
    raft.wait(Some(HANGS))
        .metrics(
            |m| m.last_log_index > Some(end.index),
            "the write is appended",
        )
        .await
        .unwrap();
    let write = log_end(&raft).await;
    assert_eq!(write.index, end.index + 1);
    let promised = data.admitted();
    assert!(promised >= LATER as u64, "{promised} for {LATER}");

    let scratch = dir.path().join("default").join("scratch");
    let taken = take_all_room(&engine, &scratch);
    // The table with the row is charged as far ahead again as it is long, so
    // the install needs about twice the row: there is that much with the room
    // promised to the write, and not without it.
    const FREE: u64 = 5 << 19;
    let needed = 2 * BROUGHT_BYTES as u64;
    assert!(FREE < needed && needed + (1 << 20) < promised + FREE);
    taken.truncate_to(taken.bytes() - promised - FREE);
    let intake = intake(&node, &engine);
    let (turn, closed) = intake.install_turn().await;
    let vote = Vote::new_committed(TERM, 2);
    // The leadership ends with the install, not before it.
    assert_eq!(node.applied_index(), before.index, "nothing commits");
    assert!(!waiting.is_finished(), "the writer is answered already");
    let waits_before = room_waits();
    tokio::time::timeout(HANGS, turn.install(&raft, vote, snapshot, closed))
        .await
        .unwrap_or_else(|_| {
            panic!(
                "the install does not end: {} waits for room, {} charged, {} promised, limit {}",
                room_waits() - waits_before,
                data.charged(),
                data.admitted(),
                data.enforced_limit(),
            )
        })
        .expect("installed");
    assert_eq!(room_waits(), waits_before, "it waited for room");
    let row = engine.get(Partition::Node, BROUGHT).unwrap();
    assert!(
        row.as_deref() == Some(&noise(BROUGHT_BYTES)[..]),
        "installed"
    );
    let told = tokio::time::timeout(HANGS, waiting).await;
    let told = told.expect("the writer is told").unwrap();
    assert!(
        matches!(told, Err(ProposalError::LeadershipLost { .. })),
        "{told:?}"
    );
    let row = engine.get(Partition::Node, b"node:1:later").unwrap();
    assert_eq!(row, None, "nobody committed the write yet");
    assert_eq!(data.admitted(), promised, "its room is still its own");

    // The new leader commits it.
    give_room_back(&engine, &scratch, taken);
    let committing = raft.append_entries(openraft::raft::AppendEntriesRequest {
        vote: Vote::new_committed(TERM, 2),
        prev_log_id: Some(write),
        entries: Vec::new(),
        leader_commit: Some(write),
    });
    let answer = committing.await.unwrap();
    assert!(answer.is_ok(), "{answer:?}");
    until("the write is applied", || {
        node.applied_index() >= write.index
    })
    .await;
    let row = engine.get(Partition::Node, b"node:1:later").unwrap();
    assert!(row.as_deref() == Some(&noise(LATER)[..]), "applied");
    until("its room comes back", || data.admitted() == 0).await;
    assert!(last.await.unwrap().is_err(), "its entry is the snapshot's");

    drop(no_entries);
    node.shutdown().await.unwrap();
    member.shutdown().await.unwrap();
    serving.abort();
}

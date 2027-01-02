//! Whose the room of an append is once the consensus was handed it.
//!
//! The consensus is stopped at a gate between two of its messages, so what a
//! test asserts there holds before the log has the entries. That a request
//! reached the consensus' queue is an event too: a call's first poll hands
//! it over, and a stream asks for the next request only after that.

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{Mutation, PartitionId, ProposalId, RaftProposal};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::footprint::{Footprint, MaintenanceScope};
use futures_util::{Stream as _, StreamExt as _};
use openraft::async_runtime::watch::WatchReceiver as _;
use openraft::entry::RaftEntry as _;
use tonic::Status;

use super::{AppendBoundary, RaftInstance, append_each, append_one};
use crate::cluster::RaftNode;
use crate::cluster::catch_up::CatchUp;
use crate::limited_store::{LIMIT, limited_engine};
use crate::storage::{CommittedLeaderId, Entry, LogId, Request as LogRequest, TypeConfig, Vote};

/// The term the requests speak for; the member is far below it.
const TERM: u64 = 1000;
/// How much of the log a request's entry takes, at least.
const ENTRY: usize = 700 << 10;
/// Only so that a defect ends the test; nothing is timed by it.
const HANGS: Duration = Duration::from_secs(30);

/// A member that follows the leader the requests speak for.
struct Member {
    node: RaftNode,
    engine: Arc<StorageEngine>,
    footprint: Arc<Footprint>,
    dir: tempfile::TempDir,
    /// The end of its log.
    last: LogId,
}

impl Member {
    async fn open() -> Self {
        let (dir, engine) = limited_engine(u32::MAX);
        let node = RaftNode::single_node(Arc::clone(&engine)).await.unwrap();
        let raft = Arc::clone(node.raft());
        // The one leader from here on is the one the requests speak for.
        raft.wait(Some(HANGS))
            .metrics(|m| m.state.is_leader(), "leads")
            .await
            .unwrap();
        raft.runtime_config().elect(false);
        let answer = raft
            .append_entries(openraft::raft::AppendEntriesRequest {
                vote: Vote::new_committed(TERM, 2),
                prev_log_id: None,
                entries: Vec::new(),
                leader_commit: None,
            })
            .await
            .unwrap();
        assert!(answer.is_ok(), "{answer:?}");
        // It led until now and may have added a record of its own last, which
        // its metrics do not show yet; following, it adds none.
        let last = log_end(&raft).await;
        let footprint = Arc::clone(engine.footprints().get("default").unwrap());
        let member = Self {
            node,
            engine,
            footprint,
            dir,
            last,
        };
        member.gives_all_back().await;
        member
    }

    /// One entry following `prev`, from the leader of `term`.
    fn request(&self, term: u64, prev: LogId) -> openraft::raft::AppendEntriesRequest<TypeConfig> {
        let leader = CommittedLeaderId { term, node_id: 2 };
        openraft::raft::AppendEntriesRequest {
            vote: Vote::new_committed(term, 2),
            prev_log_id: Some(prev),
            entries: vec![Entry::new_normal(
                LogId::new(leader, prev.index + 1),
                LogRequest::single(RaftProposal {
                    id: ProposalId::from_raw((77 << 48) + prev.index),
                    mutations: coordinode_storage::engine::scope::store_unit([Mutation::Put {
                        partition: PartitionId::Node,
                        key: b"node:1:cut".to_vec(),
                        value: vec![7u8; ENTRY],
                    }]),
                    commit_ts: Timestamp::from_raw(0),
                    start_ts: Timestamp::from_raw(0),
                    bypass_rate_limiter: true,
                }),
            )],
            leader_commit: None,
        }
    }

    /// Stop the consensus before the messages sent to it from here on, until
    /// what is returned is dropped.
    async fn gate(&self) -> std::sync::mpsc::Sender<()> {
        gate(self.node.raft()).await
    }

    /// The room `held` for a request whose call is gone is still its own:
    /// a compaction, which may take only what admitted writes leave, is not
    /// given it.
    fn keeps(&self, held: u64) {
        assert!(held >= ENTRY as u64, "{held} held for an entry of {ENTRY}");
        assert_eq!(
            self.footprint.admitted(),
            held,
            "the room went with the call"
        );
        self.footprint.set_limit(self.footprint.committed(), 0);
        let scratch = self.dir.path().join("competing");
        let competing = self.engine.footprints().file(&scratch).unwrap();
        let _compacting = MaintenanceScope::enter();
        assert!(
            competing.grow_to(4096).is_err(),
            "a compaction took the room"
        );
        self.engine.footprints().removed(&scratch);
    }

    /// Everything held for requests comes back.
    async fn gives_all_back(&self) {
        tokio::time::timeout(HANGS, async {
            while self.footprint.admitted() > 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            // A member whose log met the limit keeps its room for good.
            panic!(
                "the room of a request answered never came back: {} admitted, {} charged, \
                 limit {}, {:?}",
                self.footprint.admitted(),
                self.footprint.charged(),
                self.footprint.enforced_limit(),
                self.node.raft().metrics().borrow_watched().clone(),
            )
        });
    }

    /// The end of the log once the entry of [`Self::request`] following
    /// `prev` is written.
    fn written_after(prev: LogId) -> LogId {
        let leader = CommittedLeaderId {
            term: TERM,
            node_id: 2,
        };
        LogId::new(leader, prev.index + 1)
    }

    /// The member runs on inside its limit, its log ending with the entry
    /// `last`: every request is answered once its room is back.
    async fn ends_at(self, last: LogId) {
        self.gives_all_back().await;
        let raft = self.node.raft();
        assert_eq!(log_end(raft).await, last, "the log's end");
        let metrics = raft.metrics().borrow_watched().clone();
        assert!(metrics.running_state.is_ok(), "{metrics:?}");
        assert!(self.footprint.charged() <= self.footprint.enforced_limit());
        self.footprint.set_limit(LIMIT, 0);
        self.node.shutdown().await.unwrap();
    }
}

/// Beside a snapshot install, which shares the member and its bounds.
mod during_install;

/// Where a stream leaves the refusal that cut it. It is the last thing of the
/// stream's input to go, so the input is gone, with whatever it held, once
/// nothing holds the refusal.
struct InputGone(std::sync::Weak<parking_lot::Mutex<Option<Status>>>);

impl InputGone {
    fn watched() -> (Arc<parking_lot::Mutex<Option<Status>>>, Self) {
        let cut = Arc::default();
        let gone = Self(Arc::downgrade(&cut));
        (cut, gone)
    }

    async fn wait(self) {
        tokio::time::timeout(HANGS, async {
            while self.0.strong_count() > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the input of a stream broken off never went");
    }
}

/// The last entry of the log as the consensus has it, after everything sent to
/// it before.
async fn log_end(raft: &RaftInstance) -> LogId {
    raft.with_raft_state(|state| state.log_ids.last().copied())
        .await
        .unwrap()
        .unwrap()
}

async fn gate(raft: &RaftInstance) -> std::sync::mpsc::Sender<()> {
    let (open, shut) = std::sync::mpsc::channel::<()>();
    raft.external_request(move |_| {
        // Ends when the sender is dropped.
        tokio::task::block_in_place(|| shut.recv().unwrap_or_default());
    })
    .await
    .unwrap();
    open
}

/// Break off a call whose request of the leader of `term` the consensus has
/// in its queue and not looked at yet. Where its log ends afterwards.
async fn break_off_a_call(term: u64) {
    let member = Member::open().await;
    let last = member.last;
    let open = member.gate().await;
    let raft = member.node.raft();
    let catch_up = CatchUp::new(None);
    let boundary = AppendBoundary::default();
    let mut call = Box::pin(append_one(
        raft,
        member.engine.space(),
        &boundary,
        &catch_up,
        member.request(term, member.last),
    ));
    assert!(futures_util::poll!(&mut call).is_pending(), "answered");
    let held = member.footprint.admitted();
    drop(call);
    member.keeps(held);
    drop(open);
    member
        .ends_at(if term == TERM {
            Member::written_after(last)
        } else {
            last
        })
        .await;
}

/// The room of a call broken off before the log took its entries stays
/// theirs until they are written.
/// Bug prevented: the room went with the call, another file took it, and the
/// log met the limit in its writer, which stops the member.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_broken_off_keeps_its_room_until_the_log_has_it() {
    break_off_a_call(TERM).await;
}

/// As above, for a request the consensus then refuses: its room comes back
/// with the refusal, nothing of it in the log.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_broken_off_and_refused_gives_its_room_back() {
    break_off_a_call(TERM - 1).await;
}

/// Break off a stream as [`break_off_a_call`] does a call.
async fn break_off_a_stream(term: u64) {
    let member = Member::open().await;
    let last = member.last;
    let open = member.gate().await;
    let handed = Arc::new(tokio::sync::Notify::new());
    let told = Arc::clone(&handed);
    let request = member.request(term, member.last);
    let input =
        futures_util::stream::iter([request]).chain(futures_util::stream::poll_fn(move |_| {
            told.notify_one();
            std::task::Poll::Pending
        }));
    let (cut, input_gone) = InputGone::watched();
    let mut answers = Box::pin(append_each(
        member.node.raft(),
        Arc::clone(member.engine.space()),
        AppendBoundary::default(),
        CatchUp::new(None),
        input,
        cut,
    ));
    tokio::time::timeout(HANGS, async {
        tokio::select! {
            answer = answers.next() => panic!("answered: {:?}", answer.map(|a| a.is_ok())),
            () = handed.notified() => {}
        }
    })
    .await
    .expect("never handed over");
    let held = member.footprint.admitted();
    drop(answers);
    input_gone.wait().await;
    member.keeps(held);
    drop(open);
    member
        .ends_at(if term == TERM {
            Member::written_after(last)
        } else {
            last
        })
        .await;
}

/// As for a call: the room of a stream broken off stays with the requests
/// the consensus has.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_broken_off_keeps_its_room_until_the_log_has_it() {
    break_off_a_stream(TERM).await;
}

/// As for a call.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_broken_off_and_refused_gives_its_room_back() {
    break_off_a_stream(TERM - 1).await;
}

/// A refusal ends a stream while the consensus already has the request after
/// it, which stands on its own and is written: its room stays its own until
/// then, though the stream gives no answer for it.
/// Bug prevented: the end of the answers was taken for the end of the
/// appends, and the room of the later ones was given away.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_refusal_of_a_request_leaves_the_room_of_the_next_one_held() {
    let member = Member::open().await;
    let last = member.last;
    // Shut before the first request, then before the second.
    let first_gate = member.gate().await;
    let (tell_second, second_gate) = tokio::sync::oneshot::channel();
    let raft = Arc::clone(member.node.raft());
    // The first follows an entry the member does not have.
    let mut missing = last;
    missing.index += 10;
    let (refused, good) = (member.request(TERM, missing), member.request(TERM, last));
    let input = futures_util::stream::iter([refused])
        .chain(futures_util::stream::once(async move {
            // Asked for once the first is handed over.
            tell_second.send(gate(&raft).await).unwrap();
            good
        }))
        .chain(futures_util::stream::pending());
    // The second is handed over once the input is asked for a third.
    let handed = Arc::new(tokio::sync::Notify::new());
    let told = Arc::clone(&handed);
    let mut asked = 0;
    let mut input = Box::pin(input);
    let input = futures_util::stream::poll_fn(move |cx| {
        let next = input.as_mut().poll_next(cx);
        if next.is_ready() {
            asked += 1;
        } else if asked == 2 {
            told.notify_one();
        }
        next
    });
    let (cut, input_gone) = InputGone::watched();
    let mut answers = Box::pin(append_each(
        member.node.raft(),
        Arc::clone(member.engine.space()),
        AppendBoundary::default(),
        CatchUp::new(None),
        input,
        cut,
    ));
    tokio::time::timeout(HANGS, async {
        tokio::select! {
            answer = answers.next() => panic!("answered: {:?}", answer.map(|a| a.is_ok())),
            () = handed.notified() => {}
        }
    })
    .await
    .expect("never handed over");
    let second_gate = second_gate.await.unwrap();
    let both = member.footprint.admitted();

    drop(first_gate);
    let answer = answers.next().await.unwrap().unwrap();
    assert!(
        matches!(answer, Err(openraft::raft::AppendError::Conflict { .. })),
        "{answer:?}"
    );
    assert!(answers.next().await.is_none(), "a refusal ends the stream");
    let held = member.footprint.admitted();
    assert!(held < both, "the refused request keeps its room");
    drop(answers);
    input_gone.wait().await;
    member.keeps(held);
    drop(second_gate);
    member.ends_at(Member::written_after(last)).await;
}

/// A dropped stream releases its input even while no request is coming: the
/// input owns the caller's admission, so one kept waiting after the leader
/// went away would hold it, and the Raft handle, for good.
#[tokio::test]
async fn a_dropped_append_stream_releases_its_input() {
    let (_dir, engine) = limited_engine(u32::MAX);
    let node = RaftNode::single_node(Arc::clone(&engine)).await.unwrap();
    let owned = Arc::new(());
    let watched = Arc::downgrade(&owned);
    // Never yields: the leader opened the stream and sends nothing more.
    let input = futures_util::stream::poll_fn(move |_| {
        let _owned = &owned;
        std::task::Poll::Pending
    });
    let mut answers = Box::pin(append_each(
        node.raft(),
        Arc::clone(engine.space()),
        AppendBoundary::default(),
        CatchUp::new(None),
        input,
        Arc::default(),
    ));
    assert!(futures_util::poll!(answers.next()).is_pending());
    assert_eq!(watched.strong_count(), 1);
    drop(answers);
    assert_eq!(watched.strong_count(), 0, "the input was kept");
    node.shutdown().await.unwrap();
}

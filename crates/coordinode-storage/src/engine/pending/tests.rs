use super::*;
use crate::engine::partition::Partition;
use crate::engine::scope::NamespaceId;

/// Wide enough that the bound is not what any of these tests measures; the
/// one test about the bound builds its own table.
const ROOMY: usize = 64;

/// The namespace whose trees the keys of these tests live in.
const NS: NamespaceId = NamespaceId::from_raw(1);

/// Key `k` of `part` in the tree an engine of [`NS`] reaches.
fn key(part: Partition, k: &[u8]) -> Vec<TreeKey> {
    key_in(NS, part, k)
}

/// Key `k` of `part` in the tree an engine of `ns` reaches.
fn key_in(ns: NamespaceId, part: Partition, k: &[u8]) -> Vec<TreeKey> {
    vec![(TreeId::reached_from(ns, part), k.to_vec())]
}

fn table() -> PendingCommits {
    PendingCommits::new(ROOMY)
}

/// Admit at a fixed timestamp, which is what the commit path does with the
/// oracle's next value.
fn admit_at(
    pending: &PendingCommits,
    ts: u64,
    scope: Vec<TreeKey>,
) -> Result<Admission<'_>, Refusal> {
    pending
        .admit_allocated(|| ts, scope, Vec::new(), None)
        .map(|(_, a)| a)
}

/// Admit a commit that writes `scope` and only conditions on `guards`.
fn admit_guarded(
    pending: &PendingCommits,
    ts: u64,
    scope: Vec<TreeKey>,
    guards: Vec<TreeKey>,
) -> Result<Admission<'_>, Refusal> {
    pending
        .admit_allocated(|| ts, scope, guards, None)
        .map(|(_, a)| a)
}

/// Hold `ts` as not yet logged: what the closed-bound tests hold.
fn unlogged(pending: &Arc<PendingCommits>, ts: u64) -> (u64, Unlogged) {
    pending.obligate(|| ts)
}

fn holder_of(refusal: &Refusal) -> u64 {
    match refusal {
        Refusal::Overlap { holder_ts, .. } => *holder_ts,
        other => panic!("expected an overlap, got {other:?}"),
    }
}

/// Two commits over disjoint keys are both admitted: exclusion is by key, not
/// by the table being busy.
#[test]
fn disjoint_scopes_are_both_admitted() {
    let pending = table();
    let _first = admit_at(&pending, 10, key(Partition::Node, b"a")).expect("first");
    let _second =
        admit_at(&pending, 11, key(Partition::Node, b"b")).expect("another key is another scope");
    assert_eq!(pending.in_flight(), 2);
}

/// The same key from two commits: the later one is refused and told which
/// commit holds it, so the caller can say why rather than that something did.
#[test]
fn the_later_commit_is_refused_and_names_the_holder() {
    let pending = table();
    let _first = admit_at(&pending, 10, key(Partition::Node, b"shared")).expect("first");

    let refusal = admit_at(&pending, 11, key(Partition::Node, b"shared"))
        .expect_err("the key is already spoken for");
    assert_eq!(holder_of(&refusal), 10);
    match refusal {
        Refusal::Overlap { tree, key, .. } => {
            assert_eq!(tree, TreeId::namespace(NS, Partition::Node));
            assert_eq!(key, b"shared".to_vec());
        }
        other => panic!("expected an overlap, got {other:?}"),
    }
}

/// An overlap refuses in either direction, including when the arriving commit
/// will land first.
///
/// Letting it through is the plausible-looking mistake: it lands before the
/// one already in flight, so it looks harmless. It is not, because the commit
/// in flight read its inputs at a snapshot that cannot contain it, and applies
/// over the top of it afterwards. That is the lost update, arriving from the
/// other side.
#[test]
fn an_overlap_refuses_even_when_the_arrival_lands_first() {
    let pending = table();

    let _later =
        admit_at(&pending, 20, key(Partition::Node, b"shared")).expect("nothing else is in flight");

    let refusal = admit_at(&pending, 10, key(Partition::Node, b"shared"))
        .expect_err("the key is spoken for whichever lands first");
    assert_eq!(holder_of(&refusal), 20);
    assert_eq!(pending.in_flight(), 1);
}

/// A key one commit conditions on and another writes refuses whichever
/// arrives second: the writer would move the key after the condition on it
/// was checked.
#[test]
fn a_condition_and_a_write_on_one_key_refuse_each_other() {
    let pending = table();
    {
        let _guard = admit_guarded(&pending, 10, Vec::new(), key(Partition::Node, b"g"))
            .expect("the guard first");
        let refusal = admit_at(&pending, 11, key(Partition::Node, b"g"))
            .expect_err("a writer of a guarded key");
        assert_eq!(holder_of(&refusal), 10);
    }
    let _writer = admit_at(&pending, 12, key(Partition::Node, b"g")).expect("the writer first");
    let refusal = admit_guarded(
        &pending,
        13,
        key(Partition::Node, b"w"),
        key(Partition::Node, b"g"),
    )
    .expect_err("a condition on a key being written");
    assert_eq!(holder_of(&refusal), 12);
}

/// Two commits that only condition on one key leave it as both found it,
/// so neither holds the other up.
#[test]
fn two_conditions_on_one_key_are_both_admitted() {
    let pending = table();
    let _first = admit_guarded(
        &pending,
        10,
        key(Partition::Node, b"a"),
        key(Partition::Node, b"g"),
    )
    .expect("first");
    let _second = admit_guarded(
        &pending,
        11,
        key(Partition::Node, b"b"),
        key(Partition::Node, b"g"),
    )
    .expect("a shared condition is not a conflict");
    assert_eq!(pending.in_flight(), 2);
}

/// A registration lives exactly as long as the commit it belongs to.
#[test]
fn a_finished_commit_holds_nothing() {
    let pending = table();
    {
        let _admitted = admit_at(&pending, 10, key(Partition::Node, b"shared")).expect("first");
        assert_eq!(pending.in_flight(), 1);
    }
    assert_eq!(pending.in_flight(), 0);

    admit_at(&pending, 11, key(Partition::Node, b"shared"))
        .expect("the key was released with the commit that held it");
}

/// The snapshot stops below a commit in flight, so a reader never gets a
/// number that covers a write it cannot see.
#[test]
fn the_snapshot_floor_stops_below_a_commit_in_flight() {
    let pending = table();
    assert_eq!(
        pending.snapshot_floor(|| 100),
        100,
        "with nothing in flight the clock is the answer"
    );

    let _admitted = admit_at(&pending, 50, key(Partition::Node, b"a")).expect("admit");
    assert_eq!(
        pending.snapshot_floor(|| 100),
        50,
        "a reader must not be handed a number that covers an unapplied commit"
    );
}

/// The floor stops at the first hole, not the last: everything below the
/// oldest commit in flight has landed, and nothing above it is proved.
#[test]
fn the_floor_is_the_first_hole_not_the_last() {
    let pending = table();
    let _a = admit_at(&pending, 30, key(Partition::Node, b"a")).expect("a");
    let _b = admit_at(&pending, 20, key(Partition::Node, b"b")).expect("b");
    let _c = admit_at(&pending, 40, key(Partition::Node, b"c")).expect("c");

    assert_eq!(pending.snapshot_floor(|| 100), 20);
}

/// The floor comes back up as the commits holding it finish.
#[test]
fn the_floor_recovers_when_the_commits_below_it_finish() {
    let pending = table();
    {
        let _a = admit_at(&pending, 30, key(Partition::Node, b"a")).expect("a");
        {
            let _b = admit_at(&pending, 20, key(Partition::Node, b"b")).expect("b");
            assert_eq!(pending.snapshot_floor(|| 100), 20);
        }
        assert_eq!(
            pending.snapshot_floor(|| 100),
            30,
            "the older commit finished, so the floor moves up to the next one"
        );
    }
    assert_eq!(pending.snapshot_floor(|| 100), 100);
}

/// A commit whose timestamp is above the clock the reader sees does not hold
/// that reader back: it cannot be inside a snapshot that does not reach it.
#[test]
fn a_commit_above_the_clock_does_not_lower_the_floor() {
    let pending = table();
    let _admitted = admit_at(&pending, 200, key(Partition::Node, b"a")).expect("admit");
    assert_eq!(pending.snapshot_floor(|| 100), 100);
}

/// A view of one namespace stays below the commits in flight that can
/// change it, its own namespace's and the shared ones, and not below a
/// commit confined to another namespace; a view of the deployment stays
/// below all of them. A complete snapshot of a namespace waits only for the
/// former. Bug prevented: a slow commit of one namespace held every other
/// namespace's views below their own published versions.
#[test]
fn a_namespace_view_waits_for_its_own_and_shared_commits_only() {
    let (a, b) = (NS, NamespaceId::from_raw(2));
    let pending = table();
    let admit_owned = |ts: u64, owner: EffectOwner| {
        pending
            .admit(
                || ts,
                Vec::new(),
                Vec::new(),
                (owner, Footprint::Unknown),
                AdmissionWait::Refuse,
                None,
            )
            .map(|(_, admission)| admission)
            .expect("admit")
    };
    let confined_to_a = admit_owned(10, EffectOwner::Namespace(a));
    let in_b = ViewScope::Namespace(b);
    assert_eq!(pending.snapshot_floor_in(in_b, || 100), 100);
    assert_eq!(
        pending.complete_snapshot(in_b, || 100, Duration::from_secs(5)),
        100,
        "b's complete snapshot does not wait for a's commit"
    );
    assert_eq!(
        pending.snapshot_floor_in(ViewScope::Namespace(a), || 100),
        10
    );
    assert_eq!(pending.snapshot_floor_in(ViewScope::Deployment, || 100), 10);
    assert_eq!(pending.snapshot_floor(|| 100), 10, "the deployment's floor");

    let shared = admit_owned(20, EffectOwner::Shared);
    assert_eq!(
        pending.snapshot_floor_in(in_b, || 100),
        20,
        "a shared commit holds every namespace back"
    );
    let own = admit_owned(15, EffectOwner::Namespace(b));
    assert_eq!(pending.snapshot_floor_in(in_b, || 100), 15);
    drop((own, shared, confined_to_a));
    assert_eq!(pending.snapshot_floor(|| 100), 100);
}

/// A causal bound of a view confined to one namespace is held back only by
/// the commits that view can see: its namespace's and the shared ones. A
/// commit confined to another namespace neither holds it, nor is reported as
/// what holds it, nor keeps its wait pending; the deployment's bound still
/// waits for every commit.
#[test]
fn a_namespace_bound_is_held_only_by_what_its_view_sees() {
    let (a, b) = (NS, NamespaceId::from_raw(2));
    let pending = Arc::new(table());
    let admit_owned = |ts: u64, owner: EffectOwner| {
        pending
            .admit(
                || ts,
                Vec::new(),
                Vec::new(),
                (owner, Footprint::Unknown),
                AdmissionWait::Refuse,
                None,
            )
            .map(|(_, admission)| admission)
            .expect("admit")
    };
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let in_b = ViewScope::Namespace(b);

    let confined_to_a = admit_owned(10, EffectOwner::Namespace(a));
    assert_eq!(pending.in_flight_at(100, in_b), None);
    assert!(!pending.durable_blocked_at(100, in_b));
    assert_eq!(pending.durable_ready_through(100, in_b), None);
    assert!(
        Pin::new(&mut pending.complete_at(100, in_b))
            .poll(&mut cx)
            .is_ready()
    );
    assert!(
        Pin::new(&mut pending.durable_at(100, in_b))
            .poll(&mut cx)
            .is_ready()
    );
    assert_eq!(pending.in_flight_at(100, ViewScope::Deployment), Some(10));
    assert_eq!(
        pending.durable_ready_through(100, ViewScope::Deployment),
        Some(9)
    );
    assert!(
        Pin::new(&mut pending.complete_at(100, ViewScope::Deployment))
            .poll(&mut cx)
            .is_pending()
    );

    for owner in [EffectOwner::Shared, EffectOwner::Namespace(b)] {
        let held = admit_owned(20, owner);
        assert_eq!(pending.in_flight_at(100, in_b), Some(20), "{owner:?}");
        assert!(pending.durable_blocked_at(100, in_b), "{owner:?}");
        assert_eq!(
            pending.durable_ready_through(100, in_b),
            Some(19),
            "{owner:?}"
        );
        let mut wait = pending.complete_at(100, in_b);
        assert!(Pin::new(&mut wait).poll(&mut cx).is_pending(), "{owner:?}");
        drop(held);
        assert!(Pin::new(&mut wait).poll(&mut cx).is_ready(), "{owner:?}");
    }

    pending.lower_durable_ceiling(30);
    assert_eq!(
        pending.durable_ready_through(100, in_b),
        Some(29),
        "the journal's unsynced tail holds every namespace"
    );
    drop(confined_to_a);
}

/// A commit whose entry applied here stops holding views, its keys and the
/// closed bound once it lands, though its caller still waits for more
/// members; its own release afterwards changes nothing, and a not-yet-logged
/// hold sealed into the same proposal stays until its holder lets it go.
/// Bug prevented: a write waiting for an extra acknowledgement held every
/// later commit's bound and view below it until the acknowledgement came.
#[test]
fn a_landed_commit_holds_nothing_back_while_its_caller_waits() {
    let pending = Arc::new(table());
    let proposal = coordinode_core::txn::proposal::ProposalId::from_raw(77);
    let admission = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("admit");
    admission.seal(proposal, None, None);
    let hold = pending.hand_over(proposal, 10);
    let other = coordinode_core::txn::proposal::ProposalId::from_raw(78);
    let unrelated = admit_at(&pending, 30, key(Partition::Node, b"u")).expect("admit");
    unrelated.seal(other, None, None);

    pending.land_sealed(proposal);
    assert_eq!(pending.in_flight(), 1, "only the unrelated commit is left");
    admit_at(&pending, 11, key(Partition::Node, b"k"))
        .map(drop)
        .expect("the landed commit's key is free");
    assert_eq!(
        pending.stamp_closed_below(|| 100),
        10,
        "the hold not yet logged still holds the bound"
    );
    drop(hold);
    assert_eq!(pending.stamp_closed_below(|| 100), 30);

    // A task waiting for the unrelated commit, registered now.
    let woken = Arc::new(WakeCount::default());
    let waker = std::task::Waker::from(Arc::clone(&woken));
    let mut waiting = std::pin::pin!(pending.complete_at(30, ViewScope::Deployment));
    let polled = waiting
        .as_mut()
        .poll(&mut std::task::Context::from_waker(&waker));
    assert!(polled.is_pending(), "the unrelated commit is in flight");
    drop(admission);
    assert_eq!(pending.in_flight(), 1, "its release found nothing left");
    assert_eq!(
        woken.0.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "a release that withdrew nothing wakes no one"
    );
    drop(unrelated);
    assert_eq!(woken.0.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(pending.stamp_closed_below(|| 100), 101);
}

/// A waker counting how often it is woken.
#[derive(Default)]
struct WakeCount(std::sync::atomic::AtomicUsize);

impl std::task::Wake for WakeCount {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A commit with no exclusive writes still registers: a reader at its
/// timestamp still has to account for it, and its merge operands still land.
#[test]
fn a_commit_with_no_exclusive_writes_is_still_in_flight() {
    let pending = table();
    let _admitted = admit_at(&pending, 10, Vec::new()).expect("admit");
    assert_eq!(pending.in_flight(), 1);
    assert_eq!(pending.snapshot_floor(|| 50), 10);
}

/// Two commits sharing a timestamp are both held. A table keyed by the
/// timestamp would drop one of them and release the survivor's registration
/// when the other finished, which is the lost update coming back through the
/// mechanism that exists to stop it.
#[test]
fn two_commits_at_one_timestamp_are_both_held() {
    let pending = table();
    let _first = admit_at(&pending, 10, key(Partition::Node, b"a")).expect("first");
    let _second = admit_at(&pending, 10, key(Partition::Node, b"b")).expect("second");
    assert_eq!(pending.in_flight(), 2);

    drop(_first);
    assert_eq!(
        pending.in_flight(),
        1,
        "the commit that finished released its own registration and not the other's"
    );
    assert_eq!(pending.snapshot_floor(|| 100), 10);
}

/// A read at a named timestamp waits for the commits under it and then
/// proceeds, rather than being answered from a state missing one of them.
#[test]
fn a_named_timestamp_waits_for_the_commits_it_covers() {
    use std::sync::Arc;
    use std::time::Duration;

    let pending = Arc::new(PendingCommits::new(ROOMY));

    let holder = Arc::clone(&pending);
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let admitted = holder
            .admit_allocated(|| 50, key(Partition::Node, b"a"), Vec::new(), None)
            .map(|(_, a)| a)
            .expect("admit");
        started_tx.send(()).expect("signal");
        std::thread::sleep(Duration::from_millis(60));
        drop(admitted);
    });
    started_rx.recv().expect("the commit is in flight");

    let waited = std::time::Instant::now();
    pending
        .await_complete_at(100, Duration::from_secs(5))
        .expect("the commit landed within the wait");
    assert!(
        waited.elapsed() >= Duration::from_millis(40),
        "the reader returned before the commit it was waiting for finished"
    );
    worker.join().expect("worker");
}

/// When the wait runs out the read is refused and told what it was waiting
/// for. It is not answered from an incomplete state, and it is not quietly
/// moved to a timestamp that happens to be ready.
#[test]
fn an_exhausted_wait_names_what_it_waited_for() {
    use std::time::Duration;

    let pending = table();
    let _admitted = admit_at(&pending, 50, key(Partition::Node, b"a")).expect("admit");

    let blocking = pending
        .await_complete_at(100, Duration::from_millis(20))
        .expect_err("the commit never landed");
    assert_eq!(blocking, 50);
}

/// A commit above the requested timestamp is not in its way.
#[test]
fn a_named_timestamp_does_not_wait_for_commits_above_it() {
    use std::time::Duration;

    let pending = table();
    let _admitted = admit_at(&pending, 200, key(Partition::Node, b"a")).expect("admit");

    pending
        .await_complete_at(100, Duration::from_millis(20))
        .expect("nothing under this timestamp is in flight");
}

/// A task waits for a named timestamp without a thread: its wait is pending
/// while a commit at or below it is in flight, takes no notice of one above,
/// and the commit finishing wakes the task and completes the wait.
#[test]
fn a_task_waiting_for_a_timestamp_is_woken_by_the_commit_it_waits_for() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let pending = Arc::new(table());
    let woken = Arc::new(Count(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&woken));
    let mut cx = Context::from_waker(&waker);

    let above = admit_at(&pending, 200, key(Partition::Node, b"b")).expect("admit");
    let mut clear = pending.complete_at(100, ViewScope::Deployment);
    assert!(
        Pin::new(&mut clear).poll(&mut cx).is_ready(),
        "a commit above the timestamp is not in its way"
    );

    let below = admit_at(&pending, 50, key(Partition::Node, b"a")).expect("admit");
    let mut wait = pending.complete_at(100, ViewScope::Deployment);
    assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
    assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
    assert_eq!(pending.in_flight_at(100, ViewScope::Deployment), Some(50));

    drop(above);
    drop(below);
    assert!(
        woken.0.load(Ordering::SeqCst) >= 1,
        "the finishing commit woke the task"
    );
    assert!(Pin::new(&mut wait).poll(&mut cx).is_ready());
    assert_eq!(pending.in_flight_at(100, ViewScope::Deployment), None);
}

/// A wait's registration belongs to that wait: waits dropped while their
/// commit is still in flight leave no waker behind, a wait polled again under
/// another waker keeps only the latest one, and dropping one of two waits of
/// the same task leaves the other woken when the commit finishes.
#[test]
fn a_waits_registration_ends_with_the_wait() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let count = || Arc::new(Count(AtomicUsize::new(0)));
    let poll = |wait: &mut PendingWait, by: &Arc<Count>| {
        let waker = Waker::from(Arc::clone(by));
        Pin::new(wait).poll(&mut Context::from_waker(&waker))
    };

    let pending = Arc::new(table());
    let held = admit_at(&pending, 50, key(Partition::Node, b"a")).expect("admit");

    let gone: Vec<_> = (0..8).map(|_| count()).collect();
    for by in &gone {
        let mut wait = pending.complete_at(100, ViewScope::Deployment);
        assert!(poll(&mut wait, by).is_pending());
        drop(wait);
    }
    for by in &gone {
        assert_eq!(
            Arc::strong_count(by),
            1,
            "a wait dropped before its commit finished left its waker registered"
        );
    }

    let (old, new) = (count(), count());
    let mut moved = pending.complete_at(100, ViewScope::Deployment);
    assert!(poll(&mut moved, &old).is_pending());
    assert!(poll(&mut moved, &new).is_pending());
    assert_eq!(Arc::strong_count(&old), 1, "the replaced waker is let go");
    assert_eq!(Arc::strong_count(&new), 2, "the latest waker is kept");

    let shared = count();
    let mut left = pending.complete_at(100, ViewScope::Deployment);
    let mut kept = pending.complete_at(100, ViewScope::Deployment);
    assert!(poll(&mut left, &shared).is_pending());
    assert!(poll(&mut kept, &shared).is_pending());
    drop(left);

    drop(held);
    assert!(
        shared.0.load(Ordering::SeqCst) >= 1,
        "the kept wait is woken"
    );
    assert!(new.0.load(Ordering::SeqCst) >= 1, "the moved wait is woken");
    assert_eq!(old.0.load(Ordering::SeqCst), 0, "the replaced waker is not");
    assert!(poll(&mut kept, &shared).is_ready());
    assert!(poll(&mut moved, &new).is_ready());
    drop((kept, moved));
    assert_eq!(Arc::strong_count(&shared), 1);
    assert_eq!(Arc::strong_count(&new), 1);
}

/// A wait dropped while its commit finishes on another thread leaves nothing
/// behind, whichever of the two takes the table first.
#[test]
fn a_wait_dropped_as_its_commit_finishes_leaves_nothing_behind() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let pending = Arc::new(table());
    for round in 0..200u64 {
        let by = Arc::new(Count(AtomicUsize::new(0)));
        let waker = Waker::from(Arc::clone(&by));
        let mut wait = pending.complete_at(1_000_000, ViewScope::Deployment);
        let (ts, admission) = pending
            .admit_allocated(|| round + 1, Vec::new(), Vec::new(), None)
            .expect("admit");
        assert_eq!(ts, round + 1);
        assert!(
            Pin::new(&mut wait)
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        std::thread::scope(|scope| {
            scope.spawn(move || drop(admission));
            drop(wait);
        });
        drop(waker);
        assert_eq!(Arc::strong_count(&by), 1, "round {round} left a waker");
        assert!(by.0.load(Ordering::SeqCst) <= 1, "woken at most once");
    }
}

/// A wait for a term is woken by the term's first entry reaching the apply,
/// not by an entry of the term already applied; a later term meets it too,
/// and a term already applied is not waited for.
#[test]
fn a_wait_for_a_term_ends_once_it_or_a_later_one_applies() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let pending = Arc::new(table());
    let of_term = |term| Leadership { term, node: 1 };
    pending.note_leadership(of_term(3), 0);
    let by = Arc::new(Count(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&by));
    let mut cx = Context::from_waker(&waker);
    assert!(
        Pin::new(&mut pending.term_applied(3))
            .poll(&mut cx)
            .is_ready()
    );

    let mut next = pending.term_applied(4);
    assert!(Pin::new(&mut next).poll(&mut cx).is_pending());
    assert_eq!(by.0.load(Ordering::SeqCst), 0);
    pending.note_leadership(of_term(5), 0);
    assert_eq!(by.0.load(Ordering::SeqCst), 1, "a new term wakes it");
    assert!(Pin::new(&mut next).poll(&mut cx).is_ready());
}

/// Commits of each owner at the timestamps given, in flight.
fn owned(pending: &PendingCommits, ts: u64, owner: EffectOwner) -> Admission<'_> {
    pending
        .admit(
            || ts,
            Vec::new(),
            Vec::new(),
            (owner, Footprint::Unknown),
            AdmissionWait::Refuse,
            None,
        )
        .map(|(_, admission)| admission)
        .expect("admit")
}

/// What a member that led proved of its own log is each scope's to read: a
/// commit in flight holds the views it can change below it, and no other's.
/// The closed bound still holds every one of them on a member that proved
/// nothing, and a member with no settled view has none.
/// Bug prevented: a commit in flight in one namespace kept another's
/// acknowledged writes out of the leader's reads.
#[test]
fn a_view_of_a_member_that_led_is_held_by_its_scopes_commits_alone() {
    let (a, b) = (NS, NamespaceId::from_raw(2));
    let (in_a, in_b) = (ViewScope::Namespace(a), ViewScope::Namespace(b));
    let pending = table();
    let held = owned(&pending, 10, EffectOwner::Namespace(a));
    let view = |scope| pending.whole_view_in(scope, true, || 100);

    pending.note_led_through(31);
    assert_eq!(view(in_b), None, "no bound settled: no view at all");
    pending.note_settled(0);
    pending.note_settled(5);
    assert_eq!(
        view(in_b),
        Some(5),
        "proven before the withdrawal, forgotten"
    );

    pending.note_led_through(31);
    assert_eq!(view(in_b), Some(31));
    assert!(pending.is_whole_above(30, in_b));
    assert!(!pending.is_whole_above(31, in_b));
    assert!(pending.holds_time(30, in_b, true));
    for scope in [in_a, ViewScope::Deployment] {
        assert_eq!(view(scope), Some(10), "{scope:?}");
        assert!(!pending.is_whole_above(30, scope), "{scope:?}");
        assert!(!pending.holds_time(30, scope, true), "{scope:?}");
        assert!(pending.holds_time(9, scope, true), "{scope:?}");
    }
    assert_eq!(
        pending.whole_view_in(in_b, false, || 100),
        Some(100),
        "standalone, the clock's"
    );

    let shared = owned(&pending, 20, EffectOwner::Shared);
    assert_eq!(view(in_b), Some(20), "a shared commit holds every scope");
    drop((shared, held));
    assert_eq!(view(ViewScope::Deployment), Some(31));
}

/// A write whose owner nobody named holds every view of a member that led
/// until its entry applies or it is let go; the hand-over of an admitted
/// commit is no such write, its registration naming the owner.
#[test]
fn a_write_of_an_unnamed_owner_holds_every_view_of_a_member_that_led() {
    let (a, b) = (NS, NamespaceId::from_raw(2));
    let in_b = ViewScope::Namespace(b);
    let pending = Arc::new(table());
    pending.note_settled(5);
    pending.note_led_through(31);
    let view = || pending.whole_view_in(in_b, true, || 100);

    let commit = ProposalId::from_raw(1);
    let of_a = owned(&pending, 10, EffectOwner::Namespace(a));
    of_a.seal(commit, None, None);
    let handed = pending.hand_over(commit, 10);
    assert_eq!(view(), Some(31), "the commit's own hand-over");

    let metadata = ProposalId::from_raw(2);
    let (_, held) = unlogged(&pending, 12);
    assert_eq!(view(), Some(12), "not yet in the log");
    held.seal(metadata);
    assert_eq!(view(), Some(12), "in the log, not applied");
    pending.mark_applied([metadata]);
    assert_eq!(
        view(),
        Some(31),
        "applied, though its writer still holds it"
    );
    drop(held);

    let (_, local) = pending.obligate_local(|| 14);
    assert_eq!(view(), Some(14));
    drop(local);
    assert_eq!(view(), Some(31));
    pending.mark_applied([commit]);
    drop((handed, of_a));
}

/// A commit whose hand-over ended with its fate unknown may be in the log
/// another leader goes on from: no registration stands for it any more, and
/// it still holds every view, until a bound covers it or an entry of a later
/// leadership applies, in a later term or in the same one.
/// Bug prevented: the leader's view rose over a write that landed under it.
#[test]
fn a_write_the_log_gave_up_holds_every_view_until_its_fate_is_known() {
    let in_b = ViewScope::Namespace(NamespaceId::from_raw(2));
    let first = Leadership { term: 3, node: 1 };
    let given_up = || {
        let pending = Arc::new(table());
        pending.note_leadership(first, 4);
        pending.note_settled(5);
        pending.note_led_through(31);
        let proposal = ProposalId::from_raw(1);
        let commit = owned(&pending, 10, EffectOwner::Namespace(NS));
        commit.seal(proposal, None, None);
        let handed = pending.hand_over(proposal, 10);
        pending.mark_appended([(proposal, first)]);
        drop(commit);
        drop(handed);
        assert_eq!(pending.in_flight(), 0, "nothing is registered for it");
        assert_eq!(pending.whole_view_in(in_b, true, || 100), Some(10));
        pending
    };

    let pending = given_up();
    pending.note_settled(10);
    assert_eq!(pending.whole_view_in(in_b, true, || 100), Some(10));
    pending.note_settled(11);
    assert_eq!(
        pending.whole_view_in(in_b, true, || 100),
        Some(31),
        "a bound past it"
    );

    for next in [
        Leadership { term: 4, node: 1 },
        Leadership { term: 3, node: 2 },
    ] {
        let pending = given_up();
        pending.note_leadership(next, 25);
        assert_eq!(pending.applied_leadership(), next);
        assert_eq!(pending.earlier_leaders_below(), 25);
        assert_eq!(
            pending.whole_view_in(in_b, true, || 100),
            Some(31),
            "applied or lost by {next:?}"
        );
    }

    // Appended under a leadership another already followed: its fate was
    // known before the hand-over ended.
    let pending = Arc::new(table());
    pending.note_settled(5);
    pending.note_led_through(31);
    let proposal = ProposalId::from_raw(1);
    let handed = pending.hand_over(proposal, 10);
    pending.mark_appended([(proposal, first)]);
    pending.note_leadership(Leadership { term: 4, node: 2 }, 31);
    drop(handed);
    assert_eq!(pending.whole_view_in(in_b, true, || 100), Some(31));
}

/// A task waiting for a view wakes when the member proves more of its own
/// log, not at each commit's end alone; and once its scope's commit ends.
#[test]
fn a_wait_for_a_view_ends_with_what_a_member_that_led_proves() {
    let (a, b) = (NS, NamespaceId::from_raw(2));
    let pending = Arc::new(table());
    pending.note_settled(5);
    let _foreign = owned(&pending, 10, EffectOwner::Namespace(a));
    let own = owned(&pending, 20, EffectOwner::Namespace(b));
    let woken = Arc::new(WakeCount::default());
    let waker = Waker::from(Arc::clone(&woken));
    let mut cx = Context::from_waker(&waker);
    let count = || woken.0.load(std::sync::atomic::Ordering::SeqCst);

    let mut wait = pending.whole_above(30, ViewScope::Namespace(b));
    assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
    pending.note_led_through(31);
    assert_eq!(count(), 1, "what it led to wakes the wait");
    assert!(
        Pin::new(&mut wait).poll(&mut cx).is_pending(),
        "its own scope's commit is still in flight"
    );
    drop(own);
    assert_eq!(count(), 2);
    assert!(Pin::new(&mut wait).poll(&mut cx).is_ready());
}

/// A read waiting for an exact time makes a closing entry due on the member
/// it waits on once the bound would pass that time, with no write withdrawn;
/// not before, not for a time already closed past, and not once the wait is
/// gone. A wait on a store no log applies to asks for none.
/// Bug prevented: a read of a time after an idle group's last write waited
/// for the next write.
#[test]
fn a_wait_for_a_time_makes_a_closing_entry_due() {
    let scope = ViewScope::Namespace(NS);
    let pending = Arc::new(table());
    pending.note_settled(11);
    assert_eq!(pending.stamp_closed_below(|| 10), 11);
    let mut cx = Context::from_waker(Waker::noop());

    let mut standalone = pending.time_held(50, scope, false);
    assert!(Pin::new(&mut standalone).poll(&mut cx).is_ready());
    let mut past = pending.time_held(10, scope, true);
    assert!(Pin::new(&mut past).poll(&mut cx).is_ready());
    assert!(!pending.awaits_a_time());

    let seen = pending.await_withdrawal(u64::MAX, Duration::ZERO);
    let mut wait = pending.time_held(50, scope, true);
    assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
    assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
    assert_eq!(
        pending.await_withdrawal(seen, Duration::ZERO),
        seen + 1,
        "the closer is told once"
    );
    assert!(pending.awaits_a_time());
    assert_eq!(pending.closure_due(None, || 49), None, "not past it yet");
    assert_eq!(pending.closure_due(None, || 50), Some(51));
    drop(wait);
    assert!(!pending.awaits_a_time());
    assert_eq!(pending.closure_due(None, || 50), None, "no one waits");

    let mut wait = pending.time_held(50, scope, true);
    assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
    assert_eq!(pending.stamp_closed_below(|| 50), 51);
    assert_eq!(pending.closure_due(None, || 60), None, "closed past it");
    pending.note_settled(51);
    assert!(Pin::new(&mut wait).poll(&mut cx).is_ready());
}

/// A sync that leaves the durable ceiling where it was wakes no durable wait:
/// nothing it waits for changed. One that raises it wakes the wait, which is
/// then met.
#[test]
fn a_sync_that_leaves_the_ceiling_wakes_no_wait() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let pending = Arc::new(table());
    pending.lower_durable_ceiling(5);
    let by = Arc::new(Count(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&by));
    let mut wait = pending.durable_at(10, ViewScope::Deployment);
    assert!(
        Pin::new(&mut wait)
            .poll(&mut Context::from_waker(&waker))
            .is_pending(),
        "an unsynced entry under the bound holds the wait"
    );
    pending.raise_durable_ceiling(5);
    assert_eq!(
        by.0.load(Ordering::SeqCst),
        0,
        "an unchanged ceiling woke it"
    );
    pending.raise_durable_ceiling(u64::MAX);
    assert_eq!(
        by.0.load(Ordering::SeqCst),
        1,
        "the raised ceiling wakes it"
    );
    assert!(
        Pin::new(&mut wait)
            .poll(&mut Context::from_waker(&waker))
            .is_ready()
    );
}

/// At the ceiling a commit is refused rather than admitted, and refused
/// before its timestamp is taken: a number allocated and then thrown away is
/// a hole in the clock that nobody closes.
#[test]
fn the_table_refuses_rather_than_growing_without_bound() {
    let pending = PendingCommits::new(2);
    let _a = admit_at(&pending, 10, key(Partition::Node, b"a")).expect("a");
    let _b = admit_at(&pending, 11, key(Partition::Node, b"b")).expect("b");

    let mut allocated = false;
    let refusal = pending
        .admit_allocated(
            || {
                allocated = true;
                12
            },
            key(Partition::Node, b"c"),
            Vec::new(),
            None,
        )
        .map(|(_, a)| a)
        .expect_err("the table is full");

    assert!(
        matches!(refusal, Refusal::AtCapacity { limit: 2 }),
        "expected the ceiling to answer, got {refusal:?}"
    );
    assert!(
        !allocated,
        "a refused commit must not have taken a timestamp"
    );
    assert_eq!(pending.in_flight(), 2);
}

/// The ceiling is a ceiling on commits in flight, not a one-way latch: once
/// one finishes, the next is admitted.
#[test]
fn the_ceiling_admits_again_once_a_commit_finishes() {
    let pending = PendingCommits::new(1);
    {
        let _a = admit_at(&pending, 10, key(Partition::Node, b"a")).expect("a");
        admit_at(&pending, 11, key(Partition::Node, b"b")).expect_err("full");
    }
    admit_at(&pending, 12, key(Partition::Node, b"b")).expect("the table has room again");
}

/// A waiting commit lands after the commit holding its key instead of being
/// refused by it, and takes its timestamp only then.
#[test]
fn a_waiter_is_admitted_once_the_holder_lands() {
    let pending = table();
    let holder = admit_guarded(&pending, 10, Vec::new(), key(Partition::Schema, b"def"))
        .expect("a writer conditioned on the record");
    std::thread::scope(|s| {
        let waiter = s.spawn(|| {
            pending
                .admit_allocated_waiting(
                    || 20,
                    key(Partition::Schema, b"def"),
                    Vec::new(),
                    Instant::now() + Duration::from_secs(10),
                    None,
                )
                .map(|(ts, _)| ts)
        });
        std::thread::sleep(Duration::from_millis(100));
        assert!(!waiter.is_finished(), "the waiter waits for the holder");
        drop(holder);
        assert_eq!(waiter.join().expect("waiter thread"), Ok(20));
    });
}

/// While a commit waits, its keys turn away later commits on them, so a
/// stream of new writers cannot keep it waiting; a second waiter on the same
/// key is turned away too, instead of queueing behind the first's retries.
#[test]
fn a_waiter_reserves_its_keys_against_later_commits() {
    let pending = table();
    let holder = admit_guarded(&pending, 10, Vec::new(), key(Partition::Schema, b"def"))
        .expect("the first writer");
    std::thread::scope(|s| {
        let waiter = s.spawn(|| {
            pending
                .admit_allocated_waiting(
                    || 20,
                    key(Partition::Schema, b"def"),
                    Vec::new(),
                    Instant::now() + Duration::from_secs(10),
                    None,
                )
                .map(|(ts, _)| ts)
        });
        // The reservation is visible once the waiter blocks on the holder.
        let deadline = Instant::now() + Duration::from_secs(5);
        let later = loop {
            match admit_guarded(&pending, 11, Vec::new(), key(Partition::Schema, b"def")) {
                Err(refusal @ Refusal::Reserved { .. }) => break refusal,
                Ok(admitted) => drop(admitted),
                Err(other) => panic!("unexpected refusal {other:?}"),
            }
            assert!(
                Instant::now() < deadline,
                "the waiter never reserved its key"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(
            later,
            Refusal::Reserved {
                tree: TreeId::namespace(NS, Partition::Schema),
                key: b"def".to_vec()
            }
        );
        let second = pending.admit_allocated_waiting(
            || 30,
            key(Partition::Schema, b"def"),
            Vec::new(),
            Instant::now() + Duration::from_secs(10),
            None,
        );
        assert!(
            matches!(second, Err(Refusal::Reserved { .. })),
            "{:?}",
            second.map(|(ts, _)| ts)
        );
        // Another key is untouched by the reservation.
        admit_at(&pending, 12, key(Partition::Node, b"other")).expect("unrelated key");
        drop(holder);
        assert_eq!(waiter.join().expect("waiter thread"), Ok(20));
    });
}

/// A catalog change waiting in one namespace reserves its schema key there
/// only: a catalog change of another namespace on a key of the same bytes is
/// admitted at once, without a wait or a refusal, while a later one of the
/// same namespace is still turned away by the reservation. A key of a
/// deployment partition is one key for every namespace, and still collides.
/// Bug prevented: stores of several namespaces publishing one schema
/// together refused by each other's waiting index definitions.
#[test]
fn a_reservation_holds_its_own_namespaces_key_only() {
    let other = NamespaceId::from_raw(2);
    let pending = table();
    let holder = admit_guarded(&pending, 10, Vec::new(), key(Partition::Schema, b"def"))
        .expect("a writer conditioned on the record");
    std::thread::scope(|s| {
        let waiter = s.spawn(|| {
            pending
                .admit_allocated_waiting(
                    || 20,
                    key(Partition::Schema, b"def"),
                    Vec::new(),
                    Instant::now() + Duration::from_secs(10),
                    None,
                )
                .map(|(ts, _)| ts)
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while pending.waiting() == 0 {
            assert!(
                Instant::now() < deadline,
                "the waiter never reserved its key"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let started = Instant::now();
        let elsewhere = pending
            .admit_allocated_waiting(
                || 21,
                key_in(other, Partition::Schema, b"def"),
                Vec::new(),
                Instant::now() + Duration::from_secs(10),
                None,
            )
            .expect("another namespace's key of the same bytes is free");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "it waited for another namespace's holder"
        );
        drop(elsewhere);
        assert_eq!(
            admit_guarded(&pending, 22, Vec::new(), key(Partition::Schema, b"def"))
                .map(|_| ())
                .expect_err("the waiter's own namespace stays reserved"),
            Refusal::Reserved {
                tree: TreeId::namespace(NS, Partition::Schema),
                key: b"def".to_vec()
            }
        );
        let _shared = admit_at(&pending, 23, key_in(NS, Partition::Deployment, b"shared"))
            .expect("a deployment record");
        let refused = admit_at(
            &pending,
            24,
            key_in(other, Partition::Deployment, b"shared"),
        )
        .map(|_| ())
        .expect_err("a deployment record is one key for every namespace");
        assert_eq!(holder_of(&refused), 23);
        drop(holder);
        assert_eq!(waiter.join().expect("waiter thread"), Ok(20));
    });
}

/// A waiter whose holder outlasts the wait is refused with the overlap, and
/// its reservation goes with it.
#[test]
fn a_waiter_gives_up_at_its_deadline_and_releases_its_keys() {
    let pending = table();
    let _holder = admit_guarded(&pending, 10, Vec::new(), key(Partition::Schema, b"def"))
        .expect("a writer that does not land");
    let refused = pending
        .admit_allocated_waiting(
            || 20,
            key(Partition::Schema, b"def"),
            Vec::new(),
            Instant::now() + Duration::from_millis(50),
            None,
        )
        .map(|(ts, _)| ts)
        .expect_err("the holder outlasts the wait");
    assert_eq!(holder_of(&refused), 10);
    admit_guarded(&pending, 11, Vec::new(), key(Partition::Schema, b"def"))
        .expect("no reservation is left behind");
}

/// A commit whose caller leaves while its proposal is handed to the log keeps
/// its keys, its view and its reserved conditions until the entry applies
/// here, and the apply lets them all go, whatever is left of the hand-over.
/// Bug prevented: a commit answered before its entry applied (`w:1`, `w:0`, a
/// timeout) freed its keys with the answer, and a second attempt from the
/// same version replaced it.
#[test]
fn a_commit_left_to_the_log_holds_until_its_entry_applies() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, ClaimSet};
    let pending = Arc::new(table());
    let registry = Arc::new(crate::engine::claims::ClaimRegistry::new(64));
    let mut claims = ClaimSet::new();
    claims.insert(Claim::new(
        ClaimScope::Node(NodeId::from_raw(1)),
        ClaimPredicate::EndpointDestroyed,
        1,
    ));
    let proposal = ProposalId::from_raw(7);

    let admission = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("admit");
    let reserved = registry.reserve_attempt(&claims).expect("reserve");
    admission.seal(proposal, Some(reserved), None);
    let handed = pending.hand_over(proposal, 10);
    drop(admission);

    let refused = admit_at(&pending, 11, key(Partition::Node, b"k"))
        .map(drop)
        .expect_err("the entry can still apply");
    assert_eq!(holder_of(&refused), 10);
    assert_eq!(
        pending.snapshot_floor(|| 20),
        10,
        "nor does a view cover it"
    );
    assert_eq!(registry.attempts(), 1, "its conditions are still reserved");

    let woken = Arc::new(WakeCount::default());
    let waker = std::task::Waker::from(Arc::clone(&woken));
    let mut waiting = std::pin::pin!(pending.complete_at(10, ViewScope::Deployment));
    let polled = waiting
        .as_mut()
        .poll(&mut std::task::Context::from_waker(&waker));
    assert!(polled.is_pending());

    pending.mark_applied([proposal]);
    assert_eq!(pending.in_flight(), 0);
    assert_eq!(registry.attempts(), 0);
    assert_eq!(
        woken.0.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the apply wakes who waited for it"
    );
    drop(admit_at(&pending, 11, key(Partition::Node, b"k")).expect("the key is free"));
    drop(handed);
    assert_eq!(pending.in_flight(), 0);
    assert!(!pending.holds_sealed(proposal), "nothing is left of it");
}

/// A hand-over the log answers without applying it (refused, or given up to
/// another leader) releases the commit left to it: no holder outlives the
/// entry. One of two hand-overs ending does not: the other's entry can still
/// apply.
#[test]
fn the_last_hand_over_to_end_releases_the_commit_left_to_it() {
    let pending = Arc::new(table());
    let proposal = ProposalId::from_raw(7);
    let admission = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("admit");
    admission.seal(proposal, None, None);
    let first = pending.hand_over(proposal, 10);
    let retry = pending.hand_over(proposal, 10);
    drop(admission);

    drop(retry);
    assert_eq!(
        pending.in_flight(),
        1,
        "the first attempt's entry can still apply"
    );
    drop(first);
    assert_eq!(pending.in_flight(), 0);
    assert!(!pending.holds_sealed(proposal));
}

/// A caller that leaves once nothing of its proposal can still apply here
/// releases at once: a hand-over refused before it returned, or one applied
/// already. A definite refusal can then be retried without meeting itself.
#[test]
fn a_commit_with_nothing_left_in_the_log_is_released_by_its_caller() {
    let pending = Arc::new(table());
    let refused = ProposalId::from_raw(7);
    let admission = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("admit");
    admission.seal(refused, None, None);
    drop(pending.hand_over(refused, 10));
    assert_eq!(pending.in_flight(), 1, "the caller still holds it");
    drop(admission);
    assert_eq!(pending.in_flight(), 0);

    let applied = ProposalId::from_raw(8);
    let admission = admit_at(&pending, 11, key(Partition::Node, b"k")).expect("admit");
    admission.seal(applied, None, None);
    let handed = pending.hand_over(applied, 11);
    pending.mark_applied([applied]);
    drop(admission);
    assert_eq!(pending.in_flight(), 0, "its writes are the state already");
    drop(handed);
}

/// An entry carrying a commit is stamped only in the term the commit was
/// decided in, until the commit applies; one carrying none (metadata) in any.
/// A refusal records no bound: a withdrawal it would have covered is still
/// due a closing entry.
/// Bug prevented: a commit checked before another leader wrote was appended
/// by its first leader leading again, and replaced that write.
#[test]
fn a_commit_is_stamped_only_in_the_term_it_was_decided_in() {
    let pending = Arc::new(table());
    let (decided, metadata) = (ProposalId::from_raw(7), ProposalId::from_raw(8));
    let own = Leadership { term: 3, node: 1 };
    let later = Leadership { term: 4, node: 1 };

    let admission = admit_at(&pending, 60, key(Partition::Node, b"k")).expect("admit");
    admission.seal(decided, None, Some(own.term));
    let (_, withdrawn) = unlogged(&pending, 50);
    drop(withdrawn);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [metadata, decided], Some(later), || 70),
        None
    );
    assert!(pending.any_decided_outside(&[metadata, decided], later.term));
    assert_eq!(
        pending.closure_due(None, || 70),
        Some(60),
        "the refused entry promised nothing"
    );

    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [metadata], Some(later), || 70),
        Some(60),
        "metadata is decided where it applies"
    );
    assert!(!pending.any_decided_outside(&[decided], own.term));
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [metadata, decided], Some(own), || 70),
        Some(71)
    );

    pending.mark_applied([decided]);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [decided], Some(later), || 70),
        Some(71),
        "applied, it can only settle"
    );
    drop(admission);
}

/// A write that is no commit and was asked for in a term is stamped only in
/// that term, and holds nothing once its caller is gone.
/// Bug prevented: a name a statement needed waited for a new leader to be
/// ready, holding what the statement held.
#[test]
fn a_write_asked_for_in_a_term_is_stamped_only_in_it() {
    let pending = Arc::new(table());
    let asked = ProposalId::from_raw(9);
    let (_, held) = unlogged(&pending, 50);
    held.seal_in_term(asked, 3);
    assert!(!pending.any_decided_outside(&[asked], 3));
    assert!(pending.any_decided_outside(&[asked], 4));
    let later = Leadership { term: 4, node: 1 };
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [asked], Some(later), || 70),
        None
    );
    drop(held);
    assert!(
        !pending.any_decided_outside(&[asked], 4),
        "nothing is kept of a withdrawn write"
    );
}

/// The closed bound stops at the lowest timestamp not yet in the log,
/// admitted or held as unlogged alike, and passes the clock once nothing is.
#[test]
fn the_closed_bound_stops_below_every_timestamp_not_yet_logged() {
    let pending = Arc::new(table());
    assert_eq!(pending.stamp_closed_below(|| 50), 51, "nothing held");

    let admitted = admit_at(&pending, 60, key(Partition::Node, b"a")).expect("admit");
    let (held_ts, held) = unlogged(&pending, 55);
    assert_eq!(held_ts, 55);
    assert_eq!(
        pending.stamp_closed_below(|| 70),
        55,
        "the unlogged one is lowest"
    );

    drop(held);
    assert_eq!(pending.stamp_closed_below(|| 70), 60, "the admitted one");
    // Taken while the admission still holds it, the hand-over outlives it.
    let kept = pending.hand_over(ProposalId::from_raw(1), 60);
    drop(admitted);
    assert_eq!(pending.stamp_closed_below(|| 70), 60, "still not logged");
    drop(kept);
    assert_eq!(pending.stamp_closed_below(|| 70), 71);
}

/// The entry carrying a sealed commit closes the bound past it, since a
/// member applies the entry's proposals before its bound; an entry carrying
/// anything else stays below it. A lower timestamp held elsewhere still holds
/// the bound, in whichever order the two are handed over, and a seal names
/// one proposal: another entry's seal does not release this one.
#[test]
fn an_entry_closes_the_commit_sealed_into_it_and_nothing_else() {
    use coordinode_core::txn::proposal::ProposalId;
    let pending = Arc::new(table());
    let (own, other) = (ProposalId::from_raw(7), ProposalId::from_raw(8));

    let admitted = admit_at(&pending, 60, key(Partition::Node, b"a")).expect("admit");
    admitted.seal(own, None, None);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [own], None, || 70),
        Some(71),
        "its own entry closes past it"
    );
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [other], None, || 70),
        Some(60),
        "another entry does not"
    );
    assert_eq!(pending.stamp_closed_below(|| 70), 60, "nor an unsealed one");

    // A lower timestamp held for another entry still holds the bound.
    let (_, low) = unlogged(&pending, 55);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [own], None, || 70),
        Some(55)
    );
    low.seal(other);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [own], None, || 70),
        Some(55),
        "sealed into another proposal, it holds this entry's bound"
    );
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [other], None, || 70),
        Some(60),
        "and the other entry's bound stays below the first commit"
    );
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [other, own], None, || 70),
        Some(71),
        "one entry carrying both closes both, in whatever order it lists them"
    );
    drop(low);
    drop(admitted);
    assert_eq!(pending.stamp_closed_below(|| 70), 71);
}

/// A seal does not outlive its registration: a timestamp withdrawn and a new
/// one registered are not sealed by the old seal.
#[test]
fn a_seal_ends_with_its_registration() {
    use coordinode_core::txn::proposal::ProposalId;
    let pending = Arc::new(table());
    let own = ProposalId::from_raw(7);
    let (_, held) = unlogged(&pending, 40);
    held.seal(own);
    drop(held);
    let (_, next) = unlogged(&pending, 50);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [own], None, || 60),
        Some(50),
        "the new registration was never sealed"
    );
    drop(next);
}

/// A commit whose proposal this leader already appended to its log holds no
/// bound this same leadership stamps later: the later entry follows it in
/// every log that holds the entry. The commit is still registered (its
/// caller is not answered yet), so only the append can say so. An append
/// under another leadership proves nothing for this one, and a stamp that
/// names no leadership relies on no append.
#[test]
fn an_appended_commit_does_not_hold_its_leaderships_later_entries() {
    use coordinode_core::txn::proposal::ProposalId;
    let pending = Arc::new(table());
    let (earlier, later) = (ProposalId::from_raw(7), ProposalId::from_raw(8));
    let first = Leadership { term: 3, node: 1 };
    let next = Leadership { term: 4, node: 1 };

    let admitted = admit_at(&pending, 60, key(Partition::Node, b"a")).expect("admit");
    admitted.seal(earlier, None, None);
    let (_, held) = unlogged(&pending, 65);
    held.seal(later);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [later], Some(first), || 70),
        Some(60),
        "not appended yet, the earlier commit holds the later entry"
    );

    pending.mark_appended([(earlier, first)]);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [later], Some(first), || 70),
        Some(71),
        "appended under this leadership, it holds the later entry no more"
    );
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [later], Some(next), || 70),
        Some(60),
        "appended under another leadership, it still does"
    );
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [later], None, || 70),
        Some(60),
        "a stamp naming no leadership relies on no append"
    );
    assert!(
        pending.holds_sealed(earlier),
        "the registration itself stays until it is withdrawn"
    );

    pending.mark_appended([(earlier, next)]);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [later], Some(next), || 70),
        Some(71),
        "appended again under the next leadership, it is behind that one's entries"
    );
    drop(held);
    drop(admitted);
}

/// A proposal handed over again below the closed bound settles to the
/// commit it already made only if this member applied it, or it is in the
/// log of the leadership handing it over, before the entries that closed
/// past it. One appended under an earlier leadership and never applied may
/// have been truncated while another leader closed past its timestamp: the
/// same node leading again must not append it below that bound.
#[test]
fn a_proposal_settles_where_it_landed_only_when_applied_or_in_this_leaderships_log() {
    use coordinode_core::txn::proposal::ProposalId;
    let pending = Arc::new(table());
    let proposal = ProposalId::from_raw(7);
    let (first, later) = (
        Leadership { term: 1, node: 1 },
        Leadership { term: 3, node: 1 },
    );
    let (_, held) = unlogged(&pending, 40);
    held.seal(proposal);

    assert!(
        !pending.settles_where_it_landed(proposal, later),
        "never appended nor applied"
    );
    pending.mark_appended([(proposal, first)]);
    assert!(
        !pending.settles_where_it_landed(proposal, later),
        "appended only under an earlier leadership, maybe truncated since"
    );
    assert!(
        pending.settles_where_it_landed(proposal, first),
        "in the log of the leadership handing it over"
    );
    pending.mark_applied([proposal]);
    assert!(
        pending.settles_where_it_landed(proposal, later),
        "applied here: handing it over again repeats the same commit"
    );
    drop(held);
    assert!(
        !pending.settles_where_it_landed(proposal, later),
        "no registration, nothing known of it"
    );
}

/// An append counts only for the registrations sealed into the proposal when
/// it is marked: a mark for a proposal nothing is sealed into is not kept,
/// and a mark does not outlive the last registration sealed into it.
#[test]
fn an_append_mark_lives_with_the_seals_of_its_proposal() {
    use coordinode_core::txn::proposal::ProposalId;
    let pending = Arc::new(table());
    let (unsealed, entry) = (ProposalId::from_raw(7), ProposalId::from_raw(9));
    let leading = Leadership { term: 3, node: 1 };

    pending.mark_appended([(unsealed, leading)]);
    let (_, late) = unlogged(&pending, 40);
    late.seal(unsealed);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [entry], Some(leading), || 60),
        Some(40),
        "marked before anything was sealed into it, the append is not known"
    );
    pending.mark_appended([(unsealed, leading)]);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [entry], Some(leading), || 60),
        Some(61)
    );
    drop(late);

    let (_, again) = unlogged(&pending, 50);
    again.seal(unsealed);
    assert_eq!(
        pending.stamp_closed_below_sealing(&mut [entry], Some(leading), || 60),
        Some(50),
        "the mark ended with the last seal of its proposal"
    );
    drop(again);
}

/// A closing entry is due only when it would cover a timestamp withdrawn
/// since the last bound; stamping it makes none due again, so closing
/// entries do not breed more of themselves.
#[test]
fn a_closing_entry_is_due_once_per_uncovered_withdrawal() {
    let pending = Arc::new(table());
    pending.stamp_closed_below(|| 10);
    assert_eq!(pending.closure_due(None, || 10), None, "nothing withdrawn");

    let (_, held) = unlogged(&pending, 20);
    let bound = pending.stamp_closed_below(|| 20);
    assert_eq!(bound, 20, "the entry carrying it stops below it");
    drop(held);
    assert_eq!(
        pending.closure_due(None, || 20),
        Some(21),
        "now in the log, uncovered"
    );

    assert_eq!(pending.stamp_closed_below(|| 20), 21, "the closing entry");
    assert_eq!(
        pending.closure_due(None, || 25),
        None,
        "it covered the withdrawal"
    );
}

/// A timestamp taken for a write that never goes to the log (a member's own
/// consensus record) holds the bound while the write runs, but its release
/// makes no closing entry due: nothing reached the log for one to cover.
/// When it did, every committed index this member recorded made a closing
/// entry due, whose commit recorded the index again: an idle group appended
/// about 55 entries a second.
#[test]
fn a_local_timestamp_holds_the_bound_but_makes_no_closing_entry_due() {
    let pending = Arc::new(table());
    pending.stamp_closed_below(|| 10);
    let (ts, held) = pending.obligate_local(|| 20);
    assert_eq!(ts, 20);
    assert_eq!(
        pending.stamp_closed_below(|| 30),
        20,
        "held while it is written"
    );
    drop(held);
    assert_eq!(
        pending.closure_due(None, || 40),
        None,
        "nothing in the log to cover"
    );
}

/// A closing entry is not due while a timestamp below the would-be bound is
/// still held: the bound could not pass it, so the entry would cover
/// nothing new.
#[test]
fn a_held_timestamp_keeps_a_closing_entry_from_being_due() {
    let pending = Arc::new(table());
    let (_, low) = unlogged(&pending, 30);
    let (_, high) = unlogged(&pending, 40);
    pending.stamp_closed_below(|| 40);
    drop(high);
    assert_eq!(
        pending.closure_due(None, || 40),
        None,
        "30 still holds the bound"
    );
    drop(low);
    assert_eq!(pending.closure_due(None, || 40), Some(41));
}

/// A closing entry stamped under the leadership that appended a held
/// timestamp's proposal passes it, so it is due as soon as a later one is
/// withdrawn: the held one is in the log before it.
#[test]
fn a_held_timestamp_appended_under_the_leadership_lets_a_closing_entry_pass_it() {
    use coordinode_core::txn::proposal::ProposalId;
    let pending = Arc::new(table());
    let leading = Leadership { term: 2, node: 1 };
    let earlier = ProposalId::from_raw(5);
    let (_, low) = unlogged(&pending, 30);
    low.seal(earlier);
    let (_, high) = unlogged(&pending, 40);
    pending.stamp_closed_below(|| 40);
    drop(high);
    assert_eq!(
        pending.closure_due(Some(leading), || 40),
        None,
        "not appended yet, 30 holds the bound"
    );
    pending.mark_appended([(earlier, leading)]);
    assert_eq!(pending.closure_due(Some(leading), || 40), Some(41));
    assert_eq!(
        pending.closure_due(Some(Leadership { term: 3, node: 1 }), || 40),
        None,
        "under another leadership 30 still holds it"
    );
    drop(low);
}

/// A waiter for withdrawals wakes on the next one, and on its deadline
/// without one.
#[test]
fn a_withdrawal_wakes_its_waiter() {
    let pending = Arc::new(table());
    let seen = pending.await_withdrawal(0, std::time::Duration::from_millis(10));
    assert_eq!(seen, 0, "the deadline, with nothing withdrawn");
    let (_, held) = unlogged(&pending, 5);
    let waiter = {
        let pending = Arc::clone(&pending);
        std::thread::spawn(move || pending.await_withdrawal(0, std::time::Duration::from_secs(10)))
    };
    std::thread::sleep(std::time::Duration::from_millis(20));
    drop(held);
    assert_eq!(waiter.join().expect("waiter"), 1);
}

/// A budget ending `millis` from now, on a clock local to the test.
fn ending_in(millis: u64) -> coordinode_core::budget::QueryBudget {
    fn now() -> u64 {
        static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let epoch = *EPOCH.get_or_init(Instant::now);
        u64::try_from(epoch.elapsed().as_nanos()).expect("nanoseconds fit")
    }
    coordinode_core::budget::QueryBudget::new(1 << 20)
        .with_deadline(now() + millis * 1_000_000, now)
}

/// A command already stopped is not admitted, and holds nothing.
#[test]
fn a_stopped_command_is_not_admitted() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let pending = Arc::new(table());
    let cancel = CancelFlag::new();
    cancel.cancel();
    let cancelled = QueryBudget::new(1 << 20).with_cancel(cancel);
    assert_eq!(
        pending
            .admit_allocated(
                || 40,
                key(Partition::Node, b"a"),
                Vec::new(),
                Some(&cancelled)
            )
            .map(|(ts, _)| ts),
        Err(Refusal::Stopped(BudgetStop::Cancelled)),
        "already cancelled"
    );
    assert!(pending.inner.lock().admitted.is_empty(), "nothing held");
}

/// A command resumed after both its own stop and the wait's own bound (set
/// up deterministically: its wait is 50 ms, and it is cancelled right after
/// it wakes at that bound, the overlap still standing) ends with its own
/// reason, not the overlap, its reservation given back.
#[test]
fn a_command_resumed_past_both_bounds_ends_with_its_own_stop() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let cancelled_on_wake = |cancel: &CancelFlag| {
        let thrower = cancel.clone();
        AFTER_WAKE.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |_: &mut Table| thrower.cancel()));
        });
    };

    let pending = Arc::new(table());
    let holder = pending
        .admit_allocated(|| 10, Vec::new(), key(Partition::Schema, b"def"), None)
        .expect("a writer conditioned on the record");
    let cancel = CancelFlag::new();
    let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
    let refused = std::thread::scope(|s| {
        s.spawn(|| {
            cancelled_on_wake(&cancel);
            pending
                .admit_allocated_waiting(
                    || 21,
                    key(Partition::Schema, b"def"),
                    Vec::new(),
                    Instant::now() + Duration::from_millis(50),
                    Some(&budget),
                )
                .map(|(ts, _)| ts)
        })
        .join()
        .expect("waiter")
    });
    assert_eq!(
        refused,
        Err(Refusal::Stopped(BudgetStop::Cancelled)),
        "on an overlap"
    );
    assert!(
        pending.inner.lock().reserved.is_empty(),
        "its reservation goes"
    );
    drop(holder);
}

/// A commit waiting for overlapping commits ends with its command: its
/// deadline or cancellation refuses it with that reason long before its own
/// wait would, and its reservation goes with it.
#[test]
fn a_command_waiting_on_an_overlap_ends_with_its_budget() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let pending = table();
    let holder = admit_guarded(&pending, 10, Vec::new(), key(Partition::Schema, b"def"))
        .expect("a writer conditioned on the record");
    let wait_on = |budget: &QueryBudget| {
        let started = Instant::now();
        let refused = pending
            .admit_allocated_waiting(
                || 20,
                key(Partition::Schema, b"def"),
                Vec::new(),
                Instant::now() + Duration::from_secs(10),
                Some(budget),
            )
            .map(|(ts, _)| ts);
        (refused, started.elapsed())
    };
    let (refused, waited) = wait_on(&ending_in(200));
    assert_eq!(refused, Err(Refusal::Stopped(BudgetStop::Deadline)));
    assert!(waited < Duration::from_secs(2), "waited {waited:?}");
    assert!(
        pending.inner.lock().reserved.is_empty(),
        "its reservation goes"
    );

    let cancel = CancelFlag::new();
    let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
    let (refused, waited) = std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            cancel.cancel();
        });
        wait_on(&budget)
    });
    assert_eq!(refused, Err(Refusal::Stopped(BudgetStop::Cancelled)));
    assert!(waited < Duration::from_secs(2), "waited {waited:?}");
    assert!(
        pending.inner.lock().reserved.is_empty(),
        "its reservation goes"
    );
    drop(holder);
}

/// A waiting admission sleeps until its events: it parks once while the
/// holder stays, and its cancellation or the holder landing ends it at once,
/// where a wait polling its budget wakes every few dozen milliseconds.
#[test]
fn a_waiting_admission_wakes_on_its_events_not_on_a_timer() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    for cancelled in [false, true] {
        let pending = table();
        let holder = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("the holder");
        let cancel = CancelFlag::new();
        let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
        let (outcome, parks, after) = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let outcome = pending
                    .admit_allocated_waiting(
                        || 20,
                        key(Partition::Node, b"k"),
                        Vec::new(),
                        Instant::now() + Duration::from_secs(30),
                        Some(&budget),
                    )
                    .map(|(ts, _)| ts);
                let parks = crate::engine::wait::PARKS.with(std::cell::Cell::get);
                (outcome, parks, Instant::now())
            });
            std::thread::sleep(Duration::from_millis(600));
            let event = Instant::now();
            if cancelled {
                cancel.cancel();
            } else {
                drop(holder);
            }
            let (outcome, parks, ended) = waiter.join().expect("waiter thread");
            (outcome, parks, ended.duration_since(event))
        });
        if cancelled {
            assert_eq!(outcome, Err(Refusal::Stopped(BudgetStop::Cancelled)));
        } else {
            assert_eq!(outcome, Ok(20));
        }
        assert!(
            after < Duration::from_millis(200),
            "cancelled={cancelled}: {after:?}"
        );
        assert!(
            parks <= 2,
            "cancelled={cancelled}: parked {parks} times in 600ms"
        );
    }
}

/// A commit admitted in turn whose wait runs out while the holder still
/// stands ends with its deadline, not a conflict: nobody refused it. A
/// waiting commit that is not in turn keeps the holder's refusal.
#[test]
fn a_commit_in_turn_out_of_time_ends_with_its_deadline() {
    use coordinode_core::budget::BudgetStop;
    let pending = table();
    let _holder = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("the holder");
    let expired = Instant::now();
    let in_turn = pending
        .admit_allocated_in_turn(|| 20, key(Partition::Node, b"k"), Vec::new(), expired, None)
        .map(|(ts, _)| ts);
    assert_eq!(in_turn, Err(Refusal::Stopped(BudgetStop::Deadline)));
    let waiting = pending
        .admit_allocated_waiting(|| 30, key(Partition::Node, b"k"), Vec::new(), expired, None)
        .map(|(ts, _)| ts);
    assert!(
        matches!(waiting, Err(Refusal::Overlap { holder_ts: 10, .. })),
        "{waiting:?}"
    );
    assert!(
        pending.inner.lock().reserved.is_empty(),
        "neither left a reservation behind"
    );
}

/// A commit admitted in turn waits behind another waiter's reservation
/// instead of being refused by it, taking none of its own meanwhile; when
/// that waiter goes without an admission (cancelled), it is woken, takes its
/// place behind the holder, and is admitted once the holder lands.
#[test]
fn a_commit_in_turn_waits_behind_a_reservation_that_goes_unadmitted() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let pending = table();
    let holder = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("the holder");
    let cancel = CancelFlag::new();
    let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
    std::thread::scope(|s| {
        let first = s.spawn(|| {
            pending
                .admit_allocated_waiting(
                    || 20,
                    key(Partition::Node, b"k"),
                    Vec::new(),
                    Instant::now() + Duration::from_secs(30),
                    Some(&budget),
                )
                .map(|(ts, _)| ts)
        });
        // The first waiter's reservation stands once it waits.
        let deadline = Instant::now() + Duration::from_secs(5);
        while pending.inner.lock().reserved.is_empty() {
            assert!(Instant::now() < deadline, "the first waiter never reserved");
            std::thread::sleep(Duration::from_millis(5));
        }
        let second = s.spawn(|| {
            pending
                .admit_allocated_in_turn(
                    || 30,
                    key(Partition::Node, b"k"),
                    Vec::new(),
                    Instant::now() + Duration::from_secs(30),
                    None,
                )
                .map(|(ts, _)| ts)
        });
        std::thread::sleep(Duration::from_millis(200));
        assert!(!second.is_finished(), "behind the reservation, not refused");
        assert_eq!(
            pending.inner.lock().reserved.len(),
            1,
            "no reservation of its own"
        );
        cancel.cancel();
        assert_eq!(
            first.join().expect("first waiter"),
            Err(Refusal::Stopped(BudgetStop::Cancelled))
        );
        // Woken by the reservation going: now it waits on the holder itself.
        let deadline = Instant::now() + Duration::from_secs(5);
        while pending.inner.lock().reserved.is_empty() {
            assert!(Instant::now() < deadline, "the second never took its place");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!second.is_finished(), "the holder still stands");
        drop(holder);
        assert_eq!(second.join().expect("second waiter"), Ok(30));
    });
}

/// The rules of `label` in [`NS`].
fn rules_of(label: &str) -> ClaimScope {
    ClaimScope::LabelSchema {
        namespace: NS,
        label: label.to_string(),
    }
}

/// The records of one rule: `rule`, which its commit writes, resting on
/// `ground`, which it only reads.
fn rule_keys(rule: &[u8], ground: &[u8]) -> RuleKeys {
    RuleKeys {
        written: key(Partition::Idx, rule),
        rests_on: key(Partition::Schema, ground),
    }
}

/// Admit at `ts` a commit that writes only the rule of `rules`, in force for
/// `Doc`, and tell whether a timestamp was taken.
fn admit_settling<'p>(
    pending: &'p PendingCommits,
    ts: u64,
    rules: &RuleKeys,
) -> (Result<Admission<'p>, Refusal>, bool) {
    let taken = std::cell::Cell::new(false);
    let admitted = pending.admit(
        || {
            taken.set(true);
            ts
        },
        Vec::new(),
        Vec::new(),
        CommitEffects {
            owner: EffectOwner::Shared,
            footprint: Footprint::Unknown,
            judged: None,
            rules: rules.clone(),
            changes: vec![rules_of("Doc")],
        },
        AdmissionWait::Refuse,
        None,
    );
    (admitted.map(|(_, admission)| admission), taken.get())
}

/// A commit settling a rule is not admitted, and takes no timestamp, while
/// another writes the rule's record, conditions on it, waits for its turn on
/// it, or writes what the rule rests on. One that only conditions on that
/// ground, as every reader of a definition does, keeps nobody out.
#[test]
fn a_rule_is_settled_by_one_commit_at_a_time() {
    let rule = || key(Partition::Idx, b"rule");
    let ground = || key(Partition::Schema, b"ground");
    let rules = rule_keys(b"rule", b"ground");
    for (what, scope, guards, held) in [
        ("a writer of the record", rule(), Vec::new(), true),
        ("a condition on the record", Vec::new(), rule(), true),
        ("a writer of the ground", ground(), Vec::new(), true),
        ("a condition on the ground", Vec::new(), ground(), false),
    ] {
        let pending = table();
        let holder = admit_guarded(&pending, 10, scope, guards).expect("the holder");
        let (admitted, taken) = admit_settling(&pending, 20, &rules);
        if held {
            assert_eq!(admitted.map(|_| ()), Err(Refusal::RuleHeld), "{what}");
            assert!(!taken, "{what}: a refused commit took a timestamp");
            drop(holder);
            let (admitted, _) = admit_settling(&pending, 21, &rules);
            admitted.unwrap_or_else(|e| panic!("{what}: it ended: {e:?}"));
        } else {
            admitted.unwrap_or_else(|e| panic!("{what}: {e:?}"));
        }
    }

    // The record reserved by a commit waiting for its turn on another key.
    let pending = table();
    let holder = admit_at(&pending, 10, key(Partition::Node, b"k")).expect("the holder");
    std::thread::scope(|s| {
        let waiter = s.spawn(|| {
            let mut scope = key(Partition::Node, b"k");
            scope.extend(rule());
            pending
                .admit_allocated_waiting(
                    || 20,
                    scope,
                    Vec::new(),
                    Instant::now() + Duration::from_secs(10),
                    None,
                )
                .map(|(ts, _)| ts)
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while pending.waiting() == 0 {
            assert!(Instant::now() < deadline, "the waiter never reserved");
            std::thread::sleep(Duration::from_millis(5));
        }
        let (admitted, taken) = admit_settling(&pending, 30, &rules);
        assert_eq!(admitted.map(|_| ()), Err(Refusal::RuleHeld));
        assert!(!taken);
        drop(holder);
        assert_eq!(waiter.join().expect("waiter thread"), Ok(20));
    });
}

/// The wait for the holder of a rule ends by what holds it, not by asking
/// again: with the holder, with the command's cancellation, and at the
/// instant the commit was given, which a holder that conditions on the record
/// outlasts as a writer of it does. A commit given no instant, one that
/// refuses its own overlaps included, waits for the holder.
#[test]
fn the_wait_for_the_holder_of_a_rule_ends_by_event_or_by_its_own_instant() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let rules = rule_keys(b"rule", b"ground");
    let rule = || key(Partition::Idx, b"rule");
    for (scope, guards) in [(rule(), Vec::new()), (Vec::new(), rule())] {
        let pending = table();
        let _holder = admit_guarded(&pending, 10, scope, guards).expect("the holder");
        // An instant already past, as an overlap wait of zero gives.
        let past = Instant::now();
        let refused = pending
            .await_rules(&rules, AdmissionWait::Waiting(past), None)
            .expect_err("the holder stands");
        assert_eq!(holder_of(&refused), 10);
        assert_eq!(
            pending.await_rules(&rules, AdmissionWait::InTurn(past), None),
            Err(Refusal::Stopped(BudgetStop::Deadline))
        );
    }

    for cancelled in [false, true] {
        let pending = table();
        let holder = admit_at(&pending, 10, rule()).expect("the holder");
        let cancel = CancelFlag::new();
        let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
        let (ended, parks) = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let ended = pending.await_rules(&rules, AdmissionWait::Refuse, Some(&budget));
                (ended, crate::engine::wait::PARKS.with(std::cell::Cell::get))
            });
            std::thread::sleep(Duration::from_millis(300));
            assert!(!waiter.is_finished(), "the holder stands");
            if cancelled {
                cancel.cancel();
            } else {
                drop(holder);
            }
            waiter.join().expect("waiter thread")
        });
        let expected = if cancelled {
            Err(Refusal::Stopped(BudgetStop::Cancelled))
        } else {
            Ok(())
        };
        assert_eq!(ended, expected, "cancelled={cancelled}");
        assert!(parks <= 2, "cancelled={cancelled}: parked {parks} times");
    }
}

/// A label whose rules share no slot with those of `label`.
fn unrelated_to(versions: &RuleVersions, label: &str) -> ClaimScope {
    let own = versions.slot(&rules_of(label));
    (0..)
        .map(|n| rules_of(&format!("Other{n}")))
        .find(|scope| versions.slot(scope) != own)
        .expect("one of many")
}

/// A commit judged by rules that changed since where it writes is refused
/// before it takes a timestamp, and admitted once judged by those in force.
/// Rules changed elsewhere are none of its concern, and thousands of them
/// leave the table the size it was.
#[test]
fn a_commit_is_admitted_only_under_the_rules_it_was_judged_by() {
    let pending = table();
    let own = rules_of("Doc");
    let slots = pending.inner.lock().rules_changed.changed.len();
    let elsewhere = unrelated_to(&pending.inner.lock().rules_changed, "Doc");
    let changed = |versions: &RuleVersions, under| versions.changed_since(&own, under);
    let admit = |under: u64| {
        let taken = std::cell::Cell::new(false);
        let changed = |versions: &RuleVersions| changed(versions, under);
        let admitted = pending
            .admit(
                || {
                    taken.set(true);
                    10
                },
                key(Partition::Node, b"k"),
                Vec::new(),
                CommitEffects {
                    owner: EffectOwner::Shared,
                    footprint: Footprint::Unknown,
                    judged: Some(Judged {
                        under,
                        changed: &changed,
                    }),
                    rules: RuleKeys::default(),
                    changes: Vec::new(),
                },
                AdmissionWait::Refuse,
                None,
            )
            .map(|(ts, _)| ts);
        (admitted, taken.get())
    };

    let judged = pending.judging_rules();
    for _ in 0..5000 {
        pending.change_judging_rules(&elsewhere);
    }
    assert_eq!(admit(judged), (Ok(10), true), "changed elsewhere");
    assert_eq!(pending.inner.lock().rules_changed.changed.len(), slots);

    pending.change_judging_rules(&own);
    assert_eq!(admit(judged), (Err(Refusal::RulesChanged), false));
    assert_eq!(pending.in_flight(), 0, "nothing is held");
    assert_eq!(admit(pending.judging_rules()), (Ok(10), true));
}

/// The rules a commit settles are in force for the others once it ends, as a
/// change where they are in force and nowhere else, not at its admission: a
/// commit judged meanwhile would find neither the record nor the change.
#[test]
fn a_settled_rule_changes_the_rules_when_its_commit_ends() {
    let pending = table();
    let before = pending.judging_rules();
    let elsewhere = unrelated_to(&pending.inner.lock().rules_changed, "Doc");
    let (admitted, _) = admit_settling(&pending, 10, &rule_keys(b"rule", b"ground"));
    let admission = admitted.expect("nothing holds the rule");
    assert_eq!(pending.judging_rules(), before, "in flight");
    drop(admission);
    let table = pending.inner.lock();
    assert!(table.rules_changed.changed_since(&rules_of("Doc"), before));
    assert!(!table.rules_changed.changed_since(&elsewhere, before));
}

use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, Tier};

use super::*;

/// [`super::reserve_entries`] with no snapshot being installed.
fn reserve_entries(
    space: &coordinode_storage::engine::space::SpaceGuard,
    req: &openraft::raft::AppendEntriesRequest<TypeConfig>,
) -> Result<Handed, Status> {
    super::reserve_entries(space, &AppendBoundary::default(), req)
}

/// A client entry of `value_bytes` at `index`, by the leader of term 1.
fn client_entry(index: u64, value_bytes: usize) -> crate::storage::Entry {
    use coordinode_core::txn::proposal::{Mutation, PartitionId, ProposalId, RaftProposal};
    use coordinode_core::txn::timestamp::Timestamp;
    use openraft::entry::RaftEntry;
    crate::storage::Entry::new_normal(
        crate::storage::LogId::new(
            crate::storage::CommittedLeaderId {
                term: 1,
                node_id: 1,
            },
            index,
        ),
        crate::storage::Request::single(RaftProposal {
            id: ProposalId::from_raw(index),
            mutations: coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Node,
                key: format!("node:1:{index}").into_bytes(),
                value: vec![7u8; value_bytes],
            }]),
            commit_ts: Timestamp::from_raw(0),
            start_ts: Timestamp::from_raw(0),
            bypass_rate_limiter: false,
        }),
    )
}

/// An append from the leader of term 1 carrying `entries`, committed through
/// `commit` (none when `None`).
fn append(
    entries: Vec<crate::storage::Entry>,
    commit: Option<u64>,
) -> openraft::raft::AppendEntriesRequest<TypeConfig> {
    let leader_commit = commit.and_then(|index| {
        entries
            .iter()
            .find(|entry| entry.log_id.index == index)
            .map(|entry| entry.log_id)
    });
    openraft::raft::AppendEntriesRequest {
        vote: crate::storage::Vote::new_committed(1, 1),
        prev_log_id: None,
        entries,
        leader_commit,
    }
}

/// A store in `dir`, with a hard limit of `limit` bytes when given.
fn engine(
    dir: &std::path::Path,
    limit: Option<u64>,
) -> Arc<coordinode_storage::engine::core::StorageEngine> {
    use coordinode_storage::engine::config::StorageConfig;
    let mut endpoint =
        EndpointConfig::new("default", dir, Media::Hdd, Durability::Durable, Tier::Warm);
    if let Some(limit) = limit {
        endpoint = endpoint.with_hard_limit_bytes(limit);
    }
    Arc::new(
        coordinode_storage::engine::core::StorageEngine::open(&StorageConfig::with_endpoints(
            vec![endpoint],
        ))
        .unwrap(),
    )
}

/// A member below its free-space reserve takes no committed client entries,
/// with or without a hard limit: they are admitted as the store's own work,
/// out of the upper half of the reserve, and taken once space is freed.
#[test]
fn committed_client_entries_wait_while_the_disk_is_below_its_reserve() {
    let entry = client_entry(1, 1024);
    for limited in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let engine = engine(dir.path(), limited.then_some(256 << 20));
        let space = engine.space();
        space.set_reserve(u64::MAX, u64::MAX);
        let append = append(vec![entry.clone()], Some(1));
        assert!(
            reserve_entries(space, &append).is_err(),
            "limited {limited}: a paused member takes no committed client entry"
        );
        space.set_reserve(0, 0);
        let _rooms = reserve_entries(space, &append)
            .unwrap_or_else(|e| panic!("limited {limited}: taken once space is freed: {e}"));
    }
}

/// A request's rooms are held while it is handled and given back once it is
/// answered, whatever the answer: nothing waits for the log to be applied.
#[test]
fn a_requests_room_comes_back_when_it_is_answered() {
    let dir = tempfile::tempdir().unwrap();
    let engine = engine(dir.path(), Some(256 << 20));
    let space = engine.space();
    let footprint = Arc::clone(space.footprints().get("default").unwrap());
    let before = footprint.admitted();
    let rooms = reserve_entries(
        space,
        &append(vec![client_entry(1, 4096), client_entry(2, 4096)], Some(1)),
    )
    .expect("room for both");
    assert!(footprint.admitted() > before, "held while handled");
    drop(rooms);
    assert_eq!(footprint.admitted(), before, "given back once answered");
}

/// At the client ceiling a member refuses the client entries not committed
/// yet, which the leader sends again once room comes back, and still takes
/// the committed ones out of the recovery reserve: refusing acknowledged
/// history would only leave it behind.
#[test]
fn uncommitted_client_entries_meet_the_client_ceiling_and_committed_ones_do_not() {
    let dir = tempfile::tempdir().unwrap();
    let engine = engine(dir.path(), Some(256 << 20));
    let space = engine.space();
    let footprint = Arc::clone(space.footprints().get("default").unwrap());
    let entry = client_entry(1, 64 << 10);
    let (_, bytes) = entry_room(&entry);
    // No client room left; the reserve holds the entry and more.
    let limit = footprint.committed() + 4 * bytes;
    footprint.set_limit(limit, 4 * bytes);
    assert!(
        reserve_entries(space, &append(vec![entry.clone()], None)).is_err(),
        "an uncommitted client entry finds no client room"
    );
    let _rooms = reserve_entries(space, &append(vec![entry], Some(1)))
        .expect("a committed one is taken from the reserve");
}

/// Offer a member an entry of `entry_bytes` with `room` bytes left under its
/// limit, its log holding one entry of `before` bytes already when given,
/// written and synced. Refused for lack of room, it is not in the log;
/// let in, it goes into the log inside the limit. Returns whether it was let
/// in.
async fn offer(before: Option<usize>, entry_bytes: usize, room: u64) -> bool {
    use openraft::storage::{IOFlushed, RaftLogStorage as _};
    use openraft::type_config::TypeConfigExt as _;

    let dir = tempfile::tempdir().unwrap();
    let engine = engine(dir.path(), Some(256 << 20));
    let footprint = Arc::clone(engine.space().footprints().get("default").unwrap());
    let mut log = crate::storage::LogStore::open(Arc::clone(&engine)).unwrap();
    let mut next = 1;
    if let Some(bytes) = before {
        let (tx, rx) = TypeConfig::oneshot();
        log.append([client_entry(next, bytes)], IOFlushed::signal(tx))
            .await
            .unwrap();
        rx.await.unwrap().expect("room for all of it");
        next += 1;
    }

    // Taken after the sync: what the log's file keeps charged ahead of its
    // length by now is in it.
    let charged = footprint.charged();
    let limit = footprint.committed() + room;
    footprint.set_limit(limit, room);
    let entry = client_entry(next, entry_bytes);
    let rooms = match reserve_entries(engine.space(), &append(vec![entry.clone()], Some(next))) {
        Ok(rooms) => rooms,
        Err(refused) => {
            assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused}");
            return false;
        }
    };
    let admitted = footprint.admitted();
    let (tx, rx) = TypeConfig::oneshot();
    log.append([entry], IOFlushed::signal(tx)).await.unwrap();
    let written = rx.await.unwrap();
    assert!(
        written.is_ok(),
        "charged {charged}, room {room}, admitted {admitted}, then refused with charged {} of \
         {limit}: {written:?}",
        footprint.charged()
    );
    assert!(footprint.charged() <= limit, "past the limit");
    drop(rooms);
    true
}

/// The first entry of a segment, with room for it and not for the space the
/// file system may allocate past it, is refused before the consensus takes
/// it or is written.
/// Bug prevented: only the entry's own bytes were admitted, so an entry let
/// in met the limit in the log's writer.
#[tokio::test]
async fn the_first_entry_of_a_segment_is_refused_early_or_written() {
    offer(None, 1 << 10, 32 << 10).await;
}

/// An entry that takes its segment past the space charged ahead of it, with
/// room for its own bytes and not for the space charged ahead anew, is
/// refused before the consensus takes it or is written.
/// Bug prevented: as for the first entry of a segment.
#[tokio::test]
async fn an_entry_past_a_segments_allowance_is_refused_early_or_written() {
    offer(Some(128 << 10), 128 << 10, 160 << 10).await;
}

/// An entry with room for itself and all its segment may be charged ahead,
/// whatever the sync before it gave back, is let in and written.
/// Bug prevented: a check that refuses what fits.
#[tokio::test]
async fn an_entry_with_room_for_its_segments_growth_is_written() {
    // 16 KiB and its framing, with 64 KiB ahead of a segment this short.
    assert!(offer(Some(1 << 10), 16 << 10, 256 << 10).await, "refused");
}

/// Entries this member's log holds already are taken again at its limit: the
/// leader sends them again when it had no answer, and they write nothing.
/// An entry of another term at such an index replaces what the log holds, so
/// it needs room.
#[tokio::test]
async fn entries_the_log_holds_take_no_room_and_replacing_ones_do() {
    use openraft::storage::{IOFlushed, RaftLogStorage as _};
    use openraft::type_config::TypeConfigExt as _;

    let dir = tempfile::tempdir().unwrap();
    let engine = engine(dir.path(), Some(256 << 20));
    let footprint = Arc::clone(engine.space().footprints().get("default").unwrap());
    let mut log = crate::storage::LogStore::open(Arc::clone(&engine)).unwrap();
    let held = vec![client_entry(1, 64 << 10), client_entry(2, 64 << 10)];
    let (tx, rx) = TypeConfig::oneshot();
    log.append(held.clone(), IOFlushed::signal(tx))
        .await
        .unwrap();
    rx.await.unwrap().unwrap();
    footprint.set_limit(footprint.committed(), 0);

    let _again = reserve_entries(engine.space(), &append(held.clone(), None))
        .expect("the log holds both already");
    assert_eq!(footprint.admitted(), 0);

    let mut other = client_entry(2, 64 << 10);
    let leader = crate::storage::CommittedLeaderId {
        term: 2,
        node_id: 2,
    };
    other.log_id = crate::storage::LogId::new(leader, 2);
    let refused = reserve_entries(engine.space(), &append(vec![other], Some(2)))
        .err()
        .expect("no room for another segment");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused}");
}

//! gRPC server handler for Raft inter-node RPCs.
//!
//! Implements `RaftService` tonic trait. A server hosts replicas of several
//! consensus groups behind one service: every request names its group and is
//! dispatched to this server's replica of it. Uses msgpack for type
//! serialization.
//!
//! Every call is admitted before its payload is acted on: the connection's
//! node identity must be bound to a member of the group holding the role the
//! call needs, and the member a call speaks for (a candidate, a leader) must
//! be that member. A stream is admitted again before each message it
//! carries, so a member removed, or a peer whose trust or certificate ended,
//! stops at its next message.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use coordinode_core::group::GroupId;
use coordinode_storage::oplog::{LogPosition, LogRoom, LogWrite};
use coordinode_wire::peer::PeerConnectInfo;
use futures_util::{Stream, StreamExt};
use tonic::metadata::MetadataMap;
use tonic::{Extensions, Request, Response, Status, Streaming};
use tonic_types::{ErrorDetails, StatusExt};

use super::admission::{Admission, MembersReply, Operation};
use super::append_boundary::{AppendBoundary, AppendsClosed, Passage};
use super::append_reply::AppendReply;
use super::compaction::{Publication, PublicationTurn};
use super::handed_append::{Answers, answered};
use super::version::{
    HandshakeService, VersionGate, read_handshake, refusal_status, write_handshake,
};
use crate::proto::replication::raft_service_server::RaftService;
use crate::proto::replication::{RaftEmpty, RaftPayload};
use crate::snapshot::{
    ChunkReader, GivenUp, InstallWait, Receiving, SnapshotChunkMessage, SnapshotTransferHeader,
    Staged, Transfer,
};
use crate::storage::{CoordinodeStateMachine, TypeConfig};

type RaftInstance = openraft::Raft<TypeConfig, CoordinodeStateMachine>;

/// `ErrorInfo.reason` of a request for a group the server hosts no replica
/// of; `metadata.group` names the group.
pub const GROUP_NOT_HOSTED: &str = "GROUP_NOT_HOSTED";

/// What a snapshot from the leader goes through here before openraft takes it.
pub(crate) struct SnapshotIntake {
    /// The node's snapshot directory, where a received snapshot is staged so
    /// the install publishes it in place (see
    /// [`crate::snapshot::snapshot_dir`]).
    pub(crate) dir: PathBuf,
    /// Where it waits for the room it takes.
    pub(crate) room: InstallWait,
    /// Whose turn it is to move the snapshot openraft holds.
    pub(crate) publication: Publication,
    /// Which transfer is received.
    pub(crate) receiving: Receiving,
    /// Closed to the leader's entries while a snapshot is installed.
    pub(crate) appends: AppendBoundary,
}

impl SnapshotIntake {
    /// The turn to install a snapshot, with no entry of a leader on its way
    /// to the log and none let in until what is returned is dropped.
    async fn install_turn(&self) -> (PublicationTurn, AppendsClosed) {
        // The turn first: entries are refused only for this install.
        let turn = self.publication.turn().await;
        (turn, self.appends.close().await)
    }
}

/// This server's replica of one consensus group.
pub struct GroupReplica {
    raft: Arc<RaftInstance>,
    snapshots: SnapshotIntake,
    /// Refuses calls from members of another version before their payload
    /// is read.
    gate: Arc<VersionGate>,
    /// Which peers may call, and as which member.
    admission: Arc<Admission>,
    /// While the disk is below its free-space reserve, entries and snapshots
    /// from the leader are refused as unavailable, so the leader retries
    /// later: consensus pauses here instead of failing a log fsync on a full
    /// disk, which would stop it for good.
    space: Arc<coordinode_storage::engine::space::SpaceGuard>,
    /// While this member lacks committed entries its disk lost, every vote
    /// is withheld: its shorter log could elect a leader without them.
    catch_up: super::catch_up::CatchUp,
}

impl GroupReplica {
    fn group(&self) -> GroupId {
        self.gate.group()
    }

    /// Refuse a snapshot while the disk is below its free-space reserve: the
    /// received copy is written there. UNAVAILABLE: the leader backs off and
    /// sends again once space is freed. The hard limits are not asked here:
    /// what is left for client writes says nothing of whether the snapshot
    /// fits, which [`InstallWait::until_it_fits`] answers by its size.
    fn admit_snapshot(&self) -> Result<(), Status> {
        self.space
            .admit_free_space()
            .map_err(|e| Status::unavailable(e.to_string()))
    }
}

/// What this member's consensus answers an append with.
type AppendAnswer =
    Result<openraft::raft::AppendResult<TypeConfig>, openraft::error::RaftError<TypeConfig>>;

/// Hand `req` to the consensus and wait for its answer. The room its entries
/// take is reserved first, or they are refused as unavailable: the leader
/// admitted them against its own limit, and this member's log append must not
/// meet its limit inside the write either. The room is the entries' until the
/// answer, whether or not this is still awaited. A heartbeat writes nothing
/// and keeps this member following its leader, so it waits for no space.
async fn append_one(
    raft: &Arc<RaftInstance>,
    space: &coordinode_storage::engine::space::SpaceGuard,
    boundary: &AppendBoundary,
    catch_up: &super::catch_up::CatchUp,
    req: openraft::raft::AppendEntriesRequest<TypeConfig>,
) -> Result<openraft::raft::AppendResult<TypeConfig>, Status> {
    let answer = if req.entries.is_empty() {
        catch_up.note(&req);
        raft.append_entries(req).await
    } else {
        let room = reserve_entries(space, boundary, &req)?;
        catch_up.note(&req);
        let raft = Arc::clone(raft);
        answered(async move { raft.append_entries(req).await }, room).await
    };
    answer.map_err(|e| Status::internal(format!("append_entries: {e}")))
}

/// Hand the requests of `input` to the consensus as they come, without
/// waiting for the answer to one before the next, and give its answers in
/// order. Heartbeats pass while the disk is below its reserve; the first
/// request carrying entries that do not fit ends the input and leaves the
/// refusal in `cut`. The first answer that is not a success ends the answers.
/// A request's room is its own from before it reaches the consensus until the
/// consensus answered it, whatever became of the stream by then.
fn append_each(
    raft: &Arc<RaftInstance>,
    space: Arc<coordinode_storage::engine::space::SpaceGuard>,
    boundary: AppendBoundary,
    catch_up: super::catch_up::CatchUp,
    input: impl Stream<Item = openraft::raft::AppendEntriesRequest<TypeConfig>> + Send + 'static,
    cut: Arc<parking_lot::Mutex<Option<Status>>>,
) -> impl Stream<Item = AppendAnswer> + Send + 'static {
    let raft = Arc::clone(raft);
    let appends = input.scan((), move |(), req| {
        let room = if req.entries.is_empty() {
            None
        } else {
            match reserve_entries(&space, &boundary, &req) {
                Ok(room) => Some(room),
                Err(refused) => {
                    *cut.lock() = Some(refused);
                    return futures_util::future::ready(None);
                }
            }
        };
        catch_up.note(&req);
        let raft = Arc::clone(&raft);
        let append = async move { raft.append_entries(req).await };
        futures_util::future::ready(Some((append, room)))
    });
    // An install waits for a request let through until the consensus answered
    // it, whether or not the leader reads the answers.
    Answers::new(
        appends,
        |answer: &AppendAnswer| !matches!(answer, Ok(Ok(_))),
        |handed: &Handed| handed.passage.is_some(),
    )
}

/// The room a request's entries hold while it is handled.
type Reserved = Result<Rooms, Status>;

/// A request's entries on their way to a log with a hard limit.
pub(crate) struct Handed {
    _rooms: Rooms,
    /// Let go last: an install counts on the room being given back. `None`
    /// for a log without a limit, whose entries reserve no room in it.
    passage: Option<Passage>,
}

/// The admissions of one request's entries, given back when it drops.
#[derive(Default)]
struct Rooms {
    /// The group's own work and entries already committed.
    _recovery: coordinode_storage::engine::footprint::Admitted,
    /// Client entries not committed yet.
    _client: coordinode_storage::engine::footprint::Admitted,
}

/// The rooms a request's entries take, by whose room pays: the group's own
/// work with the client entries already committed, and the client entries
/// not committed yet ([`entries_footprint`]).
#[derive(Default)]
struct EntryRooms {
    recovery: EntryRoom,
    client: EntryRoom,
    /// The entries replace some this member's log holds.
    cuts: bool,
}

/// The room some of a request's entries take.
#[derive(Default)]
struct EntryRoom {
    /// The bytes of their writes.
    bytes: u64,
    /// What they write to the log and the most each takes there, for a log
    /// that accounts for its room.
    writes: Vec<(LogWrite, u64)>,
}

impl EntryRoom {
    fn is_empty(&self) -> bool {
        self.bytes == 0 && self.writes.is_empty()
    }
}

/// Reserve the room the entries of `req` take: the client entries not
/// committed yet as client writes, the group's own work and the entries
/// already committed from the recovery reserve. On the endpoint of a log
/// with a hard limit that is what the log grows by to hold them, so the log
/// does not meet the limit once the consensus has taken them; and while a
/// snapshot is installed, which grows the same endpoint, they are refused as
/// unavailable, whether or not they take room.
pub(crate) fn reserve_entries(
    space: &coordinode_storage::engine::space::SpaceGuard,
    boundary: &AppendBoundary,
    req: &openraft::raft::AppendEntriesRequest<TypeConfig>,
) -> Result<Handed, Status> {
    let log = space.log_room();
    let passage = match &log {
        Some(_) => Some(
            boundary
                .pass()
                .ok_or_else(|| Status::unavailable("a snapshot is being installed"))?,
        ),
        None => None,
    };
    let rooms = entries_footprint(req, log.as_deref())?;
    Ok(Handed {
        _rooms: reserve_rooms(space, log.as_ref(), &rooms)?,
        passage,
    })
}

/// [`reserve_entries`] for the rooms [`entries_footprint`] took apart. By
/// the free-space monitor's last reading: it never reads the filesystem.
fn reserve_rooms(
    space: &coordinode_storage::engine::space::SpaceGuard,
    log: Option<&Arc<LogRoom>>,
    rooms: &EntryRooms,
) -> Reserved {
    use coordinode_storage::engine::footprint::{Admit, Admitted};
    let reserve = |room: &EntryRoom, class, cuts| {
        if room.is_empty() {
            return Ok(Admitted::default());
        }
        match log {
            Some(log) => space.reserve_in_log(room.bytes, class, log, &room.writes, cuts),
            None => space.reserve(room.bytes, class),
        }
        .map_err(|e| Status::unavailable(e.to_string()))
    };
    // Client entries are client writes to the disk: below its free-space
    // reserve or at its hard limit it takes none, and the leader sends them
    // again once room comes back.
    let client = reserve(&rooms.client, Admit::Client, rooms.cuts)?;
    // Committed entries are acknowledged history the member takes as its own
    // work, out of the recovery reserve.
    // The log is cut once for the request.
    let cuts = rooms.cuts && rooms.client.is_empty();
    let recovery = reserve(&rooms.recovery, Admit::Recovery, cuts)?;
    Ok(Rooms {
        _recovery: recovery,
        _client: client,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod append_tests;

impl GroupReplica {
    /// Admit a call: its caller must be a member that `op` is open to, its
    /// version record must speak for that member, and its version must
    /// match. Returns the member the caller is. A record naming another
    /// group than this replica's is refused like a record of another
    /// version.
    fn admit(
        &self,
        metadata: &MetadataMap,
        extensions: &Extensions,
        op: Operation,
    ) -> Result<u64, Status> {
        let caller = self
            .admission
            .admit(extensions.get::<PeerConnectInfo>(), metadata, op)?;
        let record = read_handshake(metadata);
        if let Ok(record) = &record {
            Admission::same_member(caller, record.node_id)?;
        }
        self.gate.admit(record).map_err(|refusal| {
            metrics::counter!("coordinode_version_refused_calls_total").increment(1);
            refusal_status(&refusal, &self.gate.local_handshake())
        })?;
        Ok(caller)
    }

    /// Admit a call open to members of any version pair that keep the
    /// catalog in this member's layout: its caller must be a member that
    /// `op` is open to and its record must speak for that member, which is
    /// then learnt. Returns the member the caller is.
    fn admit_any_version(
        &self,
        metadata: &MetadataMap,
        extensions: &Extensions,
        op: Operation,
    ) -> Result<u64, Status> {
        let caller = self
            .admission
            .admit(extensions.get::<PeerConnectInfo>(), metadata, op)?;
        if let Ok(record) = read_handshake(metadata) {
            Admission::same_member(caller, record.node_id)?;
            self.gate.observe(&record);
        }
        Ok(caller)
    }

    /// `body` as the call's response, carrying this member's record.
    fn answer<T>(&self, body: T) -> Response<T> {
        let mut response = Response::new(body);
        write_handshake(response.metadata_mut(), &self.gate.local_handshake());
        response
    }

    /// `data` as a payload of this replica's group.
    fn payload(&self, data: Vec<u8>) -> RaftPayload {
        RaftPayload {
            data,
            group: self.group().raw(),
        }
    }
}

/// The room a log entry takes in the log, by whose room pays: the group's
/// own work (as its leader admitted it), and its client proposals. The
/// leader admits a client proposal by the same measure.
fn entry_room(entry: &crate::storage::Entry) -> (u64, u64) {
    use coordinode_storage::engine::footprint::write_footprint;
    let openraft::entry::EntryPayload::Normal(request) = &entry.payload else {
        return (0, 0);
    };
    let (mut own, mut client) = (0u64, 0u64);
    for proposal in &request.proposals {
        // Bounded by the size of one entry.
        let room = write_footprint(&proposal.mutations);
        if proposal.bypass_rate_limiter {
            own += room;
        } else {
            client += room;
        }
    }
    (own, client)
}

/// The room the entries of `req` take under a hard limit, split by whose
/// room pays: the group's own work (as the leader admitted it) and the
/// client proposals of entries already committed take the recovery
/// reserve, since a committed entry is acknowledged history the group holds
/// and refusing it would only leave this member behind; the client
/// proposals of entries not committed yet are client writes. Entries `log`
/// holds already take none: a leader sends again what it had no answer for.
fn entries_footprint(
    req: &openraft::raft::AppendEntriesRequest<TypeConfig>,
    log: Option<&LogRoom>,
) -> Result<EntryRooms, Status> {
    let committed = req.leader_commit.as_ref().map(|id| id.index);
    let mut rooms = EntryRooms::default();
    let last = log.and_then(LogRoom::last);
    let held = last.and_then(|last| held_through(&req.entries, last));
    for entry in &req.entries {
        if held.is_some_and(|held| entry.log_id.index <= held) {
            continue;
        }
        rooms.cuts |= last.is_some_and(|last| entry.log_id.index <= last.index);
        let is_committed = committed.is_some_and(|c| entry.log_id.index <= c);
        let (own, client) = entry_room(entry);
        // Bounded by the size of a message received.
        rooms.recovery.bytes += own;
        if is_committed {
            rooms.recovery.bytes += client;
        } else {
            rooms.client.bytes += client;
        }
        if log.is_some() {
            log_writes(entry, is_committed, &mut rooms)?;
        }
    }
    Ok(rooms)
}

/// The last of `entries` a log ending at `last` surely holds, with every one
/// before it. Logs that agree on one entry agree up to it, and the leader of
/// a term only appends: an entry of the term the log ends in, not past that
/// end, is the one the log holds there.
fn held_through(entries: &[crate::storage::Entry], last: LogPosition) -> Option<u64> {
    entries
        .iter()
        .rev()
        .map(|entry| crate::log_room::position(&entry.log_id))
        .find(|at| at.index <= last.index && at.term == last.term)
        .map(|at| at.index)
}

/// Add to `rooms` what `entry` writes to the log.
fn log_writes(
    entry: &crate::storage::Entry,
    committed: bool,
    rooms: &mut EntryRooms,
) -> Result<(), Status> {
    let unfit = |e: &dyn std::fmt::Display| Status::internal(format!("an entry for the log: {e}"));
    if let openraft::entry::EntryPayload::Normal(request) = &entry.payload
        && !request.proposals.is_empty()
    {
        for proposal in &request.proposals {
            let bytes = crate::log_room::proposal_bytes(proposal).map_err(|e| unfit(&e))?;
            let room = if committed || proposal.bypass_rate_limiter {
                &mut rooms.recovery
            } else {
                &mut rooms.client
            };
            room.writes.push((LogWrite::Proposal(proposal.id), bytes));
        }
        return Ok(());
    }
    let bytes = crate::log_room::bare_entry_bytes(entry).map_err(|e| unfit(&e))?;
    rooms.recovery.bytes += bytes;
    rooms
        .recovery
        .writes
        .push((LogWrite::Entry(entry.log_id.index), bytes));
    Ok(())
}

/// Why a replica could not be added to a server.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HostError {
    /// The server already hosts a replica of the group.
    #[error("this server already hosts a replica of {0}")]
    AlreadyHosted(GroupId),
}

/// The consensus groups a server hosts a replica of, by group.
#[derive(Default)]
pub struct HostedGroups {
    // no-std: spin::RwLock; read once per inter-node call, written when a
    // replica is added or removed.
    replicas: parking_lot::RwLock<BTreeMap<GroupId, Arc<GroupReplica>>>,
}

impl HostedGroups {
    /// The groups hosted, in order.
    pub fn groups(&self) -> Vec<GroupId> {
        self.replicas.read().keys().copied().collect()
    }

    /// Stop serving `group`; whether it was hosted. Requests for it are
    /// refused from then on.
    pub fn remove(&self, group: GroupId) -> bool {
        self.replicas.write().remove(&group).is_some()
    }

    fn insert(&self, replica: Arc<GroupReplica>) -> Result<(), HostError> {
        let group = replica.group();
        let mut replicas = self.replicas.write();
        if replicas.contains_key(&group) {
            return Err(HostError::AlreadyHosted(group));
        }
        replicas.insert(group, replica);
        Ok(())
    }

    /// This server's replica of `group`, or NOT_FOUND naming it.
    fn replica(&self, group: GroupId) -> Result<Arc<GroupReplica>, Status> {
        self.replicas
            .read()
            .get(&group)
            .cloned()
            .ok_or_else(|| not_hosted(group))
    }

    /// The only replica, if exactly one is hosted.
    fn sole(&self) -> Option<Arc<GroupReplica>> {
        let replicas = self.replicas.read();
        match (replicas.len(), replicas.values().next()) {
            (1, Some(sole)) => Some(Arc::clone(sole)),
            _ => None,
        }
    }

    /// The replica a call is for by the group its version record names. A
    /// call without a readable record is answered by the only replica when
    /// there is one, whose admission then refuses it for the missing record.
    fn replica_by_record(&self, metadata: &MetadataMap) -> Result<Arc<GroupReplica>, Status> {
        match read_handshake(metadata) {
            Ok(peer) => self.replica(peer.group_id),
            Err(refusal) => self
                .sole()
                .ok_or_else(|| Status::failed_precondition(format!("version mismatch: {refusal}"))),
        }
    }

    /// The version gate and admission of this server's member of `group`.
    pub(crate) fn member(
        &self,
        group: GroupId,
    ) -> Result<(Arc<VersionGate>, Arc<Admission>), Status> {
        self.replica(group)
            .map(|r| (Arc::clone(&r.gate), Arc::clone(&r.admission)))
    }

    /// The version gate and admission of the only group hosted, if exactly
    /// one is.
    pub(crate) fn sole_member(&self) -> Option<(Arc<VersionGate>, Arc<Admission>)> {
        self.sole()
            .map(|r| (Arc::clone(&r.gate), Arc::clone(&r.admission)))
    }
}

/// NOT_FOUND for a request naming a group this server does not host.
fn not_hosted(group: GroupId) -> Status {
    let details = ErrorDetails::with_error_info(
        GROUP_NOT_HOSTED,
        coordinode_core::ERROR_DOMAIN,
        [("group".to_string(), group.raw().to_string())],
    );
    Status::with_error_details(
        tonic::Code::NotFound,
        format!("this server hosts no replica of {group}"),
        details,
    )
}

/// gRPC server handler for Raft consensus RPCs of every group the server
/// hosts. Clones share the hosted groups, so a replica added through one is
/// served by all.
#[derive(Clone)]
pub struct RaftGrpcHandler {
    groups: Arc<HostedGroups>,
}

impl RaftGrpcHandler {
    /// A handler hosting `raft`, the replica of the group `gate` speaks for,
    /// taking the leader's snapshots through `snapshots`, admitting peers
    /// through `admission` and calls through `gate`, taking writes only while
    /// `space` has room and withholding votes while `catch_up` is pending.
    pub(crate) fn new(
        raft: Arc<RaftInstance>,
        snapshots: SnapshotIntake,
        gate: Arc<VersionGate>,
        admission: Arc<Admission>,
        space: Arc<coordinode_storage::engine::space::SpaceGuard>,
        catch_up: super::catch_up::CatchUp,
    ) -> Self {
        let groups = HostedGroups::default();
        let mut replicas = groups.replicas.write();
        let replica = GroupReplica {
            raft,
            snapshots,
            gate,
            admission,
            space,
            catch_up,
        };
        replicas.insert(replica.group(), Arc::new(replica));
        drop(replicas);
        Self {
            groups: Arc::new(groups),
        }
    }

    /// Serve the replicas of `other` from this handler too, so one server
    /// hosts the groups of both. Nothing is added when any of them is hosted
    /// here already.
    pub fn host(&self, other: &RaftGrpcHandler) -> Result<(), HostError> {
        let incoming: Vec<Arc<GroupReplica>> =
            other.groups.replicas.read().values().cloned().collect();
        if let Some(taken) = incoming
            .iter()
            .map(|r| r.group())
            .find(|g| self.groups.replicas.read().contains_key(g))
        {
            return Err(HostError::AlreadyHosted(taken));
        }
        for replica in incoming {
            self.groups.insert(replica)?;
        }
        Ok(())
    }

    /// The groups this handler serves.
    pub fn hosted(&self) -> &Arc<HostedGroups> {
        &self.groups
    }

    /// The frozen version exchange for the groups this handler serves, to
    /// register beside it on the same router.
    pub fn handshake_service(
        &self,
    ) -> crate::proto::internode::version_handshake_server::VersionHandshakeServer<HandshakeService>
    {
        crate::proto::internode::version_handshake_server::VersionHandshakeServer::new(
            HandshakeService::new(Arc::clone(&self.groups)),
        )
    }
}

fn ser<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, Status> {
    rmp_serde::to_vec(value).map_err(|e| Status::internal(format!("msgpack serialize: {e}")))
}

fn de<T: serde::de::DeserializeOwned>(data: &[u8]) -> Result<T, Status> {
    rmp_serde::from_slice(data)
        .map_err(|e| Status::invalid_argument(format!("msgpack deserialize: {e}")))
}

/// The member sending a snapshot, admitted, and the connection it sends over.
struct Sender {
    member: u64,
    connection: Option<PeerConnectInfo>,
}

/// One message of a snapshot transfer.
fn chunk_message(data: &[u8]) -> Result<SnapshotChunkMessage, Status> {
    rmp_serde::from_slice(data)
        .map_err(|e| Status::invalid_argument(format!("snapshot message deserialize: {e}")))
}

impl GroupReplica {
    /// Receive the snapshot `header` announces from `chunks` and install it;
    /// this member's answer to its leader.
    ///
    /// Until openraft has the snapshot, everything ends when this is dropped,
    /// when a later transfer takes its place and when the node shuts down:
    /// the receive stops at its next tree and what it wrote is removed. Then
    /// it cannot be taken back and goes on without its caller.
    async fn take_snapshot(
        &self,
        sender: Sender,
        header: SnapshotTransferHeader,
        transfer: Transfer,
        chunks: Streaming<RaftPayload>,
    ) -> Result<RaftPayload, Status> {
        #[cfg(test)]
        let _call = super::transfer_log::Call::begin();
        let group = self.group();
        let snapshots = &self.snapshots;
        tracing::info!(
            %group,
            data_size = header.data_size,
            last_log_index = header.meta.last_log_id.map(|id| id.index),
            "receiving chunked snapshot from leader"
        );

        let to_install = async {
            let staged = self.receive(&header, &transfer, chunks).await?;
            // Taken by openraft, the snapshot is this member's state whether
            // or not it is installed yet. Until there is room for it the
            // member keeps serving the state it has.
            let staged =
                snapshots
                    .room
                    .until_it_fits(staged)
                    .await
                    .map_err(|e| match e.kind() {
                        std::io::ErrorKind::Interrupted => Status::unavailable(e.to_string()),
                        _ => Status::internal(format!("room for the snapshot: {e}")),
                    })?;
            Ok::<_, Status>((snapshots.install_turn().await, staged))
        };
        let ((turn, closed), staged) = tokio::select! {
            ready = to_install => ready?,
            () = transfer.superseded() => {
                return Err(Status::aborted("a later transfer took this one's place"));
            }
            () = snapshots.room.closed() => {
                return Err(Status::unavailable("this node is shutting down"));
            }
        };

        // The transfer took a while: the caller is admitted once more
        // before what it sent replaces this member's state.
        let now = self
            .admission
            .readmit(sender.connection.as_ref(), Operation::Snapshot)?;
        Admission::same_member(sender.member, now)?;

        tracing::info!(
            %group,
            data_size = header.data_size,
            "snapshot chunks received, installing"
        );

        // openraft passes the received store to the state machine's
        // install_snapshot.
        let Staged { store, slot } = staged;
        let snapshot = openraft::storage::Snapshot {
            meta: header.meta,
            snapshot: crate::snapshot::SnapshotData::Received(store),
        };

        // install_full_snapshot returns SnapshotResponse with the
        // follower's current vote, NOT the leader's vote from the transfer.
        // This is important: the leader uses the response vote to detect
        // if the follower has seen a higher term (split-brain prevention).
        let response = turn
            .install(&self.raft, header.vote, snapshot, (slot, closed))
            .await
            .map_err(|e| Status::internal(format!("install_snapshot: {e}")))?;
        tracing::info!(%group, "chunked snapshot installation complete");
        Ok(self.payload(ser(&response)?))
    }

    /// Rebuild the store `chunks` carry, off the runtime, beside this
    /// member's own.
    async fn receive(
        &self,
        header: &SnapshotTransferHeader,
        transfer: &Transfer,
        mut chunks: Streaming<RaftPayload>,
    ) -> Result<Staged, Status> {
        let (group, size) = (self.group(), header.data_size);
        let slot = transfer.slot().await;
        let target = crate::snapshot::receive_target(&self.snapshots.dir);
        let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel::<Vec<u8>>(2);
        let (_waiting, given_up) = GivenUp::watch();
        let work = self.snapshots.room.work();
        let receiving = tokio::task::spawn_blocking(move || {
            let _work = work;
            let mut reader = ChunkReader::new(chunk_rx, size);
            // The slot is held here: a receive given up gives it to the next
            // one once its files are gone.
            coordinode_storage::engine::store_transfer::receive_store(&mut reader, &target, || {
                #[cfg(test)]
                crate::storage::RECEIVE_GATE.pass();
                given_up.is_set()
            })
            .map(|store| Staged { store, slot })
        });

        let mut received = 0u64;
        while let Some(chunk) = chunks.next().await {
            let payload =
                chunk.map_err(|e| Status::internal(format!("snapshot chunk receive: {e}")))?;
            if GroupId(payload.group) != group {
                return Err(Status::invalid_argument(format!(
                    "a chunk of another group in a snapshot of {group}"
                )));
            }
            let SnapshotChunkMessage::DataChunk(data) = chunk_message(&payload.data)? else {
                return Err(Status::invalid_argument(
                    "unexpected Header message after first message",
                ));
            };
            received += data.len() as u64;
            if received > size {
                return Err(Status::data_loss(format!(
                    "snapshot data past its size of {size}"
                )));
            }
            // A receiver that stopped refused the stream: its error is the
            // answer.
            if chunk_tx.send(data).await.is_err() {
                break;
            }
        }

        // The end of the stream: the receiver refuses one that is short.
        drop(chunk_tx);
        receiving
            .await
            .map_err(|e| Status::internal(format!("snapshot receive task: {e}")))?
            .map_err(|e| Status::data_loss(format!("receive the snapshot: {e}")))
    }
}

/// A unary request's replica, admitted for `op`, with its payload and the
/// member its caller is.
fn admitted(
    groups: &HostedGroups,
    request: Request<RaftPayload>,
    op: Operation,
) -> Result<(Arc<GroupReplica>, Vec<u8>, u64), Status> {
    let (metadata, extensions, payload) = request.into_parts();
    let replica = groups.replica(GroupId(payload.group))?;
    let caller = replica.admit(&metadata, &extensions, op)?;
    Ok((replica, payload.data, caller))
}

#[tonic::async_trait]
impl RaftService for RaftGrpcHandler {
    async fn vote(&self, request: Request<RaftPayload>) -> Result<Response<RaftPayload>, Status> {
        let (replica, data, caller) = admitted(&self.groups, request, Operation::Vote)?;
        let vote_req: openraft::raft::VoteRequest<TypeConfig> = de(&data)?;
        Admission::same_member(caller, vote_req.vote.leader_id().node_id)?;

        if replica.catch_up.pending() {
            // Withheld, not refused as an error: the candidate counts it as a
            // vote against. No last log id is offered, since this member's
            // own is shorter than what it once acknowledged.
            use openraft::async_runtime::watch::WatchReceiver;
            let current = replica.raft.metrics().borrow_watched().vote;
            let withheld = openraft::raft::VoteResponse::<TypeConfig>::new(current, None, false);
            return Ok(replica.answer(replica.payload(ser(&withheld)?)));
        }

        let vote_resp = replica
            .raft
            .vote(vote_req)
            .await
            .map_err(|e| Status::internal(format!("vote: {e}")))?;

        Ok(replica.answer(replica.payload(ser(&vote_resp)?)))
    }

    async fn pre_vote(
        &self,
        request: Request<RaftPayload>,
    ) -> Result<Response<RaftPayload>, Status> {
        let (replica, data, caller) = admitted(&self.groups, request, Operation::Vote)?;
        let vote_req: openraft::raft::VoteRequest<TypeConfig> = de(&data)?;
        Admission::same_member(caller, vote_req.vote.leader_id().node_id)?;

        // A member catching up on entries its disk lost would not grant the
        // vote itself, so it does not promise to.
        if replica.catch_up.pending() {
            use openraft::async_runtime::watch::WatchReceiver;
            let current = replica.raft.metrics().borrow_watched().vote;
            let withheld = openraft::raft::VoteResponse::<TypeConfig>::new(current, None, false);
            return Ok(replica.answer(replica.payload(ser(&withheld)?)));
        }

        let vote_resp = replica
            .raft
            .pre_vote(vote_req)
            .await
            .map_err(|e| Status::internal(format!("pre-vote: {e}")))?;

        Ok(replica.answer(replica.payload(ser(&vote_resp)?)))
    }

    async fn append_entries(
        &self,
        request: Request<RaftPayload>,
    ) -> Result<Response<RaftPayload>, Status> {
        let (replica, data, caller) = admitted(&self.groups, request, Operation::Append)?;
        let req: openraft::raft::AppendEntriesRequest<TypeConfig> = de(&data)?;
        Admission::same_member(caller, req.vote.leader_id().node_id)?;
        let reply = AppendReply::from(
            append_one(
                &replica.raft,
                &replica.space,
                &replica.snapshots.appends,
                &replica.catch_up,
                req,
            )
            .await?,
        );

        Ok(replica.answer(replica.payload(ser(&reply)?)))
    }

    type StreamAppendStream = Pin<Box<dyn Stream<Item = Result<RaftPayload, Status>> + Send>>;

    async fn stream_append(
        &self,
        request: Request<Streaming<RaftPayload>>,
    ) -> Result<Response<Self::StreamAppendStream>, Status> {
        // The stream is routed by its version record, before any message
        // arrives; every message must name the same group, and the first one
        // that does not ends the stream.
        let (metadata, extensions, input) = request.into_parts();
        let replica = self.groups.replica_by_record(&metadata)?;
        let caller = replica.admit(&metadata, &extensions, Operation::Append)?;
        let group = replica.group();
        let connection = extensions.get::<PeerConnectInfo>().cloned();

        let foreign = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let foreign_in = Arc::clone(&foreign);
        let input = input.take_while(move |result| {
            let pass = result
                .as_ref()
                .map_or(true, |payload| GroupId(payload.group) == group);
            if !pass {
                foreign_in.store(true, core::sync::atomic::Ordering::Release);
            }
            futures_util::future::ready(pass)
        });

        // A request that cannot be received or decoded ends the stream with
        // the refusal before anything after it reaches the consensus: the
        // leader sent it, so skipping it would let the stream go on as if
        // the leader had not.
        let unreadable: Arc<parking_lot::Mutex<Option<Status>>> = Arc::default();
        let unreadable_in = Arc::clone(&unreadable);
        let input_stream = input
            .map(|result| {
                let payload = result.map_err(|e| Status::aborted(format!("receive: {e}")))?;
                rmp_serde::from_slice::<openraft::raft::AppendEntriesRequest<TypeConfig>>(
                    &payload.data,
                )
                .map_err(|e| Status::invalid_argument(format!("decode an append request: {e}")))
            })
            .take_while(move |decoded| {
                let pass = match decoded {
                    Ok(_) => true,
                    Err(status) => {
                        *unreadable_in.lock() = Some(status.clone());
                        false
                    }
                };
                futures_util::future::ready(pass)
            })
            .filter_map(|decoded| futures_util::future::ready(decoded.ok()));
        let unreadable = futures_util::stream::once(async move { unreadable.lock().take() })
            .filter_map(|status| async move { status.map(Err) });

        // Each request is admitted again before it reaches the consensus:
        // the caller must still be the member it opened the stream as,
        // proving an identity that still verifies, and speak for itself.
        // The first that is not ends the stream with the refusal.
        let admission = Arc::clone(&replica.admission);
        let refused: Arc<parking_lot::Mutex<Option<Status>>> = Arc::default();
        let refused_in = Arc::clone(&refused);
        let input_stream = input_stream.take_while(move |req| {
            let check = admission
                .readmit(connection.as_ref(), Operation::Append)
                .and_then(|now| Admission::same_member(caller, now))
                .and_then(|()| Admission::same_member(caller, req.vote.leader_id().node_id));
            let pass = match check {
                Ok(()) => true,
                Err(status) => {
                    *refused_in.lock() = Some(status);
                    false
                }
            };
            futures_util::future::ready(pass)
        });
        let refusal = futures_util::stream::once(async move { refused.lock().take() })
            .filter_map(|status| async move { status.map(Err) });

        // Entries that do not fit end the reply stream with UNAVAILABLE, so
        // the leader backs off and sends again later.
        let cut: Arc<parking_lot::Mutex<Option<Status>>> = Arc::default();
        let output = append_each(
            &replica.raft,
            Arc::clone(&replica.space),
            replica.snapshots.appends.clone(),
            replica.catch_up.clone(),
            input_stream,
            Arc::clone(&cut),
        );
        let no_space = futures_util::stream::once(async move { cut.lock().take() })
            .filter_map(|refused| async move { refused.map(Err) });
        let wrong_group = futures_util::stream::once(async move {
            foreign.load(core::sync::atomic::Ordering::Acquire)
        })
        .filter_map(move |foreign| async move {
            foreign.then(|| {
                Err(Status::invalid_argument(format!(
                    "a message of another group in a stream of {group}"
                )))
            })
        });

        // Serialize output stream: AppendResult → AppendReply → RaftPayload
        let output_stream = output.map(move |result| match result {
            Ok(result) => {
                let reply = AppendReply::from(result);
                let data = rmp_serde::to_vec(&reply)
                    .map_err(|e| Status::internal(format!("serialize: {e}")))?;
                Ok(RaftPayload {
                    data,
                    group: group.raw(),
                })
            }
            Err(fatal) => Err(Status::internal(format!("fatal: {fatal}"))),
        });

        // A consensus that has stopped answers only the next request: on a
        // stream an idle leader sends nothing over, it never would, and the
        // open stream keeps its connection, and the services that
        // connection routes to, alive past the stop.
        // So the stream also ends when the stop is published.
        let watched = Arc::clone(&replica.raft);
        let consensus_stopped = async move {
            use openraft::async_runtime::watch::WatchReceiver;
            let mut metrics = watched.metrics();
            while metrics.borrow_watched().running_state.is_ok() {
                if metrics.changed().await.is_err() {
                    break;
                }
            }
        };
        let output_stream = output_stream.take_until(consensus_stopped);

        // Ended by the stop, the answers end without a word and may leave a
        // request unanswered. A leader reading a cleanly ended stream keeps
        // waiting on that request and neither retries nor falls back to a
        // snapshot, so such a stream ends with an error that makes the leader
        // reconnect.
        let raft = Arc::clone(&replica.raft);
        let stopped = futures_util::stream::once(async move {
            use openraft::async_runtime::watch::WatchReceiver;
            raft.metrics().borrow_watched().running_state.clone().err()
        })
        .filter_map(|fatal| async move {
            fatal.map(|fatal| Err(Status::unavailable(format!("raft stopped: {fatal}"))))
        });

        Ok(replica.answer(Box::pin(
            output_stream
                .chain(stopped)
                .chain(unreadable)
                .chain(refusal)
                .chain(no_space)
                .chain(wrong_group),
        ) as Self::StreamAppendStream))
    }

    type SnapshotStream = Pin<Box<dyn Stream<Item = Result<RaftPayload, Status>> + Send>>;

    async fn snapshot(
        &self,
        request: Request<Streaming<RaftPayload>>,
    ) -> Result<Response<Self::SnapshotStream>, Status> {
        let (metadata, extensions, mut stream) = request.into_parts();

        // ── Chunked snapshot protocol ──────────────────────────────
        // Message 1: SnapshotChunkMessage::Header (metadata)
        // Messages 2..N: SnapshotChunkMessage::DataChunk (the store's bytes)
        //
        // The first message names the group and routes the transfer; its
        // payload is read only once the replica admitted the call. The
        // answer opens then: the leader's deadline bounds that much, and the
        // rest takes what this member's disk takes.

        let first = stream
            .next()
            .await
            .ok_or_else(|| Status::invalid_argument("empty snapshot stream"))?
            .map_err(|e| Status::internal(format!("snapshot stream error: {e}")))?;
        let replica = self.groups.replica(GroupId(first.group))?;
        let caller = replica.admit(&metadata, &extensions, Operation::Snapshot)?;
        replica.admit_snapshot()?;

        let SnapshotChunkMessage::Header(header) = chunk_message(&first.data)? else {
            return Err(Status::invalid_argument(
                "first snapshot message must be Header",
            ));
        };
        Admission::same_member(caller, header.vote.leader_id().node_id)?;
        let transfer = replica
            .snapshots
            .receiving
            .admit(header.vote)
            .ok_or_else(|| {
                Status::failed_precondition("a newer leader's snapshot was sent to this member")
            })?;
        let sender = Sender {
            member: caller,
            connection: extensions.get::<PeerConnectInfo>().cloned(),
        };

        // Dropped with the call, whatever it has come to.
        let taken = Arc::clone(&replica);
        let answer = async move { taken.take_snapshot(sender, header, transfer, stream).await };
        Ok(replica.answer(Box::pin(futures_util::stream::once(answer)) as Self::SnapshotStream))
    }

    async fn transfer_leader(
        &self,
        request: Request<RaftPayload>,
    ) -> Result<Response<RaftEmpty>, Status> {
        let (replica, data, caller) = admitted(&self.groups, request, Operation::TransferLeader)?;
        let req: openraft::raft::TransferLeaderRequest<TypeConfig> = de(&data)?;
        Admission::same_member(caller, req.from_leader().leader_id().node_id)?;

        // alpha.25 splits the result: outer = Fatal (engine error), inner =
        // TransferLeaderError (the transfer was rejected, e.g. not leader). Both
        // surface to the caller as a gRPC Status so the client's network layer
        // maps them to an RPCError.
        replica
            .raft
            .handle_transfer_leader(req)
            .await
            .map_err(|e| Status::internal(format!("transfer_leader: {e}")))?
            .map_err(|e| Status::internal(format!("transfer_leader rejected: {e}")))?;

        Ok(replica.answer(RaftEmpty {}))
    }

    async fn members(
        &self,
        request: Request<RaftPayload>,
    ) -> Result<Response<RaftPayload>, Status> {
        // Answered whatever pair of versions the caller runs, as long as it
        // keeps the catalog in this member's layout: a member updated before
        // the group's log reached it must learn who the members are to admit
        // the leader whose handshake tells it that it runs ahead.
        let (metadata, extensions, payload) = request.into_parts();
        let replica = self.groups.replica(GroupId(payload.group))?;
        replica.admit_any_version(&metadata, &extensions, Operation::Members)?;
        let reply = MembersReply {
            deployment: replica.admission.deployment(),
            view: replica.admission.own_view(),
        };
        Ok(replica.answer(replica.payload(ser(&reply)?)))
    }
}

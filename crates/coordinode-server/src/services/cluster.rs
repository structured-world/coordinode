//! ClusterService gRPC handler — cluster join/leave lifecycle for CE 3-node HA.
//!
//! Implements the admin cluster management protocol:
//! - [`ClusterServiceImpl::join_node`]: initiates join (add_learner → background promotion)
//! - [`ClusterServiceImpl::join_progress`]: streams join phase events until COMPLETE/FAILED
//! - [`ClusterServiceImpl::get_cluster_status`]: current node roles + replication lag
//! - [`ClusterServiceImpl::add_node`]: low-level learner-only add (no auto-promotion)
//! - [`ClusterServiceImpl::remove_node`]: membership remove
//! - [`ClusterServiceImpl::replace_node`]: a new member in place of one that
//!   can no longer take part, resumable by repeating the request
//!
//! ## Join Lifecycle
//!
//! ```text
//! Operator:  coordinode admin node join --node leader:7080 --id 3 --addr node3:7080
//!               ↓ gRPC → ClusterService.JoinNode
//! Server:    add_node(3, "node3:7080")  ← add_learner, fast Raft proposal
//!            spawn monitor_and_promote(3, tx)  ← background task
//!               ↓ broadcast JoinProgressEvent every 500ms
//! Operator:  coordinode admin node join ... --follow  ← subscribes JoinProgress stream
//!               LEARNER: lag=50000 (5%) …
//!               LEARNER: lag=1200  (97%) …
//!               READY_CHECK: lag=800, promoting …
//!               PROMOTING …
//!               COMPLETE — node 3 is now a Voter
//! ```

#![allow(clippy::unwrap_used)] // Only used in lock().unwrap() on non-poisoned Mutex

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures_util::Stream;
use tokio::sync::broadcast;
use tokio_stream::StreamExt as _;
use tokio_stream::wrappers::BroadcastStream;
use tonic::{Request, Response, Status};

use coordinode_raft::cluster::{
    JoinPhase, JoinProgressEvent, NodeReplicationStatus, NodeRole, RaftNode,
};

use crate::proto::admin::cluster::{
    AddNodeRequest, ClusterNode, ClusterStatus, DecommissionNodeRequest, DecommissionNodeResponse,
    GetClusterStatusRequest, JoinNodeRequest, JoinNodeResponse, JoinProgressRequest, JoinStatus,
    NodeRole as ProtoNodeRole, NodeState as ProtoNodeState, RemoveNodeRequest, RemoveNodeResponse,
    ReplaceNodeRequest, ReplaceNodeResponse, cluster_service_server::ClusterService,
};

// ── Join state registry ────────────────────────────────────────────────────────

/// Active join operations keyed by node ID.
/// Entries are removed once the join completes or fails.
type JoinRegistry = Arc<Mutex<HashMap<u64, broadcast::Sender<JoinProgressEvent>>>>;

// ── Service impl ──────────────────────────────────────────────────────────────

pub struct ClusterServiceImpl {
    raft_node: Arc<RaftNode>,
    /// Active join channels. Each JoinNode call inserts an entry; the background
    /// task removes it when the join completes or fails.
    join_registry: JoinRegistry,
    /// Who a client call acts as.
    access: Arc<crate::client_access::ClientAccess>,
}

impl ClusterServiceImpl {
    pub fn new(raft_node: Arc<RaftNode>) -> Self {
        Self {
            raft_node,
            join_registry: Arc::new(Mutex::new(HashMap::new())),
            // The embedding host's own administration; a server names its
            // clients' access with `with_client_access`.
            access: Arc::new(crate::client_access::ClientAccess::Trusted),
        }
    }

    /// The same service authenticating its clients' calls by `access`.
    pub(crate) fn with_client_access(
        self,
        access: Arc<crate::client_access::ClientAccess>,
    ) -> Self {
        Self { access, ..self }
    }

    /// Admit a client's read of the cluster's state: a caller proving a
    /// principal where the deployment serves principals, any caller where it
    /// chose full trust.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal where one is
    /// required.
    fn admit_status_read<T>(&self, request: &Request<T>) -> Result<(), Status> {
        self.access.authenticate_request(request).map(|_| ())
    }

    /// Admit a client's change of the cluster's membership: every caller
    /// where the deployment chose full trust; under principals the caller is
    /// authenticated first, and no right a principal holds (a namespace's
    /// admin, the right to create namespaces) controls membership, so the
    /// change is refused before anything of it is done.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal;
    /// `PERMISSION_DENIED` for a principal.
    fn admit_membership_change<T>(&self, request: &Request<T>) -> Result<(), Status> {
        match self.access.authenticate_request(request)? {
            crate::client_access::Authenticated::Trusted => Ok(()),
            crate::client_access::Authenticated::Principal(proved) => {
                Err(Status::permission_denied(format!(
                    "{} may not change the cluster's membership: under client_access: \
                     principals no principal's right covers membership control",
                    proved.principal.subject
                )))
            }
        }
    }
}

// ── Proto mapping helpers ──────────────────────────────────────────────────────

fn proto_phase(phase: JoinPhase) -> i32 {
    use crate::proto::admin::cluster::JoinPhase as P;
    match phase {
        JoinPhase::Learner => P::Learner as i32,
        JoinPhase::ReadyCheck => P::ReadyCheck as i32,
        JoinPhase::Promoting => P::Promoting as i32,
        JoinPhase::Complete => P::Complete as i32,
        JoinPhase::Failed => P::Failed as i32,
    }
}

fn event_to_proto(ev: JoinProgressEvent) -> JoinStatus {
    JoinStatus {
        node_id: ev.node_id,
        phase: proto_phase(ev.phase),
        lag_entries: if ev.lag_entries == u64::MAX {
            0
        } else {
            ev.lag_entries
        },
        percent: ev.percent as u32,
        message: ev.message,
    }
}

/// The node identity a join names: a SPIFFE ID, compared whole. Required,
/// since the member is admitted under this identity alone.
fn node_identity(value: &str) -> Result<coordinode_wire::peer::PeerIdentity, Status> {
    if value.is_empty() {
        return Err(Status::invalid_argument(
            "node_identity is required: the SPIFFE ID the new node proves",
        ));
    }
    coordinode_wire::peer::SpiffeId::parse(value)
        .map(coordinode_wire::peer::PeerIdentity::Spiffe)
        .map_err(|e| Status::invalid_argument(format!("node_identity '{value}': {e}")))
}

fn proto_role(role: NodeRole) -> i32 {
    match role {
        NodeRole::Leader => ProtoNodeRole::Leader as i32,
        NodeRole::Follower => ProtoNodeRole::Follower as i32,
        NodeRole::Learner => ProtoNodeRole::Learner as i32,
    }
}

fn proto_state(status: &NodeReplicationStatus) -> i32 {
    // Down: acknowledged nothing yet (unreachable, or never reached).
    // Healthy: lag ≤ 1 000 entries.
    // Degraded: lag ≤ 50 000 entries (still catching up but alive).
    // Down: lag > 50 000 (stale or unreachable).
    let lag = status.lag_entries;
    if status.matched_index.is_none() {
        ProtoNodeState::Down as i32
    } else if lag <= 1_000 {
        ProtoNodeState::Healthy as i32
    } else if lag <= 50_000 {
        ProtoNodeState::Degraded as i32
    } else {
        ProtoNodeState::Down as i32
    }
}

// ── tonic service impl ─────────────────────────────────────────────────────────

#[tonic::async_trait]
impl ClusterService for ClusterServiceImpl {
    // ── Status ──────────────────────────────────────────────────────────────

    async fn get_cluster_status(
        &self,
        req: Request<GetClusterStatusRequest>,
    ) -> Result<Response<ClusterStatus>, Status> {
        self.admit_status_read(&req)?;
        let leader_id = self
            .raft_node
            .current_leader()
            .map(|id| id.to_string())
            .unwrap_or_default();

        let term = self.raft_node.current_term();

        let mut nodes = Vec::new();

        // Build node list from replication status (leader-only).
        // Falls back to empty list if this node is not the leader.
        let identity = |id: u64| {
            self.raft_node
                .member_identity(id)
                .map(|identity| identity.to_string())
                .unwrap_or_default()
        };
        if let Some(statuses) = self.raft_node.replication_status() {
            for s in statuses {
                let state = proto_state(&s);
                nodes.push(ClusterNode {
                    node_id: s.node_id.to_string(),
                    address: self.raft_node.node_addr(s.node_id).unwrap_or_default(),
                    role: proto_role(s.role),
                    state,
                    lag_entries: s.lag_entries,
                    node_identity: identity(s.node_id),
                });
            }
        } else {
            // Not leader — report self as follower with unknown lag.
            let id = self.raft_node.node_id();
            nodes.push(ClusterNode {
                node_id: id.to_string(),
                address: self.raft_node.node_addr(id).unwrap_or_default(),
                role: ProtoNodeRole::Follower as i32,
                state: ProtoNodeState::Healthy as i32,
                lag_entries: 0,
                node_identity: identity(id),
            });
        }

        Ok(Response::new(ClusterStatus {
            nodes,
            leader_id,
            raft_term: term,
            deployment: self
                .raft_node
                .deployment()
                .map(|d| d.to_string())
                .unwrap_or_default(),
        }))
    }

    // ── Join lifecycle ──────────────────────────────────────────────────────

    async fn join_node(
        &self,
        req: Request<JoinNodeRequest>,
    ) -> Result<Response<JoinNodeResponse>, Status> {
        self.admit_membership_change(&req)?;
        let r = req.into_inner();
        let node_id = r.node_id;
        let addr = r.address;
        let pre_seeded = r.pre_seeded;
        let identity = node_identity(&r.node_identity)?;

        tracing::info!(
            node_id,
            addr,
            identity = %identity,
            pre_seeded,
            "JoinNode: initiating cluster join lifecycle"
        );

        // Step 1: add the node as a learner, bound to its identity.
        // This is a Raft proposal and completes quickly. Returns before three-tier
        // recovery starts on the joining node.
        self.raft_node
            .add_node(node_id, addr.clone(), identity)
            .await
            .map_err(|e| match e {
                // The node or identity it names cannot be bound: the request
                // is at fault, not the cluster.
                coordinode_raft::cluster::RaftNodeError::Identity(reason) => {
                    Status::failed_precondition(reason)
                }
                e => Status::internal(format!("add_learner failed: {e}")),
            })?;

        // Create progress broadcast channel (capacity 128 events).
        let (tx, _) = broadcast::channel::<JoinProgressEvent>(128);
        self.join_registry
            .lock()
            .unwrap()
            .insert(node_id, tx.clone());

        // Send initial LEARNER event so subscribers get immediate feedback.
        let _ = tx.send(JoinProgressEvent {
            node_id,
            phase: JoinPhase::Learner,
            lag_entries: u64::MAX,
            percent: 0,
            message: format!(
                "Node {node_id} added as Learner at {addr}{}",
                if pre_seeded {
                    " (pre-seeded: Tier 3 skip expected)"
                } else {
                    ""
                }
            ),
        });

        // Step 2: a background task watches the learner's replication and
        // promotes it once it has answered and lags little enough.
        let raft = Arc::clone(&self.raft_node);
        let registry = Arc::clone(&self.join_registry);
        let tx_bg = tx.clone();

        tokio::spawn(async move {
            if let Err(e) = raft.monitor_and_promote(node_id, tx_bg.clone()).await {
                tracing::error!(node_id, error = %e, "JoinNode: background promotion failed");
                let _ = tx_bg.send(JoinProgressEvent {
                    node_id,
                    phase: JoinPhase::Failed,
                    lag_entries: 0,
                    percent: 0,
                    message: format!("Promotion failed: {e}"),
                });
            } else {
                tracing::info!(node_id, "JoinNode: node promoted to Voter");
            }
            // Clean up registry entry after join completes or fails.
            registry.lock().unwrap().remove(&node_id);
        });

        Ok(Response::new(JoinNodeResponse {
            node_id,
            status: "JOIN_INITIATED".to_string(),
        }))
    }

    type JoinProgressStream =
        Pin<Box<dyn Stream<Item = Result<JoinStatus, Status>> + Send + 'static>>;

    async fn join_progress(
        &self,
        req: Request<JoinProgressRequest>,
    ) -> Result<Response<Self::JoinProgressStream>, Status> {
        self.admit_status_read(&req)?;
        let node_id = req.into_inner().node_id;

        let rx = {
            let registry = self.join_registry.lock().unwrap();
            registry
                .get(&node_id)
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "No active join for node {node_id}. \
                         Either JoinNode was not called, or the join has already completed."
                    ))
                })?
                .subscribe()
        };

        let stream = BroadcastStream::new(rx)
            // BroadcastStream yields Result<T, BroadcastStreamRecvError> where the error
            // is a Lagged variant (subscriber fell behind). We filter those out — the
            // client will miss intermediate events but will still receive phase transitions.
            .filter_map(|item| match item {
                Ok(event) => Some(Ok(event_to_proto(event))),
                Err(_lagged) => None,
            })
            // Stop streaming once COMPLETE or FAILED is observed.
            .take_while(|item| match item {
                Ok(status) => {
                    use crate::proto::admin::cluster::JoinPhase as P;
                    let phase = status.phase;
                    phase != P::Complete as i32 && phase != P::Failed as i32
                }
                Err(_) => false,
            });

        Ok(Response::new(Box::pin(stream)))
    }

    // ── Low-level node management ───────────────────────────────────────────

    async fn add_node(
        &self,
        req: Request<AddNodeRequest>,
    ) -> Result<Response<ClusterNode>, Status> {
        let _r = req.into_inner();

        // Node ID is auto-assigned from the next available slot for the low-level
        // AddNode (legacy API). Use JoinNode for operator-assigned IDs.
        // For now return an error directing to JoinNode.
        return Err(Status::unimplemented(
            "AddNode is not implemented for auto-assigned IDs. \
             Use JoinNode with an explicit node_id and address.",
        ));
    }

    async fn remove_node(
        &self,
        req: Request<RemoveNodeRequest>,
    ) -> Result<Response<RemoveNodeResponse>, Status> {
        self.admit_membership_change(&req)?;
        let node_id: u64 = req
            .into_inner()
            .node_id
            .parse()
            .map_err(|e| Status::invalid_argument(format!("invalid node_id: {e}")))?;

        self.raft_node
            .remove_node(node_id)
            .await
            .map_err(|e| Status::internal(format!("remove_node failed: {e}")))?;

        tracing::info!(node_id, "RemoveNode: node removed from cluster membership");

        Ok(Response::new(RemoveNodeResponse {}))
    }

    // ── Decommission lifecycle ──────────────────────────────────────────────

    async fn decommission_node(
        &self,
        req: Request<DecommissionNodeRequest>,
    ) -> Result<Response<DecommissionNodeResponse>, Status> {
        // A node connection reaches this one client method only to forward
        // its own decommission; it is admitted as the member it is now.
        let forwarded_by = match req
            .extensions()
            .get::<coordinode_wire::peer::PeerConnectInfo>()
        {
            Some(info) if info.node.is_some() => {
                Some(self.forwarding_member(info, req.metadata(), req.get_ref())?)
            }
            _ => None,
        };
        // A client's decommission is a membership change; a member's own,
        // forwarded over its node connection, was admitted above.
        if forwarded_by.is_none() {
            self.admit_membership_change(&req)?;
        }
        let r = req.into_inner();
        let node_id = r.node_id;
        let pruning = r.pruning;
        let force = r.force;
        let skip_confirmation = r.skip_confirmation;

        if let Some(identity) = forwarded_by {
            tracing::info!(
                node_id,
                pruning,
                "DecommissionNode: forwarded by the member itself"
            );
            let result = self
                .raft_node
                .decommission_forwarded_self(node_id, &identity, pruning)
                .await
                .map_err(decommission_refusal)?;
            return Ok(Response::new(DecommissionNodeResponse {
                node_id: result.node_id,
                message: result.message,
                operator_cleanup_required: result.operator_cleanup_required,
            }));
        }

        // Guard: --force requires explicit confirmation to prevent accidental data loss.
        if force && !skip_confirmation {
            return Err(Status::failed_precondition(
                "Emergency decommission (force=true) requires skip_confirmation=true. \
                 This acknowledges that permanent data loss may occur if the node held \
                 the only copy of any shard. Re-run with --skip-confirmation to proceed.",
            ));
        }

        tracing::info!(
            node_id,
            pruning,
            force,
            "DecommissionNode: initiating decommission lifecycle"
        );

        // Self-decommission path (this node is being decommissioned):
        //   1. Transfer leadership to a peer.
        //   2. Forward DecommissionNode to the new leader, which runs the quorum
        //      gate and the membership remove.
        // Taken by the node's own account of its leadership: a leader no
        // quorum has confirmed lately still leads, and must hand over too. A
        // node that does not lead sends the caller to the one that does.
        if node_id == self.raft_node.node_id() && !force {
            if !self.raft_node.leads_by_its_own_account() {
                return Err(not_the_leader(
                    self.raft_node.current_leader().filter(|l| *l != node_id),
                ));
            }
            return self
                .decommission_self(node_id, pruning, skip_confirmation)
                .await;
        }

        // Normal path: quorum gate + membership remove, both inside
        // RaftNode::decommission_node(). The current node must be the Raft leader for change_membership to succeed.
        let result = self
            .raft_node
            .decommission_node(node_id, pruning, force)
            .await
            .map_err(decommission_refusal)?;

        Ok(Response::new(DecommissionNodeResponse {
            node_id: result.node_id,
            message: result.message,
            operator_cleanup_required: result.operator_cleanup_required,
        }))
    }

    // ── Replacement ─────────────────────────────────────────────────────────

    async fn replace_node(
        &self,
        req: Request<ReplaceNodeRequest>,
    ) -> Result<Response<ReplaceNodeResponse>, Status> {
        self.admit_membership_change(&req)?;
        let r = req.into_inner();
        if r.old_node_id == r.new_node_id {
            return Err(Status::invalid_argument(format!(
                "member {} is replaced under a new node id, never its own",
                r.old_node_id
            )));
        }
        let identity = node_identity(&r.node_identity)?;
        tracing::info!(
            old = r.old_node_id,
            new = r.new_node_id,
            addr = r.address,
            identity = %identity,
            "ReplaceNode: replacing a member"
        );
        // Nothing streams this call's progress; it returns when it is done.
        let (progress, _) = broadcast::channel::<JoinProgressEvent>(1);
        self.raft_node
            .replace_member(r.old_node_id, r.new_node_id, r.address, identity, progress)
            .await
            .map_err(|e| match e {
                // The request names an identity or a state the group does
                // not allow: a leader elsewhere, a node bound to another
                // identity, a retired identity, no quorum, no catch-up.
                coordinode_raft::cluster::RaftNodeError::Identity(reason)
                | coordinode_raft::cluster::RaftNodeError::Membership(reason) => {
                    Status::failed_precondition(reason)
                }
                e => Status::internal(format!("replace_member failed: {e}")),
            })?;
        Ok(Response::new(ReplaceNodeResponse {
            old_node_id: r.old_node_id,
            new_node_id: r.new_node_id,
        }))
    }
}

/// The refusal of a member's own decommission asked of it while it does not
/// lead: the leader makes the change, and while none is known the caller can
/// retry.
fn not_the_leader(leader: Option<u64>) -> Status {
    match leader {
        Some(leader) => Status::failed_precondition(format!(
            "node {leader} is the leader; send the change there. Nothing was changed."
        )),
        None => Status::unavailable("no leader is known now. Nothing was changed."),
    }
}

/// A refused decommission as the caller sees it: a state the group does not
/// allow (no voter, quorum, an identity the number is no longer bound to) is
/// a failed precondition, anything else internal.
fn decommission_refusal(e: coordinode_raft::cluster::RaftNodeError) -> Status {
    match e {
        coordinode_raft::cluster::RaftNodeError::Identity(reason) => {
            Status::failed_precondition(reason)
        }
        e => {
            let msg = e.to_string();
            if msg.contains("voter set") || msg.contains("quorum") {
                Status::failed_precondition(msg)
            } else {
                Status::internal(msg)
            }
        }
    }
}

// ── Self-decommission helper ───────────────────────────────────────────────────

impl ClusterServiceImpl {
    /// The identity of the member forwarding `request` over a node
    /// connection: admitted by the peer admission (its deployment and its
    /// membership) as the very member the request decommissions, gracefully.
    /// A member never forwards another's decommission, nor a forced one.
    fn forwarding_member(
        &self,
        info: &coordinode_wire::peer::PeerConnectInfo,
        metadata: &tonic::metadata::MetadataMap,
        request: &DecommissionNodeRequest,
    ) -> Result<coordinode_wire::peer::PeerIdentity, Status> {
        use coordinode_wire::peer::PeerAdmission as _;
        let admission = self
            .raft_node
            .admission()
            .ok_or_else(|| Status::permission_denied("this member admits no peers"))?;
        let bound = admission.admit_peer(Some(info), metadata)?;
        if bound != request.node_id {
            return Err(Status::permission_denied(format!(
                "node {bound} forwards only its own decommission, not node {}'s",
                request.node_id
            )));
        }
        if request.force {
            return Err(Status::permission_denied(
                "a member forwards only a graceful decommission",
            ));
        }
        info.node
            .as_ref()
            .ok_or_else(|| Status::permission_denied("not a node connection"))?
            .identity()
            .map_err(|e| Status::permission_denied(format!("the caller's identity: {e}")))
    }

    /// Handle the self-decommission case: this node is the leader being removed.
    ///
    /// Steps:
    /// 1. Find a peer voter to transfer leadership to.
    /// 2. Transfer leadership via openraft TimeoutNow.
    /// 3. Forward DecommissionNode to the new leader via gRPC (using the peer's address
    ///    from openraft membership config).
    /// 4. Return the forwarded response to the original caller.
    ///
    /// This keeps the service layer responsible for cross-node coordination,
    /// leaving `RaftNode::decommission_node()` to handle only local Raft operations.
    async fn decommission_self(
        &self,
        node_id: u64,
        pruning: bool,
        skip_confirmation: bool,
    ) -> Result<Response<DecommissionNodeResponse>, Status> {
        // The voter set must allow the removal before leadership moves: a
        // refusal leaves the leader and the members as they were. The new
        // leader decides again by the same rule.
        self.raft_node
            .check_graceful_decommission(node_id)
            .await
            .map_err(decommission_refusal)?;

        // Find a peer to transfer leadership to. The check above left at least
        // two other voters, so none here means none answered this leader
        // within an election timeout: a state the caller can retry.
        let peer_id = self.raft_node.find_transfer_target().ok_or_else(|| {
            Status::unavailable(
                "self-decommission: no other voter has answered this leader lately, so none \
                 can take over leadership. Nothing was changed.",
            )
        })?;

        // The peer as the membership records it: where to find it and the
        // identity it must prove there.
        let (Some(peer), Some(connections)) = (
            self.raft_node.member_target(peer_id),
            self.raft_node.connections(),
        ) else {
            return Err(Status::internal(format!(
                "self-decommission: the membership records no address and identity of peer \
                 node {peer_id}"
            )));
        };
        let peer_addr = peer.addr.clone();

        tracing::info!(
            node_id,
            peer_id,
            peer_addr,
            "DecommissionNode self: transferring leadership before membership remove"
        );

        // Transfer leadership; returns once the peer leads. A peer that does
        // not take over in time is a condition the caller can retry.
        self.raft_node
            .transfer_leadership_to(peer_id)
            .await
            .map_err(|e| match e {
                coordinode_raft::cluster::RaftNodeError::TransferTimeout { .. }
                | coordinode_raft::cluster::RaftNodeError::TransferSuperseded { .. } => {
                    Status::unavailable(format!("leadership transfer failed: {e}"))
                }
                e => Status::internal(format!("leadership transfer failed: {e}")),
            })?;

        tracing::info!(
            node_id,
            peer_id,
            "DecommissionNode self: leadership transferred, forwarding to new leader"
        );

        // Forward DecommissionNode to the new leader (the peer we transferred to).
        // The peer now runs the quorum gate and the membership remove and
        // returns the result.
        let channel = connections.channel(&peer).map_err(|e| {
            Status::unavailable(format!(
                "self-decommission: could not dial the new leader at {peer_addr}: {e}"
            ))
        })?;
        let mut client =
            crate::proto::admin::cluster::cluster_service_client::ClusterServiceClient::new(
                channel,
            );

        // Stamped with this member's deployment, which the new leader's peer
        // admission checks.
        let mut forwarded = tonic::Request::new(DecommissionNodeRequest {
            node_id,
            pruning,
            force: false,
            skip_confirmation,
        });
        if let Some(admission) = self.raft_node.admission() {
            use coordinode_wire::peer::PeerAdmission as _;
            admission.stamp(forwarded.metadata_mut());
        }
        // The new leader's decision reaches the caller as it was given: code,
        // message, details and metadata.
        let resp = client.decommission_node(forwarded).await?.into_inner();

        tracing::info!(
            node_id,
            peer_reply = %resp.message,
            "DecommissionNode self: complete"
        );

        Ok(Response::new(resp))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

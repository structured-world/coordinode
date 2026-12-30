//! Opening the member: what the configuration sets on its store, on its
//! consensus node and on how it joins its group.

use std::sync::Arc;
use std::time::Duration;

use coordinode_embed::replication::routing::RoutingLimits;
use coordinode_embed::replication::{Founding, Member, MemberOptions, Peering};
use coordinode_raft::cluster::{ElectionTiming, RaftNode, SnapshotTriggerConfig};
use coordinode_storage::engine::config::StorageConfig;
use coordinode_wire::peer::PeerTimeouts;
use tokio::net::TcpListener;
use tonic::transport::Server;
use tracing::info;

use crate::config::ServerConfig;
use crate::config::server::ByteSizes;
use crate::node_identity::NodeIdentity;
use crate::registry;

/// The address peers reach this node at: the gRPC address unless another is
/// advertised.
pub(super) fn advertised_address(cfg: &ServerConfig) -> &str {
    cfg.advertise_addr.as_deref().unwrap_or(&cfg.grpc_addr)
}

/// Apply the configured sizes on top of the resolved storage topology.
pub(super) fn apply_sizes(storage: &mut StorageConfig, sizes: &ByteSizes) {
    if let Some(bytes) = sizes.cache_bytes {
        storage.block_cache_bytes = bytes;
    }
    if let Some(bytes) = sizes.write_buffer_bytes {
        storage.max_write_buffer_bytes = bytes;
    }
    if let Some(bytes) = sizes.maintenance_bytes_per_sec {
        storage.maintenance_bytes_per_sec = bytes;
    }
    if let Some(bytes) = sizes.write_slowdown_bytes_per_sec {
        storage.write_slowdown_bytes_per_sec = bytes;
    }
}

/// How the member is opened. A node with peers forms its group or joins one
/// under `identity`; a standalone server is a group of one, which is what
/// lets it grow later.
///
/// # Errors
///
/// The node identity settings do not say what the member needs to form its
/// group or to join one.
pub(super) fn options(
    cfg: &ServerConfig,
    timing: ElectionTiming,
    timeouts: PeerTimeouts,
    identity: Option<&NodeIdentity>,
) -> Result<MemberOptions, String> {
    let mut options = MemberOptions::new(cfg.node_id);
    let snapshots = SnapshotTriggerConfig::default();
    options.snapshots = SnapshotTriggerConfig {
        logs_since_last: cfg
            .raft_snapshot_entries
            .map_or(snapshots.logs_since_last, |n| n.get()),
        log_bytes: cfg
            .raft_snapshot_log_bytes
            .map_or(snapshots.log_bytes, |n| n.get()),
        min_interval: cfg
            .raft_snapshot_min_interval_secs
            .map_or(snapshots.min_interval, |n| Duration::from_secs(n.get())),
    };
    let routing = RoutingLimits::default();
    options.routing = RoutingLimits {
        commands: cfg.commands_max.map_or(routing.commands, |n| n.get()),
        session_commands: cfg
            .session_commands_max
            .map_or(routing.session_commands, |n| n.get()),
        waiting_commands: cfg.waiting_commands_max.unwrap_or(routing.waiting_commands),
        frames_ahead: cfg
            .routed_frames_ahead
            .map_or(routing.frames_ahead, |n| n.get()),
        row_batch_bytes: cfg
            .routed_row_batch_bytes
            .map_or(routing.row_batch_bytes, |n| n.get()),
    };
    options.timing = timing;
    options.preference = cfg.election_preference();
    if let Some(secs) = cfg.sole_voter_ready_timeout_secs {
        options.sole_voter_ready_timeout = Duration::from_secs(secs.get());
    }
    // The member's database opens the one consumer registry over the group's
    // log; the operator's cadence reaches its background service.
    options.consumers = registry::background_config(registry::RegistryTuning {
        heartbeat_window_ms: cfg.registry_heartbeat_ms,
    });
    options.checkpoints = Some(cfg.checkpoint_directory());
    // A server is not embedded in an application with a format of its own:
    // its host epoch is zero.
    options.host_epoch = 0;
    match identity {
        Some(identity) => {
            info!(identity = %identity.context().identity(), "node identity");
            options.peering = Some(Peering {
                security: Arc::clone(identity.context()),
                advertise: advertised_address(cfg).to_owned(),
                founding: founding(cfg, identity)?,
                timeouts,
            });
        }
        None => info!(node_id = cfg.node_id, "standalone mode: a group of one"),
    }
    Ok(options)
}

/// Whether the member forms its group or joins one.
fn founding(cfg: &ServerConfig, identity: &NodeIdentity) -> Result<Founding, String> {
    let (node_id, peers) = (cfg.node_id, cfg.peers.len());
    if node_id == 1 {
        info!(
            peers,
            node_id, "cluster mode: the member the group is formed around"
        );
        // A deployment named here is the one an existing deployment's node
        // forms its group in; none founds a new one.
        return Ok(Founding::Form {
            deployment: identity.deployment()?,
        });
    }
    info!(peers, node_id, "cluster mode: joining node");
    Ok(Founding::Join(identity.enrollment()?))
}

/// Set the bounds of membership changes the configuration names.
pub(super) fn apply_membership_limits(node: &RaftNode, cfg: &ServerConfig) {
    if let Some(secs) = cfg.membership_change_timeout_secs {
        node.set_membership_settle_timeout(Duration::from_secs(secs));
    }
    if let Some(entries) = cfg.join_readiness_lag_entries {
        node.set_join_readiness_lag(entries);
    }
    if let Some(secs) = cfg.join_timeout_secs {
        node.set_join_timeout(Duration::from_secs(secs.get()));
    }
}

/// Serve only the peers of a joining `member` on the gRPC port until its
/// group has caught it up, and return the port for the full server.
///
/// The group reaches the member on this port to catch it up, and its clients
/// are served once its namespace has arrived. The peers are served through a
/// second handle on the bound socket, so the port is held throughout.
///
/// # Errors
///
/// The node has no identity to serve peers under, the port cannot be shared,
/// or the member never served.
pub(super) async fn serve_peers_until_caught_up(
    member: &mut Member,
    listener: TcpListener,
    identity: Option<&NodeIdentity>,
    timeouts: &PeerTimeouts,
    max_request_bytes: usize,
) -> Result<TcpListener, String> {
    let identity = identity.ok_or("a joining member needs node_identity to serve its peers")?;
    let held = listener
        .into_std()
        .map_err(|e| format!("the gRPC port: {e}"))?;
    let early = held
        .try_clone()
        .and_then(TcpListener::from_std)
        .map_err(|e| format!("the gRPC port: {e}"))?;
    let held = TcpListener::from_std(held).map_err(|e| format!("the gRPC port: {e}"))?;
    let incoming = coordinode_wire::peer::incoming(
        early,
        Some(identity.context()),
        coordinode_wire::peer::Accept {
            clients: None,
            handshake_timeout: timeouts.handshake,
            keepalive: timeouts.keepalive,
        },
    )
    .map_err(|e| format!("gRPC port TLS configuration: {e}"))?;
    let mut routes = tonic::service::Routes::builder();
    member.add_inter_node_services(&mut routes, max_request_bytes);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let peers_served = tokio::spawn(
        Server::builder()
            .add_routes(routes.routes())
            .serve_with_incoming_shutdown(incoming, async {
                if stopped.await.is_err() {
                    tracing::debug!("the joining member's peer listener lost its handle");
                }
            }),
    );
    info!(
        node_id = member.node().node_id(),
        "awaiting the group's catalog before serving clients"
    );
    let served = member.serve().await.map(|_| ());
    drop(stop);
    match peers_served.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::warn!(%e, "the joining member's peer listener failed"),
        Err(e) => tracing::warn!(%e, "the joining member's peer listener task failed"),
    }
    served.map_err(|e| format!("the member never served: {e}"))?;
    Ok(held)
}

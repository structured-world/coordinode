//! The `serve` subcommand: open storage, join or bootstrap Raft, wire every
//! protocol frontend onto its port and run until a shutdown signal arrives.

use std::net::SocketAddr;
use std::sync::Arc;

use tonic::transport::Server;
use tracing::info;

use crate::checkpoint;
use crate::config;
use crate::grpc;
use crate::logging;
use crate::ops;
use crate::pg;
use crate::proto;
use crate::registry;
use crate::services;

/// The encoded descriptor set of the client-facing services: what the REST
/// proxy transcodes by and what names their routed methods.
pub(crate) static CLIENT_DESCRIPTOR_SET: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/coordinode.descriptor.bin"));

/// Raise the process open-file-descriptor soft limit before opening storage.
///
/// `target = Some(n)` requests `n` descriptors (clamped to the hard limit);
/// `None` raises the soft limit to the current hard limit. Returns the
/// effective `(soft, hard)` pair, or `None` when the syscall fails. The storage
/// engine keeps many files open at once, so a low limit surfaces as
/// "too many open files" under load.
#[cfg(unix)]
fn set_nofile_limit(target: Option<u64>) -> Option<(u64, u64)> {
    // `None` means "raise to the hard limit": request u64::MAX, which the helper
    // clamps to the current hard limit.
    let want = target.unwrap_or(u64::MAX);
    match rlimit::increase_nofile_limit(want) {
        Ok(soft) => {
            let hard = rlimit::Resource::NOFILE
                .get()
                .map(|(_, hard)| hard)
                .unwrap_or(soft);
            Some((soft, hard))
        }
        Err(_) => None,
    }
}

/// No descriptor limit to manage on non-unix platforms.
#[cfg(not(unix))]
fn set_nofile_limit(_target: Option<u64>) -> Option<(u64, u64)> {
    None
}

/// Delay before a periodic task's first run: `node_id mod 16` sixteenths of
/// its interval, so a fleet does not run it in lockstep. The product is at
/// most the interval itself, so it cannot overflow.
fn startup_jitter(interval: std::time::Duration, node_id: u64) -> std::time::Duration {
    // Below 16, so the conversion is lossless.
    let slot = (node_id % 16) as u32;
    interval / 16 * slot
}

/// The CA client certificates are verified under, as read at startup.
struct ClientCa {
    path: String,
    pem: Vec<u8>,
    roots: Vec<coordinode_wire::tls::CertificateDer<'static>>,
}

impl ClientCa {
    /// A verifier of client certificates issued by this CA; with
    /// `mandatory` false a client may also connect without one.
    fn verifier(
        &self,
        mandatory: bool,
    ) -> Result<Arc<dyn coordinode_wire::tls::ClientCertVerifier>, String> {
        coordinode_wire::tls::client_verifier(self.roots.clone(), mandatory)
            .map_err(|e| format!("tls_ca {}: {e}", self.path))
    }
}

/// A standalone server's client-facing TLS identity: a certificate chain and
/// its key, read and admitted under the local identity policy before the
/// server binds a port or opens its store.
struct StandaloneIdentity {
    cert_pem: Vec<u8>,
    key_pem: Vec<u8>,
    #[cfg(feature = "rest-proxy")]
    chain: Vec<coordinode_wire::tls::CertificateDer<'static>>,
    #[cfg(feature = "rest-proxy")]
    key: coordinode_wire::tls::PrivateKeyDer<'static>,
}

impl StandaloneIdentity {
    /// Read `cert` and `key` and admit them: a chain with a certificate and
    /// a key of a supported local identity algorithm.
    fn load(cert: &str, key: &str) -> Result<Self, String> {
        let cert_pem = std::fs::read(cert).map_err(|e| format!("read tls_cert {cert}: {e}"))?;
        let key_pem = std::fs::read(key).map_err(|e| format!("read tls_key {key}: {e}"))?;
        let chain = coordinode_wire::tls::load_certs(&cert_pem)
            .map_err(|e| format!("tls_cert {cert}: {e}"))?;
        if chain.is_empty() {
            return Err(format!("tls_cert {cert}: no certificate"));
        }
        let parsed = coordinode_wire::tls::load_private_key(&key_pem)
            .map_err(|e| format!("tls_key {key}: {e}"))?;
        #[cfg(not(feature = "rest-proxy"))]
        let _ = (chain, parsed);
        Ok(Self {
            cert_pem,
            key_pem,
            #[cfg(feature = "rest-proxy")]
            chain,
            #[cfg(feature = "rest-proxy")]
            key: parsed,
        })
    }
}

/// Run the server until SIGTERM or Ctrl+C.
///
/// `config_path` selects the YAML config file (absent = built-in defaults);
/// `overrides` are the command-line flags, folded over the file last so the
/// command line wins.
pub(crate) async fn serve(
    extensions: crate::builder::ServerBuilder,
    config_path: Option<String>,
    overrides: Box<config::CliOverrides>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Resolve the single config gate: built-in defaults, overlaid by the
    // YAML config file (if `--config` given), overlaid last by the
    // command-line flags. A malformed / unreadable config file is a
    // startup error rather than a silent fallback.
    let mut cfg = config::ServerConfig::load(config_path.as_deref())
        .map_err(|e| format!("config error: {e}"))?;
    cfg.apply_overrides(&overrides);

    // Set the inter-node wire compression level before any gRPC service
    // starts; the transport codec reads it per message.
    coordinode_wire::set_wire_zstd_level(cfg.wire_compression_level);

    // Select the TLS crypto provider before any TLS config is built. The stock
    // server takes the pure-Rust one (no C FFI); a downstream distribution can
    // have registered another on the builder.
    coordinode_wire::tls::install_crypto_provider(
        extensions
            .crypto_provider
            .clone()
            .unwrap_or_else(coordinode_wire::tls::rustcrypto_provider),
    )?;

    // Resolve the operational mode from the merged string value, so a
    // mode set in the config file is validated exactly like a CLI flag.
    //
    // `full` is the built-in and parses here. A downstream distribution makes
    // further values legal by registering a handler for them; a value nobody
    // registered keeps the built-in rejection, message and exit code.
    let extension_mode = extensions.serve_modes.get(&cfg.mode).cloned();
    let mode: String = match config::ServeMode::parse(&cfg.mode) {
        Ok(m) => m.to_string(),
        Err(_) if extension_mode.is_some() => cfg.mode.clone(),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    // Resolve the storage topology (an explicit multi-endpoint list or
    // the single-endpoint `data_dir` desugar) and the page-ECC request
    // once, while the config is still whole — the destructure below
    // moves it field-by-field.
    let mut storage_config = match cfg.resolve_storage_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: storage endpoints: {e}");
            std::process::exit(1);
        }
    };
    let page_ecc_requested = cfg.page_ecc_requested();
    let sizes = match cfg.byte_sizes() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    // Bind the resolved settings into the local names the rest of the
    // handler uses. `peers` becomes `None` when empty (= standalone),
    // matching the cluster-detection contract below.
    // Capture the scrub config before destructuring moves `cfg`.
    let scrub_cfg = cfg.scrub_config();
    // Capture checkpoint settings before destructuring moves `cfg`.
    let checkpoint_enabled = cfg.checkpoint_enabled;
    let checkpoint_interval_secs = cfg.checkpoint_interval_secs;
    let checkpoint_keep = cfg.checkpoint_keep;
    let checkpoint_dir = cfg.checkpoint_directory();
    // Capture AFTER COMMIT trigger dispatch settings before the move
    // (config-file surface; applied to the Database / worker below).
    let trigger_dispatch_cfg = cfg.trigger_dispatch_config();
    let trigger_dispatch_interval = cfg.trigger_dispatch_interval();
    let namespace_session_limits = cfg.namespace_session_limits();
    let blob_gc_policy = cfg.blob_gc_policy();
    let statement_defaults = cfg.statement_defaults();
    let peer_timeouts = cfg.peer_timeouts();
    // Refused at start: a timing that keeps a healthy group electing is not
    // one to run with.
    let election_timing = cfg.election_timing()?;
    let election_preference = cfg.election_preference();
    let config::ServerConfig {
        node_id,
        grpc_addr,
        advertise_addr,
        rest_addr,
        ops_addr,
        pg_addr,
        data_dir,
        storage: _,
        nofile,
        max_connections,
        request_timeout_secs,
        shutdown_grace_secs,
        http2_keepalive_secs,
        // Converted to bytes above (`sizes`).
        max_request_size_mb: _,
        cache_size_mb: _,
        write_buffer_mb: _,
        // Applied to the engine through resolve_storage_config above.
        retention_window_secs: _,
        max_invariant_claims: _,
        max_commits_in_flight: _,
        snapshot_wait_ms: _,
        min_free_bytes: _,
        index_feed_capacity: _,
        text_index_batch: _,
        text_index_retry_ms: _,
        temporal_node_copies: _,
        resume_free_bytes: _,
        free_space_check_ms: _,
        maintenance_mb_per_sec: _,
        maintenance_backoff_ms: _,
        compaction_strategy: _,
        write_slowdown_mb_per_sec: _,
        vector_locality_depth: _,
        scan_read_ahead_bytes: _,
        blob_block_bytes: _,
        blob_chunk_bytes: _,
        blob_file_dictionary_bytes: _,
        columnar_encoded_from_level: _,
        node_shard: _,
        registry_heartbeat_ms,
        cdc_batch_size,
        cdc_buffer_bytes,
        // Already captured above (statement_defaults) before the move.
        default_read_concern: _,
        default_read_preference: _,
        default_write_concern: _,
        statement_timeout_ms: _,
        interactive_txn_idle_timeout_secs,
        interactive_txn_max_bytes,
        interactive_txn_timeout_outcome,
        autocommit_retry_attempts,
        autocommit_retry_backoff_ms,
        operation_admission_window,
        peers: peers_vec,
        membership_change_timeout_secs,
        join_readiness_lag_entries,
        join_timeout_secs,
        raft_snapshot_entries,
        raft_snapshot_log_bytes,
        raft_snapshot_min_interval_secs,
        commands_max,
        session_commands_max,
        waiting_commands_max,
        routed_frames_ahead,
        routed_row_batch_bytes,
        // Already captured above (election_timing / _preference) before the move.
        election_profile: _,
        election_heartbeat_ms: _,
        election_timeout_min_ms: _,
        election_timeout_max_ms: _,
        election_preference: _,
        planner_stats_ttl_secs,
        slow_query_ms,
        auto_advisory,
        vector_build_wait_ms,
        query_memory_limit_mb,
        vector_retired_bytes_budget,
        index_build_max_running,
        index_build_older_transactions_wait_secs,
        index_build_unique_read_limit,
        index_build_statement_wait_secs,
        index_check_interval_secs,
        index_check_repair_batch,
        index_check_memory_mb,
        index_check_max_repairs,
        index_implication_page,
        index_fold_page,
        index_maintenance_page_mb,
        mode: _,
        // Already consumed above via set_wire_zstd_level before serving.
        wire_compression_level: _,
        tls_cert,
        tls_key,
        tls_ca,
        tls_require_client_auth,
        node_identity: node_identity_settings,
        // Already captured above (peer_timeouts) before the move.
        peer_connect_timeout_ms: _,
        peer_call_timeout_ms: _,
        peer_handshake_timeout_ms: _,
        tcp_keepalive_idle_secs: _,
        tcp_keepalive_interval_secs: _,
        // Already captured above via scrub_cfg before the move.
        scrub_enabled: _,
        scrub_interval_secs: _,
        scrub_throttle_ms: _,
        // Already captured above before the move.
        checkpoint_enabled: _,
        checkpoint_interval_secs: _,
        checkpoint_dir: _,
        checkpoint_keep: _,
        // Already captured above (blob_gc_policy) before the move.
        blob_gc_grace_secs: _,
        blob_gc_upload_expiry_secs: _,
        blob_gc_batch: _,
        blob_gc_reconcile_interval_secs: _,
        blob_gc_reconcile_max_contents: _,
        blob_gc_retry_interval_secs: _,
        blob_gc_compact_after_mb: _,
        blob_gc_compact_after_secs: _,
        // Already captured above (trigger_dispatch_cfg / _interval) before the move.
        trigger_max_cascade_depth: _,
        trigger_default_retry_attempts: _,
        trigger_default_backoff_ms: _,
        trigger_dispatch_interval_ms: _,
        // Already captured above (namespace_session_limits) before the move.
        namespace_idle_close_secs: _,
        max_open_namespaces: _,
        extensions: extension_config,
    } = cfg;
    let peers = if peers_vec.is_empty() {
        None
    } else {
        Some(peers_vec)
    };
    #[cfg(not(feature = "rest-proxy"))]
    let _ = rest_addr;

    // Cross-field validation, deferred from CLI parse because the peer
    // list can arrive from the config file: a node id above 1 only makes
    // sense as a member of a multi-node cluster.
    if node_id > 1 && peers.is_none() {
        eprintln!(
            "error: node_id={node_id} requires peers. \
                     Single-node deployments always use node-id=1."
        );
        std::process::exit(1);
    }
    if tls_require_client_auth && tls_ca.is_none() {
        return Err("tls_require_client_auth requires tls_ca".into());
    }
    // A node with peers authenticates every inter-node call under its node
    // identity; there is no plaintext peer channel to fall back to. Its port
    // presents that certificate to clients too, so a second server
    // certificate would be ambiguous.
    let node_identity = match (&peers, node_identity_settings) {
        (Some(_), None) => {
            return Err(
                "a node with peers needs node_identity: the certificate, key and \
                        trust bundles it proves itself to its peers with"
                    .into(),
            );
        }
        (Some(_), Some(_)) if tls_cert.is_some() || tls_key.is_some() => {
            return Err(
                "tls_cert / tls_key are not used with peers: the gRPC port presents \
                        the node_identity certificate, which may carry the DNS names clients \
                        verify"
                    .into(),
            );
        }
        (Some(_), Some(settings)) => Some(Arc::new(
            crate::node_identity::NodeIdentity::load(settings)
                .map_err(|e| format!("node_identity: {e}"))?,
        )),
        (None, Some(_)) => {
            // Logging starts below; this line must not be lost.
            eprintln!("warning: node_identity is configured without peers and is not used");
            None
        }
        (None, None) => None,
    };
    // A standalone server's client identity: the certificate and its key go
    // together, and both are read and admitted before anything binds or opens,
    // so a half pair or an unsupported key never leaves a server serving
    // plaintext or reaching the TLS stack. A node with peers presents its node
    // identity instead (a second pair is refused above).
    let standalone_identity = match (peers.is_some(), tls_cert.as_deref(), tls_key.as_deref()) {
        (true, _, _) | (false, None, None) => None,
        (false, Some(cert), Some(key)) => Some(StandaloneIdentity::load(cert, key)?),
        (false, Some(_), None) => {
            return Err("tls_cert is set without tls_key: set both, or neither".into());
        }
        (false, None, Some(_)) => {
            return Err("tls_key is set without tls_cert: set both, or neither".into());
        }
    };
    // Client certificates are verified within a TLS connection, which needs a
    // server identity to present.
    if tls_require_client_auth && standalone_identity.is_none() && node_identity.is_none() {
        return Err(
            "tls_require_client_auth needs a server identity: tls_cert and tls_key, \
                    or node_identity on a node with peers"
                .into(),
        );
    }
    // The client CA, read once: every port that verifies client certificates
    // verifies them under this one copy for the server's whole life.
    let client_ca = match tls_ca.as_deref() {
        Some(path) => {
            let pem = std::fs::read(path).map_err(|e| format!("read tls_ca {path}: {e}"))?;
            let roots = coordinode_wire::tls::load_certs(&pem)
                .map_err(|e| format!("tls_ca {path}: {e}"))?;
            Some(ClientCa {
                path: path.to_owned(),
                pem,
                roots,
            })
        }
        None => None,
    };

    let cdc_tuning = {
        let default = services::cdc::CdcStreamTuning::default();
        services::cdc::CdcStreamTuning {
            batch_size: cdc_batch_size.unwrap_or(default.batch_size),
            buffer_bytes: cdc_buffer_bytes.unwrap_or(default.buffer_bytes),
        }
    };

    // Held until `serve` returns: dropping it flushes the queued lines.
    let log = logging::init_logging();
    let dropped_log_lines = log.dropped();

    // Raise the open-file-descriptor limit before opening storage: the
    // engine keeps many files open at once. Honour an explicit target or
    // raise the soft limit to the hard limit.
    if let Some((soft, hard)) = set_nofile_limit(nofile) {
        info!(soft, hard, "file-descriptor limit");
    }

    let addr: SocketAddr = grpc_addr.parse()?;
    // Bind the gRPC port before opening storage: a port already in use fails
    // the start at once, rather than after the store has been opened (and
    // possibly recovered) only to be abandoned. A client that connects before
    // the services are wired waits in the accept backlog. TCP_NODELAY is the
    // value `serve_with_shutdown(addr)` would have applied.
    let grpc_listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("cannot bind the gRPC address {addr}: {e}"))?;
    // The ops and REST ports are claimed here too. A node running without its
    // ops listener has no /ready of its own, so a health check against that
    // port would get its answer from whatever holds it; one running without
    // REST looks healthy while that API reaches nothing.
    let ops_sock: SocketAddr = ops_addr.parse()?;
    let ops_listener = tokio::net::TcpListener::bind(ops_sock)
        .await
        .map_err(|e| format!("cannot bind the ops address {ops_sock}: {e}"))?;
    #[cfg(feature = "rest-proxy")]
    let rest_listener = tokio::net::TcpListener::bind(rest_addr.as_str())
        .await
        .map_err(|e| format!("cannot bind the REST address {rest_addr}: {e}"))?;
    // Advertise address is what peers use to connect to this node.
    // Falls back to grpc_addr when not explicitly set.
    let effective_advertise = advertise_addr.unwrap_or_else(|| grpc_addr.clone());
    let cluster_mode = peers.is_some();
    info!(
        data_dir = %data_dir,
        mode = %mode,
        node_id = node_id,
        cluster = cluster_mode,
        advertise = %effective_advertise,
        "coordinode v{} starting on {addr}",
        env!("CARGO_PKG_VERSION")
    );
    // The start's phases at debug level under one target, so a slow start can
    // be told apart (bind, store, consensus, serving) by enabling just these.
    tracing::debug!(target: "coordinode::startup", "listeners bound");
    // Test builds only: COORDINODE_TEST_STARTUP_DELAY_MS holds the start
    // between binding and opening the store, so a test drives a slow or hung
    // start through the process.
    #[cfg(feature = "test-faults")]
    if let Some(ms) = std::env::var("COORDINODE_TEST_STARTUP_DELAY_MS")
        .ok()
        .and_then(|ms| ms.parse::<u64>().ok())
    {
        tracing::warn!(ms, "test fault: the start is held before the store opens");
        tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
    }

    coordinode_vector::metrics::log_simd_capabilities();

    // All modes use RaftProposalPipeline — unified write path.
    //
    // - Standalone (no --peers): single-node Raft (node_id=1, StubNetwork).
    //   Writes go through Raft → oplog always populated → CDC works in both modes.
    // - Cluster (--peers): multi-node Raft (GrpcNetwork, leader election).
    //   Writes replicated to followers before commit.
    //
    // `raft_node_shared` provides the follower-read fence, ClusterService
    // administration, and ensures consistent apply ordering via oracle.

    // Common setup: open storage engine + timestamp oracle. The storage
    // topology was resolved from config above (a multi-endpoint list or
    // the single-endpoint `data_dir` desugar); apply the cache / write-
    // buffer size overrides on top.
    if let Some(bytes) = sizes.cache_bytes {
        storage_config.block_cache_bytes = bytes;
    }
    if let Some(bytes) = sizes.write_buffer_bytes {
        storage_config.max_write_buffer_bytes = bytes;
    }
    if let Some(bytes) = sizes.maintenance_bytes_per_sec {
        storage_config.maintenance_bytes_per_sec = bytes;
    }
    if let Some(bytes) = sizes.write_slowdown_bytes_per_sec {
        storage_config.write_slowdown_bytes_per_sec = bytes;
    }
    // Surface the page-ECC build/config mismatch: an operator who asked
    // for per-block ECC on a binary built without the feature gets a
    // no-op, not a silent one.
    if page_ecc_requested && !cfg!(feature = "page_ecc") {
        tracing::warn!(
            "a storage endpoint requests per-block ECC (page_ecc) but \
                     this binary was built without the `page_ecc` feature — the \
                     request has no on-disk effect; rebuild with \
                     `--features page_ecc` to enable it"
        );
    }
    // The member: the store, its consensus node and the database over the
    // replicated pipeline, assembled by the embedded library the same way an
    // embedding host gets it. Every mode writes through the log: a standalone
    // server is a group of one, which is what lets it grow later.
    let defaults = coordinode_raft::cluster::SnapshotTriggerConfig::default();
    let mut member_options = coordinode_embed::replication::MemberOptions::new(node_id);
    member_options.snapshots = coordinode_raft::cluster::SnapshotTriggerConfig {
        logs_since_last: raft_snapshot_entries.map_or(defaults.logs_since_last, |n| n.get()),
        log_bytes: raft_snapshot_log_bytes.map_or(defaults.log_bytes, |n| n.get()),
        min_interval: raft_snapshot_min_interval_secs.map_or(defaults.min_interval, |n| {
            std::time::Duration::from_secs(n.get())
        }),
    };
    let routing = coordinode_embed::replication::routing::RoutingLimits::default();
    member_options.routing = coordinode_embed::replication::routing::RoutingLimits {
        commands: commands_max.map_or(routing.commands, |n| n.get()),
        session_commands: session_commands_max.map_or(routing.session_commands, |n| n.get()),
        waiting_commands: waiting_commands_max.unwrap_or(routing.waiting_commands),
        frames_ahead: routed_frames_ahead.map_or(routing.frames_ahead, |n| n.get()),
        row_batch_bytes: routed_row_batch_bytes.map_or(routing.row_batch_bytes, |n| n.get()),
    };
    member_options.timing = election_timing;
    member_options.preference = election_preference;
    // The member's database opens the one consumer registry over the
    // group's log; the operator's cadence reaches its background service.
    member_options.consumers = registry::background_config(registry::RegistryTuning {
        heartbeat_window_ms: registry_heartbeat_ms,
    });
    // A server is not embedded in an application with a format of its own:
    // its host epoch is zero.
    member_options.host_epoch = 0;
    if let (Some(peers_list), Some(identity)) = (&peers, &node_identity) {
        info!(identity = %identity.context().identity(), "node identity");
        let founding = if node_id == 1 {
            info!(
                peers = peers_list.len(),
                node_id, "cluster mode: the member the group is formed around"
            );
            // A deployment named here is the one an existing deployment's
            // node forms its group in; none founds a new one.
            coordinode_embed::replication::Founding::Form {
                deployment: identity.deployment()?,
            }
        } else {
            info!(
                peers = peers_list.len(),
                node_id, "cluster mode: joining node"
            );
            coordinode_embed::replication::Founding::Join(identity.enrollment()?)
        };
        member_options.peering = Some(coordinode_embed::replication::Peering {
            security: Arc::clone(identity.context()),
            advertise: effective_advertise.clone(),
            founding,
            timeouts: peer_timeouts,
        });
    } else {
        info!(node_id, "standalone mode: a group of one");
    }
    let mut member = coordinode_embed::replication::Member::open(&storage_config, member_options)
        .await
        .map_err(|e| format!("failed to open the member: {e}"))?;
    let engine = Arc::clone(member.engine());
    let raft_node = Arc::clone(member.node());

    // The operational HTTP server (default :7084, configurable via
    // --ops-addr) serves from here on: a member that joins its group is
    // alive while its group catches it up, and ready only once it serves.
    // What it answers from the database is set once the member serves it.
    let readiness = ops::Readiness::default();
    let ops_views = Arc::new(ops::DatabaseViews::default());
    // Consensus that stopped on a fatal error commits nothing more, and the
    // process does not try to carry on: after a failed log sync the kernel
    // may already have dropped the unsynced pages, so nothing written since
    // the last good sync can be trusted. The node stops reporting ready and
    // shuts down with an error; its supervisor restarts it and recovery
    // replays the durable state, where every acknowledged write is.
    let (fatal_tx, fatal_rx) = tokio::sync::watch::channel(None::<String>);
    {
        let node = Arc::clone(&raft_node);
        let consensus_readiness = readiness.clone();
        tokio::spawn(async move {
            if let Some(fatal) = node.consensus_stopped().await {
                // Down before anything else, so no probe that follows the
                // report finds the node ready.
                consensus_readiness.consensus_failed();
                tracing::error!(
                    %fatal,
                    "consensus stopped on a fatal error; the process exits so it restarts \
                     from its durable state"
                );
                fatal_tx.send_replace(Some(fatal));
            }
        });
    }
    // Test builds only: SIGUSR1 makes every later write of the Raft log fail,
    // as a full disk does, so a test drives the failure through the process.
    #[cfg(all(unix, feature = "test-faults"))]
    {
        let mut fault =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::user_defined1())
                .map_err(|e| format!("failed to install SIGUSR1 handler: {e}"))?;
        let node = Arc::clone(&raft_node);
        tokio::spawn(async move {
            while fault.recv().await.is_some() {
                node.fail_log_writes();
                tracing::warn!("test fault: Raft log writes now fail");
            }
        });
        // SIGUSR2 starts, and the next one stops, a stalling disk under the
        // Raft log. By default each of its syncs first writes to the disk for
        // a second, so the node waits on real block I/O as a disk shared with
        // other writers makes it, and slows every process on that disk; a
        // duration, not an amount, so a fast disk stalls as long. A
        // process started with COORDINODE_TEST_DISK_STALL_OWN_MS instead
        // holds each of its own syncs that long, as its own slow disk does,
        // and leaves the disk to the others.
        let own_ms: Option<u64> = std::env::var("COORDINODE_TEST_DISK_STALL_OWN_MS")
            .ok()
            .and_then(|ms| ms.parse().ok());
        let mut stall =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::user_defined2())
                .map_err(|e| format!("failed to install SIGUSR2 handler: {e}"))?;
        tokio::spawn(async move {
            use coordinode_storage::oplog::segment::{SYNC_STALL_IO_MS, SYNC_STALL_MS};
            use std::sync::atomic::Ordering;
            let (switch, on) = match own_ms {
                Some(ms) => (&SYNC_STALL_MS, ms),
                None => (&SYNC_STALL_IO_MS, 1_000),
            };
            while stall.recv().await.is_some() {
                let stalled = switch.load(Ordering::Relaxed) == 0;
                switch.store(if stalled { on } else { 0 }, Ordering::Relaxed);
                tracing::warn!(
                    stalled,
                    own = own_ms.is_some(),
                    "test fault: Raft log syncs stall"
                );
            }
        });
    }
    // Reading the node's files again, on `POST /reload` and on SIGHUP: a
    // renewed certificate or changed trust bundles take effect without a
    // restart, and a set that does not validate leaves the last in force.
    let reload: Option<ops::ReloadHook> = node_identity.clone().map(|identity| {
        let hook: ops::ReloadHook = Arc::new(move || {
            let outcome = identity.reload();
            match &outcome {
                Ok(()) => info!("node credentials and trust reloaded"),
                Err(e) => tracing::error!(%e, "node credentials and trust not reloaded; the last valid ones stay"),
            }
            outcome
        });
        hook
    });
    #[cfg(unix)]
    if let Some(reload) = reload.clone() {
        let mut hangup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
            .map_err(|e| format!("failed to install SIGHUP handler: {e}"))?;
        tokio::spawn(async move {
            while hangup.recv().await.is_some() {
                let reload = Arc::clone(&reload);
                // The outcome is logged by the hook.
                let _ = tokio::task::spawn_blocking(move || reload()).await;
            }
        });
    }
    let version_view: ops::VersionView = {
        let node = Arc::clone(&raft_node);
        Arc::new(move || {
            serde_json::to_string(&node.version_report())
                .unwrap_or_else(|e| format!(r#"{{"error":"version report: {e}"}}"#))
        })
    };
    {
        let (readiness, views) = (readiness.clone(), Arc::clone(&ops_views));
        tokio::spawn(async move {
            if let Err(e) =
                ops::start_ops_server(ops_listener, readiness, version_view, reload, views).await
            {
                tracing::error!("ops server error: {e}");
            }
        });
    }

    // Background integrity scrub. Each node verifies its OWN local
    // storage independently (no leader election — silent bit rot is a
    // per-node, per-disk concern), so this is multi-instance-safe with
    // no shared state. The scan is blocking file I/O, kept off the async
    // runtime via spawn_blocking and throttled per config so it yields to
    // production traffic.
    {
        if scrub_cfg.enabled {
            let scrub_engine = Arc::clone(&engine);
            let interval = scrub_cfg.interval;
            // For WAL-replay repair: the Raft oplog source + the checkpoint
            // base directory.
            let scrub_raft = Arc::clone(&raft_node);
            let scrub_ckpt_dir = checkpoint_dir.clone();
            // Peers to pull a fresh copy from when scrub finds corruption
            // (CE basic replica-fetch repair): the members at repair time,
            // none when standalone. Each node repairs its own corruption
            // independently.
            let repair_installer = Arc::new(coordinode_replicate::SegmentInstaller::new(
                Arc::clone(&engine),
            ));
            // Stagger the first run by node id so a fleet does not scrub
            // in lockstep and saturate I/O cluster-wide at once.
            let jitter = startup_jitter(interval, node_id);
            tokio::spawn(async move {
                tokio::time::sleep(jitter).await;
                let mut ticker = tokio::time::interval(interval);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    ticker.tick().await;
                    let eng = Arc::clone(&scrub_engine);
                    let cfg2 = scrub_cfg.clone();
                    match tokio::task::spawn_blocking(move || {
                        coordinode_storage::scrub::scrub_all(&eng, &cfg2)
                    })
                    .await
                    {
                        Ok(Ok(report)) => {
                            let now = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map(|d| d.as_secs_f64())
                                .unwrap_or(0.0);
                            metrics::gauge!("coordinode_scrub_last_timestamp_seconds").set(now);
                            metrics::gauge!("coordinode_scrub_duration_seconds")
                                .set(report.duration.as_secs_f64());
                            metrics::gauge!("coordinode_scrub_blocks_checked")
                                .set(report.blocks_checked as f64);
                            metrics::counter!("coordinode_scrub_pages_scanned_total")
                                .increment(report.blocks_checked);
                            let mut corrupt = std::collections::HashSet::new();
                            if report.has_errors() {
                                metrics::counter!("coordinode_scrub_errors_total")
                                    .increment(report.errors.len() as u64);
                                for err in &report.errors {
                                    tracing::error!(
                                        tree = %err.tree,
                                        detail = %err.message,
                                        "scrub detected corruption"
                                    );
                                    corrupt.insert(err.tree);
                                }
                            }
                            // A rebuild a crash interrupted left its tree with
                            // an unknown part of its data; the tree scrubs
                            // clean, so only its intent says so.
                            match scrub_engine.pending_rebuilds() {
                                Ok(pending) => {
                                    for id in pending {
                                        tracing::error!(
                                            tree = %id,
                                            "tree rebuild was interrupted"
                                        );
                                        corrupt.insert(id);
                                    }
                                }
                                Err(e) => tracing::warn!(%e, "reading rebuild intents failed"),
                            }
                            if !corrupt.is_empty() {
                                // Basic replica-fetch repair: re-pull each
                                // affected tree from healthy peers over the
                                // swarm transport and re-install it. A
                                // standalone node has no peer to repair from.
                                // Peers serve the same tree, the same
                                // partition of the same namespace, so a
                                // namespace's corruption is repaired from its
                                // own copies and no other.
                                let trees: std::collections::BTreeSet<_> =
                                    corrupt.into_iter().collect();
                                for tree in trees {
                                    // 1) Replica-fetch repair from healthy peers.
                                    let repair_peers =
                                        coordinode_embed::replication::segment_peers(&scrub_raft);
                                    let from_peers = match &repair_peers {
                                        None => None,
                                        Some((links, peers)) => Some(
                                            repair_installer
                                                .repair_tree(
                                                    links,
                                                    peers,
                                                    tree,
                                                    1 << 20,
                                                    coordinode_replicate::PieceEncoding::None,
                                                )
                                                .await,
                                        ),
                                    };
                                    match from_peers {
                                        Some(Ok(bytes)) => {
                                            metrics::counter!("coordinode_scrub_repairs_total")
                                                .increment(1);
                                            tracing::info!(
                                                %tree,
                                                bytes,
                                                "repaired tree from peers"
                                            );
                                            continue;
                                        }
                                        // No reachable replica (or none configured) → fall
                                        // through to WAL-replay repair below.
                                        None
                                        | Some(Err(coordinode_replicate::RepairError::NoSource(
                                            _,
                                        ))) => {}
                                        Some(Err(e)) => {
                                            tracing::warn!(%tree, %e, "tree repair failed");
                                            continue;
                                        }
                                    }

                                    // 2) Rebuild from the latest local checkpoint and
                                    // the Raft log, with the applies paused.
                                    let Some(ckpt) = checkpoint::latest_checkpoint(&scrub_ckpt_dir)
                                    else {
                                        tracing::warn!(
                                            %tree,
                                            "no checkpoint available for WAL-replay repair"
                                        );
                                        continue;
                                    };
                                    let raft = Arc::clone(&scrub_raft);
                                    match tokio::task::spawn_blocking(move || {
                                        raft.rebuild_tree_from_checkpoint(&ckpt, tree)
                                    })
                                    .await
                                    {
                                        Ok(Ok(())) => {
                                            metrics::counter!("coordinode_scrub_wal_repairs_total")
                                                .increment(1);
                                            tracing::info!(
                                                %tree,
                                                "repaired tree by WAL replay from checkpoint"
                                            );
                                        }
                                        Ok(Err(e)) => {
                                            tracing::warn!(%tree, %e, "WAL-replay repair failed")
                                        }
                                        Err(e) => {
                                            tracing::warn!(%tree, %e, "WAL-replay repair task panicked")
                                        }
                                    }
                                }
                            } else {
                                tracing::info!(
                                    blocks = report.blocks_checked,
                                    ssts = report.sst_files_checked,
                                    duration_ms = report.duration.as_millis(),
                                    "background scrub clean"
                                );
                            }
                        }
                        Ok(Err(e)) => tracing::warn!(%e, "background scrub failed"),
                        Err(e) => tracing::warn!(%e, "background scrub task panicked"),
                    }
                }
            });
        }
    }

    // Periodic local checkpoints: the base WAL-replay repair rebuilds a
    // corrupt partition from when no healthy replica can serve it. Per
    // node, no leader election; blocking I/O kept off the runtime.
    {
        if checkpoint_enabled {
            let ckpt_engine = Arc::clone(&engine);
            let interval = std::time::Duration::from_secs(checkpoint_interval_secs.max(1));
            let jitter = startup_jitter(interval, node_id);
            tokio::spawn(async move {
                tokio::time::sleep(jitter).await;
                let mut ticker = tokio::time::interval(interval);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    ticker.tick().await;
                    // A checkpoint copies the store to disk; with the disk
                    // below its reserve it waits for the next tick.
                    if ckpt_engine.space().is_paused() {
                        tracing::warn!(
                            "periodic checkpoint skipped: disk below its free-space reserve"
                        );
                        continue;
                    }
                    let eng = Arc::clone(&ckpt_engine);
                    let dir = checkpoint_dir.clone();
                    let now_secs = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    match tokio::task::spawn_blocking(move || {
                        let path = checkpoint::run_checkpoint_cycle(
                            &eng,
                            &dir,
                            checkpoint_keep,
                            now_secs,
                        )?;
                        // A rebuild from this checkpoint replays the Raft log
                        // from what its trees lack; the log keeps that.
                        let floor =
                            coordinode_storage::engine::core::Deployment::checkpoint_raft_floor(
                                &path,
                            )
                            .map_err(|e| format!("read the checkpoint's raft floor: {e}"))?;
                        eng.set_raft_log_keep_from(floor);
                        Ok::<_, String>(path)
                    })
                    .await
                    {
                        Ok(Ok(path)) => {
                            metrics::counter!("coordinode_checkpoint_total").increment(1);
                            metrics::gauge!("coordinode_checkpoint_last_timestamp_seconds")
                                .set(now_secs as f64);
                            tracing::info!(checkpoint = %path.display(), "checkpoint written");
                        }
                        Ok(Err(e)) => {
                            metrics::counter!("coordinode_checkpoint_failures_total").increment(1);
                            tracing::warn!(%e, "periodic checkpoint failed");
                        }
                        Err(e) => tracing::warn!(%e, "checkpoint task panicked"),
                    }
                }
            });
        }
    }

    // The deployment a node joining this one's is configured with.
    if let Some(deployment) = raft_node.deployment() {
        info!(%deployment, "deployment");
    }
    if let Some(secs) = membership_change_timeout_secs {
        raft_node.set_membership_settle_timeout(std::time::Duration::from_secs(secs));
    }
    if let Some(entries) = join_readiness_lag_entries {
        raft_node.set_join_readiness_lag(entries);
    }
    if let Some(secs) = join_timeout_secs {
        raft_node.set_join_timeout(std::time::Duration::from_secs(secs.get()));
    }

    // A member that joins its group serves its peers before it serves data:
    // the group reaches it on the gRPC port to catch it up, and its clients
    // are served once its namespace has arrived. Until then the port answers
    // nodes only, through a second handle on the bound socket, so the port
    // is held throughout and the full server below takes it over.
    let grpc_listener = match member.database() {
        Some(_) => grpc_listener,
        None => {
            let identity = node_identity
                .as_ref()
                .ok_or("a joining member needs node_identity to serve its peers")?;
            let held = grpc_listener
                .into_std()
                .map_err(|e| format!("the gRPC port: {e}"))?;
            let early = held
                .try_clone()
                .and_then(tokio::net::TcpListener::from_std)
                .map_err(|e| format!("the gRPC port: {e}"))?;
            let held = tokio::net::TcpListener::from_std(held)
                .map_err(|e| format!("the gRPC port: {e}"))?;
            let incoming = coordinode_wire::peer::incoming(
                early,
                identity.context(),
                coordinode_wire::peer::Accept {
                    inbound: coordinode_wire::peer::InboundAuth::NodeOnly,
                    plaintext_clients: false,
                    handshake_timeout: peer_timeouts.handshake,
                    keepalive: peer_timeouts.keepalive,
                },
            )
            .map_err(|e| format!("gRPC port TLS configuration: {e}"))?;
            let mut routes = tonic::service::Routes::builder();
            member.add_inter_node_services(&mut routes, sizes.max_request_bytes);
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
                node_id,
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
            held
        }
    };
    // The database is configured before the member's background work
    // starts, below: an interrupted index build resumes under these settings.
    let database = Arc::clone(
        member
            .database()
            .ok_or("the member serves no database after joining")?,
    );
    {
        let mut database = database.write();
        if let Some(secs) = planner_stats_ttl_secs {
            database.set_stats_ttl(std::time::Duration::from_secs(secs));
        }
        if let Some(ms) = vector_build_wait_ms {
            database.set_vector_build_wait(std::time::Duration::from_millis(ms));
        }
        database.set_auto_advisory(auto_advisory);
        if let Some(mib) = query_memory_limit_mb {
            // Refused at start rather than clamped: an operator who wrote a
            // limit past the ceiling meant something the server cannot honour.
            let bytes = mib
                .checked_mul(1 << 20)
                .ok_or_else(|| format!("query_memory_limit_mb = {mib} does not fit in bytes"))?;
            database
                .set_query_memory_limit(bytes)
                .map_err(|e| format!("query_memory_limit_mb = {mib}: {e}"))?;
        }
        if let Some(bytes) = vector_retired_bytes_budget {
            // A budget past the address space is no bound at all, which is what
            // `usize::MAX` means.
            database.set_vector_retired_bytes_budget(usize::try_from(bytes).unwrap_or(usize::MAX));
        }
        // Before any build resumes: this process takes up interrupted builds only
        // once it leads, below.
        let defaults = database.index_build_config();
        let check_memory = match index_check_memory_mb {
            None => defaults.check_memory,
            // Refused at start rather than clamped, as the query limit is.
            Some(mib) => mib
                .get()
                .checked_mul(1 << 20)
                .ok_or_else(|| format!("index_check_memory_mb = {mib} does not fit in bytes"))?,
        };
        let maintenance_page_bytes = match index_maintenance_page_mb {
            None => defaults.maintenance_page_bytes,
            // Refused at start rather than clamped, as the check memory is.
            Some(mib) => mib.get().checked_mul(1 << 20).ok_or_else(|| {
                format!("index_maintenance_page_mb = {mib} does not fit in bytes")
            })?,
        };
        database.set_index_build_config(coordinode_query::index::IndexBuildConfig {
            max_running: index_build_max_running.map_or(defaults.max_running, |n| n.get()),
            older_transactions_wait: index_build_older_transactions_wait_secs.map_or(
                defaults.older_transactions_wait,
                std::time::Duration::from_secs,
            ),
            unique_admission_read_limit: index_build_unique_read_limit
                .unwrap_or(defaults.unique_admission_read_limit),
            statement_wait: index_build_statement_wait_secs
                .map_or(defaults.statement_wait, std::time::Duration::from_secs),
            check_repair_batch: index_check_repair_batch
                .map_or(defaults.check_repair_batch, |n| n.get()),
            check_memory,
            check_max_repairs: index_check_max_repairs.unwrap_or(defaults.check_max_repairs),
            // Zero turns the periodic check off; reports and requests still
            // check.
            check_interval: match index_check_interval_secs {
                None => defaults.check_interval,
                Some(0) => None,
                Some(secs) => Some(std::time::Duration::from_secs(secs)),
            },
            reconcile_page: index_implication_page.map_or(defaults.reconcile_page, |n| n.get()),
            fold_page: index_fold_page.map_or(defaults.fold_page, |n| n.get()),
            maintenance_page_bytes,
        });
        // What a statement executes under when neither it nor its session names a
        // concern.
        database.set_read_concern(statement_defaults.read_concern);
        database.set_write_concern(statement_defaults.write_concern);
    }

    // Live session registry for operational introspection
    // (SHOW SESSIONS / SHOW TRANSACTIONS). Shared between the session
    // binding (which updates it as sessions open and attach to
    // transactions) and the query engine (which reads a snapshot). The
    // transactions themselves, with their countdowns, are the database's.
    let session_registry = Arc::new(coordinode_session::SessionRegistry::new());

    // Interactive-transaction tunables. Always resolved (the
    // config gate carries the built-in defaults: 30s idle timeout,
    // 256 MiB buffered-write ceiling per open transaction). The member's idle
    // reaper reads the timeout set here at every pass.
    {
        let mut db = database.write();
        db.set_interactive_idle_timeout(std::time::Duration::from_secs(
            interactive_txn_idle_timeout_secs,
        ));
        db.set_max_interactive_txn_bytes(interactive_txn_max_bytes as usize);
        db.set_interactive_timeout_outcome(interactive_txn_timeout_outcome.into());
        db.set_autocommit_retry(
            autocommit_retry_attempts,
            std::time::Duration::from_millis(autocommit_retry_backoff_ms),
        );
        db.set_operation_admission_window(operation_admission_window);
        // AFTER COMMIT trigger dispatch knobs from the config file.
        // The same setter is the runtime `setParameters` seam.
        db.set_trigger_dispatch_config(trigger_dispatch_cfg);
        // Orphan blob collection from the config file; the same setter
        // retunes the running collector.
        db.set_blob_gc_policy(blob_gc_policy);
        // Extension-op handlers registered by a downstream distribution. The
        // planner resolves an op to its handler by name while building the
        // plan, so this costs nothing on the row path. CE registers none and
        // the registry stays empty.
        for (name, handler) in &extensions.query_extensions {
            db.register_extension(name.clone(), Arc::clone(handler));
            info!(extension = %name, "query extension registered");
        }
        // Procedures a downstream distribution adds to the CE catalog. A name
        // clash stops startup: serving a different procedure than the one
        // registered would be worse than not serving.
        for procedure in &extensions.procedures {
            db.register_procedure(Arc::clone(procedure))?;
            info!(procedure = %procedure.signature().name, "procedure registered");
        }
    }

    // Per-shard consumer-retention registry: every change-stream consumer is
    // registered here with its retention policy, over the history this node
    // holds (the Raft log, the MVCC store). The member's database opened it
    // over the group's log and took up the registrations an earlier run
    // recorded; the server registers through that one registry, so a restart
    // finds them again. Its background service lives with the database.
    let consumer_registry = database
        .read()
        .consumer_registry()
        .ok_or("the member's database opened no consumer registry")?;

    // Vector index observability: per-index serving state + freshness lag as
    // Prometheus gauges. The lag needs the engine's current committed HLC,
    // which is only meaningful at sample time, so a scrape samples them.
    let sample_gauges: ops::SampleGauges = {
        let db_metrics = Arc::clone(&database);
        let engine_metrics = Arc::clone(&engine);
        let version_node = Arc::clone(&raft_node);
        let registry_metrics = consumer_registry.clone();
        Arc::new(move || {
            // Log lines dropped because the log writer fell behind.
            metrics::gauge!("coordinode_log_dropped_lines").set(dropped_log_lines.get() as f64);
            // How far each change-stream consumer is behind, sampled per
            // scrape.
            registry::sample_consumer_gauges(&registry_metrics);
            // Where this member stands in consensus, sampled per scrape.
            {
                let raft = &version_node;
                metrics::gauge!("coordinode_raft_term").set(raft.current_term() as f64);
                metrics::gauge!("coordinode_raft_commit_index").set(raft.commit_index() as f64);
                metrics::gauge!("coordinode_raft_applied_index").set(raft.applied_index() as f64);
                let leads = raft.current_leader() == Some(raft.node_id());
                metrics::gauge!("coordinode_raft_leader").set(if leads { 1.0 } else { 0.0 });
            }
            // This member's version, its group's, and whether it is
            // read-only or its group paused: sampled per scrape.
            {
                let report = version_node.version_report();
                metrics::gauge!("coordinode_version_engine_format").set(report.pair.engine as f64);
                metrics::gauge!("coordinode_version_host_epoch").set(report.pair.host_epoch as f64);
                if let Some(group) = report.group_pair {
                    metrics::gauge!("coordinode_version_group_engine_format")
                        .set(group.pair.engine as f64);
                    metrics::gauge!("coordinode_version_group_host_epoch")
                        .set(group.pair.host_epoch as f64);
                }
                metrics::gauge!("coordinode_version_read_only")
                    .set(if report.read_only.is_some() { 1.0 } else { 0.0 });
                metrics::gauge!("coordinode_version_pause_seconds")
                    .set(report.pause_ms.map_or(0.0, |ms| ms as f64 / 1000.0));
            }
            // Orphan blob collection: backlog, what holds it, and what came
            // back, sampled per scrape.
            match db_metrics.read().blob_gc_status() {
                Ok(status) => ops::sample_blob_gc(&status),
                Err(e) => tracing::warn!(error = %e, "blob collection status unavailable"),
            }
            {
                let committed = engine_metrics.snapshot();
                let health = db_metrics.read().vector_index_registry().all_health();
                for (label, property, state) in health {
                    let code = match &state {
                        coordinode_vector::health::IndexHealthState::Ready { .. } => 0.0,
                        coordinode_vector::health::IndexHealthState::Rebuilding { .. } => 1.0,
                        coordinode_vector::health::IndexHealthState::Offline { .. } => 2.0,
                    };
                    metrics::gauge!(
                        "coordinode_vector_index_state",
                        "label" => label.clone(),
                        "property" => property.clone(),
                    )
                    .set(code);
                    // Clamped at zero on purpose: the index may pass
                    // `committed` after it was sampled, which is no lag.
                    let lag = state
                        .indexed_hlc()
                        .map(|h| committed.saturating_sub(h))
                        .unwrap_or(0);
                    metrics::gauge!(
                        "coordinode_vector_index_lag_hlc",
                        "label" => label,
                        "property" => property,
                    )
                    .set(lag as f64);
                }
                // Neighbour-list publication: memory replaced lists still
                // hold for running searches, the age of the oldest of those,
                // contention, and writers held off by the budget.
                let publication = db_metrics
                    .read()
                    .vector_index_registry()
                    .all_publication_stats();
                for (label, property, s) in publication {
                    let gauges: [(&'static str, f64); 5] = [
                        (
                            "coordinode_vector_index_retired_bytes",
                            s.retired_bytes as f64,
                        ),
                        (
                            "coordinode_vector_index_retired_lists",
                            s.retired_lists as f64,
                        ),
                        (
                            "coordinode_vector_index_oldest_operation_seconds",
                            s.oldest_operation.as_secs_f64(),
                        ),
                        (
                            "coordinode_vector_index_retired_nodes",
                            s.retired_nodes as f64,
                        ),
                        ("coordinode_vector_index_free_slots", s.free_slots as f64),
                    ];
                    for (name, value) in gauges {
                        metrics::gauge!(
                            name,
                            "label" => label.clone(),
                            "property" => property.clone(),
                        )
                        .set(value);
                    }
                    // Monotonic since the index was created.
                    let counters: [(&'static str, u64); 3] = [
                        ("coordinode_vector_index_lost_cas_total", s.lost_cas),
                        (
                            "coordinode_vector_index_admission_waits_total",
                            s.admission_waits,
                        ),
                        (
                            "coordinode_vector_index_admission_wait_microseconds_total",
                            s.admission_wait.as_micros() as u64,
                        ),
                    ];
                    for (name, value) in counters {
                        metrics::counter!(
                            name,
                            "label" => label.clone(),
                            "property" => property.clone(),
                        )
                        .absolute(value);
                    }
                }
            }
        })
    };

    let raft_node_shared: Option<Arc<coordinode_raft::cluster::RaftNode>> =
        Some(Arc::clone(&raft_node));

    // The member's background work, now that the database is configured:
    // index definitions brought live as their entries apply, and on the
    // leader the index builds no executor finishes and AFTER COMMIT trigger
    // dispatch, passes at least `trigger_dispatch_interval` apart.
    member.start_background(trigger_dispatch_interval);

    // Each typed call works in the namespace it names, through the database
    // the member serves for it.
    member
        .served_database()
        .set_session_limits(namespace_session_limits);
    let databases = services::namespace::Databases::serving(Arc::clone(member.served_database()));
    let graph_service = services::graph::GraphServiceImpl::serving(databases.clone());
    let schema_service = services::schema::SchemaServiceImpl::serving(databases.clone());
    // One path for every Cypher statement, whichever transport carries it:
    // the unary service and the session share the settings, fence and
    // forwarding; the database records each statement for the advisor.
    let statement_executor = {
        // Over every namespace the member serves: a client session names its
        // namespace, whose session opens beside the member on first use.
        let executor =
            services::statement::StatementExecutor::serving(Arc::clone(member.served_database()))?
                .with_statement_defaults(statement_defaults)
                // The member's slots: its clients' commands and the ones its
                // peers route here run in the same ones.
                .with_command_slots(member.command_slots().clone())
                .with_slow_query_threshold(Some(slow_query_ms.map_or(
                    services::statement::DEFAULT_SLOW_QUERY,
                    std::time::Duration::from_millis,
                )));
        match raft_node_shared {
            Some(ref rn) => executor.with_raft_node(Arc::clone(rn)),
            None => executor,
        }
    };
    let cypher_service =
        services::cypher::CypherServiceImpl::from_executor(statement_executor.clone());
    let vector_service = services::vector::VectorServiceImpl::serving(databases.clone());
    let text_service = services::text::TextServiceImpl::serving(databases.clone());
    let health_service = services::health::HealthServiceImpl;
    // CDC service: tails the Raft log up to the entries this node applied.
    // Empty stream in embedded mode: there is no Raft log. Shared with the
    // session service, whose subscriptions read through it.
    let cdc_service = Arc::new(
        match raft_node_shared {
            Some(ref rn) => services::cdc::ChangeEventServiceImpl::for_raft_node(
                &database.read().engine_shared(),
                Arc::clone(rn),
                consumer_registry,
            )?,
            None => services::cdc::ChangeEventServiceImpl::new(
                0,
                database.read().engine_shared(),
                Vec::new(),
                consumer_registry,
                Arc::new(|| 0),
                None,
            ),
        }
        .with_tuning(cdc_tuning),
    );
    // Let SHOW SESSIONS / SHOW TRANSACTIONS / SHOW CHANGE STREAMS read this
    // node's live sessions and change streams, before anything is served.
    database
        .write()
        .set_operations_view(Arc::new(services::cdc::NodeOperations::new(
            Arc::clone(&session_registry),
            Arc::clone(&cdc_service),
        )));

    // ClusterService: cluster join/leave lifecycle.
    // Available only in cluster mode (requires a RaftNode).
    let cluster_service = raft_node_shared
        .as_ref()
        .map(|rn| services::cluster::ClusterServiceImpl::new(Arc::clone(rn)));

    // BlobService writes through the database, whose commits go through the
    // same log as every other write.
    let blob_service =
        services::blob::BlobServiceImpl::serving(databases).with_node(Arc::clone(&raft_node));

    // What the ops server answers from the database, now that the member
    // serves it: the gauges sampled per scrape, the series that go with what
    // they describe (a columnar table's with its drop, a label's with its
    // last node) and the operator's view of orphan blob collection.
    let owned_series: ops::OwnedSeries = {
        let engine = Arc::clone(&engine);
        Arc::new(move |out: &mut String| {
            engine.table_metrics().render(out);
            engine.node_counts().render(out);
        })
    };
    let blob_gc: ops::BlobGcView = {
        let database = Arc::clone(&database);
        Arc::new(move |request| {
            let db = database.read();
            match request {
                ops::BlobGcRequest::Status => db
                    .blob_gc_status()
                    .map_err(|e| e.to_string())
                    .and_then(|status| serde_json::to_string(&status).map_err(|e| e.to_string())),
                ops::BlobGcRequest::Run { reconcile } => db
                    .run_blob_gc(reconcile)
                    .map_err(|e| e.to_string())
                    .and_then(|pass| serde_json::to_string(&pass).map_err(|e| e.to_string())),
            }
        })
    };
    if ops_views.sample.set(sample_gauges).is_err()
        || ops_views.owned.set(owned_series).is_err()
        || ops_views.blob_gc.set(blob_gc).is_err()
    {
        return Err("the ops server's database views were set twice".into());
    }

    // The embedded REST/JSON proxy (default :7081, configurable via
    // --rest-addr) transcodes HTTP/JSON requests to the gRPC services via
    // their google.api.http annotations. It is configured here and starts
    // serving once the services are registered, below. Compiled only when the
    // `rest-proxy` feature is enabled (default); disable for embedded/mobile
    // builds: --no-default-features --features vector,full-text
    #[cfg(feature = "rest-proxy")]
    let rest_proxy = {
        use structured_proxy::config::{DescriptorSource, ProxyConfig};
        // The config types are #[non_exhaustive]: start from the proxy's
        // defaults and set what CoordiNode wires. Everything not named here
        // keeps the default, including the forwarded headers (authorization,
        // dpop, request id, forwarding and client headers, idempotency key).
        let mut config = ProxyConfig::default();
        config.descriptors = vec![DescriptorSource::Embedded {
            bytes: CLIENT_DESCRIPTOR_SET,
        }];
        config.listen.http = rest_addr.clone();
        config.service.name = "coordinode".into();
        // A REST call names its namespace as a gRPC call does: the header
        // reaches the service it is transcoded to.
        config
            .forwarded_headers
            .push(services::namespace::NAMESPACE_HEADER.to_owned());
        // The proxy would otherwise mount its own /health and /metrics on the
        // REST port, reporting proxy state. CoordiNode publishes those for the
        // database itself on the ops port, where the documented endpoints live.
        config.health.enabled = false;
        config.metrics.enabled = false;
        config
            .validate()
            .map_err(|e| format!("REST proxy config: {e}"))?;
        structured_proxy::ProxyServer::from_config(config)
    };

    // PostgreSQL wire-protocol frontend: opt-in (only when an address is
    // configured), trust authentication. Shares the same database handle
    // as the gRPC/REST services so SQL over the wire sees identical state.
    if let Some(pg_addr) = pg_addr {
        match pg_addr.parse::<SocketAddr>() {
            Ok(pg_sockaddr) => {
                let pg_db =
                    services::namespace::Databases::serving(Arc::clone(member.served_database()));
                // SQL statements run in the member's slots, as every other
                // command does.
                let pg_slots = member.command_slots().clone();
                // The server's statement timeout, read live, for connections
                // that set none.
                let pg_executor = statement_executor.clone();
                tokio::spawn(async move {
                    if let Err(e) = pg::serve(pg_sockaddr, pg_db, pg_slots, pg_executor).await {
                        tracing::error!("PostgreSQL wire server error: {e}");
                    }
                });
            }
            Err(e) => tracing::error!(addr = %pg_addr, "invalid --pg-addr: {e}"),
        }
    }

    info!(
        port = addr.port(),
        node_id,
        mode = %mode,
        "gRPC server listening"
    );

    // Graceful shutdown: wait for SIGTERM (Docker / test harness) or Ctrl+C.
    // When the signal fires, `serve_with_shutdown` stops accepting new
    // connections and waits for in-flight RPCs to complete before returning.
    // The returned future resolves → all Arc<Database> / Arc<RaftNode> drop
    // → StorageEngine::Drop flushes all memtables to SST files.
    #[cfg(unix)]
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| format!("failed to install SIGTERM handler: {e}"))?;

    let shutdown_readiness = readiness.clone();
    let signals = async move {
        #[cfg(unix)]
        tokio::select! {
            _ = sigterm.recv() => {
                info!("SIGTERM received, initiating graceful shutdown");
            }
            _ = tokio::signal::ctrl_c() => {
                info!("Ctrl+C received, initiating graceful shutdown");
            }
        }
        // A Windows console process is asked to stop by a console control
        // event, not a signal: Ctrl+C at a terminal, CTRL_BREAK from a
        // supervisor that started it in its own process group, CTRL_CLOSE
        // when its console goes away (`docker stop` on a Windows container)
        // and CTRL_SHUTDOWN when the system shuts down. Each one gets the
        // same graceful shutdown as SIGTERM.
        #[cfg(windows)]
        {
            use tokio::signal::windows;
            match (
                windows::ctrl_c(),
                windows::ctrl_break(),
                windows::ctrl_close(),
                windows::ctrl_shutdown(),
            ) {
                (Ok(mut c), Ok(mut brk), Ok(mut close), Ok(mut shutdown)) => {
                    let event = tokio::select! {
                        _ = c.recv() => "CTRL_C",
                        _ = brk.recv() => "CTRL_BREAK",
                        _ = close.recv() => "CTRL_CLOSE",
                        _ = shutdown.recv() => "CTRL_SHUTDOWN",
                    };
                    info!(
                        event,
                        "console control event received, initiating graceful shutdown"
                    );
                }
                // Without the handlers the process would still end on these
                // events, only without draining; Ctrl+C alone is what is left.
                _ => {
                    tracing::warn!(
                        "could not install the console control handlers; only Ctrl+C \
                         shuts down gracefully"
                    );
                    if let Err(e) = tokio::signal::ctrl_c().await {
                        tracing::warn!(%e, "Ctrl+C handler failed");
                    }
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            if let Err(e) = tokio::signal::ctrl_c().await {
                tracing::warn!(%e, "Ctrl+C handler failed");
            }
            info!("Ctrl+C received, initiating graceful shutdown");
        }
    };
    let mut fatal_watch = fatal_rx.clone();
    // Set once the stop starts: the drain window counts from it.
    let (stopping_tx, stopping_rx) = tokio::sync::watch::channel(false);
    // Sent on the stop request, and again when the gRPC serving ends on its
    // own: the REST port stops then too, its window counted from that moment.
    let stopping_tx = Arc::new(stopping_tx);
    let stopping_on_signal = Arc::clone(&stopping_tx);
    // The member stops taking work once, on the stop request or when the
    // serving ends otherwise: /ready turns a balancer away, and new commands,
    // from clients or routed by peers, are refused while those running end
    // as they do. The engine closes at the end of this stop, so it starts no
    // compaction either: the stop's flushes share the disk only with the
    // compactions the workers had already taken, and closing waits only for
    // those. Commands already admitted and the log's apply still write.
    let stop_taking_work = {
        let (readiness, slots, engine) = (
            shutdown_readiness,
            member.command_slots().clone(),
            Arc::clone(member.engine()),
        );
        move || {
            readiness.set(false);
            slots.close();
            engine.stop_starting_compactions();
        }
    };
    let stop_taking_work_on_signal = stop_taking_work.clone();
    // The member's consensus stops in a task of its own, started by the stop
    // request or by the serving's end, whichever comes first, and run to its
    // end once: the serving can be cut off at the drain window without
    // cutting off the stop.
    let (stop_consensus, mut consensus_asked) = tokio::sync::watch::channel(false);
    let (consensus_done, consensus_stopped) = tokio::sync::watch::channel(false);
    // The node connections of the shared port, once it accepts them: after
    // the consensus stops they carry nothing this member serves, and the
    // peers, still running, would hold them open through the drain.
    let node_connections: Arc<std::sync::OnceLock<coordinode_wire::peer::NodeConnections>> =
        Arc::default();
    let consensus_stop = {
        let node = Arc::clone(&raft_node);
        let node_connections = Arc::clone(&node_connections);
        tokio::spawn(async move {
            if consensus_asked.wait_for(|asked| *asked).await.is_err() {
                // The sender dropped with the serving: stop then too.
                tracing::debug!("the serving ended without a stop request");
            }
            info!("stopping consensus before closing connections");
            #[cfg(feature = "test-faults")]
            consensus_stop_fault(&node, "start");
            let stopped = node.shutdown().await;
            #[cfg(feature = "test-faults")]
            consensus_stop_fault(&node, "end");
            if let Some(connections) = node_connections.get() {
                connections.close();
            }
            consensus_done.send_replace(true);
            stopped
        })
    };
    let stop_consensus_on_signal = stop_consensus.clone();
    let shutdown = async move {
        tokio::select! {
            () = signals => {}
            () = fatal_reported(&mut fatal_watch) => {
                info!("shutting down after a fatal consensus error");
            }
        }
        stop_taking_work_on_signal();
        stopping_on_signal.send_replace(true);
        // Consensus stops while the server still serves: a leader hands its
        // leadership over through the peers' connections, which only close
        // after this. Waiting for them first would keep a member that no
        // longer takes connections in the group, leading, until they did.
        stop_consensus_on_signal.send_replace(true);
        let mut stopped = consensus_stopped;
        if stopped.wait_for(|done| *done).await.is_err() {
            // The stop task ended without reporting: it is over either way.
            tracing::debug!("the consensus stop task ended");
        }
    };
    let grace = std::time::Duration::from_secs(shutdown_grace_secs.map_or(15, |s| s.get()));

    // Network limits: per-request timeout, per-connection in-flight cap,
    // and HTTP/2 keepalive pings. Each applies only when configured.
    let mut server = Server::builder();
    if let Some(secs) = request_timeout_secs {
        server = server.timeout(std::time::Duration::from_secs(secs));
    }
    if let Some(n) = max_connections {
        server = server.concurrency_limit_per_connection(n);
    }
    if let Some(secs) = http2_keepalive_secs {
        server = server.http2_keepalive_interval(Some(std::time::Duration::from_secs(secs)));
    }
    // TCP keepalive on the standalone listener, as on the shared port, whose
    // own accept loop applies it.
    server = server
        .tcp_keepalive(Some(peer_timeouts.keepalive.idle))
        .tcp_keepalive_interval(Some(peer_timeouts.keepalive.interval));

    // Client TLS. A standalone node serves TLS when a cert+key are
    // configured; the crypto provider was installed above so tonic's rustls
    // config uses it. With require-client-auth, client certificates are
    // verified against the CA (mutual TLS).
    //
    // A node with peers serves one port to clients and nodes alike: it makes
    // the TLS connection itself, presenting the node certificate, and tells a
    // node's connection from a client's by the identity the certificate
    // proves. Clients may connect in plain text unless they must present a
    // certificate; nodes never.
    // The client verifier of a node's port, which its REST port shares.
    #[cfg(feature = "rest-proxy")]
    let mut port_clients = None;
    let shared_port = match node_identity.as_ref() {
        Some(identity) => {
            let clients = client_ca
                .as_ref()
                .map(|ca| ca.verifier(tls_require_client_auth))
                .transpose()?;
            #[cfg(feature = "rest-proxy")]
            {
                port_clients = clients.clone();
            }
            info!(
                client_certificates = clients.is_some(),
                mtls = tls_require_client_auth,
                "gRPC port shared by clients and nodes"
            );
            Some((
                Arc::clone(identity.context()),
                coordinode_wire::peer::Accept {
                    inbound: coordinode_wire::peer::InboundAuth::Shared { clients },
                    plaintext_clients: !tls_require_client_auth,
                    handshake_timeout: peer_timeouts.handshake,
                    keepalive: peer_timeouts.keepalive,
                },
            ))
        }
        None => {
            if let Some(identity) = standalone_identity.as_ref() {
                use tonic::transport::{Certificate, Identity, ServerTlsConfig};
                let mut tls = ServerTlsConfig::new()
                    .identity(Identity::from_pem(&identity.cert_pem, &identity.key_pem));
                if tls_require_client_auth && let Some(ca) = client_ca.as_ref() {
                    tls = tls.client_ca_root(Certificate::from_pem(&ca.pem));
                }
                server = server
                    .tls_config(tls)
                    .map_err(|e| format!("tls config: {e}"))?;
                info!(mtls = tls_require_client_auth, "gRPC TLS enabled");
            }
            None
        }
    };

    // Cap the decoded size of any single request to guard against
    // unbounded-allocation messages. Applied to every service.
    let max_req_bytes = sizes.max_request_bytes;

    // Publish the running server to everything registered on the builder.
    // Placement defaults to the single-shard, single-node strategy; a
    // downstream distribution replaces it via `with_placement`.
    let (routing, topology) = extensions.placement.clone().unwrap_or_else(|| {
        (
            Arc::new(coordinode_cluster::SingleShardRouting::new()),
            Arc::new(coordinode_cluster::SingleNodeTopology::from_storage(
                &storage_config,
            )),
        )
    });
    let ctx = crate::builder::ServerContext::new(
        node_id,
        data_dir.clone(),
        cluster_mode,
        max_req_bytes,
        Arc::clone(&database),
        Arc::clone(&engine),
        Arc::clone(&raft_node),
        Arc::clone(&session_registry),
        routing,
        topology,
        extension_config,
    );

    // Bring the node into a registered non-built-in mode before it accepts
    // traffic. `full` has no handler and nothing runs here.
    if let Some(handler) = extension_mode {
        handler.start(&ctx)?;
        info!(mode = %mode, "serve mode handler started");
    }

    for task in &extensions.background_tasks {
        task.start(&ctx);
    }

    // Services are collected into a `Routes` first, so a downstream
    // distribution can contribute its own before the router is assembled.
    // `Server::add_routes` and `Server::add_service` both end at
    // `Router::new`, so registration order is what it always was.
    let mut routes = tonic::service::Routes::builder();
    routes
        .add_service(
            proto::graph::graph_service_server::GraphServiceServer::new(graph_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::v2::graph::schema_service_server::SchemaServiceServer::new(schema_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::query::cypher_service_server::CypherServiceServer::new(cypher_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::operation::operation_service_server::OperationServiceServer::new(
                services::operation::OperationServiceImpl::new(statement_executor.clone()),
            )
            .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::session::session_service_server::SessionServiceServer::new({
                let svc = services::session::SessionSvc::new(
                    statement_executor.clone(),
                    Arc::clone(&session_registry),
                )
                .with_change_streams(Arc::clone(&cdc_service));
                // In a cluster, a session reports what its node can
                // actually do: whether a leader is reachable, and so
                // whether writes go through. Standalone keeps the
                // always-writable default, which there is the truth.
                match raft_node_shared.as_ref() {
                    Some(raft) => svc.with_cluster(Arc::clone(raft)),
                    None => svc,
                }
            })
            .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::query::vector_service_server::VectorServiceServer::new(vector_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::query::text_service_server::TextServiceServer::new(text_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::health::health_service_server::HealthServiceServer::new(health_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::graph::blob_service_server::BlobServiceServer::new(blob_service)
                .max_decoding_message_size(max_req_bytes),
        )
        .add_service(
            proto::replication::cdc::change_stream_service_server::ChangeStreamServiceServer::from_arc(
                cdc_service,
            )
            .max_decoding_message_size(max_req_bytes),
        );

    // Register ClusterService only in cluster mode (requires Raft node).
    if let Some(cs) = cluster_service {
        routes.add_service(
            proto::admin::cluster::cluster_service_server::ClusterServiceServer::new(cs)
                .max_decoding_message_size(max_req_bytes),
        );
        info!("ClusterService registered — cluster join/leave management available");
    }

    // The services peers call (version handshake, consensus, segment
    // transfer) share the main gRPC port with the client services; each one
    // refuses a caller that is not an admitted node before it reads the
    // message. A standalone member serves none.
    // Every service added below also names its methods here, so the metrics
    // count them by name and any other path as `unknown`.
    let mut routed: Vec<&[u8]> = vec![CLIENT_DESCRIPTOR_SET];
    if member.add_inter_node_services(&mut routes, max_req_bytes) {
        routed.extend([
            coordinode_raft::proto::HANDSHAKE_DESCRIPTOR_SET,
            coordinode_raft::proto::RAFT_DESCRIPTOR_SET,
            coordinode_replicate::transfer::proto::DESCRIPTOR_SET,
        ]);
        info!(node_id, "inter-node services registered on the shared port");
    }
    // Commands peers route here from the clients they serve run on the path
    // this member's own clients take.
    if member.add_command_routing(
        &mut routes,
        Arc::new(services::routing::ServerCommandExecutor::new(
            statement_executor.clone(),
        )),
    ) {
        routed.push(coordinode_raft::proto::ROUTING_DESCRIPTOR_SET);
    }

    // Services contributed by a downstream distribution, added after the
    // built-in ones. CE registers no providers and this loop does nothing.
    for provider in &extensions.grpc_services {
        provider.register(&ctx, &mut routes);
        routed.push(provider.file_descriptor_set());
    }
    let mut routed_methods = Vec::new();
    for set in routed {
        routed_methods.extend(
            grpc::routed_methods(set)
                .map_err(|e| format!("a gRPC service's descriptor set: {e}"))?,
        );
    }

    // NodeInfoLayer: inject x-coordinode-node / x-coordinode-hops /
    // x-coordinode-load response headers on every gRPC response, and on a
    // member that does not lead, the leader to move to.
    let leadership: grpc::LeadershipSource = {
        let node = Arc::clone(&raft_node);
        Arc::new(move || match node.current_leader() {
            Some(id) if id == node.node_id() => grpc::Leadership::Here,
            Some(id) => grpc::Leadership::Elsewhere(id),
            None => grpc::Leadership::Unknown,
        })
    };
    let node_info = grpc::NodeInfoLayer::new(node_id)
        .serving(routed_methods)
        .with_leadership(leadership);
    let mut server = server.layer(node_info.clone());
    let routes = routes.routes();
    #[cfg(feature = "rest-proxy")]
    let rest_routes = routes.clone();
    let router = server.add_routes(routes);

    // The REST port serves the same services in process: the transcoder calls
    // them through the limits the gRPC port applies (the request timeout, the
    // cap on calls in flight, the node's response headers and metrics), and
    // nothing but transcoded HTTP reaches them there. It presents the server
    // identity the gRPC port presents, the node's as its last reload left it,
    // and requires the client certificates that port requires; with no
    // client TLS configured it serves plain HTTP. It serves before the server
    // reports itself ready, and stops with the gRPC port within the drain
    // window both count from the stop.
    #[cfg(feature = "rest-proxy")]
    let rest_serving = {
        // Outermost first: the gate, the timeout's status, the optional
        // timeout over services whose error is already boxed, the optional
        // cap on calls in flight (shared by every REST call, as one channel
        // to the gRPC port shared it), the node layer, the services.
        let upstream = tower::ServiceBuilder::new()
            .layer_fn(rest::TranscodedOnly::new)
            .map_err(rest::timeout_status as fn(tower::BoxError) -> tower::BoxError)
            .option_layer(request_timeout_secs.map(|secs| {
                tower::timeout::TimeoutLayer::new(std::time::Duration::from_secs(secs))
            }))
            .map_err(rest::never as fn(std::convert::Infallible) -> tower::BoxError)
            .option_layer(max_connections.map(tower::limit::ConcurrencyLimitLayer::new))
            .layer(node_info)
            .service(rest_routes.prepare());
        let tls = match (standalone_identity.as_ref(), node_identity.as_ref()) {
            (Some(identity), _) => {
                // The gRPC port asks for client certificates only when it
                // requires them, and so does its REST port.
                let clients = match client_ca.as_ref() {
                    Some(ca) if tls_require_client_auth => Some(ca.verifier(true)?),
                    _ => None,
                };
                Some(
                    coordinode_wire::tls::server_config(
                        identity.chain.clone(),
                        identity.key.clone_key(),
                        clients,
                    )
                    .map_err(|e| format!("REST port TLS: {e}"))?,
                )
            }
            // A node's port admits plaintext clients unless certificates are
            // required, and so does its REST port, verifying them with the
            // very verifier of that port.
            (None, Some(node)) if tls_require_client_auth => Some(
                node.context()
                    .client_server_config(port_clients)
                    .map_err(|e| format!("REST port TLS: {e}"))?,
            ),
            _ => None,
        };
        info!(tls = tls.is_some(), "REST port serving");
        // The drain is the window below, counted from the stop.
        let mut options = structured_proxy::ServeOptions::new().drain_timeout(None);
        if let Some(config) = tls {
            options = options.tls(config);
        }
        let service = rest_proxy
            .service(upstream)
            .map_err(|e| format!("REST proxy: {e}"))?;
        let mut stop = stopping_rx.clone();
        let stopped = async move {
            if stop.wait_for(|stopping| *stopping).await.is_err() {
                tracing::debug!("the stop's sender is gone; the REST port stops");
            }
        };
        tokio::spawn(drain_within(
            structured_proxy::serve_with_shutdown(rest_listener, service, options, stopped),
            stopping_rx.clone(),
            grace,
        ))
    };

    // The listener is bound and every service registered: connections that
    // arrive now are accepted as soon as the server below starts polling.
    tracing::debug!(target: "coordinode::startup", "serving");
    readiness.set(true);
    let served = match shared_port {
        Some((context, accept)) => {
            match coordinode_wire::peer::incoming(grpc_listener, &context, accept) {
                Ok(incoming) => {
                    // Set before serving, which is what starts a stop.
                    if node_connections.set(incoming.node_connections()).is_err() {
                        tracing::error!("the shared port's node connections were set twice");
                    }
                    drain_within(
                        router.serve_with_incoming_shutdown(incoming, shutdown),
                        stopping_rx,
                        grace,
                    )
                    .await
                    .map_err(|e| e.to_string())
                }
                Err(e) => Err(format!("gRPC port TLS configuration: {e}")),
            }
        }
        None => {
            let incoming =
                tonic::transport::server::TcpIncoming::from(grpc_listener).with_nodelay(Some(true));
            drain_within(
                router.serve_with_incoming_shutdown(incoming, shutdown),
                stopping_rx,
                grace,
            )
            .await
            .map_err(|e| e.to_string())
        }
    };
    // However the serving ended, the member stops taking work and leaves
    // consensus (the stop started on the request, or now), and the cleanup
    // below runs before a serving error is returned.
    stop_taking_work();
    // The REST port stops too, whether a stop request or a serving error ended
    // the gRPC port; a request already sent the same value.
    stopping_tx.send_replace(true);
    stop_consensus.send_replace(true);
    // Both ports end before the member closes: the REST port's calls run on
    // it, within the window counted from the stop.
    #[cfg(feature = "rest-proxy")]
    match rest_serving.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::error!(%e, "the REST port failed"),
        Err(e) => tracing::error!(%e, "the REST port task failed"),
    }
    match consensus_stop.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::warn!(%e, "consensus did not stop cleanly"),
        Err(e) => tracing::error!(%e, "the consensus stop task failed"),
    }
    // The member's background work finishes the pass it is in, then the
    // member closes off the async runtime: closing joins its threads.
    member.stop_background().await;
    if let Err(e) = tokio::task::spawn_blocking(move || drop(member)).await {
        tracing::error!(%e, "closing the database failed");
    }
    served?;

    if let Some(fatal) = fatal_rx.borrow().clone() {
        return Err(format!("consensus stopped on a fatal error: {fatal}").into());
    }
    Ok(())
}

/// Run `serving` until it returns, or until `grace` has passed since
/// `stopping` was set, whichever comes first; dropping it then closes the
/// connections still open. A graceful stop waits for every connection to
/// end, and the long-lived ones members hold to each other end only when
/// those members stop: members stopped together would otherwise wait on
/// each other forever.
async fn drain_within<E>(
    serving: impl std::future::Future<Output = Result<(), E>>,
    mut stopping: tokio::sync::watch::Receiver<bool>,
    grace: std::time::Duration,
) -> Result<(), E> {
    let window = async move {
        if stopping.wait_for(|s| *s).await.is_err() {
            // The stop signal can no longer come: serving decides alone.
            std::future::pending::<()>().await;
        }
        tokio::time::sleep(grace).await;
    };
    tokio::select! {
        served = serving => served,
        () = window => {
            tracing::warn!(
                grace_secs = grace.as_secs(),
                "connections still open after the drain window; closing them"
            );
            Ok(())
        }
    }
}

/// Test builds only: `COORDINODE_TEST_CONSENSUS_STOP_MARKS` names a file
/// that gets a line with `mark` each time the member's consensus stop starts
/// and ends, so a test counts the stops; at the start,
/// `COORDINODE_TEST_CONSENSUS_STOP_DELAY_MS` holds the stop that long before
/// the consensus goes down, so a test drives it past the drain window.
#[cfg(feature = "test-faults")]
fn consensus_stop_fault(node: &coordinode_raft::cluster::RaftNode, mark: &str) {
    use std::io::Write;

    if let Some(path) = std::env::var_os("COORDINODE_TEST_CONSENSUS_STOP_MARKS") {
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut marks| writeln!(marks, "{mark}"));
        if let Err(e) = written {
            tracing::error!(%e, "test fault: writing a consensus stop mark");
        }
    }
    if mark == "start"
        && let Some(ms) = std::env::var("COORDINODE_TEST_CONSENSUS_STOP_DELAY_MS")
            .ok()
            .and_then(|ms| ms.parse::<u64>().ok())
    {
        tracing::warn!(ms, "test fault: the consensus stop is held");
        node.before_consensus_stop(tokio::time::sleep(std::time::Duration::from_millis(ms)));
    }
}

/// Resolves once the consensus watcher reports a fatal error; never when the
/// watcher ends without one, which is a normal stop.
async fn fatal_reported(fatal: &mut tokio::sync::watch::Receiver<Option<String>>) {
    if fatal.wait_for(Option::is_some).await.is_err() {
        std::future::pending::<()>().await;
    }
}

#[cfg(feature = "rest-proxy")]
mod rest;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

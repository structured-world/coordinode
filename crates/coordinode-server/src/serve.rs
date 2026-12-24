//! The `serve` subcommand: open storage, join or bootstrap Raft, wire every
//! protocol frontend onto its port and run until a shutdown signal arrives.

use std::net::SocketAddr;
use std::sync::Arc;

use tonic::transport::Server;
use tracing::info;

use crate::config;
use crate::grpc;
use crate::logging;
use crate::ops;
use crate::pg;
use crate::proto;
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

    // Resolve the storage topology: an explicit multi-endpoint list or the
    // single-endpoint `data_dir` desugar.
    let mut storage_config = or_exit(cfg.resolve_storage_config(), "storage endpoints: ");
    let sizes = or_exit(cfg.byte_sizes(), "");

    let scrub_cfg = cfg.scrub_config();
    let checkpoint_dir = cfg.checkpoint_directory();
    let statement_defaults = cfg.statement_defaults();
    let peer_timeouts = cfg.peer_timeouts();
    // Refused at start: a timing that keeps a healthy group electing is not
    // one to run with.
    let election_timing = cfg.election_timing()?;
    check_together(&cfg)?;
    let clustered = !cfg.peers.is_empty();
    let node_identity = credentials::node_identity(clustered, cfg.node_identity.take())?;
    let client_tls = credentials::client_tls(&cfg, node_identity.as_deref())?;
    // Who client sessions act as, chosen by the configuration before any
    // request and checked against the client profile above. A configuration
    // that chooses nothing serves no client: nothing is put in force in its
    // place.
    let client_access = Arc::new(
        crate::client_access::ClientAccess::from_config(
            cfg.client_access,
            &cfg.api_keys,
            client_tls.is_some(),
            client_tls
                .as_ref()
                .is_some_and(coordinode_wire::peer::ClientTls::verifies_clients),
        )
        .map_err(|e| e.to_string())?,
    );
    let extension_config = std::mem::take(&mut cfg.extensions);

    // Every setting is named here, so one added to the configuration does not
    // compile until it is taken up: bound for this function, or `_` with what
    // applies it. The bound ones are borrowed or copied; `cfg` stays whole.
    let config::ServerConfig {
        node_id,
        ref grpc_addr,
        ref rest_addr,
        ref ops_addr,
        ref pg_addr,
        ref data_dir,
        nofile,
        shutdown_grace_secs,
        cdc_batch_size,
        cdc_buffer_bytes,
        slow_query_ms,
        tls_require_client_auth,
        checkpoint_enabled,
        checkpoint_interval_secs,
        checkpoint_keep,
        // Resolved above: the mode, the storage topology, the wire level, the
        // node identity, the client profile and access, the extensions' own.
        mode: _,
        storage: _,
        wire_compression_level: _,
        peers: _,
        node_identity: _,
        tls_cert: _,
        tls_key: _,
        tls_ca: _,
        client_access: _,
        api_keys: _,
        extensions: _,
        // Applied by `limited_server`, and the first two to the REST port.
        request_timeout_secs: _,
        max_connections: _,
        http2_keepalive_secs: _,
        // Converted to bytes above (`sizes`).
        max_request_size_mb: _,
        cache_size_mb: _,
        write_buffer_mb: _,
        maintenance_mb_per_sec: _,
        write_slowdown_mb_per_sec: _,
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
        maintenance_backoff_ms: _,
        compaction_strategy: _,
        vector_locality_depth: _,
        scan_read_ahead_bytes: _,
        blob_block_bytes: _,
        blob_chunk_bytes: _,
        blob_file_dictionary_bytes: _,
        columnar_encoded_from_level: _,
        node_shard: _,
        // Resolved above into `statement_defaults`.
        default_read_concern: _,
        default_read_preference: _,
        default_write_concern: _,
        statement_timeout_ms: _,
        // Resolved above into `election_timing`.
        election_profile: _,
        election_heartbeat_ms: _,
        election_timeout_min_ms: _,
        election_timeout_max_ms: _,
        // Resolved above into `peer_timeouts`.
        peer_connect_timeout_ms: _,
        peer_call_timeout_ms: _,
        peer_handshake_timeout_ms: _,
        tcp_keepalive_idle_secs: _,
        tcp_keepalive_interval_secs: _,
        // Resolved above into `scrub_cfg` and `checkpoint_dir`.
        scrub_enabled: _,
        scrub_interval_secs: _,
        scrub_throttle_ms: _,
        checkpoint_dir: _,
        // Applied by `member::options`.
        advertise_addr: _,
        election_preference: _,
        sole_voter_ready_timeout_secs: _,
        registry_heartbeat_ms: _,
        raft_snapshot_entries: _,
        raft_snapshot_log_bytes: _,
        raft_snapshot_min_interval_secs: _,
        commands_max: _,
        session_commands_max: _,
        waiting_commands_max: _,
        routed_frames_ahead: _,
        routed_row_batch_bytes: _,
        // Applied by `member::apply_membership_limits`.
        membership_change_timeout_secs: _,
        join_readiness_lag_entries: _,
        join_timeout_secs: _,
        // Applied by `database_settings::apply`.
        interactive_txn_idle_timeout_secs: _,
        interactive_txn_max_bytes: _,
        interactive_txn_timeout_outcome: _,
        autocommit_retry_attempts: _,
        autocommit_retry_backoff_ms: _,
        operation_admission_window: _,
        planner_stats_ttl_secs: _,
        auto_advisory: _,
        vector_build_wait_ms: _,
        query_memory_limit_mb: _,
        vector_retired_bytes_budget: _,
        index_build_max_running: _,
        index_build_older_transactions_wait_secs: _,
        index_build_unique_read_limit: _,
        index_build_statement_wait_secs: _,
        index_check_interval_secs: _,
        index_check_repair_batch: _,
        index_check_memory_mb: _,
        index_check_max_repairs: _,
        index_implication_page: _,
        index_fold_page: _,
        index_maintenance_page_mb: _,
        blob_gc_grace_secs: _,
        blob_gc_upload_expiry_secs: _,
        blob_gc_batch: _,
        blob_gc_reconcile_interval_secs: _,
        blob_gc_reconcile_max_contents: _,
        blob_gc_retry_interval_secs: _,
        blob_gc_compact_after_mb: _,
        blob_gc_compact_after_secs: _,
        trigger_max_cascade_depth: _,
        trigger_default_retry_attempts: _,
        trigger_default_backoff_ms: _,
        // Applied where the member's background work and served namespaces
        // are set up, below.
        trigger_dispatch_interval_ms: _,
        namespace_idle_close_secs: _,
        max_open_namespaces: _,
    } = cfg;
    #[cfg(not(feature = "rest-proxy"))]
    let _ = rest_addr;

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
    info!(
        data_dir = %data_dir,
        mode = %mode,
        node_id = node_id,
        cluster = clustered,
        advertise = %member::advertised_address(&cfg),
        "coordinode v{} starting on {addr}",
        env!("CARGO_PKG_VERSION")
    );
    // The start's phases at debug level under one target, so a slow start can
    // be told apart (bind, store, consensus, serving) by enabling just these.
    tracing::debug!(target: "coordinode::startup", "listeners bound");
    #[cfg(feature = "test-faults")]
    test_faults::hold_start().await;

    coordinode_vector::metrics::log_simd_capabilities();

    // All modes use RaftProposalPipeline — unified write path.
    //
    // - Standalone (no --peers): single-node Raft (node_id=1, StubNetwork).
    //   Writes go through Raft → oplog always populated → CDC works in both modes.
    // - Cluster (--peers): multi-node Raft (GrpcNetwork, leader election).
    //   Writes replicated to followers before commit.
    //
    // The member's consensus node provides the follower-read fence,
    // ClusterService administration, and ensures consistent apply ordering via
    // oracle.
    member::apply_sizes(&mut storage_config, &sizes);
    // Surface the page-ECC build/config mismatch: an operator who asked
    // for per-block ECC on a binary built without the feature gets a
    // no-op, not a silent one.
    if cfg.page_ecc_requested() && !cfg!(feature = "page_ecc") {
        tracing::warn!(
            "a storage endpoint requests per-block ECC (page_ecc) but \
             this binary was built without the `page_ecc` feature: the \
             request has no on-disk effect; rebuild with \
             `--features page_ecc` to enable it"
        );
    }
    // The member: the store, its consensus node and the database over the
    // replicated pipeline, assembled by the embedded library the same way an
    // embedding host gets it. Every mode writes through the log.
    let member_options = member::options(
        &cfg,
        election_timing,
        peer_timeouts,
        node_identity.as_deref(),
    )?;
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
    let fatal_rx = stopping::watch_consensus(Arc::clone(&raft_node), readiness.clone());
    #[cfg(all(unix, feature = "test-faults"))]
    test_faults::listen(Arc::clone(&raft_node))?;
    let reload = node_identity.clone().map(credentials::reload_hook);
    #[cfg(unix)]
    if let Some(reload) = reload.clone() {
        credentials::reload_on_hangup(reload)?;
    }
    ops_port::spawn(
        ops_listener,
        readiness.clone(),
        Arc::clone(&raft_node),
        reload,
        Arc::clone(&ops_views),
    );

    // The background integrity scrub, and the repair of what it finds.
    if scrub_cfg.enabled {
        let scrub = maintenance::Scrub::new(
            Arc::clone(&engine),
            Arc::clone(&raft_node),
            checkpoint_dir.clone(),
            scrub_cfg,
        );
        tokio::spawn(scrub.run(node_id));
    }

    // The checkpoints a damaged tree is rebuilt from when no healthy replica
    // can serve it.
    if checkpoint_enabled {
        let checkpoints = maintenance::Checkpoints {
            engine: Arc::clone(&engine),
            dir: checkpoint_dir,
            keep: checkpoint_keep,
            interval: std::time::Duration::from_secs(checkpoint_interval_secs.max(1)),
        };
        tokio::spawn(checkpoints.run(node_id));
    }

    // The deployment a node joining this one's is configured with.
    if let Some(deployment) = raft_node.deployment() {
        info!(%deployment, "deployment");
    }
    member::apply_membership_limits(&raft_node, &cfg);

    // A member that joins its group serves its peers before it serves data;
    // the full server below takes the port over.
    let grpc_listener = match member.database() {
        Some(_) => grpc_listener,
        None => {
            member::serve_peers_until_caught_up(
                &mut member,
                grpc_listener,
                node_identity.as_deref(),
                &peer_timeouts,
                sizes.max_request_bytes,
            )
            .await?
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
        database_settings::apply(&mut database, &cfg, &statement_defaults)?;
        database_settings::register_extensions(&mut database, &extensions)?;
    }

    // Live session registry for operational introspection
    // (SHOW SESSIONS / SHOW TRANSACTIONS). Shared between the session
    // binding (which updates it as sessions open and attach to
    // transactions) and the query engine (which reads a snapshot). The
    // transactions themselves, with their countdowns, are the database's.
    let session_registry = Arc::new(coordinode_session::SessionRegistry::new());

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
    let sample_gauges = gauges::GaugeSources {
        database: Arc::clone(&database),
        engine: Arc::clone(&engine),
        raft: Arc::clone(&raft_node),
        consumers: consumer_registry.clone(),
        dropped_log_lines,
    }
    .into_sampler();

    // The member's background work, now that the database is configured:
    // index definitions brought live as their entries apply, and on the
    // leader the index builds no executor finishes and AFTER COMMIT trigger
    // dispatch, passes at least the configured interval apart.
    member.start_background(cfg.trigger_dispatch_interval());

    // Each typed call works in the namespace it names, through the database
    // the member serves for it.
    member
        .served_database()
        .set_session_limits(cfg.namespace_session_limits());
    let databases = services::namespace::Databases::serving(
        Arc::clone(member.served_database()),
        Arc::clone(&client_access),
    )
    .with_node(Arc::clone(&raft_node));
    // One path for every Cypher statement, whichever transport carries it:
    // the unary service and the session share the settings, fence and
    // forwarding; the database records each statement for the advisor.
    // Over every namespace the member serves: a client session names its
    // namespace, whose session opens beside the member on first use.
    let statement_executor = services::statement::StatementExecutor::serving(
        Arc::clone(member.served_database()),
        Arc::clone(&client_access),
    )?
    .with_statement_defaults(statement_defaults)
    // The member's slots: its clients' commands and the ones its peers route
    // here run in the same ones.
    .with_command_slots(member.command_slots().clone())
    .with_slow_query_threshold(Some(slow_query_ms.map_or(
        services::statement::DEFAULT_SLOW_QUERY,
        std::time::Duration::from_millis,
    )))
    .with_raft_node(Arc::clone(&raft_node));
    let cypher_service =
        services::cypher::CypherServiceImpl::from_executor(statement_executor.clone());
    let graph_service = services::graph::GraphServiceImpl::serving(databases.clone())
        .timed_by(statement_executor.clone());
    // A publication this member does not decide goes to the leader the
    // statement path finds, carried whole.
    let schema_service = services::schema::SchemaServiceImpl::serving(databases.clone())
        .routing_through(statement_executor.clone());
    let vector_service = services::vector::VectorServiceImpl::serving(databases.clone());
    let text_service = services::text::TextServiceImpl::serving(databases.clone());
    let health_service = services::health::HealthServiceImpl;
    // CDC service: tails the Raft log up to the entries this node applied.
    // Shared with the session service, whose subscriptions read through it.
    let cdc_service = Arc::new(
        services::cdc::ChangeEventServiceImpl::for_raft_node(
            &database.read().engine_shared(),
            Arc::clone(&raft_node),
            consumer_registry,
        )?
        .with_tuning(cdc_tuning)
        // Its clients' streams read for the principal they prove.
        .with_client_access(Arc::clone(&client_access)),
    );
    // Let SHOW SESSIONS / SHOW TRANSACTIONS / SHOW CHANGE STREAMS read this
    // node's live sessions and change streams, before anything is served.
    database
        .write()
        .set_operations_view(Arc::new(services::cdc::NodeOperations::new(
            Arc::clone(&session_registry),
            Arc::clone(&cdc_service),
        )));

    // ClusterService: cluster join/leave lifecycle. Its clients act as their
    // credentials prove, as on every service; a member's forwarded
    // decommission is admitted apart.
    let cluster_service = services::cluster::ClusterServiceImpl::new(Arc::clone(&raft_node))
        .with_client_access(Arc::clone(&client_access));

    // BlobService writes through the database, whose commits go through the
    // same log as every other write.
    let blob_service =
        services::blob::BlobServiceImpl::serving(databases).with_node(Arc::clone(&raft_node));

    ops_port::publish_database_views(
        &ops_views,
        sample_gauges,
        Arc::clone(&engine),
        Arc::clone(&database),
    )?;

    // The embedded REST/JSON proxy (default :7081, configurable via
    // --rest-addr). It is configured here and starts serving once the services
    // are registered, below. Compiled only when the `rest-proxy` feature is
    // enabled (default); disable for embedded/mobile builds:
    // --no-default-features --features vector,full-text
    #[cfg(feature = "rest-proxy")]
    let rest_proxy = rest::transcoder(rest_addr)?;

    // PostgreSQL wire-protocol frontend: opt-in, only when an address is
    // configured.
    if let Some(pg_addr) = pg_addr {
        let databases = services::namespace::Databases::serving(
            Arc::clone(member.served_database()),
            Arc::clone(&client_access),
        )
        .with_node(Arc::clone(&raft_node));
        spawn_pg(
            pg_addr,
            databases,
            member.command_slots().clone(),
            statement_executor.clone(),
        );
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
    let stop_requests = stop_request::StopRequests::listen()?;

    // Set once the stop starts: the drain window counts from it.
    let (stopping_tx, stopping_rx) = tokio::sync::watch::channel(false);
    // Sent on the stop request, and again when the gRPC serving ends on its
    // own: the REST port stops then too, its window counted from that moment.
    let stopping_tx = Arc::new(stopping_tx);
    // The member stops taking work once, on the stop request or when the
    // serving ends otherwise: /ready turns a balancer away, and new commands,
    // from clients or routed by peers, are refused while those running end
    // as they do. The engine closes at the end of this stop, so it starts no
    // compaction either: the stop's flushes share the disk only with the
    // compactions the workers had already taken, and closing waits only for
    // those. Commands already admitted and the log's apply still write.
    let stop_taking_work = {
        let (readiness, slots, engine) = (
            readiness.clone(),
            member.command_slots().clone(),
            Arc::clone(member.engine()),
        );
        move || {
            readiness.set(false);
            slots.close();
            engine.stop_starting_compactions();
        }
    };
    // The member's consensus stops in a task of its own, started by the stop
    // request or by the serving's end, whichever comes first, and run to its
    // end once: the serving can be cut off at the drain window without
    // cutting off the stop.
    let (stop_consensus, consensus_asked) = tokio::sync::watch::channel(false);
    let (consensus_done, consensus_stopped) = tokio::sync::watch::channel(false);
    // The node connections of the shared port, once it accepts them.
    let node_connections: Arc<std::sync::OnceLock<coordinode_wire::peer::NodeConnections>> =
        Arc::default();
    let consensus_stop = tokio::spawn(stopping::stop_consensus_when_asked(
        Arc::clone(&raft_node),
        consensus_asked,
        Arc::clone(&node_connections),
        consensus_done,
    ));
    let shutdown = stopping::Shutdown {
        requests: stop_requests,
        fatal: fatal_rx.clone(),
        stop_taking_work: stop_taking_work.clone(),
        stopping: Arc::clone(&stopping_tx),
        stop_consensus: stop_consensus.clone(),
        consensus_stopped,
    }
    .run();
    let grace = std::time::Duration::from_secs(shutdown_grace_secs.map_or(15, |s| s.get()));
    let server = limited_server(&cfg, peer_timeouts.keepalive);

    // Client TLS: one client profile (tls_cert/tls_key, tls_ca,
    // tls_require_client_auth) for the gRPC and REST ports, standalone and
    // clustered alike. A node with peers serves its peers on the same gRPC
    // port under its node identity; each connection's profile is selected
    // from its ClientHello, and neither profile takes anything from the
    // other. Where nodes share the port, a node identity is refused as a
    // client certificate. Without tls_cert clients connect in plain text.
    let client_profile = match client_tls.as_ref() {
        Some(tls) => coordinode_wire::peer::ClientProfile::Tls(tls.clone()),
        None => coordinode_wire::peer::ClientProfile::Plaintext,
    };
    info!(
        tls = client_tls.is_some(),
        client_certificates = client_tls
            .as_ref()
            .is_some_and(coordinode_wire::peer::ClientTls::verifies_clients),
        mtls = tls_require_client_auth,
        peers = node_identity.is_some(),
        "gRPC port client profile"
    );
    // Plain-text clients on a standalone server keep the stock listener;
    // every other port accepts through the profile-selecting listener.
    let shared_port = match (node_identity.as_ref(), &client_profile) {
        (None, coordinode_wire::peer::ClientProfile::Plaintext) => None,
        (identity, _) => Some((
            identity.map(|identity| Arc::clone(identity.context())),
            coordinode_wire::peer::Accept {
                clients: Some(client_profile),
                handshake_timeout: peer_timeouts.handshake,
                keepalive: peer_timeouts.keepalive,
            },
        )),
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
        clustered,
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
    let session_service = services::session::SessionSvc::new(
        statement_executor.clone(),
        Arc::clone(&session_registry),
    )
    .with_change_streams(Arc::clone(&cdc_service))
    // A session reports what its node can actually do: whether a leader is
    // reachable, and so whether writes go through.
    .with_cluster(Arc::clone(&raft_node));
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
            proto::session::session_service_server::SessionServiceServer::new(session_service)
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
        )
        .add_service(
            proto::admin::cluster::cluster_service_server::ClusterServiceServer::new(
                cluster_service,
            )
            .max_decoding_message_size(max_req_bytes),
        );
    info!("ClusterService registered: cluster join/leave management available");

    // The services peers call (version handshake, consensus, segment
    // transfer) share the main gRPC port with the client services; each one
    // refuses a caller that is not an admitted node before it reads the
    // message. A standalone member serves none.
    // Every service added below also names its methods here, so the metrics
    // count them by name and any other path as `unknown`.
    let mut routed: Vec<&[u8]> = vec![CLIENT_DESCRIPTOR_SET];
    // The methods a node connection may reach: the inter-node services this
    // member actually serves, and nothing a client calls (beyond the one
    // forwarded call the profile layer names itself).
    let mut inter_node: Vec<&[u8]> = Vec::new();
    if member.add_inter_node_services(&mut routes, max_req_bytes) {
        inter_node.extend([
            coordinode_raft::proto::HANDSHAKE_DESCRIPTOR_SET,
            coordinode_raft::proto::RAFT_DESCRIPTOR_SET,
            coordinode_replicate::transfer::proto::DESCRIPTOR_SET,
        ]);
        info!(node_id, "inter-node services registered on the shared port");
    }
    // Commands peers route here from the clients they serve run on the path
    // this member's own clients take, for whom this member's own client
    // access admits: a peer whose choice differs never brings full trust in.
    if member.add_command_routing(
        &mut routes,
        Arc::new(services::routing::ServerCommandExecutor::new(
            statement_executor.clone(),
        )),
        client_access.routed_actors(),
    ) {
        inter_node.push(coordinode_raft::proto::ROUTING_DESCRIPTOR_SET);
    }
    let node_methods = methods_of(&inter_node)
        .map_err(|e| format!("an inter-node service's descriptor set: {e}"))?;
    routed.extend(inter_node);

    // Services contributed by a downstream distribution, added after the
    // built-in ones. CE registers no providers and this loop does nothing.
    for provider in &extensions.grpc_services {
        provider.register(&ctx, &mut routes);
        routed.push(provider.file_descriptor_set());
    }
    let routed_methods =
        methods_of(&routed).map_err(|e| format!("a gRPC service's descriptor set: {e}"))?;

    // NodeInfoLayer: inject x-coordinode-node / x-coordinode-hops /
    // x-coordinode-load response headers on every gRPC response, and on a
    // member that does not lead, the leader to move to.
    let node_info = grpc::NodeInfoLayer::new(node_id)
        .serving(routed_methods)
        .with_leadership(leadership_of(Arc::clone(&raft_node)));
    // A later layer wraps the earlier ones: a node connection's call outside
    // the inter-node methods is refused before any service sees it.
    let mut server = server
        .layer(node_info.clone())
        .layer(grpc::ConnectionProfileLayer::new(node_methods));
    let routes = routes.routes();
    #[cfg(feature = "rest-proxy")]
    let rest_routes = routes.clone();
    let router = server.add_routes(routes);

    // The REST port serves the same services in process: the transcoder calls
    // them through the limits the gRPC port applies (the request timeout, the
    // cap on calls in flight, the node's response headers and metrics), and
    // nothing but transcoded HTTP reaches them there. It serves only the
    // client profile: the certificate the gRPC port shows clients, never the
    // node identity, and the client certificates that port requires; with no
    // client TLS configured it serves plain HTTP. It serves before the server
    // reports itself ready, and stops with the gRPC port within the drain
    // window both count from the stop.
    #[cfg(feature = "rest-proxy")]
    let rest_serving = rest::RestPort {
        listener: rest_listener,
        proxy: rest_proxy,
        routes: rest_routes,
        node_info,
        request_timeout_secs: cfg.request_timeout_secs,
        max_connections: cfg.max_connections,
        // The client profile of the gRPC port, with the very client
        // verifier, offering HTTP/1.1 beside HTTP/2.
        tls: client_tls.map(|tls| tls.http_config().clone()),
        stopping: stopping_rx.clone(),
        grace,
    }
    .spawn()?;

    // The listener is bound and every service registered: connections that
    // arrive now are accepted as soon as the server below starts polling.
    tracing::debug!(target: "coordinode::startup", "serving");
    readiness.set(true);
    let served = match shared_port {
        Some((context, accept)) => {
            match coordinode_wire::peer::incoming(grpc_listener, context.as_ref(), accept) {
                Ok(incoming) => {
                    // Set before serving, which is what starts a stop.
                    stopping::hold_node_connections(&node_connections, incoming.node_connections());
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

/// `result`, or the end of the process with exit code 1 when a setting is
/// refused: the refusal, after `context`, goes to stderr, as logging has not
/// started yet.
fn or_exit<T, E: std::fmt::Display>(result: Result<T, E>, context: &str) -> T {
    match result {
        Ok(value) => value,
        Err(e) => {
            eprintln!("error: {context}{e}");
            std::process::exit(1);
        }
    }
}

/// Check the settings no single setting's parser can: those that need each
/// other. They are checked here because either may come from the config file.
///
/// # Errors
///
/// `tls_require_client_auth` is set without the CA it verifies against. A
/// node id that needs peers and has none ends the process.
fn check_together(cfg: &config::ServerConfig) -> Result<(), String> {
    // A node id above 1 only makes sense as a member of a multi-node cluster.
    if cfg.node_id > 1 && cfg.peers.is_empty() {
        eprintln!(
            "error: node_id={} requires peers. \
                     Single-node deployments always use node-id=1.",
            cfg.node_id
        );
        std::process::exit(1);
    }
    if cfg.tls_require_client_auth && cfg.tls_ca.is_none() {
        return Err("tls_require_client_auth requires tls_ca".to_owned());
    }
    Ok(())
}

/// A server under the configured network limits: per-request timeout,
/// per-connection in-flight cap and HTTP/2 keepalive pings, each only when
/// configured. TCP keepalive applies to the standalone listener as to the
/// shared port, whose own accept loop applies it.
fn limited_server(
    cfg: &config::ServerConfig,
    keepalive: coordinode_wire::peer::Keepalive,
) -> Server {
    let mut server = Server::builder();
    if let Some(secs) = cfg.request_timeout_secs {
        server = server.timeout(std::time::Duration::from_secs(secs));
    }
    if let Some(n) = cfg.max_connections {
        server = server.concurrency_limit_per_connection(n);
    }
    if let Some(secs) = cfg.http2_keepalive_secs {
        server = server.http2_keepalive_interval(Some(std::time::Duration::from_secs(secs)));
    }
    server
        .tcp_keepalive(Some(keepalive.idle))
        .tcp_keepalive_interval(Some(keepalive.interval))
}

/// Start the PostgreSQL wire-protocol frontend on `addr`: trust
/// authentication, over the namespaces the gRPC and REST services serve, so
/// SQL over the wire sees identical state. Its statements run in the member's
/// `slots`, as every other command does, and connections that set no
/// statement timeout read the server's live from `executor`. An address that
/// does not parse or bind is logged and stops nothing else.
fn spawn_pg(
    addr: &str,
    databases: services::namespace::Databases,
    slots: coordinode_embed::replication::routing::CommandSlots,
    executor: services::statement::StatementExecutor,
) {
    let sockaddr = match addr.parse::<SocketAddr>() {
        Ok(sockaddr) => sockaddr,
        Err(e) => {
            tracing::error!(addr = %addr, "invalid --pg-addr: {e}");
            return;
        }
    };
    tokio::spawn(async move {
        if let Err(e) = pg::serve(sockaddr, databases, slots, executor).await {
            tracing::error!("PostgreSQL wire server error: {e}");
        }
    });
}

/// The methods the services of these encoded descriptor sets route.
fn methods_of(descriptor_sets: &[&[u8]]) -> Result<Vec<String>, prost::DecodeError> {
    let mut methods = Vec::new();
    for set in descriptor_sets {
        methods.extend(grpc::routed_methods(set)?);
    }
    Ok(methods)
}

/// Where the group's leader is, as `node` sees it at each call.
fn leadership_of(node: Arc<coordinode_raft::cluster::RaftNode>) -> grpc::LeadershipSource {
    Arc::new(move || match node.current_leader() {
        Some(id) if id == node.node_id() => grpc::Leadership::Here,
        Some(id) => grpc::Leadership::Elsewhere(id),
        None => grpc::Leadership::Unknown,
    })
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

/// Resolves once the consensus watcher reports a fatal error; never when the
/// watcher ends without one, which is a normal stop.
async fn fatal_reported(fatal: &mut tokio::sync::watch::Receiver<Option<String>>) {
    if fatal.wait_for(Option::is_some).await.is_err() {
        std::future::pending::<()>().await;
    }
}

mod credentials;
mod database_settings;
mod gauges;
mod maintenance;
mod member;
mod ops_port;
#[cfg(feature = "rest-proxy")]
mod rest;
mod stop_request;
mod stopping;
#[cfg(feature = "test-faults")]
mod test_faults;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

//! CoordiNode server library.
//!
//! The `coordinode` binary is a thin wrapper over this crate: it parses argv
//! and hands the resulting [`cli::Command`] to [`run`]. Everything else lives
//! here, so an enterprise distribution can link the same serving stack and
//! extend it through [`ServerBuilder`] instead of forking the binary.
//!
//! # Cluster-ready notes
//! - gRPC server is stateless: all state in CoordiNode storage.
//! - In CE 3-node HA: each node runs identical gRPC server.
//! - Inter-node communication uses the same :7080 port (distributed mode).

/// Unit tests only: the system allocator, its allocations attributed to
/// groups so a test counts what a piece of work held at once
/// (`coordinode_test_fixtures::alloc_peak`).
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

pub mod proto {
    pub mod common {
        tonic::include_proto!("coordinode.v1.common");
    }
    pub mod graph {
        tonic::include_proto!("coordinode.v1.graph");
    }
    pub mod query {
        tonic::include_proto!("coordinode.v1.query");
    }
    pub mod session {
        tonic::include_proto!("coordinode.v1.session");
    }
    pub mod operation {
        tonic::include_proto!("coordinode.v1.operation");
    }
    pub mod health {
        tonic::include_proto!("coordinode.v1.health");
    }
    pub mod replication {
        pub mod cdc {
            tonic::include_proto!("coordinode.v1.replication");
        }
        // Every replication type at this level, so generated code for other
        // proto packages that import coordinode.v1.replication resolves it via
        // `super::replication::TypeName`, a type added to the package included.
        pub use cdc::*;
    }
    pub mod admin {
        pub mod cluster {
            tonic::include_proto!("coordinode.v1.admin");
        }
    }
    // Generated v2 code names the v1 types it imports by their package path
    // (`super::super::v1::common::PropertyValue`).
    pub mod v1 {
        pub use super::common;
        pub use super::operation;
        pub use super::query;
        pub use super::replication;
    }
    pub mod v2 {
        pub mod graph {
            tonic::include_proto!("coordinode.v2.graph");
        }
    }
}

mod admin;
mod builder;
mod checkpoint;
pub mod cli;
pub mod config;
mod grpc;
mod healthcheck;
mod logging;
mod metrics_catalog;
mod node_identity;
mod ops;
mod pg;
mod registry;
mod serve;
/// The gRPC services this binary serves.
///
/// Public so an integration test can stand a service up on a port and drive it
/// the way a client does. Nothing here is a stable API for other crates: the
/// binary is the product, and no crate may depend on it.
pub mod services;
mod writer;

use admin::{admin_node_decommission, admin_node_join, admin_open_engine, admin_storage_config};
use tracing::info;

pub use builder::{
    BackgroundTask, GrpcServiceProvider, ServeModeHandler, ServerBuilder, ServerContext,
};

/// Version of the server this binary is built from.
///
/// A distribution that wraps the server reports this number as its own: the
/// wrapper ships the same release with more of it enabled, so there is one
/// version to name in a support request, not two to reconcile.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Execute a parsed CLI command with an unextended server.
///
/// This is the whole of the `coordinode` binary's behaviour; `main` only
/// parses argv and calls here. To extend the server first, build a
/// [`ServerBuilder`] and call [`ServerBuilder::run`] instead.
pub async fn run(command: cli::Command) -> Result<(), Box<dyn std::error::Error>> {
    run_with(ServerBuilder::new(), command).await
}

/// Execute a parsed CLI command against an assembled [`ServerBuilder`].
///
/// Only `serve` consults the registrations; every other subcommand is
/// self-contained and ignores them.
pub(crate) async fn run_with(
    extensions: ServerBuilder,
    command: cli::Command,
) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        cli::Command::Version => {
            println!("coordinode v{}", env!("CARGO_PKG_VERSION"));
        }

        cli::Command::Healthcheck {
            config_path,
            ops_addr,
            timeout_ms,
        } => {
            let ops_addr = healthcheck::ops_addr(ops_addr, config_path.as_deref())?;
            healthcheck::probe_ready(&ops_addr, std::time::Duration::from_millis(timeout_ms))?;
        }

        cli::Command::Verify {
            data_dir,
            config_path,
            deep,
        } => {
            let _log = logging::init_logging();
            info!(data_dir = %data_dir, deep = deep, "verifying storage integrity");

            let config = admin_storage_config(config_path.as_deref(), &data_dir)?;
            let engine = admin_open_engine(&config)?;
            let disk = engine.disk_space()?;
            info!(disk_bytes = disk, "storage opened successfully");

            if deep {
                info!("deep verification: scrubbing all on-disk blocks...");
                // Full-speed scrub (operator-invoked, not a background pass):
                // verify every block's checksum across every tree of every
                // namespace.
                let report = coordinode_storage::scrub::scrub_all(
                    &engine,
                    &coordinode_storage::scrub::ScrubConfig::default(),
                )?;
                info!(
                    blocks_checked = report.blocks_checked,
                    sst_files_checked = report.sst_files_checked,
                    errors = report.errors.len(),
                    duration_ms = report.duration.as_millis(),
                    "deep verification complete"
                );
                if report.has_errors() {
                    for err in &report.errors {
                        tracing::error!(
                            tree = %err.tree,
                            detail = %err.message,
                            "corruption detected"
                        );
                    }
                    return Err(format!(
                        "deep verification found {} corrupt block(s)",
                        report.errors.len()
                    )
                    .into());
                }
            }

            info!("verification complete");
        }

        cli::Command::Checkpoint {
            data_dir,
            config_path,
            output,
        } => {
            let _log = logging::init_logging();
            info!(data_dir = %data_dir, output = %output, "creating checkpoint");

            let config = admin_storage_config(config_path.as_deref(), &data_dir)?;
            let engine = admin_open_engine(&config)?;
            let output_dir = std::path::Path::new(&output);
            let summary = engine
                .create_checkpoint(output_dir)
                .map_err(|e| format!("checkpoint failed: {e}"))?;
            // Rebind the checkpoint to one directory, so `serve --data` opens
            // it whatever endpoint layout it came from.
            drop(
                coordinode_storage::engine::core::StorageEngine::open_checkpoint(output_dir)
                    .map_err(|e| format!("open the checkpoint: {e}"))?,
            );
            info!(
                partitions = summary.partitions,
                copied_bytes = summary.total_bytes,
                oplog_bytes = summary.oplog_bytes,
                max_seqno = summary.max_seqno,
                output = %output,
                "checkpoint complete"
            );
        }

        cli::Command::Compact {
            data_dir,
            config_path,
        } => {
            let _log = logging::init_logging();
            info!(data_dir = %data_dir, "compacting database");

            let config = admin_storage_config(config_path.as_deref(), &data_dir)?;
            let engine = admin_open_engine(&config)?;
            for &part in coordinode_storage::engine::partition::Partition::all() {
                engine
                    .force_compaction(part)
                    .map_err(|e| format!("compaction failed for {part:?}: {e}"))?;
                info!(partition = ?part, "partition compacted");
            }
            info!(data_dir = %data_dir, "compaction complete");
        }

        cli::Command::AdminRaftReset {
            data_dir,
            config_path,
            apply,
            backup,
        } => {
            let _log = logging::init_logging();
            let config = admin_storage_config(config_path.as_deref(), &data_dir)?;
            let engine = admin_open_engine(&config)?;
            let survey = coordinode_raft::storage::offline_reset::survey(&engine)?;
            println!("member:    {:?}", survey.member);
            println!(
                "voters:    {:?} (applied from {:?})",
                survey.voters, survey.membership_at
            );
            println!("vote:      {:?}", survey.vote);
            println!("committed: {:?}", survey.committed);
            println!("purged:    {:?}", survey.purged);
            println!("catch_up:  {:?}", survey.catch_up);
            println!("applied:   {:?}", survey.applied);
            for segment in &survey.segments {
                let first = segment.entries.first();
                let last = segment.entries.last();
                // Holes inside one segment: an index not one past the last.
                let holes = segment
                    .entries
                    .windows(2)
                    .filter(|w| w[1].0 != w[0].0 + 1)
                    .count();
                println!(
                    "segment {} set_aside={} entries={} first={first:?} last={last:?} holes={holes} \
                     memberships={:?} blanks={:?}",
                    segment.path.display(),
                    segment.set_aside,
                    segment.entries.len(),
                    segment.memberships,
                    segment.blanks,
                );
            }
            for (index, ts, key, value) in &survey.record_history {
                // HLC: wall-clock milliseconds in the upper 48 bits.
                println!("journal {index} wall_ms={} {key} = {value}", ts >> 16);
            }
            if apply {
                return Err(format!(
                    "applying a reset is not available yet (backup {backup:?} untouched)"
                )
                .into());
            }
        }

        cli::Command::Serve {
            config_path,
            overrides,
        } => {
            serve::serve(extensions, config_path, overrides).await?;
        }

        cli::Command::Backup {
            data_dir,
            config_path,
            output,
            format,
            namespace,
        } => {
            admin::run_backup(data_dir, config_path, output, format, namespace)?;
        }

        cli::Command::Restore {
            data_dir,
            config_path,
            input,
            format,
            namespace,
            only_labels,
            force,
        } => {
            admin::run_restore(
                data_dir,
                config_path,
                input,
                format,
                namespace,
                only_labels,
                force,
            )?;
        }

        cli::Command::AdminNodeJoin {
            cluster_addr,
            node_id,
            node_addr,
            node_identity,
            pre_seeded,
            follow,
        } => {
            admin_node_join(
                cluster_addr,
                node_id,
                node_addr,
                node_identity,
                pre_seeded,
                follow,
            )
            .await?;
        }

        cli::Command::AdminNodeDecommission {
            cluster_addr,
            node_id,
            pruning,
            force,
            skip_confirmation,
        } => {
            admin_node_decommission(cluster_addr, node_id, pruning, force, skip_confirmation)
                .await?;
        }
        cli::Command::AdminNodeReplace {
            cluster_addr,
            old_node_id,
            new_node_id,
            node_addr,
            node_identity,
        } => {
            admin::admin_node_replace(
                cluster_addr,
                old_node_id,
                new_node_id,
                node_addr,
                node_identity,
            )
            .await?;
        }
    }

    Ok(())
}

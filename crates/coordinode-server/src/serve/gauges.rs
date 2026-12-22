//! The gauges whose value is only meaningful when sampled: a scrape of the
//! ops port sets them right before it renders `/metrics`.

use std::sync::Arc;

use coordinode_embed::Database;
use coordinode_raft::cluster::RaftNode;
use coordinode_replicate::ShardConsumerRegistry;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_vector::health::IndexHealthState;
use coordinode_vector::hnsw::PublicationSnapshot;
use parking_lot::RwLock;

use crate::{logging, ops, registry};

/// What the sampled gauges are read from.
pub(super) struct GaugeSources {
    pub(super) database: Arc<RwLock<Database>>,
    pub(super) engine: Arc<StorageEngine>,
    pub(super) raft: Arc<RaftNode>,
    pub(super) consumers: ShardConsumerRegistry,
    pub(super) dropped_log_lines: logging::DroppedLines,
}

impl GaugeSources {
    /// The sampler a scrape runs.
    pub(super) fn into_sampler(self) -> ops::SampleGauges {
        Arc::new(move || self.sample())
    }

    fn sample(&self) {
        // Log lines dropped because the log writer fell behind.
        metrics::gauge!("coordinode_log_dropped_lines").set(self.dropped_log_lines.get() as f64);
        // How far each change-stream consumer is behind.
        registry::sample_consumer_gauges(&self.consumers);
        self.sample_consensus();
        self.sample_versions();
        // Orphan blob collection: backlog, what holds it, and what came back.
        match self.database.read().blob_gc_status() {
            Ok(status) => ops::sample_blob_gc(&status),
            Err(e) => tracing::warn!(error = %e, "blob collection status unavailable"),
        }
        self.sample_vector_indexes();
    }

    /// Where this member stands in consensus.
    fn sample_consensus(&self) {
        let raft = &self.raft;
        metrics::gauge!("coordinode_raft_term").set(raft.current_term() as f64);
        metrics::gauge!("coordinode_raft_commit_index").set(raft.commit_index() as f64);
        metrics::gauge!("coordinode_raft_applied_index").set(raft.applied_index() as f64);
        let leads = raft.current_leader() == Some(raft.node_id());
        metrics::gauge!("coordinode_raft_leader").set(if leads { 1.0 } else { 0.0 });
    }

    /// This member's version, its group's, and whether it is read-only or its
    /// group paused.
    fn sample_versions(&self) {
        let report = self.raft.version_report();
        metrics::gauge!("coordinode_version_engine_format").set(report.pair.engine as f64);
        metrics::gauge!("coordinode_version_host_epoch").set(report.pair.host_epoch as f64);
        if let Some(group) = report.group_pair {
            metrics::gauge!("coordinode_version_group_engine_format").set(group.pair.engine as f64);
            metrics::gauge!("coordinode_version_group_host_epoch")
                .set(group.pair.host_epoch as f64);
        }
        metrics::gauge!("coordinode_version_read_only").set(if report.read_only.is_some() {
            1.0
        } else {
            0.0
        });
        metrics::gauge!("coordinode_version_pause_seconds")
            .set(report.pause_ms.map_or(0.0, |ms| ms as f64 / 1000.0));
    }

    /// Each vector index's serving state and how far it is behind the
    /// engine's committed position, which is read here: it means something
    /// only at sample time.
    fn sample_vector_indexes(&self) {
        let committed = self.engine.snapshot();
        let health = self.database.read().vector_index_registry().all_health();
        for (label, property, state) in health {
            sample_health(label, property, &state, committed);
        }
        let publication = self
            .database
            .read()
            .vector_index_registry()
            .all_publication_stats();
        for (label, property, stats) in publication {
            sample_publication(&label, &property, &stats);
        }
    }
}

fn sample_health(label: String, property: String, state: &IndexHealthState, committed: u64) {
    let code = match state {
        IndexHealthState::Ready { .. } => 0.0,
        IndexHealthState::Rebuilding { .. } => 1.0,
        IndexHealthState::Offline { .. } => 2.0,
    };
    metrics::gauge!(
        "coordinode_vector_index_state",
        "label" => label.clone(),
        "property" => property.clone(),
    )
    .set(code);
    // Clamped at zero on purpose: the index may pass `committed` after it was
    // sampled, which is no lag.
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

/// Neighbour-list publication: memory replaced lists still hold for running
/// searches, the age of the oldest of those, contention, and writers held off
/// by the budget.
fn sample_publication(label: &str, property: &str, s: &PublicationSnapshot) {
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
            "label" => label.to_owned(),
            "property" => property.to_owned(),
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
            "label" => label.to_owned(),
            "property" => property.to_owned(),
        )
        .absolute(value);
    }
}

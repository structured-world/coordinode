//! What the configuration and a downstream distribution set on the member's
//! database, before its background work starts.

use std::sync::Arc;
use std::time::Duration;

use coordinode_embed::Database;
use coordinode_query::index::IndexBuildConfig;
use tracing::info;

use crate::builder::ServerBuilder;
use crate::config::{ServerConfig, StatementDefaults};

/// Why `mib` MiB of the setting `key` is refused. Such a size stops the start
/// rather than being clamped: an operator who wrote it meant something the
/// server cannot honour.
fn past_the_address_space(key: &str, mib: impl std::fmt::Display) -> String {
    format!("{key} = {mib} does not fit in bytes")
}

/// Apply the configured settings to `database`. Each setter is also what
/// retunes the running database.
///
/// # Errors
///
/// A setting names a value the database cannot honour.
pub(super) fn apply(
    database: &mut Database,
    cfg: &ServerConfig,
    statement_defaults: &StatementDefaults,
) -> Result<(), String> {
    if let Some(secs) = cfg.planner_stats_ttl_secs {
        database.set_stats_ttl(Duration::from_secs(secs));
    }
    if let Some(ms) = cfg.vector_build_wait_ms {
        database.set_vector_build_wait(Duration::from_millis(ms));
    }
    database.set_auto_advisory(cfg.auto_advisory);
    if let Some(mib) = cfg.query_memory_limit_mb {
        // A limit past the ceiling is refused too, not clamped.
        let bytes = mib
            .checked_mul(1 << 20)
            .ok_or_else(|| past_the_address_space("query_memory_limit_mb", mib))?;
        database
            .set_query_memory_limit(bytes)
            .map_err(|e| format!("query_memory_limit_mb = {mib}: {e}"))?;
    }
    if let Some(bytes) = cfg.vector_retired_bytes_budget {
        // A budget past the address space is no bound at all, which is what
        // `usize::MAX` means.
        database.set_vector_retired_bytes_budget(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    // Before any build resumes: this process takes up interrupted builds only
    // once it leads, after this.
    let builds = index_builds(cfg, &database.index_build_config())?;
    database.set_index_build_config(builds);
    // What a statement executes under when neither it nor its session names a
    // concern.
    database.set_read_concern(statement_defaults.read_concern);
    database.set_write_concern(statement_defaults.write_concern);
    apply_transactions(database, cfg);
    database.set_trigger_dispatch_config(cfg.trigger_dispatch_config());
    database.set_blob_gc_policy(cfg.blob_gc_policy());
    Ok(())
}

/// The index build and check settings: the configured ones over `defaults`.
fn index_builds(
    cfg: &ServerConfig,
    defaults: &IndexBuildConfig,
) -> Result<IndexBuildConfig, String> {
    let check_memory = match cfg.index_check_memory_mb {
        None => defaults.check_memory,
        Some(mib) => mib
            .get()
            .checked_mul(1 << 20)
            .ok_or_else(|| past_the_address_space("index_check_memory_mb", mib))?,
    };
    let maintenance_page_bytes = match cfg.index_maintenance_page_mb {
        None => defaults.maintenance_page_bytes,
        Some(mib) => mib
            .get()
            .checked_mul(1 << 20)
            .ok_or_else(|| past_the_address_space("index_maintenance_page_mb", mib))?,
    };
    Ok(IndexBuildConfig {
        max_running: cfg
            .index_build_max_running
            .map_or(defaults.max_running, |n| n.get()),
        older_transactions_wait: cfg
            .index_build_older_transactions_wait_secs
            .map_or(defaults.older_transactions_wait, Duration::from_secs),
        unique_admission_read_limit: cfg
            .index_build_unique_read_limit
            .unwrap_or(defaults.unique_admission_read_limit),
        statement_wait: cfg
            .index_build_statement_wait_secs
            .map_or(defaults.statement_wait, Duration::from_secs),
        check_repair_batch: cfg
            .index_check_repair_batch
            .map_or(defaults.check_repair_batch, |n| n.get()),
        check_memory,
        check_max_repairs: cfg
            .index_check_max_repairs
            .unwrap_or(defaults.check_max_repairs),
        // Zero turns the periodic check off; reports and requests still
        // check.
        check_interval: match cfg.index_check_interval_secs {
            None => defaults.check_interval,
            Some(0) => None,
            Some(secs) => Some(Duration::from_secs(secs)),
        },
        reconcile_page: cfg
            .index_implication_page
            .map_or(defaults.reconcile_page, |n| n.get()),
        fold_page: cfg.index_fold_page.map_or(defaults.fold_page, |n| n.get()),
        maintenance_page_bytes,
    })
}

/// The bounds of interactive transactions, whose idle reaper reads the
/// timeout set here at every pass, and of repeated auto-commit statements.
fn apply_transactions(database: &mut Database, cfg: &ServerConfig) {
    database
        .set_interactive_idle_timeout(Duration::from_secs(cfg.interactive_txn_idle_timeout_secs));
    database.set_max_interactive_txn_bytes(cfg.interactive_txn_max_bytes as usize);
    database.set_interactive_timeout_outcome(cfg.interactive_txn_timeout_outcome.into());
    database.set_autocommit_retry(
        cfg.autocommit_retry_attempts,
        Duration::from_millis(cfg.autocommit_retry_backoff_ms),
    );
    database.set_operation_admission_window(cfg.operation_admission_window);
}

/// Register what a downstream distribution adds to the database: extension-op
/// handlers, which the planner resolves by name while building a plan, so
/// they cost nothing on the row path, and procedures. The stock server
/// registers neither.
///
/// # Errors
///
/// A procedure's name is taken: serving a different procedure than the one
/// registered would be worse than not serving.
pub(super) fn register_extensions(
    database: &mut Database,
    extensions: &ServerBuilder,
) -> Result<(), Box<dyn std::error::Error>> {
    for (name, handler) in &extensions.query_extensions {
        database.register_extension(name.clone(), Arc::clone(handler));
        info!(extension = %name, "query extension registered");
    }
    for procedure in &extensions.procedures {
        database.register_procedure(Arc::clone(procedure))?;
        info!(procedure = %procedure.signature().name, "procedure registered");
    }
    Ok(())
}

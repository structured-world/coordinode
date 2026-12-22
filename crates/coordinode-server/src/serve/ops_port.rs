//! What the ops port answers from the member and its database.

use std::sync::Arc;

use coordinode_embed::Database;
use coordinode_raft::cluster::RaftNode;
use coordinode_storage::engine::core::StorageEngine;
use parking_lot::RwLock;
use tokio::net::TcpListener;

use crate::ops;

/// Serve the ops port on `listener` until the process ends. What it answers
/// from the database comes from `views`, once they are published.
pub(super) fn spawn(
    listener: TcpListener,
    readiness: ops::Readiness,
    node: Arc<RaftNode>,
    reload: Option<ops::ReloadHook>,
    views: Arc<ops::DatabaseViews>,
) {
    let version = version_view(node);
    tokio::spawn(async move {
        if let Err(e) = ops::start_ops_server(listener, readiness, version, reload, views).await {
            tracing::error!("ops server error: {e}");
        }
    });
}

/// The member's version report as JSON.
fn version_view(node: Arc<RaftNode>) -> ops::VersionView {
    Arc::new(move || {
        serde_json::to_string(&node.version_report())
            .unwrap_or_else(|e| format!(r#"{{"error":"version report: {e}"}}"#))
    })
}

/// Give the ops server its answers from the database, now that the member
/// serves it: the gauges `sample` sets per scrape, the series that go with
/// what they describe (a columnar table's with its drop, a label's with its
/// last node) and the operator's view of orphan blob collection.
///
/// # Errors
///
/// The views were already set.
pub(super) fn publish_database_views(
    views: &ops::DatabaseViews,
    sample: ops::SampleGauges,
    engine: Arc<StorageEngine>,
    database: Arc<RwLock<Database>>,
) -> Result<(), String> {
    let owned_series: ops::OwnedSeries = Arc::new(move |out: &mut String| {
        engine.table_metrics().render(out);
        engine.node_counts().render(out);
    });
    let blob_gc: ops::BlobGcView = Arc::new(move |request| answer_blob_gc(&database, request));
    if views.sample.set(sample).is_err()
        || views.owned.set(owned_series).is_err()
        || views.blob_gc.set(blob_gc).is_err()
    {
        return Err("the ops server's database views were set twice".to_owned());
    }
    Ok(())
}

fn answer_blob_gc(
    database: &RwLock<Database>,
    request: ops::BlobGcRequest,
) -> Result<String, String> {
    let db = database.read();
    match request {
        ops::BlobGcRequest::Status => {
            let status = db.blob_gc_status().map_err(|e| e.to_string())?;
            serde_json::to_string(&status).map_err(|e| e.to_string())
        }
        ops::BlobGcRequest::Run { reconcile } => {
            let pass = db.run_blob_gc(reconcile).map_err(|e| e.to_string())?;
            serde_json::to_string(&pass).map_err(|e| e.to_string())
        }
    }
}

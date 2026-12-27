//! Brings a member's B-tree, vector and text indexes in line with the index
//! definitions as their entries apply: a replica's copy of a leader's
//! CREATE / DROP INDEX, and on a single member the definitions the log
//! replays after the database opened.

use std::sync::{Arc, Weak};

use coordinode_modality::IndexBuildRecord;
use coordinode_storage::engine::applied::{AppliedEvent, AppliedStop};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use parking_lot::RwLock;

use crate::Database;

/// Queue of applied Schema events the follower may fall behind on; a full
/// queue arrives as "replaced" and costs one refresh, never a missed one.
const QUEUE: usize = 1024;

/// The follower thread, stopped and joined when dropped.
pub(super) struct IndexDefinitionFollower {
    stop: AppliedStop,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl IndexDefinitionFollower {
    /// Follow `engine`'s applied Schema entries for `database`. Woken only by
    /// an entry that writes an index definition (or replaces the partition),
    /// so an ordinary write costs nothing here.
    pub(super) fn spawn(engine: &Arc<StorageEngine>, database: Weak<RwLock<Database>>) -> Self {
        // Changes only: a rise of the closed bound writes no definition.
        let applied = engine.subscribe_applied_changes(Partition::Schema, QUEUE);
        let stop = applied.stopper();
        // A definition applied after the database loaded its catalog and
        // before the subscription above raised no event this follower sees;
        // every later one arrives as an event. The B-tree definitions writers
        // bind to are brought in line here, before the caller hands the
        // database out, so its first write binds to the version in force.
        // The vector and text indexes, whose rebuild may be long, follow in
        // the thread.
        if let Some(db) = database.upgrade()
            && let Err(e) = db.read().refresh_btree_indexes()
        {
            tracing::warn!(%e, "B-tree index refresh failed");
        }
        // Reached without the database's lock: a commit waiting for a build
        // holds it, and a writer queued behind that commit would keep this
        // thread from waking it.
        let vectors = database
            .upgrade()
            .map(|db| db.read().vector_index_registry_weak())
            .unwrap_or_default();
        let thread = std::thread::Builder::new()
            .name("index-def-follower".to_string())
            .spawn(move || {
                match database.upgrade() {
                    Some(db) => refresh_rebuilt_indexes(&db.read()),
                    None => return,
                }
                // Asleep until a Schema entry applies; `None` once stopped.
                while let Some(first) = applied.next(None) {
                    let mut event = Some(first);
                    let mut definitions_changed = false;
                    let mut builds_changed = false;
                    while let Some(current) = event {
                        match current {
                            AppliedEvent::Keys { keys, .. } => {
                                definitions_changed |=
                                    keys.iter().any(|k| k.starts_with(b"schema:idx:"));
                                builds_changed |=
                                    keys.iter().any(|k| k.starts_with(IndexBuildRecord::PREFIX));
                            }
                            // A command or a replaced partition: which keys
                            // changed is not known.
                            AppliedEvent::Replaced => definitions_changed = true,
                        }
                        event = applied.try_next();
                    }
                    // A first vector here may wait for the outcome of a build
                    // another member ran, or for its index to go: the catalog
                    // says either now.
                    if (definitions_changed || builds_changed)
                        && let Some(vectors) = vectors.upgrade()
                    {
                        vectors.held_changes().changed();
                    }
                    if !definitions_changed {
                        continue;
                    }
                    let Some(db) = database.upgrade() else {
                        break;
                    };
                    refresh_index_definitions(&db.read());
                }
            })
            .map_err(|e| tracing::error!(%e, "could not start the index definition follower"))
            .ok();
        Self { stop, thread }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

impl Drop for IndexDefinitionFollower {
    fn drop(&mut self) {
        self.stop.stop();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the index definition follower panicked");
        }
    }
}

/// Register, rebuild or drop this member's indexes to match the stored
/// definitions.
fn refresh_index_definitions(db: &Database) {
    refresh_rebuilt_indexes(db);
    // B-tree definitions another member created or dropped: their entries
    // arrive in the log, the definitions tell this member to maintain and use
    // them.
    if let Err(e) = db.refresh_btree_indexes() {
        tracing::warn!(%e, "B-tree index refresh failed");
    }
}

/// Bring the vector and text indexes, which this member builds itself, in
/// line with the stored definitions.
fn refresh_rebuilt_indexes(db: &Database) {
    // Register + local HNSW rebuild (the graph itself is never replicated).
    match db.refresh_vector_indexes() {
        Ok(0) => {}
        Ok(n) => tracing::info!(n, "vector indexes brought live from apply"),
        Err(e) => tracing::warn!(%e, "vector index refresh failed"),
    }
    // Text index definitions another member created or dropped: registered
    // and rebuilt from the store here; the text worker keeps them current
    // from then on.
    match db.refresh_text_indexes() {
        Ok(0) => {}
        Ok(n) => tracing::info!(n, "text indexes brought in line from apply"),
        Err(e) => tracing::warn!(%e, "text index refresh failed"),
    }
}

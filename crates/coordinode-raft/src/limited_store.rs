//! A store under a hard limit whose room a test takes and gives back.

use std::path::Path;
use std::sync::Arc;

use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::footprint::FileCharge;

pub(crate) const LIMIT: u64 = 64 << 20;

/// Have the members' own log printed, each line with its time: what a test
/// that fails was at, whether the wait for room had ended and how long each
/// step of the install took.
pub(crate) fn log_steps() {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing_subscriber::fmt()
            .with_env_filter("coordinode_raft=debug,coordinode_storage=debug,openraft=off")
            .with_test_writer()
            .init();
    });
}

/// The configuration of a store at `path` under [`LIMIT`].
pub(crate) fn limited_config(path: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![
        EndpointConfig::new("default", path, Media::Hdd, Durability::Durable, Tier::Warm)
            .with_hard_limit_bytes(LIMIT),
    ])
}

/// A store under [`LIMIT`] whose log seals a segment every `per_segment`
/// entries.
pub(crate) fn limited_engine(per_segment: u32) -> (tempfile::TempDir, Arc<StorageEngine>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = limited_config(dir.path());
    config.oplog_segment_max_entries = per_segment;
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    (dir, engine)
}

/// Take all the room the store has left: the charge of the file `scratch`
/// holds it until [`give_room_back`].
pub(crate) fn take_all_room(engine: &StorageEngine, scratch: &Path) -> Arc<FileCharge> {
    let footprints = engine.footprints();
    let footprint = footprints.get("default").expect("a limit");
    let taken = footprints.file(scratch).expect("a charge");
    // Growth also leaves the next open its room: halve what is asked until
    // not even one block is given.
    let mut ask = footprint.enforced_limit();
    while ask >= 4096 {
        if taken.grow_to(taken.bytes() + ask).is_err() {
            ask /= 2;
        }
    }
    taken
}

pub(crate) fn give_room_back(engine: &StorageEngine, scratch: &Path, taken: Arc<FileCharge>) {
    engine.footprints().removed(scratch);
    drop(taken);
}

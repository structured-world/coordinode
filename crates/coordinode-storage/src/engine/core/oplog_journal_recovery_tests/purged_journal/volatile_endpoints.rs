//! A volatile endpoint beside a durable one: losing it loses no data, whatever
//! place it has in the configuration, and no table is left on it as its only
//! copy.

use std::path::{Path, PathBuf};

use coordinode_core::txn::proposal::{Mutation, PartitionId, in_namespace};
use coordinode_core::txn::write_concern::Journal;
use lsm_tree::AbstractTree as _;
use lsm_tree::fs::{Fault, FaultOp, FaultRule};

use super::super::{PowerRig, recovery_files};
use super::records_rebuild::checkpoint;
use super::{PURGES, Store, config_of, lose};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::partition::Partition;
use crate::engine::rebuild::Rebuild;
use crate::engine::scope::TreeId;
use crate::error::StorageError;

/// A volatile cache first, then the disk that keeps the data.
fn cache_first(rig: &PowerRig) -> StorageConfig {
    let mut config = config_of(rig);
    let root = config.endpoints[0].path.clone();
    config.endpoints = vec![
        EndpointConfig::new(
            "cache",
            root.join("cache"),
            Media::Nvme,
            Durability::Volatile,
            Tier::HotCache,
        ),
        EndpointConfig::new(
            "disk",
            root.join("disk"),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        ),
    ];
    config
}

/// The device behind the first endpoint is gone, with all that lay on it.
fn lose_the_cache(config: &StorageConfig) {
    let cache = &config.endpoints[0].path;
    if cache.exists() {
        lose(config, cache);
    }
}

/// Every file under `dir`, by path and contents.
fn files_under(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("list") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                let bytes = std::fs::read(&path).expect("read");
                files.push((path, bytes));
            }
        }
    }
    files.sort();
    files
}

/// The cache is lost behind a purge of the journal, so nothing is left to
/// write again what lay on it alone: the store opens with the namespace under
/// the id it had, its schema and its rows. Bug prevented: the catalog and the
/// trees' manifests lay on the first endpoint, volatile as it was.
#[test]
fn a_store_outlives_the_loss_of_a_volatile_first_endpoint() {
    const SCHEMA: &[u8] = b"schema:probe";
    for purge in PURGES {
        let case = format!("{purge:?}");
        let rig = PowerRig::new();
        let config = cache_first(&rig);
        let store = Store::open(&config, &case);
        let (busy, kept) = (store.create("busy"), store.create("kept"));
        store.write(kept, &["a"]);
        let schema = Mutation::Put {
            partition: PartitionId::Schema,
            key: SCHEMA.to_vec(),
            value: b"declared".to_vec(),
        };
        store
            .deployment
            .engine(kept)
            .expect("bind")
            .commit_logged(
                &in_namespace(kept, [schema]),
                store.oracle.next().as_raw(),
                Journal::Journal,
            )
            .expect("commit the schema record");
        store.purge_all_so_far(purge, busy, "first");
        rig.cut(store.deployment);
        lose_the_cache(&config);

        let store = Store::open(&config, &case);
        let found = store.deployment.namespace_id("kept");
        assert!(
            matches!(&found, Ok(id) if *id == kept),
            "{case}: {found:?}, was {kept}"
        );
        store.assert_holds(kept, &["a"], &case);
        store.assert_holds(busy, &["first-0", "first-1", "first-2", "first-3"], &case);
        let engine = store.deployment.engine(kept).expect("bind");
        let declared = engine.get(Partition::Schema, SCHEMA).expect("read");
        assert_eq!(declared.as_deref(), Some(&b"declared"[..]), "{case}");
        drop(engine);
        rig.cut(store.deployment);
    }
}

/// A rebuild of the nodes is cut short after it cleared their tree, and the
/// cache is lost with the power. The rebuild is still owed at the next open,
/// before anything restores the rows, and the checkpoint it is made from is
/// there: it gives back every row, and nothing is owed any more. Bug
/// prevented: the record of the unfinished rebuild lay on the volatile
/// endpoint, and the cleared tree would be taken for whole. The clear itself
/// is ordered before what follows it, and only a sync of the device makes it
/// outlive the power: without one the tree may come back as it was, no less
/// owed.
#[test]
fn an_interrupted_rebuild_stays_owed_when_a_volatile_first_endpoint_is_lost() {
    let cases = PURGES.map(|purge| [(purge, true), (purge, false)]);
    for (purge, synced) in cases.into_iter().flatten() {
        let case = format!("{purge:?}, the clear synced {synced}");
        let rig = PowerRig::new();
        let config = cache_first(&rig);
        let store = Store::open(&config, &case);
        let (busy, kept) = (store.create("busy"), store.create("kept"));
        store.write(kept, &["a"]);
        store.purge_all_so_far(purge, busy, "first");
        let base = checkpoint(&store, config.data_dir(), 0);
        store.write(kept, &["b"]);

        let nodes = TreeId::namespace(kept, Partition::Node);
        let engine = store.deployment.engine(kept).expect("bind");
        let floor = engine.checkpoint_replay_floor(&base).expect("floor");
        let since = engine
            .oplog_read_since(floor)
            .expect("read the journal")
            .expect("a journal");
        // The clear changes the manifest and removes tables; the rebuilt rows
        // then find no table to be written to.
        let tables = nodes.dir().join("tables").display().to_string();
        for op in [FaultOp::Open, FaultOp::Write, FaultOp::SyncAll] {
            rig.faults.arm(
                FaultRule::new(op, Fault::Error(lsm_tree::io::ErrorKind::Other))
                    .on_path(tables.clone()),
            );
        }
        let failed = engine.repair_partition_from_checkpoint(&base, &since, Partition::Node);
        assert!(failed.is_err(), "{case}: {failed:?}");
        let owed = store.deployment.pending_rebuilds().expect("intents");
        assert_eq!(owed, [nodes], "{case}: owed after the failure");
        let tables_of = |tree: &lsm_tree::AnyTree| tree.current_version().iter_tables().count();
        let tree = engine.tree(Partition::Node).expect("the nodes");
        assert_eq!(tables_of(tree), 0, "{case}: failed before the clear");
        if synced {
            tree.sync_devices().expect("sync the clear");
        }
        drop(engine);
        // The faults stand until the power is gone: a background flush would
        // write the rows left in memory to a table.
        rig.cut(store.deployment);
        lose_the_cache(&config);

        let store = Store::open(&config, &case);
        let owed = store.deployment.pending_rebuilds().expect("intents");
        assert_eq!(owed, [nodes], "{case}: owed after the loss");
        let refused = store.deployment.refuse_owed_rebuild();
        assert!(
            matches!(&refused, Err(StorageError::RebuildOwed { .. })),
            "{case}: {refused:?}"
        );
        let engine = store.deployment.engine(kept).expect("bind");
        if synced {
            let left = tables_of(engine.tree(Partition::Node).expect("the nodes"));
            assert_eq!(left, 0, "{case}: the clear was lost");
        }

        let since = engine
            .oplog_read_since(floor)
            .expect("read the journal")
            .expect("a journal");
        let rebuilt = engine
            .repair_partition_from_checkpoint(&base, &since, Partition::Node)
            .expect("rebuild");
        assert!(
            matches!(rebuilt, Rebuild::Rebuilt { .. }),
            "{case}: {rebuilt:?}"
        );
        let owed = store.deployment.pending_rebuilds().expect("intents");
        assert_eq!(owed, [], "{case}: owed after the rebuild");
        drop(engine);
        store.assert_holds(kept, &["a", "b"], &case);
        rig.cut(store.deployment);

        let store = Store::open(&config, &case);
        store.assert_holds(kept, &["a", "b"], &case);
        rig.cut(store.deployment);
    }
}

/// The format marker lies on the disk that keeps the data and is read there: a
/// store another release wrote is refused by its format, with no file of it
/// changed, and opens again under its own.
#[test]
fn the_format_is_read_where_the_data_is_kept() {
    let rig = PowerRig::new();
    let config = cache_first(&rig);
    let store = Store::open(&config, "create");
    let kept = store.create("kept");
    store.write(kept, &["a"]);
    rig.cut(store.deployment);

    let disk = &config.endpoints[1].path;
    let marker = disk.join(crate::format::MARKER_FILE);
    let own = std::fs::read(&marker).expect("the marker is on the disk");
    let runs = coordinode_core::version::engine_format_version();
    std::fs::write(&marker, format!("{}\n", runs + 1)).expect("another release's marker");
    let before = files_under(disk);
    for open in 0..2 {
        let refused = Store::try_open(&config).err();
        assert!(
            matches!(
                &refused,
                Some(StorageError::UnsupportedFormat { found, path, .. })
                    if *found == runs + 1 && *path == disk.display().to_string()
            ),
            "open {open}: {refused:?}"
        );
        assert!(
            files_under(disk) == before,
            "open {open}: the store changed"
        );
    }

    std::fs::write(&marker, own).expect("its own marker back");
    let store = Store::open(&config, "its own format");
    store.assert_holds(kept, &["a"], "its own format");
    rig.cut(store.deployment);
}

/// The endpoint that keeps the store stops being the primary one, because it
/// is declared volatile or because another is listed before it, and the one
/// that takes its place is empty. The open is refused twice, naming where the
/// store is, with no file of it changed and nothing made in the empty
/// directory, and the store opens with its rows under the endpoints it had.
/// The same holds for a store without a format marker, as releases wrote one
/// whose first endpoint was volatile: it is told by the tree of its records.
/// Bug prevented: the empty directory was taken for a new store and an empty
/// database was served beside the data.
#[test]
fn no_new_store_is_made_beside_the_one_another_endpoint_keeps() {
    for (case, durability) in [
        ("declared volatile", Durability::Volatile),
        ("listed second", Durability::Durable),
    ] {
        for marked in [true, false] {
            let case = format!("{case}, marked {marked}");
            let rig = PowerRig::new();
            let mut config = config_of(&rig);
            let root = config.endpoints[0].path.clone();
            let endpoint = |id: &str, durability| {
                EndpointConfig::new(id, root.join(id), Media::Hdd, durability, Tier::Warm)
            };
            config.endpoints = vec![endpoint("old", Durability::Durable)];
            let store = Store::open(&config, &case);
            let kept = store.create("kept");
            store.write(kept, &["a"]);
            rig.cut(store.deployment);
            let (old, new) = (root.join("old"), root.join("new"));
            let marker = old.join(crate::format::MARKER_FILE);
            let written = std::fs::read(&marker).expect("the marker");
            if !marked {
                std::fs::remove_file(&marker).expect("a store without a marker");
            }

            let mut moved = config.clone();
            moved.endpoints = vec![
                endpoint("new", Durability::Durable),
                endpoint("old", durability),
            ];
            let before = files_under(&old);
            for open in 0..2 {
                let refused = Store::try_open(&moved).err();
                assert!(
                    matches!(
                        &refused,
                        Some(StorageError::PrimaryMoved { path, found, holds, .. })
                            if *path == new.display().to_string()
                                && *found == old.display().to_string()
                                && holds.starts_with("the format marker") == marked
                    ),
                    "{case}, open {open}: {refused:?}"
                );
                assert!(files_under(&old) == before, "{case}, open {open}: changed");
                assert!(files_under(&new).is_empty(), "{case}, open {open}: made");
            }

            std::fs::write(&marker, &written).expect("the marker as it was");
            let store = Store::open(&config, &case);
            store.assert_holds(kept, &["a"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// An endpoint that holds the first levels of the trees is declared volatile
/// while the store is stopped. The store is refused, naming the endpoint, with
/// its journal, its marker and the tables there as they were, and opens with
/// every row once the endpoint is declared as it was. Bug prevented: the
/// stored routes were taken by the endpoint's id alone, and new tables went on
/// landing where losing them is allowed.
#[test]
fn a_store_with_tables_on_an_endpoint_declared_volatile_since_is_refused() {
    let rig = PowerRig::new();
    let mut config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let endpoint = |id: &str, tier| {
        EndpointConfig::new(id, root.join(id), Media::Hdd, Durability::Durable, tier)
    };
    config.endpoints = vec![endpoint("slow", Tier::Warm), endpoint("fast", Tier::Hot)];
    let store = Store::open(&config, "create");
    let kept = store.create("kept");
    store.write(kept, &["a"]);
    store.deployment.persist().expect("persist");
    store.write(kept, &["b"]);
    rig.cut(store.deployment);
    let fast = config.endpoints[1].path.clone();
    let nodes = fast
        .join(TreeId::namespace(kept, Partition::Node).dir())
        .join("tables");
    let holds_rows = files_under(&nodes)
        .iter()
        .any(|(_, bytes)| !bytes.is_empty());
    assert!(holds_rows, "no table of the nodes on the fast endpoint");

    let mut redeclared = config.clone();
    redeclared.endpoints[1].durability = Durability::Volatile;
    let before = (recovery_files(&config), files_under(&fast));
    for open in 0..2 {
        let refused = Store::try_open(&redeclared).err();
        assert!(
            matches!(
                &refused,
                Some(StorageError::Io(reason))
                    if reason.contains("\"fast\"") && reason.contains("volatile")
            ),
            "open {open}: {refused:?}"
        );
        let after = (recovery_files(&config), files_under(&fast));
        assert!(after == before, "open {open}: the store changed");
    }

    let store = Store::open(&config, "declared as it was");
    store.assert_holds(kept, &["a", "b"], "declared as it was");
    rig.cut(store.deployment);
}

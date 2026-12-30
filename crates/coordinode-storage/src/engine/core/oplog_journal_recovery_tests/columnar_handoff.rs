//! A store with columnar rows opened in turn by a build with columnar support,
//! one without it, and the first again. No one build can show it, so each step
//! is a test of its own, left out of an ordinary run and started in order by
//! `scripts/columnar-handoff.sh` over one directory.

use std::path::PathBuf;
use std::sync::Arc;

use coordinode_core::txn::timestamp::TimestampOracle;

use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::Deployment;
use crate::engine::scope::{NamespaceId, STORE_NAMESPACE};

/// The directory the steps share.
const DIR: &str = "COORDINODE_COLUMNAR_HANDOFF_DIR";
#[cfg(feature = "columnar")]
const TABLE: &str = "t@1";
const PURGES: [&str; 2] = ["expired", "reclaimed"];

fn config(purge: &str) -> StorageConfig {
    let root = std::env::var_os(DIR).expect("run by scripts/columnar-handoff.sh");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        PathBuf::from(root).join(purge),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.oplog_segment_max_entries = 2;
    config.oplog_retention_secs = 1;
    config
}

fn open(config: &StorageConfig) -> (Arc<Deployment>, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let deployment = Deployment::open_embedded(config, Arc::clone(&oracle)).expect("open");
    (deployment, oracle)
}

const OWN: NamespaceId = STORE_NAMESPACE;

/// One row in the table's file, one more in the journal alone: the process
/// ends as a crash ends it.
#[cfg(feature = "columnar")]
#[test]
#[ignore = "a step of scripts/columnar-handoff.sh"]
fn step_1_leaves_a_row_in_the_journal_alone() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_core::txn::proposal::{Mutation, in_namespace};
    use coordinode_core::txn::write_concern::Journal;

    use super::{PowerRig, purged_journal::copy_dir};

    for purge in PURGES {
        let target = config(purge).endpoints[0].path.clone();
        let rig = PowerRig::new();
        let mut config = rig.config();
        config.oplog_segment_max_entries = 2;
        let (deployment, oracle) = open(&config);
        // A new store: its namespace is made by the first use.
        let engine = deployment.single_store().expect("bind");
        assert_eq!(engine.namespace(), OWN);
        engine
            .columnar_insert(
                TABLE,
                b"a".to_vec(),
                b"in a file".to_vec(),
                oracle.next().as_raw(),
            )
            .expect("insert");
        deployment.persist().expect("persist");
        let row = Mutation::TableRow {
            tree: TABLE.into(),
            label: LabelId::new(1).expect("a label id"),
            key: b"b".to_vec(),
            value: b"journalled".to_vec(),
        };
        engine
            .commit_logged(
                &in_namespace(OWN, [row]),
                oracle.next().as_raw(),
                Journal::Journal,
            )
            .expect("commit");
        drop(engine);
        rig.kill(deployment);
        copy_dir(&config.endpoints[0].path, &target);
    }
}

/// The other build works on the store, purges its journal, and closes it.
#[cfg(not(feature = "columnar"))]
#[test]
#[ignore = "a step of scripts/columnar-handoff.sh"]
fn step_2_purges_without_columnar_support() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId, in_namespace};
    use coordinode_core::txn::write_concern::Journal;

    for purge in PURGES {
        let (deployment, oracle) = open(&config(purge));
        let engine = deployment.engine(OWN).expect("bind");
        for key in [b"k0", b"k1", b"k2", b"k3"] {
            let put = Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: b"x".to_vec(),
            };
            engine
                .commit_logged(
                    &in_namespace(OWN, [put]),
                    oracle.next().as_raw(),
                    Journal::Journal,
                )
                .expect("commit");
        }
        if purge == "expired" {
            deployment
                .oplog_purge_expired(4_000_000_000, u64::MAX)
                .expect("purge");
        } else {
            deployment.reclaim_journal().expect("reclaim");
        }
    }
}

/// Both rows are there again, on two opens.
#[cfg(feature = "columnar")]
#[test]
#[ignore = "a step of scripts/columnar-handoff.sh"]
fn step_3_reads_every_row_back() {
    for purge in PURGES {
        for nth in 0..2 {
            let (deployment, _) = open(&config(purge));
            let engine = deployment.engine(OWN).expect("bind");
            assert_eq!(
                engine.columnar_scan(TABLE, u64::MAX).expect("scan"),
                [
                    (b"a".to_vec(), b"in a file".to_vec()),
                    (b"b".to_vec(), b"journalled".to_vec()),
                ],
                "{purge}, open {nth}"
            );
            let other = engine
                .get(crate::engine::partition::Partition::Node, b"k3")
                .expect("get");
            assert_eq!(other.as_deref(), Some(b"x".as_slice()), "{purge}: k3");
        }
    }
}

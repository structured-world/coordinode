//! A group member whose Raft tree and the beginning of its member-local
//! journal are both gone. What they held is made good without them: the
//! consensus records by their second copy, which the consensus log settles,
//! the marks and guards of the index copies by taking every copy as unknown.
//! A loss those do not account for stays refused.

use std::sync::Arc;

use super::{
    PowerRig, lose_first_local_segment, member_put, open_group_deployment, schema_put, segments_of,
};
use crate::engine::config::StorageConfig;
use crate::engine::core::{Deployment, LocalSync, LocalWrite};
use crate::engine::index_copies::INDEX_TRANSFER_KEY;
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, store_tree};
use crate::error::StorageError;

const INCARNATION: [u8; 16] = [7; 16];

/// A deployment of two namespaces bound to a group, the member's vote its
/// first local record.
fn bound_member(config: &StorageConfig) -> (Arc<Deployment>, [NamespaceId; 2]) {
    let deployment = open_group_deployment(config).expect("open");
    let a = deployment.create_namespace("a").expect("a");
    let b = deployment.create_namespace("b").expect("b");
    deployment
        .bind_consensus_log(&INCARNATION)
        .expect("bind the consensus log");
    deployment
        .commit_local(vec![member_put(b"vote", b"v1")], LocalSync::BeforeUse)
        .expect("vote");
    (deployment, [a, b])
}

fn write(deployment: &Arc<Deployment>, id: NamespaceId, write: LocalWrite) {
    deployment
        .engine(id)
        .expect("bind")
        .commit_local(vec![write], LocalSync::BeforeUse)
        .expect("commit");
}

/// Whether every index copy of namespace `id` is taken as unknown.
fn copies_unknown(deployment: &Arc<Deployment>, id: NamespaceId) -> bool {
    deployment
        .engine(id)
        .expect("bind")
        .index_transfer_inventory()
        .expect("read")
        == Some(None)
}

/// What the index layer writes once it marked every copy.
fn transfer_taken() -> LocalWrite {
    LocalWrite::Delete {
        partition: Partition::Schema,
        key: INDEX_TRANSFER_KEY.to_vec(),
    }
}

/// Removed through the rig's file system: one it did not see removed comes
/// back at the next power cut.
fn lose_raft_tree(config: &StorageConfig) {
    let tree = config.endpoints[0]
        .path
        .join(store_tree(Partition::Raft).dir());
    let fs = config.fs.as_ref().expect("the rig's file system");
    fs.remove_dir_all(&tree).expect("lose the Raft tree");
}

fn lose_tree_and_journal(config: &StorageConfig) {
    lose_raft_tree(config);
    std::fs::remove_dir_all(super::local_journal_dir(config)).expect("lose the local journal");
}

/// With the Raft tree and the whole journal gone, every namespace's index
/// copies are unknown, whether the trees hold local records of the lost
/// entries or a power cut left none in any table. What the trees do hold is
/// kept, and a power cut after the open leaves the next one as careful.
#[test]
fn every_index_copy_is_unknown_after_the_members_records_are_lost() {
    for in_tables in [true, false] {
        let case = format!("in tables {in_tables}");
        let rig = PowerRig::new();
        let mut config = rig.config();
        if in_tables {
            config.local_journal_compact_entries = 1;
        }
        let (deployment, ids) = bound_member(&config);
        for id in ids {
            write(&deployment, id, schema_put(b"mark", b"kept"));
        }
        assert!(!deployment.member_records_lost(), "{case}");
        rig.cut(deployment);
        lose_tree_and_journal(&config);

        for open in 0..2 {
            let deployment = open_group_deployment(&config)
                .unwrap_or_else(|e| panic!("{case}, open {open}: {e}"));
            // With nothing in any table the entry the first open wrote is the
            // journal's own beginning again, and holds all there is.
            assert_eq!(
                deployment.member_records_lost(),
                in_tables || open == 0,
                "{case}, open {open}"
            );
            for id in ids {
                assert!(copies_unknown(&deployment, id), "{case}, open {open}: {id}");
                let mark = deployment
                    .engine(id)
                    .expect("bind")
                    .get(Partition::Schema, b"mark")
                    .expect("get");
                assert_eq!(mark.is_some(), in_tables, "{case}, open {open}: {id}");
            }
            rig.cut(deployment);
        }
    }
}

/// Until the consensus log settled the member's records no compaction records
/// the bound, however due: it would say the Raft tree holds what it lost, and
/// a crash there would leave the next open trusting it. Once they are
/// settled the bound is recorded, and the next open finds no loss and checks
/// no copy again.
#[test]
fn a_lost_beginning_is_found_again_until_the_records_are_settled() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.local_journal_compact_entries = 1;
    let (deployment, [a, b]) = bound_member(&config);
    write(&deployment, a, schema_put(b"mark", b"kept"));
    rig.cut(deployment);
    lose_tree_and_journal(&config);

    let deployment = open_group_deployment(&config).expect("open over the loss");
    write(&deployment, a, transfer_taken());
    assert!(!copies_unknown(&deployment, a));
    assert!(deployment.member_records_lost(), "no compaction ran");
    rig.cut(deployment);

    let deployment = open_group_deployment(&config).expect("open again");
    assert!(deployment.member_records_lost(), "found again");
    assert!(copies_unknown(&deployment, a), "checked again");
    write(&deployment, a, transfer_taken());
    deployment
        .commit_local(vec![member_put(b"vote", b"v2")], LocalSync::BeforeUse)
        .expect("restore the vote");
    deployment
        .bind_consensus_log(&INCARNATION)
        .expect("settled");
    assert!(!deployment.member_records_lost());
    rig.cut(deployment);

    let deployment = open_group_deployment(&config).expect("open after the settling");
    assert!(!deployment.member_records_lost(), "the bound is recorded");
    assert!(!copies_unknown(&deployment, a), "taken once");
    assert!(copies_unknown(&deployment, b), "never taken");
    assert_eq!(
        deployment
            .system_get(Partition::Raft, b"vote")
            .expect("get")
            .as_deref(),
        Some(b"v2".as_slice())
    );
    rig.cut(deployment);
}

/// The journal's end survived the loss of its beginning: its entries are
/// replayed, and one of them removing the record of an earlier transfer does
/// not make the copies known again.
#[test]
fn a_surviving_end_does_not_make_the_copies_known() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let (deployment, [a, _]) = bound_member(&config);
    write(&deployment, a, schema_put(b"mark", b"lost"));
    write(&deployment, a, schema_put(INDEX_TRANSFER_KEY, b""));
    write(&deployment, a, transfer_taken());
    deployment
        .commit_local(vec![member_put(b"vote", b"v2")], LocalSync::BeforeUse)
        .expect("vote");
    rig.cut(deployment);
    lose_raft_tree(&config);
    lose_first_local_segment(&config);

    for open in 0..2 {
        let deployment =
            open_group_deployment(&config).unwrap_or_else(|e| panic!("open {open}: {e}"));
        assert!(deployment.member_records_lost(), "open {open}");
        assert!(copies_unknown(&deployment, a), "open {open}");
        assert_eq!(
            deployment
                .system_get(Partition::Raft, b"vote")
                .expect("get")
                .as_deref(),
            Some(b"v2".as_slice()),
            "open {open}: the surviving entries are replayed"
        );
        rig.cut(deployment);
    }
}

/// One past the last entry of the member-local journal.
fn journal_end(deployment: &Deployment) -> u64 {
    let local = deployment.local_journal.as_ref().expect("a local journal");
    let log = local.log().lock().expect("the journal");
    log.next_index()
}

/// A member whose log refuses it at every start adds nothing to the journal
/// it cannot shorten after the first: a namespace the surviving entries leave
/// unknown takes no marker at all, one they leave with an inventory takes one,
/// once. An inventory is no reason to spare the copies it names.
#[test]
fn a_member_refused_at_every_start_marks_the_copies_once() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let (deployment, [a, b]) = bound_member(&config);
    write(&deployment, a, schema_put(b"mark", b"lost"));
    write(&deployment, a, schema_put(INDEX_TRANSFER_KEY, b""));
    write(&deployment, b, schema_put(INDEX_TRANSFER_KEY, &[1, 9]));
    let kept = deployment
        .engine(b)
        .expect("bind")
        .index_transfer_inventory()
        .expect("read");
    assert_eq!(kept, Some(Some(vec![9])), "the scenario needs an inventory");
    let end = journal_end(&deployment);
    rig.cut(deployment);
    lose_raft_tree(&config);
    lose_first_local_segment(&config);

    for open in 0..3 {
        let deployment =
            open_group_deployment(&config).unwrap_or_else(|e| panic!("open {open}: {e}"));
        assert!(deployment.member_records_lost(), "open {open}");
        for id in [a, b] {
            assert!(copies_unknown(&deployment, id), "open {open}: {id}");
        }
        assert_eq!(journal_end(&deployment), end + 1, "open {open}");
        rig.cut(deployment);
    }
}

/// The same loss in a store no group's log was bound to is refused: no second
/// copy of anything vouches for it. A marker that names no incarnation binds
/// nothing either, and one that cannot be read is an error of its own.
#[test]
fn a_loss_outside_a_bound_store_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.local_journal_compact_entries = 1;
    let (deployment, [a, _]) = bound_member(&config);
    write(&deployment, a, schema_put(b"mark", b"kept"));
    rig.cut(deployment);
    lose_tree_and_journal(&config);

    let marker = config.endpoints[0].path.join("consensus-log");
    let named = std::fs::read(&marker).expect("the marker");
    std::fs::write(&marker, b"").expect("a marker without an incarnation");
    super::assert_beginning_unproven(&config, 2, "unnamed");
    std::fs::remove_file(&marker).expect("no marker");
    super::assert_beginning_unproven(&config, 2, "unbound");
    std::fs::write(&marker, b"not an incarnation").expect("a damaged marker");
    let refused = open_group_deployment(&config);
    assert!(
        matches!(&refused, Err(StorageError::Io(why)) if why.contains("consensus log marker")),
        "{:?}",
        refused.err()
    );

    std::fs::write(&marker, named).expect("the marker back");
    let deployment = open_group_deployment(&config).expect("bound again");
    assert!(deployment.member_records_lost());
    rig.cut(deployment);
}

/// A tree of another kind took a local record, and may have lost others with
/// the journal: nothing replaces those, so the store is refused naming it.
#[test]
fn a_loss_in_a_tree_nothing_restores_is_refused() {
    let rig = PowerRig::new();
    let config = rig.config();
    let (deployment, _) = bound_member(&config);
    deployment
        .commit_local(
            vec![LocalWrite::Put {
                partition: Partition::Registry,
                key: b"own".to_vec(),
                value: b"x".to_vec(),
            }],
            LocalSync::BeforeUse,
        )
        .expect("commit");
    deployment.persist().expect("flush");
    rig.cut(deployment);
    lose_tree_and_journal(&config);
    let refused = open_group_deployment(&config);
    let registry = store_tree(Partition::Registry).to_string();
    assert!(
        matches!(
            &refused,
            Err(StorageError::CoverageUnprovable { tree, from: 0, to: 2, .. })
                if *tree == registry
        ),
        "{:?}",
        refused.err()
    );
}

/// The Raft tree still says which entries it held below the lost ones: the
/// loss is of the journal alone, and what another tree lacks of it is
/// refused as before.
#[test]
fn a_lost_beginning_the_raft_tree_outlived_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let (deployment, [a, _]) = bound_member(&config);
    for i in 0..4u8 {
        write(&deployment, a, schema_put(&[b'k', i], b"x"));
    }
    deployment
        .member_engine()
        .persist_partition(Partition::Raft)
        .expect("flush the Raft tree");
    rig.cut(deployment);
    lose_first_local_segment(&config);
    super::assert_beginning_unproven(&config, 2, "the Raft tree is there");
}

/// An entry lost in the middle is no lost beginning: refused, though the Raft
/// tree is gone too.
#[test]
fn a_loss_in_the_middle_is_refused_with_the_raft_tree_gone() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let (deployment, [a, _]) = bound_member(&config);
    for i in 0..6u8 {
        write(&deployment, a, schema_put(&[b'k', i], b"x"));
    }
    rig.cut(deployment);
    lose_raft_tree(&config);
    let segments = segments_of(&super::local_journal_dir(&config));
    std::fs::remove_file(&segments[1]).expect("lose the second segment");
    let refused = open_group_deployment(&config);
    assert!(
        matches!(
            refused,
            Err(StorageError::CoverageUnprovable { from: 2, to: 4, .. })
        ),
        "{:?}",
        refused.err()
    );
}

//! The record of which namespaces' trees a member has opened: what tells an
//! empty tree of a namespace not used yet from one that lost its rows.

use super::*;
use coordinode_core::txn::proposal::{MetadataCommand, in_namespace};

fn create(name: &str) -> Vec<Mutation> {
    crate::engine::scope::store_unit([Mutation::Command(MetadataCommand::CreateNamespace {
        name: name.into(),
        token: crate::engine::metadata::namespace_token(),
        storage: Default::default(),
    })])
}

fn drop_of(namespace: NamespaceId) -> Vec<Mutation> {
    crate::engine::scope::store_unit([Mutation::Command(MetadataCommand::DropNamespace {
        namespace,
    })])
}

/// Replace the catalog of `engine` by the one `peer` holds below entry `next`.
fn replace_catalog(engine: &StorageEngine, peer: &StorageEngine, next: u64) {
    let rows = peer.replicated_rows(Partition::Deployment).expect("rows");
    let repair = engine
        .begin_partition_rebuild(Partition::Deployment, &rows)
        .expect("replace");
    engine
        .finish_raft_rebuild(repair, next, b"id")
        .expect("finish");
}

/// A member's store whose trees all hold the entries below 5.
fn member(dir: &TempDir) -> (StorageEngine, Arc<TimestampOracle>) {
    let (engine, oracle) = open(dir);
    engine
        .reset_raft_coverage(5, b"id-of-4")
        .expect("establish");
    engine.register_raft_fence(Arc::new(OpenFence));
    (engine, oracle)
}

/// The store of `dir` again, bound to the member's `own` namespace: it holds
/// several, so it does not open as a store of one.
fn reopen(dir: &TempDir, own: NamespaceId) -> StorageEngine {
    let deployment = Deployment::open_with_oracle(&config(dir), Arc::new(TimestampOracle::new()))
        .expect("reopen the store");
    deployment.engine(own).expect("bind")
}

fn apply(engine: &StorageEngine, oracle: &TimestampOracle, index: u64, unit: &[Mutation]) {
    engine
        .apply_raft_proposal(unit, oracle.next().as_raw(), index, 0, |_| false)
        .expect("apply");
}

fn opening(engine: &StorageEngine, namespace: NamespaceId) -> Option<Opening> {
    let records = engine.system_tree(Partition::Deployment).expect("records");
    Opening::read(records, namespace).expect("read")
}

fn at_5() -> Option<Opening> {
    Some(Opening::At {
        next: 5,
        payload: b"id-of-4".to_vec(),
    })
}

/// A namespace is recorded as not opened by the entry creating it, and by no
/// other: neither a repeat of its name nor a change of its settings proves
/// anything of its trees. Its first opening takes the bound the deployment's
/// trees stand at and gives it to its trees, once.
#[test]
fn a_namespace_is_recorded_from_its_creation_to_its_first_opening() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create("made"));
    let made = engine.deployment().namespace_id("made").expect("made");
    assert_eq!(opening(&engine, made), Some(Opening::Never));
    assert!(!engine.deployment().namespace_is_open(made));

    let own = engine.namespace();
    let alter = |namespace| {
        crate::engine::scope::store_unit([Mutation::Command(
            MetadataCommand::SetNamespaceStorage {
                namespace,
                change: Default::default(),
            },
        )])
    };
    apply(&engine, &oracle, 6, &alter(own));
    assert_eq!(opening(&engine, own), None, "a change of settings");

    let bound = engine.deployment().engine(made).expect("open it");
    assert_eq!(opening(&engine, made), at_5());
    for &part in Partition::all().iter().filter(|part| !part.is_deployment()) {
        assert_eq!(base_of(&bound, part), Some(5), "{part:?}");
    }

    engine.fold_raft_coverage(5, 7, b"id-of-6", |_| false);
    apply(&engine, &oracle, 7, &create("made"));
    apply(&engine, &oracle, 8, &alter(made));
    assert_eq!(opening(&engine, made), at_5(), "recorded once");
}

/// What the record proves ends with the log: the trees of a namespace opened
/// at an entry are whole while the log holds everything from there on, and may
/// lack the first entry it no longer does.
#[test]
fn an_opened_namespace_without_a_bound_is_whole_only_while_the_log_is() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create("made"));
    let made = engine.deployment().namespace_id("made").expect("made");
    let bound = engine.deployment().engine(made).expect("open it");
    engine.fold_raft_coverage(5, 9, b"id-of-8", |_| false);
    assert_eq!(engine.raft_coverage().expect("read").lacking(8), None);

    // The tree as a loss leaves it: open, empty and without a bound.
    let node = bound.tree_id(Partition::Node);
    let tree = engine.tree_of(node).expect("tree");
    tree.remove(Domain::Raft.base_key(), engine.next_seqno());
    let coverage = engine.raft_coverage().expect("read");
    assert_eq!(coverage.base_of(node), Some(5));
    assert_eq!(coverage.resume_point(), Some((5, b"id-of-4".as_slice())));
    assert_eq!(coverage.lacking(4), None, "the log holds entry 5");
    assert_eq!(coverage.lacking(5), Some((node, 5)));
}

/// A tree nothing is recorded of proves nothing: the member's own namespace,
/// which no entry created, and a tree of the deployment. The bounds of the
/// trees beside it are not its own.
#[test]
fn a_tree_without_any_record_may_lack_every_entry() {
    let dir = TempDir::new().expect("dir");
    let (engine, _) = member(&dir);
    for lost in [
        engine.tree_id(Partition::Node),
        TreeId::system(Partition::Deployment),
    ] {
        let tree = engine.tree_of(lost).expect("tree");
        tree.remove(Domain::Raft.base_key(), engine.next_seqno());
        let coverage = engine.raft_coverage().expect("read");
        assert_eq!(coverage.base_of(lost), None);
        assert_eq!(coverage.lacking(0), Some((lost, 0)));
        assert_eq!(coverage.resume_point(), Some((0, &[][..])));
        tree.insert(
            Domain::Raft.base_key(),
            coverage::encode_base(5, b"id-of-4"),
            engine.next_seqno(),
        );
    }
    let whole = engine.raft_coverage().expect("read");
    assert_eq!(whole.lacking(4), None, "each bound put back");
}

/// A catalog replaced by a peer's keeps what this member recorded of its own
/// trees, and a namespace only the copy knows is recorded as not opened: its
/// creation is never applied here. One the copy shows dropped has no record
/// left, whether this member opened it or not. Bugs prevented: a namespace
/// whole and empty was taken for a lost one at the next start, and the record
/// of a dropped one came back.
#[test]
fn a_copied_catalog_keeps_the_record_and_tells_the_new_namespaces() {
    let peer_dir = TempDir::new().expect("dir");
    let (peer, peer_oracle) = member(&peer_dir);
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    let id = |of: &StorageEngine, name| of.deployment().namespace_id(name).expect("id");
    for (index, name) in [(5, "first"), (6, "dropped")] {
        let unit = create(name);
        apply(&peer, &peer_oracle, index, &unit);
        apply(&engine, &oracle, index, &unit);
        let made = id(&engine, name);
        engine.deployment().engine(made).expect("open it");
    }
    let (first, dropped) = (id(&engine, "first"), id(&engine, "dropped"));
    for (index, name) in [(7, "second"), (8, "dropped-unseen")] {
        apply(&peer, &peer_oracle, index, &create(name));
    }
    let (second, unseen) = (id(&peer, "second"), id(&peer, "dropped-unseen"));
    apply(&peer, &peer_oracle, 9, &drop_of(dropped));
    apply(&peer, &peer_oracle, 10, &drop_of(unseen));
    assert_eq!(opening(&engine, dropped), at_5());

    replace_catalog(&engine, &peer, 11);
    assert_eq!(opening(&engine, first), at_5());
    assert_eq!(opening(&engine, second), Some(Opening::Never));
    assert_eq!(opening(&engine, dropped), None);
    assert_eq!(opening(&engine, unseen), None);
    assert_eq!(opening(&engine, engine.namespace()), None);
}

/// A copy older than a namespace does not name it, which is no drop: the log
/// brings its creation again, over the trees this member has.
#[test]
fn a_catalog_older_than_a_namespace_keeps_its_record() {
    let peer_dir = TempDir::new().expect("dir");
    let (peer, _) = member(&peer_dir);
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    let unit = create("made");
    apply(&engine, &oracle, 5, &unit);
    let made = engine.deployment().namespace_id("made").expect("made");
    engine.deployment().engine(made).expect("open it");

    replace_catalog(&engine, &peer, 5);
    assert_eq!(opening(&engine, made), at_5());
    apply(&engine, &oracle, 5, &unit);
    assert_eq!(engine.deployment().namespace_id("made").ok(), Some(made));
    assert_eq!(opening(&engine, made), at_5(), "recorded once");
}

/// A catalog owed a rebuild may show an older state than the one it held, so
/// "not opened yet" proves nothing there: the namespace's trees take no bound
/// from the trees beside them, which stand further, and the log is needed from
/// its start. What a namespace's own record proves still holds. With the
/// catalog whole the same store has all its bounds. Bug prevented: the bound
/// of the others was written into a tree that may have lost its rows, as its
/// own.
#[test]
fn a_catalog_that_may_lack_rows_gives_no_tree_the_bound_of_others() {
    for whole in [true, false] {
        let dir = TempDir::new().expect("dir");
        let (own, unused, opened) = {
            let (engine, oracle) = member(&dir);
            apply(&engine, &oracle, 5, &create("opened"));
            apply(&engine, &oracle, 6, &create("unused"));
            let id = |name| engine.deployment().namespace_id(name).expect("id");
            let (unused, opened) = (id("unused"), id("opened"));
            let bound = engine.deployment().engine(opened).expect("open it");
            engine.fold_raft_coverage(5, 9, b"id-of-8", |_| false);
            let tree = engine
                .tree_of(bound.tree_id(Partition::Node))
                .expect("tree");
            tree.remove(Domain::Raft.base_key(), engine.next_seqno());
            if !whole {
                // A replacement begun while the catalog had no bound: its
                // intent keeps the member's records and says none.
                let records = engine.system_tree(Partition::Deployment).expect("records");
                records.remove(Domain::Raft.base_key(), engine.next_seqno());
                let begun = engine.begin_replacements(&[Partition::Deployment]);
                drop(begun.expect("begin"));
                records.insert(
                    Domain::Raft.base_key(),
                    coverage::encode_base(9, b"id-of-8"),
                    engine.next_seqno(),
                );
            }
            engine.persist().expect("persist");
            (engine.namespace(), unused, opened)
        };

        let engine = reopen(&dir, own);
        let [unused_node, opened_node] =
            [unused, opened].map(|of| TreeId::namespace(of, Partition::Node));
        let coverage = engine.raft_coverage().expect("read");
        assert_eq!(coverage.base_of(opened_node), Some(5), "{whole}: its own");
        let lacking = coverage.lacking(4);
        if whole {
            assert_eq!(coverage.base_of(unused_node), Some(9));
            assert_eq!(lacking, None);
            assert_eq!(coverage.resume_point().map(|(next, _)| next), Some(5));
        } else {
            assert_eq!(coverage.base_of(unused_node), None);
            let (tree, from) = lacking.expect("nothing proves its trees whole");
            assert_eq!((tree.scope, from), (Scope::Namespace(unused), 0));
            assert_eq!(coverage.resume_point(), Some((0, &[][..])));
        }

        engine.bind_unfolded_trees(&coverage).expect("bind");
        let bound = if whole { 9 } else { 0 };
        let coverage = engine.raft_coverage().expect("read");
        assert_eq!(coverage.base_of(unused_node), Some(bound), "{whole}");
        let recorded = opening(&engine, unused);
        assert!(
            matches!(recorded, Some(Opening::At { next, .. }) if next == bound),
            "{whole}: {recorded:?}"
        );
    }
}

/// A crash inside a replacement of a whole catalog refuses nobody: its intent
/// kept where the catalog stood, and no entry below that wrote to a namespace
/// not opened by then, whether the log still holds the one that created it or
/// not. The neighbours, folded further before the replacement was begun again
/// over the catalog so owed, lend it nothing: the first bound is kept, and
/// once the log no longer holds the entries from there on, its trees may lack
/// them. What the intent keeps goes back by the catalog that is in place: the
/// record of a namespace the copy shows dropped stays gone, and the bound is
/// the intent's alone. Bugs prevented: a member stopped in a repair of its own
/// was refused for good, and its next start brought back the record of a
/// dropped namespace.
#[test]
fn a_replacement_cut_short_keeps_the_bound_of_the_unopened() {
    let peer_dir = TempDir::new().expect("dir");
    let (peer, peer_oracle) = member(&peer_dir);
    let dir = TempDir::new().expect("dir");
    let records = TreeId::system(Partition::Deployment);
    let (own, unused, unseen, dropped) = {
        let (engine, oracle) = member(&dir);
        for (index, name) in [(5, "unused"), (6, "dropped")] {
            let unit = create(name);
            apply(&engine, &oracle, index, &unit);
            apply(&peer, &peer_oracle, index, &unit);
        }
        let id = |name| peer.deployment().namespace_id(name).expect("id");
        let (unused, dropped) = (id("unused"), id("dropped"));
        engine.deployment().engine(dropped).expect("open it");
        assert_eq!(opening(&engine, dropped), at_5());
        apply(&peer, &peer_oracle, 7, &create("unseen"));
        let unseen = id("unseen");
        // Every tree holds the entry that created the namespace.
        engine.fold_raft_coverage(5, 7, b"id-of-6", |_| false);

        let cut_short = || {
            let rows = peer.replicated_rows(Partition::Deployment).expect("rows");
            let repair = engine.begin_partition_rebuild(Partition::Deployment, &rows);
            drop(repair.expect("begin"));
        };
        cut_short();
        assert_eq!(opening(&engine, dropped), at_5(), "not dropped yet");
        engine.fold_raft_coverage(7, 9, b"id-of-8", |tree| tree == records);
        // The second intent keeps the record the second copy drops.
        apply(&peer, &peer_oracle, 8, &drop_of(dropped));
        cut_short();
        engine.persist().expect("persist");
        (engine.namespace(), unused, unseen, dropped)
    };

    let engine = reopen(&dir, own);
    assert_eq!(opening(&engine, dropped), None, "the copy shows it dropped");
    let held = engine.system_tree(Partition::Deployment).expect("records");
    let bound = held.get(coverage::REBUILD_BOUND_KEY, lsm_tree::SeqNo::MAX);
    assert!(bound.expect("read").is_none(), "the intent's alone");

    let coverage = engine.raft_coverage().expect("read");
    for namespace in [unused, unseen] {
        let node = TreeId::namespace(namespace, Partition::Node);
        assert_eq!(coverage.base_of(node), Some(7), "{namespace}");
    }
    assert_eq!(coverage.lacking(6), None, "purged of the creation");
    assert_eq!(coverage.lacking(7).map(|(_, from)| from), Some(7));

    engine.bind_unfolded_trees(&coverage).expect("bind");
    let at_7 = Some(Opening::At {
        next: 7,
        payload: b"id-of-6".to_vec(),
    });
    assert_eq!(opening(&engine, unused), at_7);
    assert_eq!(opening(&engine, unseen), at_7);
}

/// A replacement stopped before it touched the catalog leaves every record it
/// held: the catalog in place shows no namespace dropped. A record its intent
/// caught that the tree had only in memory comes from the intent.
#[test]
fn a_replacement_stopped_before_the_catalog_loses_no_record() {
    let dir = TempDir::new().expect("dir");
    let (own, opened, unused) = {
        let (engine, oracle) = member(&dir);
        for (index, name) in [(5, "opened"), (6, "unused")] {
            apply(&engine, &oracle, index, &create(name));
        }
        let id = |name| engine.deployment().namespace_id(name).expect("id");
        let (opened, unused) = (id("opened"), id("unused"));
        engine.persist().expect("persist");
        engine.deployment().engine(opened).expect("open it");
        assert_eq!(opening(&engine, opened), at_5());
        drop(
            engine
                .begin_replacements(&[Partition::Deployment])
                .expect("begin"),
        );
        (engine.namespace(), opened, unused)
    };
    let engine = reopen(&dir, own);
    assert_eq!(opening(&engine, opened), at_5());
    assert_eq!(opening(&engine, unused), Some(Opening::Never));
}

/// A namespace dropped while it is opened for the first time keeps no record:
/// the open that finds the drop does not put back what the drop removed.
#[test]
fn a_first_opening_overtaken_by_its_drop_leaves_no_record() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create("made"));
    let deployment = Arc::clone(engine.deployment());
    let made = deployment.namespace_id("made").expect("made");
    let own = engine.namespace();
    BEFORE_FIRST_PUBLISH.with(|hook| {
        let deployment = Arc::clone(&deployment);
        let oracle = Arc::clone(&oracle);
        *hook.borrow_mut() = Some(Box::new(move || {
            let engine = deployment.engine(own).expect("bind");
            apply(&engine, &oracle, 6, &drop_of(made));
        }));
    });
    assert!(matches!(
        deployment.engine(made),
        Err(StorageError::UnknownNamespace { .. })
    ));
    let ran = BEFORE_FIRST_PUBLISH.with(|hook| hook.borrow().is_none());
    assert!(ran, "the drop came in between");
    assert_eq!(opening(&engine, made), None);
}

/// A snapshot replaces the catalog first and each namespace's trees later, so
/// what is recorded of those trees stays: they are still the ones it is of. A
/// namespace only the snapshot knows is recorded as not opened, at the bound
/// the log's own tree still stands at, not at the snapshot's; and one the
/// snapshot does not hold is dropped, its record with it. Bugs prevented: a
/// member stopped between the two found no record of whole trees and was
/// refused, and new trees were taken for ones that hold the snapshot.
#[test]
fn an_installed_catalog_keeps_the_record_of_trees_not_replaced_yet() {
    let source_dir = TempDir::new().expect("dir");
    let (source, source_oracle) = member(&source_dir);
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    for (index, name) in [(5, "opened"), (6, "unused")] {
        let unit = create(name);
        apply(&engine, &oracle, index, &unit);
        apply(&source, &source_oracle, index, &unit);
    }
    apply(&source, &source_oracle, 7, &create("theirs"));
    let id = |of: &StorageEngine, name| of.deployment().namespace_id(name).expect("id");
    let (opened, unused) = (id(&engine, "opened"), id(&engine, "unused"));
    let theirs = id(&source, "theirs");
    engine.deployment().engine(opened).expect("open it");
    // Of a namespace the snapshot does not name.
    let absent = NamespaceId::from_raw(theirs.as_raw() + 1_000);
    let records = engine.system_tree(Partition::Deployment).expect("records");
    Opening::Never.write(records, absent, engine.next_seqno());
    engine
        .install_raft_image(
            &[Partition::Deployment],
            RowsCopy::of_store(&source),
            9,
            b"id-of-8",
            &[],
            None,
        )
        .expect("install");
    engine.deployment().adopt_catalog().expect("adopt");
    assert_eq!(opening(&engine, opened), at_5());
    assert_eq!(opening(&engine, unused), Some(Opening::Never));
    assert_eq!(opening(&engine, theirs), Some(Opening::Never));
    assert_eq!(opening(&engine, absent), None);

    let bound = engine.deployment().engine(theirs).expect("open it");
    assert_eq!(opening(&engine, theirs), at_5());
    assert_eq!(base_of(&bound, Partition::Node), Some(5));
}

/// A member that joins a group has no namespace until its first snapshot
/// brings the catalog. Replacing the catalog opens none of the namespaces it
/// names: they are recorded as not opened, and open afterwards. Bug
/// prevented: the replacement asked the member's engine something only a
/// namespace answers, which opened one while the replacement held off first
/// openings, and the install waited for itself for good.
#[test]
fn a_member_without_a_namespace_takes_its_first_catalog() {
    let source_dir = TempDir::new().expect("dir");
    let (source, _) = member(&source_dir);
    let served = source.namespace();
    let dir = TempDir::new().expect("dir");
    let joining = Deployment::open(&config(&dir)).expect("open an empty store");
    let joining = Arc::new(joining.member_engine());
    assert!(!joining.is_bound());
    joining.register_raft_fence(Arc::new(OpenFence));

    let (installed, end) = std::sync::mpsc::channel();
    let installing = Arc::clone(&joining);
    std::thread::spawn(move || {
        let rows = installing.install_raft_image(
            &[Partition::Deployment],
            RowsCopy::of_store(&source),
            9,
            b"id-of-8",
            &[],
            None,
        );
        installed.send(rows).expect("the test waits");
    });
    end.recv_timeout(std::time::Duration::from_secs(20))
        .expect("the install ends")
        .expect("install");
    assert_eq!(opening(&joining, served), Some(Opening::Never));
    assert!(!joining.deployment().namespace_is_open(served));

    joining.deployment().adopt_catalog().expect("adopt");
    joining.deployment().engine(served).expect("open it");
    assert!(matches!(
        opening(&joining, served),
        Some(Opening::At { .. })
    ));
}

/// A namespace closed for being idle keeps the bound it closed with while the
/// log is purged past it. Before a snapshot replaces its trees they take the
/// bound the applies stand at, which they hold: a crash that leaves one of
/// them owed a rebuild then finds none behind the log. A tree at the log's
/// bound already, one ahead of it and one without any are left alone.
#[test]
fn trees_of_an_idle_namespace_are_bound_before_a_snapshot_replaces_them() {
    let dir = TempDir::new().expect("dir");
    let (engine, _) = member(&dir);
    let stood = RaftPosition {
        next: 10,
        payload: b"id-of-9".to_vec(),
    };
    let set = |part, base: Option<u64>| {
        let tree = engine.tree(part).expect("tree");
        match base {
            Some(next) => {
                coverage::write_fold(tree, Domain::Raft, 0, next, b"own", engine.next_seqno());
            }
            None => {
                tree.remove(Domain::Raft.base_key(), engine.next_seqno());
            }
        }
    };
    let log = engine.system_tree(Partition::Raft).expect("log");
    coverage::write_fold(log, Domain::Raft, 0, 9, b"id-of-8", engine.next_seqno());
    set(Partition::Node, Some(3));
    set(Partition::Adj, Some(9));
    set(Partition::EdgeProp, Some(12));
    set(Partition::Blob, None);
    engine.bind_idle_trees(&stood).expect("bind");
    for (part, base) in [
        (Partition::Node, Some(10)),
        (Partition::Adj, Some(9)),
        (Partition::EdgeProp, Some(12)),
        (Partition::Blob, None),
    ] {
        assert_eq!(base_of(&engine, part), base, "{part:?}");
    }
}

/// The record goes with the namespace it is of.
#[test]
fn a_dropped_namespace_leaves_no_record() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create("made"));
    let made = engine.deployment().namespace_id("made").expect("made");
    apply(&engine, &oracle, 6, &drop_of(made));
    assert_eq!(opening(&engine, made), None);
}

/// A record that does not read back is an error, never an absent one.
#[test]
fn a_malformed_record_is_refused() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create("made"));
    let made = engine.deployment().namespace_id("made").expect("made");
    let records = engine.system_tree(Partition::Deployment).expect("records");
    records.insert(
        coverage::opening_key(made),
        &b"short"[..],
        engine.next_seqno(),
    );
    Opening::read(records, made).expect_err("five bytes hold no entry number");
}

/// A store outside any group records nothing of its namespaces.
#[test]
fn a_store_without_a_group_keeps_no_record() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    let made = engine.deployment().create_namespace("made").expect("made");
    let put = Mutation::Put {
        partition: PartitionId::Node,
        key: b"k".to_vec(),
        value: b"v".to_vec(),
    };
    engine
        .apply_proposal_at(&in_namespace(made, [put]), oracle.next().as_raw())
        .expect("apply");
    assert_eq!(opening(&engine, made), None);
    assert!(!engine.raft_coverage().expect("read").has_record());
}

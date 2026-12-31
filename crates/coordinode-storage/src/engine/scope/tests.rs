use super::*;

/// The system set holds the consensus log, the consumer registry and the
/// deployment's records, and nothing of a namespace's; a namespace set holds
/// every data partition and its own Schema tree, and none of the
/// deployment's. Every partition is in exactly one kind of set.
#[test]
fn each_set_holds_its_own_partitions() {
    let system: Vec<_> = Scope::System.partitions().collect();
    assert_eq!(
        system,
        vec![Partition::Raft, Partition::Registry, Partition::Deployment]
    );

    let ns = Scope::Namespace(NamespaceId::from_raw(7));
    let data: Vec<_> = ns.partitions().collect();
    assert!(data.contains(&Partition::Schema));
    assert!(data.contains(&Partition::Node));
    assert!(data.contains(&Partition::NodeHistory));
    assert!(!data.contains(&Partition::Raft));
    assert!(!data.contains(&Partition::Registry));
    assert!(!data.contains(&Partition::Deployment));
    assert_eq!(data.len() + system.len(), Partition::all().len());
}

/// A namespace's trees live under its own directory, the system set's under
/// its own; two namespaces never share one.
#[test]
fn trees_live_under_their_sets_directory() {
    assert_eq!(
        TreeId::system(Partition::Raft).dir(),
        PathBuf::from("system/raft")
    );
    let a = TreeId::namespace(NamespaceId::from_raw(1), Partition::Node).dir();
    let b = TreeId::namespace(NamespaceId::from_raw(2), Partition::Node).dir();
    assert_eq!(a, PathBuf::from("ns/0000000000000001/node"));
    assert_ne!(a, b);
}

/// A tree's name gives the tree back. A name without its set, a bare
/// partition name as a copy of the store carried before trees had sets
/// included, and a partition the named set holds no tree of, give none.
#[test]
fn tree_names_round_trip_and_refuse_others() {
    let ns = NamespaceId::from_raw(0xab);
    for tree in [
        TreeId::system(Partition::Raft),
        TreeId::system(Partition::Deployment),
        TreeId::namespace(ns, Partition::Node),
        TreeId::namespace(ns, Partition::Schema),
    ] {
        assert_eq!(TreeId::parse(&tree.name()), Some(tree), "{}", tree.name());
    }
    for name in [
        "node",
        "raft",
        "system/node",
        "system/schema",
        "ns/00000000000000ab/raft",
        "ns/00000000000000ab/deployment",
        "ns/ab/node",
        "ns/00000000000000ab",
        "ns/00000000000000ab/node/extra",
        "tables/t",
        "",
    ] {
        assert_eq!(TreeId::parse(name), None, "{name:?}");
    }
}

/// A table is one component of a path whatever its name holds, gets its name
/// back from it, and shares it with no other. Bug prevented: the id was the
/// directory's name as it was, so one with a separator was another directory.
#[test]
fn a_tables_file_name_is_one_component_and_gives_the_table_back() {
    let ids = [
        ("trades@7", "trades@7"),
        ("имя@7", "имя@7"),
        ("a/b@7", "a%2Fb@7"),
        ("../../out@7", "%2E%2E%2F%2E%2E%2Fout@7"),
        ("..", "%2E%2E"),
        ("a\\b:c*?\"<>|", "a%5Cb%3Ac%2A%3F%22%3C%3E%7C"),
        ("a%2Fb@7", "a%252Fb@7"),
        ("nul.txt\0\n ", "nul%2Etxt%00%0A%20"),
    ];
    for (id, name) in ids {
        assert_eq!(table_file_name(id), name, "{id:?}");
        assert_eq!(table_of_file_name(name).as_deref(), Some(id), "{name}");
        let path = PathBuf::from(name);
        let parts: Vec<_> = path.components().collect();
        assert!(
            matches!(parts[..], [std::path::Component::Normal(_)]),
            "{name}: {parts:?}"
        );
    }
    // Names no table is given: a raw one, and other spellings of one.
    for name in [
        "", ".", "..", "a/b", "a.b", "a%2fb", "a%41", "a%", "a%2", "a%zz", "a%+5", "a%é", "a%E9",
    ] {
        assert_eq!(table_of_file_name(name), None, "{name:?}");
    }
}

/// A namespace directory name gives its id back; any other name gives none,
/// so a stray directory is never taken for a namespace.
#[test]
fn namespace_dir_names_round_trip_and_refuse_others() {
    for raw in [0, 1, 0xdead_beef, u64::MAX] {
        let id = NamespaceId::from_raw(raw);
        assert_eq!(NamespaceId::from_dir_name(&id.dir_name()), Some(id));
    }
    for name in [
        "",
        "1",
        "000000000000000g",
        "00000000000000001",
        "+000000000000001",
    ] {
        assert_eq!(NamespaceId::from_dir_name(name), None, "{name:?}");
    }
}

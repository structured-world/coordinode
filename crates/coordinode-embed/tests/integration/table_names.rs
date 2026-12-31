//! A table of cells keeps its files in a directory of its own, under the
//! store's. Whatever its name holds, the files stay there and the store opens
//! again with every row in it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// Everything under `dir` but the store at `store`.
fn beside(dir: &Path, store: &Path) -> BTreeSet<PathBuf> {
    let mut found = BTreeSet::new();
    let mut left = vec![dir.to_path_buf()];
    while let Some(dir) = left.pop() {
        for entry in std::fs::read_dir(&dir).expect("dir") {
            let path = entry.expect("entry").path();
            if path == store {
                continue;
            }
            if path.is_dir() {
                left.push(path.clone());
            }
            found.insert(path);
        }
    }
    found
}

fn stored(db: &mut Database, table: &str) -> Option<Value> {
    db.execute_cypher(&format!(
        "MATCH (n:`{table}` {{id: 1}}) RETURN count(n) AS c"
    ))
    .expect("count")[0]
        .get("c")
        .cloned()
}

/// Bug prevented: the name was taken for a path. One with a separator put the
/// table's files into another directory, outside the store when it went up far
/// enough, and the store did not open again.
#[test]
fn a_table_stays_in_the_store_whatever_its_name() {
    let mut wrong = Vec::new();
    for name in [
        "a/b",
        "../../../../../../out",
        "x/../../../../../../out",
        "/out",
        "..",
        "a\\b:c*?\"<>|",
        "a%2Fb",
        "a@1",
        "имя",
    ] {
        let outer = tempfile::tempdir().expect("tempdir");
        let root = outer.path().join("one/two/three/store");
        std::fs::create_dir_all(&root).expect("root");
        let before = beside(outer.path(), &root);
        {
            let mut db = Database::open(&root).expect("open");
            for statement in [
                format!("CREATE TABLE `{name}` (id BIGINT PRIMARY KEY) STORAGE COLUMNAR"),
                format!("CREATE (:`{name}` {{id: 1}})"),
            ] {
                if let Err(e) = db.execute_cypher(&statement) {
                    wrong.push(format!("{statement}: {e}"));
                }
            }
        }
        let strays: Vec<_> = beside(outer.path(), &root)
            .difference(&before)
            .take(3)
            .cloned()
            .collect();
        if !strays.is_empty() {
            wrong.push(format!("{name}: outside the store: {strays:?}"));
        }
        match Database::open(&root) {
            Err(e) => wrong.push(format!("{name}: reopen: {e}")),
            Ok(mut db) => {
                let found = stored(&mut db, name);
                if found != Some(Value::Int(1)) {
                    wrong.push(format!("{name}: {found:?} after a reopen"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The directories of tables in the store at `root`.
fn table_dirs(root: &Path) -> Vec<String> {
    use coordinode_storage::engine::scope::{STORE_NAMESPACE, Scope, TABLES_DIR};
    let dir = root
        .join(Scope::Namespace(STORE_NAMESPACE).dir())
        .join(TABLES_DIR);
    std::fs::read_dir(dir)
        .expect("dir")
        .map(|entry| entry.expect("entry").file_name().into_string())
        .collect::<Result<_, _>>()
        .expect("a name")
}

/// A drop removes the table's own directory. Bug prevented: it removed the
/// one the name led to as a path.
#[test]
fn a_dropped_table_takes_its_directory_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for name in ["kept", "../kept", "a/b"] {
        db.execute_cypher(&format!(
            "CREATE TABLE `{name}` (id BIGINT PRIMARY KEY) STORAGE COLUMNAR"
        ))
        .expect(name);
        db.execute_cypher(&format!("CREATE (:`{name}` {{id: 1}})"))
            .expect(name);
    }
    assert_eq!(table_dirs(dir.path()).len(), 3);
    for name in ["../kept", "a/b"] {
        db.execute_cypher(&format!("DROP TABLE `{name}`"))
            .expect(name);
    }
    let left = table_dirs(dir.path());
    assert!(
        matches!(&left[..], [one] if one.contains("kept") && !one.contains("%2F")),
        "{left:?}"
    );
    assert_eq!(stored(&mut db, "kept"), Some(Value::Int(1)));
}

/// A table no file can be named by is refused with the reason, and nothing
/// of it is left; the longest name one can be named by is served. Bug
/// prevented: the statement failed with the filesystem's own error, at a
/// length that differed from one host to another.
#[test]
fn a_table_no_file_can_be_named_by_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let create =
        |name: &str| format!("CREATE TABLE {name} (id BIGINT PRIMARY KEY) STORAGE COLUMNAR");
    let long = "t".repeat(201);
    let refused = db.execute_cypher(&create(&long)).expect_err("too long");
    let expected = "a name of 201 bytes is longer than the 200-byte limit";
    assert!(refused.to_string().contains(expected), "{refused}");
    assert_eq!(table_dirs(dir.path()), [""; 0]);

    let longest = &long[1..];
    db.execute_cypher(&create(longest)).expect("the longest");
    db.execute_cypher(&format!("CREATE (:{longest} {{id: 1}})"))
        .expect("a row");
    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    let count = |db: &mut Database, label: &str| {
        db.execute_cypher(&format!("MATCH (n:{label} {{id: 1}}) RETURN count(n) AS c"))
            .expect("count")[0]
            .get("c")
            .cloned()
    };
    assert_eq!(count(&mut db, longest), Some(Value::Int(1)));
    // The refused name is free: a table kept as nodes may have it.
    db.execute_cypher(&format!("CREATE TABLE {long} (id BIGINT PRIMARY KEY)"))
        .expect("a table of nodes");
    db.execute_cypher(&format!("CREATE (:{long} {{id: 1}})"))
        .expect("a row");
    assert_eq!(count(&mut db, &long), Some(Value::Int(1)));
}

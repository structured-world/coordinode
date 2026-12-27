use super::BackupFormat;
use super::export;
use super::restore::{self, RestoreOptions};
use crate::Database;

/// Options for a binary restore that may override its compatibility gates.
fn forced() -> RestoreOptions<'static> {
    RestoreOptions {
        force: true,
        ..Default::default()
    }
}

/// An index declared without a dimension takes, in the database a dump is
/// loaded into, the one of the vectors loaded, though no commit there brought
/// one under the index: with them gone and the database reopened it still
/// refuses another.
#[test]
fn a_restored_index_takes_the_dimension_of_the_vectors_loaded() {
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    let source_dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(source_dir.path()).unwrap();
    for statement in [
        "CREATE VECTOR INDEX item_emb ON :Item(emb) OPTIONS {metric: \"l2\"}",
        "CREATE (:Item {emb: [1.0, 0.0]})",
    ] {
        source.execute_cypher(statement).unwrap();
    }
    // A cypher dump carries no definitions.
    for format in [BackupFormat::Binary, BackupFormat::Json] {
        let input = dump(&source, format);
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.restore(format, &input, &RestoreOptions::default())
            .unwrap();
        let taken = {
            let store = LocalIndexStore::new(db.engine());
            let id = store.resolve_name("item_emb").unwrap().unwrap();
            store.bound_dimension(id).unwrap()
        };
        assert_eq!(taken, Some(2), "{format:?}");
        db.execute_cypher("MATCH (n:Item) DELETE n").unwrap();
        drop(db);

        let mut db = Database::open(dir.path()).unwrap();
        match db.execute_cypher("CREATE (:Item {emb: [1.0, 0.0, 0.0]})") {
            Err(crate::DatabaseError::VectorRefused { error, .. }) => assert_eq!(
                error,
                coordinode_vector::hnsw::VectorDomainError::DimensionMismatch { left: 3, right: 2 },
                "{format:?}"
            ),
            other => panic!("{format:?}: expected a refusal, got {other:?}"),
        }
        assert_eq!(node_count(&mut db), 0, "{format:?}");
    }
}

/// The encoded form of a dictionary with no bindings.
fn empty_dictionary() -> Vec<u8> {
    coordinode_core::graph::intern::FieldInterner::new()
        .to_bytes()
        .unwrap()
}

#[test]
fn json_export_nodes_and_edges() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    db.execute_cypher("CREATE (a:User {name: 'Alice', age: 30})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {name: 'Bob', age: 25})")
        .unwrap();
    db.execute_cypher(
        "MATCH (a:User {name: 'Alice'}), (b:User {name: 'Bob'}) CREATE (a)-[:FOLLOWS]->(b)",
    )
    .unwrap();

    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    let stats =
        export::export_json(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();

    assert_eq!(stats.nodes, 2, "should export 2 nodes");
    assert_eq!(stats.edges, 1, "should export 1 edge");

    let output = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines.len(), 3, "2 nodes + 1 edge = 3 lines");

    // Parse first node line
    let node_json: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(node_json["type"], "node");
    assert!(node_json["id"].is_number());
    assert!(node_json["labels"].is_array());
}

#[test]
fn cypher_export_format() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    db.execute_cypher("CREATE (a:User {name: 'Alice'})")
        .unwrap();

    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    let stats = export::export_cypher(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf)
        .unwrap();

    assert_eq!(stats.nodes, 1);
    let output = String::from_utf8(buf).unwrap();
    assert!(
        output.contains("CREATE (n"),
        "should contain CREATE statement"
    );
    assert!(output.contains(":User"), "should contain label");
}

#[test]
fn binary_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    db.execute_cypher("CREATE (a:User {name: 'Alice', age: 30})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {name: 'Bob'})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {name: 'Alice'}), (b:User {name: 'Bob'}) CREATE (a)-[:FOLLOWS]->(b)",
    )
    .unwrap();

    // Export
    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    let export_stats =
        export::export_binary(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf)
            .unwrap();
    assert!(export_stats.nodes >= 2);

    // Restore to new database
    let dir2 = tempfile::tempdir().unwrap();
    let mut db2 = Database::open(dir2.path()).unwrap();

    let restore_stats = db2
        .restore(BackupFormat::Binary, &buf, &RestoreOptions::default())
        .unwrap();

    assert_eq!(restore_stats.nodes, export_stats.nodes);
    // The records are read through the bindings the dump carried.
    let rows = db2
        .execute_cypher("MATCH (n:User {name: 'Alice'}) RETURN n.age AS age")
        .unwrap();
    assert_eq!(
        rows[0].get("age"),
        Some(&coordinode_core::graph::types::Value::Int(30))
    );
}

/// A binary dump's records carry the source's ids, so the restore publishes
/// exactly those bindings, and refuses a target whose own bindings give the
/// same ids other meanings instead of reading the dump under the wrong names.
#[test]
fn binary_restore_keeps_the_dump_ids_and_refuses_contradicting_targets() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE (:User {name: 'Alice', age: 30})")
        .unwrap();
    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    let source = db.interner().unwrap();
    export::export_binary(db.engine(), &source, 1, &snapshot, &mut buf).unwrap();

    let dir2 = tempfile::tempdir().unwrap();
    let db2 = Database::open(dir2.path()).unwrap();
    db2.restore(BackupFormat::Binary, &buf, &RestoreOptions::default())
        .unwrap();
    let restored = db2.interner().unwrap();
    for (name, id) in source.iter() {
        assert_eq!(restored.lookup(name), Some(id), "binding of {name}");
    }

    // A target that bound these names differently is refused.
    let dir3 = tempfile::tempdir().unwrap();
    let mut db3 = Database::open(dir3.path()).unwrap();
    db3.execute_cypher("CREATE (:Other {zzz: 1, age: 2, name: 'x'})")
        .unwrap();
    let refused = db3.restore(BackupFormat::Binary, &buf, &forced());
    assert!(
        refused.is_err(),
        "a contradicting target restored: {refused:?}"
    );
}

/// Who implies a label is known to a restored catalog as to the one that was
/// dumped: a definition of an implied label the restored type does not fit is
/// refused, one it fits is made, in every format that carries definitions.
/// Bug prevented: definitions restored as records left nothing saying which
/// types imply a label, so any definition of it was accepted.
#[test]
fn a_restored_catalog_knows_which_types_imply_a_label() {
    use coordinode_core::schema::label_id::IMPLIED_BY_KEY_PREFIX;
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(dir.path()).unwrap();
    for query in [
        "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)",
        "CREATE NODE TYPE Sub IMPLIES (Task) WITH (title: STRING)",
        "CREATE (:Sub {title: 'a'})",
    ] {
        source.execute_cypher(query).unwrap();
    }
    for format in OWN_FORMATS {
        if format == BackupFormat::Cypher {
            continue;
        }
        let input = dump(&source, format);
        let dir = tempfile::tempdir().unwrap();
        let mut restored = Database::open(dir.path()).unwrap();
        restored
            .restore(format, &input, &RestoreOptions::default())
            .unwrap();
        let entries = restored
            .engine()
            .prefix_scan(Partition::Schema, IMPLIED_BY_KEY_PREFIX)
            .unwrap()
            .count();
        assert_eq!(entries, 2, "{format:?}");
        let unfit = restored.execute_cypher("CREATE NODE TYPE Thing WITH (due: INT)");
        assert!(
            matches!(&unfit, Err(crate::DatabaseError::CatalogRefused(why))
                if why.contains("Task")),
            "{format:?}: {unfit:?}"
        );
        restored
            .execute_cypher("CREATE NODE TYPE Thing WITH (title: STRING)")
            .unwrap();
        assert_eq!(
            restored
                .execute_cypher("MATCH (n:Thing) RETURN n")
                .unwrap()
                .len(),
            1,
            "{format:?}"
        );
    }
}

/// A restored database tells the planner how much it holds.
///
/// The node and label counts the cost estimator reads are counter rows
/// maintained by the write path, and a binary restore writes the rows
/// themselves rather than replaying the writes. Without a rebuild the
/// restored database reports an empty graph while holding a full one, and
/// every plan chosen on it is costed against zero.
#[test]
fn a_restored_database_reports_what_it_holds() {
    use coordinode_core::graph::stats::StorageStats;
    use coordinode_storage::engine::stats::StorageStatsComputer;

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    db.execute_cypher("CREATE (:User {name: 'Alice'})").unwrap();
    db.execute_cypher("CREATE (:User {name: 'Bob'})").unwrap();
    db.execute_cypher("CREATE (:Post {title: 'Hello'})")
        .unwrap();

    let source = StorageStatsComputer::compute(db.engine()).unwrap();
    assert_eq!(source.total_node_count(), 3, "the source counts its nodes");
    assert_eq!(source.node_count_for_label("User"), Some(2));
    assert_eq!(source.node_count_for_label("Post"), Some(1));

    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    export::export_binary(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();

    let dir2 = tempfile::tempdir().unwrap();
    let db2 = Database::open(dir2.path()).unwrap();
    db2.restore(BackupFormat::Binary, &buf, &RestoreOptions::default())
        .unwrap();

    let restored = StorageStatsComputer::compute(db2.engine()).unwrap();
    assert_eq!(
        restored.total_node_count(),
        source.total_node_count(),
        "a restored database holds as many nodes as the one it came from"
    );
    assert_eq!(
        restored.node_count_for_label("User"),
        Some(2),
        "and as many of each label"
    );
    assert_eq!(restored.node_count_for_label("Post"), Some(1));
}

/// The same obligation on the JSON path, which writes its rows through the
/// typed node store rather than through the executor that stages the
/// counters, and so leaves them behind exactly as the binary path does.
#[test]
fn a_json_restore_also_reports_what_it_holds() {
    use coordinode_core::graph::stats::StorageStats;
    use coordinode_storage::engine::stats::StorageStatsComputer;

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE (:User {name: 'Alice'})").unwrap();
    db.execute_cypher("CREATE (:User {name: 'Bob'})").unwrap();

    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    export::export_json(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();

    let dir2 = tempfile::tempdir().unwrap();
    let db2 = Database::open(dir2.path()).unwrap();
    db2.restore(BackupFormat::Json, &buf, &RestoreOptions::default())
        .unwrap();

    let restored = StorageStatsComputer::compute(db2.engine()).unwrap();
    assert_eq!(restored.total_node_count(), 2);
    assert_eq!(restored.node_count_for_label("User"), Some(2));
}

/// A JSON restore registers the names it writes, so the restored properties
/// read back, and still do after a reopen.
#[test]
fn json_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    db.execute_cypher("CREATE (a:User {name: 'Alice', age: 30})")
        .unwrap();

    // Export JSON
    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    export::export_json(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();

    // Restore to new database
    let dir2 = tempfile::tempdir().unwrap();
    {
        let db2 = Database::open(dir2.path()).unwrap();
        let stats = db2
            .restore(BackupFormat::Json, &buf, &RestoreOptions::default())
            .unwrap();
        assert_eq!(stats.nodes, 1, "should restore 1 node");
        db2.persist().unwrap();
    }

    let mut db2 = Database::open(dir2.path()).unwrap();
    let rows = db2
        .execute_cypher("MATCH (n:User) RETURN n.name AS name, n.age AS age")
        .unwrap();
    assert_eq!(
        rows[0].get("name"),
        Some(&coordinode_core::graph::types::Value::String(
            "Alice".into()
        ))
    );
    assert_eq!(
        rows[0].get("age"),
        Some(&coordinode_core::graph::types::Value::Int(30))
    );
}

/// A float survives an export and restore in each own format bit for bit.
/// The text formats write the shortest decimal that reads back to the same
/// double, so any drift is the reader's: a parser that rounds long mantissas
/// approximately lands one unit in the last place away on some values.
#[test]
fn a_roundtrip_keeps_every_float_bit() {
    use coordinode_core::graph::types::Value;

    let mut values = vec![
        2_251_799_813_685_247.0_f64,
        0.1,
        1e-300,
        1.797_693_134_862_315_7e308,
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    while values.len() < 2000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let f = f64::from_bits(state);
        if f.is_finite() {
            values.push(f);
        }
    }
    let rows: Vec<String> = values
        .iter()
        .enumerate()
        .map(|(i, f)| format!("{{i: {i}, v: {f:?}}}"))
        .collect();

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher(&format!(
        "UNWIND [{}] AS r CREATE (:F {{i: r.i, v: r.v}})",
        rows.join(", ")
    ))
    .unwrap();

    for format in OWN_FORMATS {
        let buf = dump(&db, format);
        let dir2 = tempfile::tempdir().unwrap();
        let mut db2 = Database::open(dir2.path()).unwrap();
        db2.restore(format, &buf, &RestoreOptions::default())
            .unwrap();

        let restored = db2
            .execute_cypher("MATCH (n:F) RETURN n.i AS i, n.v AS v")
            .unwrap();
        assert_eq!(restored.len(), values.len(), "{format:?}");
        let mut drifted = Vec::new();
        for row in &restored {
            let Some(Value::Int(i)) = row.get("i") else {
                panic!("{format:?}: row without an index: {row:?}");
            };
            let expected = values[usize::try_from(*i).unwrap()];
            match row.get("v") {
                Some(Value::Float(f)) if f.to_bits() == expected.to_bits() => {}
                other => drifted.push((expected, other.cloned())),
            }
        }
        assert!(
            drifted.is_empty(),
            "{format:?}: {} of {} floats changed, first: {:?}",
            drifted.len(),
            values.len(),
            drifted.first()
        );
    }
}

#[test]
fn apoc_json_restore_loads_nodes_edges_and_is_queryable() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    // apoc.export.json.all shape: string ids, `relationship` records.
    let dump = concat!(
        r#"{"type":"node","id":"0","labels":["User"],"properties":{"name":"Alice"}}"#,
        "\n",
        r#"{"type":"node","id":"1","labels":["User"],"properties":{"name":"Bob"}}"#,
        "\n",
        r#"{"type":"relationship","id":"0","label":"KNOWS","start":{"id":"0"},"end":{"id":"1"},"properties":{"since":2020}}"#,
    );

    let stats = db
        .restore(
            BackupFormat::ApocJson,
            &dump.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap();

    assert_eq!(stats.nodes, 2, "two nodes");
    assert_eq!(stats.edges, 1, "one relationship");

    // The restored edge is traversable end to end.
    let rows = db
        .execute_cypher("MATCH (a)-[:KNOWS]->(b) RETURN b.name")
        .unwrap();
    assert_eq!(rows.len(), 1, "KNOWS edge must traverse");
}

#[test]
fn apoc_cypher_plain_restore_loads_nodes_and_edges() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    // Non-optimized apoc.export.cypher.all output.
    let dump = concat!(
        "BEGIN\n",
        "CREATE (:`User`:`UNIQUE IMPORT LABEL` {`name`:\"Alice\", `UNIQUE IMPORT ID`:0});\n",
        "CREATE (:`User`:`UNIQUE IMPORT LABEL` {`name`:\"Bob\", `UNIQUE IMPORT ID`:1});\n",
        "COMMIT\n",
        "BEGIN\n",
        "MATCH (n1:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`:0}), ",
        "(n2:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`:1}) ",
        "CREATE (n1)-[r:`KNOWS` {`since`:2020}]->(n2);\n",
        "COMMIT\n",
    );

    let stats = db
        .restore(
            BackupFormat::ApocCypher,
            &dump.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap();

    assert_eq!(stats.nodes, 2, "two nodes (constraint statements skipped)");
    assert_eq!(stats.edges, 1, "one relationship");

    let rows = db
        .execute_cypher("MATCH (a)-[:KNOWS]->(b) RETURN b.name")
        .unwrap();
    assert_eq!(rows.len(), 1);
}

#[test]
fn apoc_cypher_unwind_batch_restore_loads_nodes_and_edges() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    // APOC's default optimized (UNWIND-batch) output, multi-line.
    let dump = concat!(
        "UNWIND [{_id:0, properties:{`name`:\"Alice\"}}, ",
        "{_id:1, properties:{`name`:\"Bob\"}}] AS row\n",
        "CREATE (n:`User`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties;\n",
        "UNWIND [{start: {_id:0}, end: {_id:1}, properties:{`since`:2020}}] AS row\n",
        "MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})\n",
        "MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})\n",
        "CREATE (start)-[r:`KNOWS`]->(end) SET r += row.properties;\n",
    );

    let stats = db
        .restore(
            BackupFormat::ApocCypher,
            &dump.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap();

    assert_eq!(stats.nodes, 2, "two nodes from the UNWIND batch");
    assert_eq!(stats.edges, 1, "one relationship from the UNWIND batch");

    let rows = db
        .execute_cypher("MATCH (a)-[:KNOWS]->(b) RETURN b.name")
        .unwrap();
    assert_eq!(rows.len(), 1);
}

#[test]
fn hetio_json_restore_maps_kinds_and_resolves_edges() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    // Hetnet shape: nodes keyed by (kind, identifier) where identifier is a
    // string OR an integer; edges reference endpoints by [kind, identifier].
    let doc = concat!(
        r#"{"nodes":["#,
        r#"{"kind":"Gene","identifier":9489,"name":"GeneA","data":{"chromosome":"1"}},"#,
        r#"{"kind":"Disease","identifier":"DOID:1","name":"DiseaseB","data":{}}"#,
        r#"],"edges":["#,
        r#"{"source_id":["Gene",9489],"target_id":["Disease","DOID:1"],"kind":"associates","direction":"both","data":{"score":0.9}}"#,
        r#"]}"#,
    );

    let stats = db
        .restore(
            BackupFormat::HetioJson,
            &doc.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap();

    assert_eq!(stats.nodes, 2, "two hetnet nodes");
    assert_eq!(stats.edges, 1, "one hetnet edge");

    // kind became the label; the integer-id Gene resolves the edge to the
    // string-id Disease (mixed identifier types map consistently).
    let rows = db
        .execute_cypher("MATCH (g:Gene)-[:associates]->(d:Disease) RETURN d.name")
        .unwrap();
    assert_eq!(rows.len(), 1, "edge resolves across mixed-type identifiers");
    // identifier is preserved as a property.
    let g = db
        .execute_cypher("MATCH (g:Gene {identifier: 9489}) RETURN g.name")
        .unwrap();
    assert_eq!(g.len(), 1, "node found by its original hetnet identifier");
}

#[test]
fn json_restore_only_labels_filters_nodes_and_edges() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    // Two User nodes + one Post node; a User->User FOLLOWS edge (kept) and a
    // User->Post WROTE edge (must be dropped because Post is filtered out).
    let dump = concat!(
        r#"{"type":"node","id":1,"labels":["User"],"properties":{"name":"Alice"}}"#,
        "\n",
        r#"{"type":"node","id":2,"labels":["User"],"properties":{"name":"Bob"}}"#,
        "\n",
        r#"{"type":"node","id":3,"labels":["Post"],"properties":{"title":"Hi"}}"#,
        "\n",
        r#"{"type":"edge","source":1,"target":2,"edge_type":"FOLLOWS","properties":{}}"#,
        "\n",
        r#"{"type":"edge","source":1,"target":3,"edge_type":"WROTE","properties":{}}"#,
    );
    let only: std::collections::HashSet<String> = ["User".to_string()].into_iter().collect();
    let stats = db
        .restore(
            BackupFormat::Json,
            &dump.as_bytes(),
            &RestoreOptions {
                only_labels: Some(&only),
                ..Default::default()
            },
        )
        .unwrap();

    assert_eq!(stats.nodes, 2, "only the two User nodes are kept");
    assert_eq!(
        stats.edges, 1,
        "only the User->User edge kept; User->Post dropped"
    );
    let f = db
        .execute_cypher("MATCH (a:User)-[:FOLLOWS]->(b:User) RETURN b.name")
        .unwrap();
    assert_eq!(f.len(), 1, "kept FOLLOWS edge traverses");
    // The filtered-out WROTE edge to the dropped Post must be gone.
    let w = db
        .execute_cypher("MATCH (a)-[:WROTE]->(b) RETURN b")
        .unwrap();
    assert_eq!(w.len(), 0, "edge to filtered node dropped");
}

#[test]
fn empty_database_export() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();

    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    let stats =
        export::export_json(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();

    assert_eq!(stats.nodes, 0);
    assert_eq!(stats.edges, 0);
    assert!(buf.is_empty(), "empty DB should produce no output");
}

/// Encode a list of backup entries into the length-prefixed binary
/// stream that `restore_binary` consumes.
fn encode_dump(entries: &[export::BackupEntry]) -> Vec<u8> {
    let mut buf = Vec::new();
    for e in entries {
        let encoded = rmp_serde::to_vec(e).unwrap();
        buf.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        buf.extend_from_slice(&encoded);
    }
    buf
}

#[test]
fn binary_restore_accepts_manifest_at_current_version() {
    // A normally-produced dump carries a manifest at the current format
    // version and restores into a fresh database without forcing.
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE (a:User {name: 'Alice'})")
        .unwrap();

    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    export::export_binary(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();

    let dir2 = tempfile::tempdir().unwrap();
    let db2 = Database::open(dir2.path()).unwrap();
    let stats = db2
        .restore(BackupFormat::Binary, &buf, &RestoreOptions::default())
        .unwrap();
    assert_eq!(stats.nodes, 1, "restore should accept current-version dump");
}

#[test]
fn binary_restore_rejects_newer_format_version() {
    // A dump whose format version is newer than this build understands
    // must be refused (the encodings inside may be undecodable here).
    let newer = export::BINARY_FORMAT_VERSION + 1;
    let dump = encode_dump(&[
        export::BackupEntry::Manifest {
            format_version: newer,
            producer: "coordinode-embed/99.0.0".to_string(),
            schema_fingerprint: 0,
        },
        export::BackupEntry::Interner(empty_dictionary()),
    ]);

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();

    let err = db
        .restore(BackupFormat::Binary, &dump, &RestoreOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, restore::RestoreError::IncompatibleVersion(_)),
        "newer format version must be rejected, got {err:?}"
    );

    // Force overrides the version gate for a best-effort restore.
    db.restore(BackupFormat::Binary, &dump, &forced())
        .expect("force should bypass the version gate");
}

/// A dump of an older format holds records laid out for a format this build
/// does not read: it is refused before any of it is interpreted, and force
/// does not override that, since nothing converts the older layout.
#[test]
fn binary_restore_refuses_an_older_format_even_forced() {
    let older = export::BINARY_FORMAT_VERSION - 1;
    let dump = encode_dump(&[
        export::BackupEntry::Manifest {
            format_version: older,
            producer: "coordinode-embed/0.8.0".to_string(),
            schema_fingerprint: 0xcbf2_9ce4_8422_2325,
        },
        export::BackupEntry::Interner(empty_dictionary()),
        export::BackupEntry::Node {
            key: b"node:\x00\x01\x00\x00\x00\x00\x00\x00\x00\x01".to_vec(),
            value: Vec::new(),
        },
    ]);

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    for options in [RestoreOptions::default(), forced()] {
        let err = db
            .restore(BackupFormat::Binary, &dump, &options)
            .unwrap_err();
        assert!(
            matches!(&err, restore::RestoreError::IncompatibleVersion(m) if m.contains(&format!("v{older}"))),
            "an older format must be refused, got {err:?}"
        );
    }
    let rows = db.engine().snapshot();
    let nodes = db
        .engine()
        .snapshot_prefix_scan(
            &rows,
            coordinode_storage::engine::partition::Partition::Node,
            b"node:",
        )
        .unwrap();
    assert!(nodes.is_empty(), "nothing of the refused dump was written");
}

#[test]
fn binary_restore_rejects_missing_manifest() {
    // A pre-versioned or truncated dump that does not lead with a
    // manifest is refused unless forced.
    let dump = encode_dump(&[export::BackupEntry::Interner(empty_dictionary())]);

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();

    let err = db
        .restore(BackupFormat::Binary, &dump, &RestoreOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, restore::RestoreError::IncompatibleVersion(_)),
        "missing manifest must be rejected, got {err:?}"
    );

    db.restore(BackupFormat::Binary, &dump, &forced())
        .expect("force should bypass the manifest requirement");
}

/// A dump whose records come before the dictionary that encodes them cannot
/// be restored safely: the records would land with no meaning.
#[test]
fn binary_restore_refuses_records_ahead_of_their_dictionary() {
    let dump = encode_dump(&[
        export::BackupEntry::Manifest {
            format_version: export::BINARY_FORMAT_VERSION,
            producer: export::producer_tag(),
            schema_fingerprint: 0xcbf2_9ce4_8422_2325,
        },
        export::BackupEntry::Node {
            key: b"node:\x00\x01\x00\x00\x00\x00\x00\x00\x00\x01".to_vec(),
            value: Vec::new(),
        },
    ]);
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    let err = db
        .restore(BackupFormat::Binary, &dump, &RestoreOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, restore::RestoreError::InvalidFormat(_)),
        "records ahead of the dictionary must be refused, got {err:?}"
    );
}

#[test]
fn binary_restore_rejects_schema_fingerprint_mismatch() {
    use coordinode_storage::engine::partition::Partition;

    // Target database already holds schema whose fingerprint differs
    // from the dump's: merging would risk conflicting type definitions.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    db.engine()
        .put(Partition::Schema, b"schema:label:Widget", b"v1")
        .unwrap();

    let dump = encode_dump(&[
        export::BackupEntry::Manifest {
            format_version: export::BINARY_FORMAT_VERSION,
            producer: export::producer_tag(),
            schema_fingerprint: 0xdead_beef,
        },
        export::BackupEntry::Interner(empty_dictionary()),
    ]);

    let err = db
        .restore(BackupFormat::Binary, &dump, &RestoreOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, restore::RestoreError::SchemaMismatch(_)),
        "differing schema fingerprint must be rejected, got {err:?}"
    );

    // Force overrides the schema guard.
    db.restore(BackupFormat::Binary, &dump, &forced())
        .expect("force should bypass the schema fingerprint guard");
}

/// The formats CoordiNode writes and reads back.
const OWN_FORMATS: [BackupFormat; 3] = [
    BackupFormat::Json,
    BackupFormat::Cypher,
    BackupFormat::Binary,
];

/// A dump of `db` in one of its own formats.
fn dump(db: &Database, format: BackupFormat) -> Vec<u8> {
    dump_at(db, format, db.engine().snapshot())
}

/// The database as it stood at `snapshot`, its dictionary included, as a
/// backup reads it.
fn dump_at(
    db: &Database,
    format: BackupFormat,
    snapshot: coordinode_storage::engine::StorageSnapshot,
) -> Vec<u8> {
    let mut buf = Vec::new();
    let interner =
        coordinode_storage::engine::metadata::load_field_dictionary_at(db.engine(), snapshot)
            .unwrap();
    match format {
        BackupFormat::Json => export::export_json(db.engine(), &interner, 1, &snapshot, &mut buf),
        BackupFormat::Cypher => {
            export::export_cypher(db.engine(), &interner, 1, &snapshot, &mut buf)
        }
        BackupFormat::Binary => {
            export::export_binary(db.engine(), &interner, 1, &snapshot, &mut buf)
        }
        other => panic!("not an export format: {other:?}"),
    }
    .unwrap();
    buf
}

/// A database holding the named people, and their ids in name order.
fn people(names: &[&str]) -> (Database, tempfile::TempDir, Vec<u64>) {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    let mut ids = Vec::new();
    for name in names {
        let rows = db
            .execute_cypher(&format!(
                "CREATE (n:Person {{name: '{name}'}}) RETURN id(n) AS id"
            ))
            .unwrap();
        match rows[0].get("id") {
            Some(coordinode_core::graph::types::Value::Int(id)) => ids.push(*id as u64),
            other => panic!("no id: {other:?}"),
        }
    }
    (db, dir, ids)
}

/// How many nodes `db` holds.
fn node_count(db: &mut Database) -> i64 {
    let rows = db.execute_cypher("MATCH (n) RETURN count(n) AS c").unwrap();
    match rows[0].get("c") {
        Some(coordinode_core::graph::types::Value::Int(c)) => *c,
        other => panic!("no count: {other:?}"),
    }
}

/// Whether a load is recorded as unfinished on `db`.
fn load_recorded(db: &Database) -> bool {
    db.engine()
        .get(
            coordinode_storage::engine::partition::Partition::Schema,
            restore::LOAD_KEY,
        )
        .unwrap()
        .is_some()
}

/// A restore onto a target that already issued the dump's identifiers is
/// refused whole, names them, and writes nothing: a written node would replace
/// the target's own under the same key.
#[test]
fn a_restore_onto_issued_identifiers_is_refused_and_writes_nothing() {
    for format in OWN_FORMATS {
        let (source, _keep, ids) = people(&["Ada", "Bea", "Cal"]);
        let buf = dump(&source, format);

        let (mut target, _keep_target, _) = people(&["Zed"]);
        let refused = target.restore(format, &buf, &forced()).unwrap_err();
        match refused {
            restore::RestoreError::IdentifiersIssued { count, first } => {
                assert_eq!(count, 3, "{format:?}: every issued id counted");
                assert_eq!(first, ids, "{format:?}: the issued ids named");
            }
            other => panic!("{format:?}: expected IdentifiersIssued, got {other:?}"),
        }
        assert_eq!(node_count(&mut target), 1, "{format:?}: nothing written");
        assert!(!load_recorded(&target), "{format:?}: no load recorded");
        let rows = target
            .execute_cypher("MATCH (n:Person) RETURN n.name AS name")
            .unwrap();
        assert_eq!(
            rows[0].get("name"),
            Some(&coordinode_core::graph::types::Value::String("Zed".into())),
            "{format:?}: the target's own node untouched"
        );
    }
}

/// An identifier the target handed out stays issued after its node is
/// deleted: loading a node under it would reinstate a deleted identity.
#[test]
fn a_deleted_identifier_is_still_issued() {
    let (mut target, _keep, ids) = people(&["Gone"]);
    target
        .execute_cypher("MATCH (n:Person) DETACH DELETE n")
        .unwrap();
    assert_eq!(node_count(&mut target), 0);

    let dump = format!(
        r#"{{"type":"node","id":{},"labels":["Person"],"properties":{{"name":"Back"}}}}"#,
        ids[0]
    );
    let refused = target
        .restore(
            BackupFormat::Json,
            &dump.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap_err();
    assert!(
        matches!(
            refused,
            restore::RestoreError::IdentifiersIssued { count: 1, .. }
        ),
        "a deleted id must stay issued, got {refused:?}"
    );
    assert_eq!(node_count(&mut target), 0, "nothing reinstated");
}

/// An identifier of another origin hint is never allocated by this target, so
/// only a node already stored under it makes it issued.
#[test]
fn a_foreign_hint_identifier_is_issued_only_by_a_record() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    // Hint 3, sequence 5.
    let foreign = (3u64 << 44) | 5;
    let dump = format!(
        r#"{{"type":"node","id":{foreign},"labels":["Person"],"properties":{{"name":"Far"}}}}"#
    );

    db.restore(
        BackupFormat::Json,
        &dump.as_bytes(),
        &RestoreOptions::default(),
    )
    .expect("a foreign id no record holds loads");
    let again = db
        .restore(
            BackupFormat::Json,
            &dump.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap_err();
    assert!(
        matches!(&again, restore::RestoreError::IdentifiersIssued { count: 1, first } if first == &[foreign]),
        "a stored foreign id is issued, got {again:?}"
    );

    let rows = db
        .execute_cypher("CREATE (n:Person {name: 'Near'}) RETURN id(n) AS id")
        .unwrap();
    assert_ne!(
        rows[0].get("id"),
        Some(&coordinode_core::graph::types::Value::Int(foreign as i64)),
        "the local allocator never hands out a foreign id"
    );
    assert_eq!(node_count(&mut db), 2);
}

/// `force` relaxes the compatibility gates of a binary dump, never the
/// identifier check: overwriting nodes is not a compatibility question.
#[test]
fn force_does_not_bypass_the_identifier_check() {
    let (source, _keep, _) = people(&["Ada"]);
    let buf = dump(&source, BackupFormat::Binary);
    let (mut target, _keep_target, _) = people(&["Zed"]);

    let refused = target
        .restore(BackupFormat::Binary, &buf, &forced())
        .unwrap_err();
    assert!(
        matches!(refused, restore::RestoreError::IdentifiersIssued { .. }),
        "force must not bypass the identifier check, got {refused:?}"
    );
    assert_eq!(node_count(&mut target), 1);
}

/// Record a load of `input` as unfinished on `db`.
fn record_load(db: &Database, input: &[u8], max_sequence: u64) {
    use sha2::Digest as _;

    let digest: [u8; 32] = sha2::Sha256::digest(input).into();
    db.engine()
        .put(
            coordinode_storage::engine::partition::Partition::Schema,
            restore::LOAD_KEY,
            &restore::load_record(&digest, max_sequence),
        )
        .unwrap();
}

/// A load interrupted after its record was written completes when the same
/// input is loaded again, whether none or all of its nodes were already in:
/// its own nodes are not taken for collisions, and a node created afterwards
/// still gets a fresh id.
#[test]
fn an_interrupted_load_completes_when_rerun_with_the_same_input() {
    for format in OWN_FORMATS {
        let (source, _keep, ids) = people(&["Ada", "Bea"]);
        let buf = dump(&source, format);
        let max = ids.iter().copied().max().unwrap();
        let record_load = |db: &Database| record_load(db, &buf, max);

        // Interrupted before it took its sequences, so before any record.
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        record_load(&db);
        db.restore(format, &buf, &RestoreOptions::default())
            .unwrap_or_else(|e| panic!("{format:?}: resume from nothing: {e:?}"));
        assert_eq!(node_count(&mut db), 2, "{format:?}");
        assert!(!load_recorded(&db), "{format:?}: load finished");

        // Interrupted after the last record, before the load was closed, and
        // the process gone: its sequences are taken under its own token, so
        // the rerun after a reopen knows the nodes it finds are its own.
        record_load(&db);
        db.persist().unwrap();
        drop(db);
        let mut db = Database::open(dir.path()).unwrap();
        assert!(
            load_recorded(&db),
            "{format:?}: the record survives a reopen"
        );
        db.restore(format, &buf, &RestoreOptions::default())
            .unwrap_or_else(|e| panic!("{format:?}: resume from everything: {e:?}"));
        assert_eq!(node_count(&mut db), 2, "{format:?}: no node doubled");
        assert!(!load_recorded(&db), "{format:?}: load finished");

        let rows = db
            .execute_cypher("CREATE (n:Person {name: 'Cal'}) RETURN id(n) AS id")
            .unwrap();
        match rows[0].get("id") {
            Some(coordinode_core::graph::types::Value::Int(id)) => {
                assert!(!ids.contains(&(*id as u64)), "{format:?}: fresh id {id}")
            }
            other => panic!("no id: {other:?}"),
        }
        assert_eq!(node_count(&mut db), 3, "{format:?}");
    }
}

/// A load that may have written records holds the target until the same
/// input completes it: a different input is refused before it writes
/// anything. A load that stopped before taking its sequences wrote nothing,
/// so it holds nothing and a different input proceeds.
#[test]
fn an_unfinished_load_refuses_a_different_input() {
    let (source, _keep, _) = people(&["Ada"]);
    let buf = dump(&source, BackupFormat::Json);
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();

    // A load of identifiers of other hints only writes from its start.
    record_load(&db, b"another input", 0);
    let refused = db
        .restore(BackupFormat::Json, &buf, &RestoreOptions::default())
        .unwrap_err();
    assert!(
        matches!(refused, restore::RestoreError::UnfinishedLoad),
        "got {refused:?}"
    );
    assert_eq!(node_count(&mut db), 0, "nothing written");
    assert!(load_recorded(&db), "the unfinished load stays recorded");

    // A load whose sequences no grant took never reached its records.
    record_load(&db, b"another input", 7);
    db.restore(BackupFormat::Json, &buf, &RestoreOptions::default())
        .expect("a load that wrote nothing holds nothing");
    assert_eq!(node_count(&mut db), 1);
    assert!(!load_recorded(&db), "the load finished");
}

/// Imports that bring their own numbering (Hetionet from 0, APOC with the
/// source's ids) keep it, raise the lease past it, and refuse a second load
/// onto the nodes the first one wrote.
#[test]
fn imported_identifiers_are_never_issued_again() {
    let hetio = concat!(
        r#"{"nodes":["#,
        r#"{"kind":"Gene","identifier":1,"name":"A","data":{}},"#,
        r#"{"kind":"Gene","identifier":2,"name":"B","data":{}}"#,
        r#"],"edges":[]}"#,
    );
    let apoc = concat!(
        r#"{"type":"node","id":"7","labels":["Gene"],"properties":{"name":"A"}}"#,
        "\n",
        r#"{"type":"node","id":"9","labels":["Gene"],"properties":{"name":"B"}}"#,
    );
    for (format, input) in [
        (BackupFormat::HetioJson, hetio),
        (BackupFormat::ApocJson, apoc),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.restore(format, &input.as_bytes(), &RestoreOptions::default())
            .unwrap_or_else(|e| panic!("{format:?}: {e:?}"));
        let loaded: Vec<i64> = db
            .execute_cypher("MATCH (n:Gene) RETURN id(n) AS id")
            .unwrap()
            .iter()
            .filter_map(|r| match r.get("id") {
                Some(coordinode_core::graph::types::Value::Int(id)) => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(loaded.len(), 2, "{format:?}");

        let rows = db
            .execute_cypher("CREATE (n:Gene {name: 'C'}) RETURN id(n) AS id")
            .unwrap();
        match rows[0].get("id") {
            Some(coordinode_core::graph::types::Value::Int(id)) => {
                assert!(!loaded.contains(id), "{format:?}: fresh id {id}")
            }
            other => panic!("no id: {other:?}"),
        }
        assert_eq!(node_count(&mut db), 3, "{format:?}: nothing replaced");

        let again = db
            .restore(format, &input.as_bytes(), &RestoreOptions::default())
            .unwrap_err();
        assert!(
            matches!(
                again,
                restore::RestoreError::IdentifiersIssued { count: 2, .. }
            ),
            "{format:?}: got {again:?}"
        );
    }
}

/// The text formats' hex reads back what it wrote, in either case, and
/// refuses an odd length or a non-hex character instead of guessing.
#[test]
fn hex_round_trips_and_refuses_malformed_text() {
    use super::export::hex;

    let bytes: Vec<u8> = (0..=255).collect();
    let text = hex::encode(&bytes);
    assert_eq!(text.len(), 512);
    assert_eq!(&text[..8], "00010203");
    assert_eq!(hex::decode(&text), Some(bytes.clone()));
    assert_eq!(hex::decode(&text.to_uppercase()), Some(bytes));
    assert_eq!(hex::decode(""), Some(Vec::new()));
    assert_eq!(hex::decode("abc"), None, "odd length");
    assert_eq!(hex::decode("0g"), None, "not a hex digit");
}

/// A string value that holds the text of a cypher comment marker stays a
/// value: only a comment that ends the line counts, so the node is not taken
/// for a temporal version and the edge not for a discriminated instance.
#[test]
fn a_string_holding_a_comment_marker_is_not_taken_for_one() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE (:Note {body: 'x; // valid_from 5'}), (:Note {body: 'y'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (a:Note {body: 'y'}), (b:Note {body: 'x; // valid_from 5'}) \
         CREATE (a)-[:REFS {why: 'z; // discriminator ab'}]->(b)",
    )
    .unwrap();
    let buf = dump(&db, BackupFormat::Cypher);

    let dir2 = tempfile::tempdir().unwrap();
    let mut db2 = Database::open(dir2.path()).unwrap();
    db2.restore(BackupFormat::Cypher, &buf, &RestoreOptions::default())
        .unwrap();
    let rows = db2
        .execute_cypher("MATCH (:Note)-[r:REFS]->(b:Note) RETURN b.body AS body, r.why AS why")
        .unwrap();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        rows[0].get("body"),
        Some(&Value::String("x; // valid_from 5".into()))
    );
    assert_eq!(
        rows[0].get("why"),
        Some(&Value::String("z; // discriminator ab".into()))
    );
}

/// What a restore can leave in its target: the position of the engine's
/// sequence, an unfinished load's record, the nodes and the dictionary
/// bindings.
///
/// The sequence is shared by writes and by the timestamps reads draw (a
/// query here takes one), so `seqno` is read right before and right after
/// the restore, with no read in between; a restore that writes nothing
/// leaves it where it was.
#[derive(Debug, PartialEq)]
struct TargetState {
    seqno: u64,
    load_recorded: bool,
    nodes: i64,
    bindings: usize,
}

/// The target's state, its sequence position given as `seqno`: the
/// queries this makes move the sequence, so the caller reads it apart.
fn target_state(db: &mut Database, seqno: u64) -> TargetState {
    TargetState {
        seqno,
        load_recorded: load_recorded(db),
        nodes: node_count(db),
        bindings: db.interner().unwrap().iter().count(),
    }
}

/// Restore `dump` into a fresh database: the outcome, and the target's
/// state just before and just after the restore.
fn restore_into_fresh(
    dump: &[u8],
    options: &RestoreOptions<'_>,
) -> (
    Result<restore::RestoreStats, restore::RestoreError>,
    TargetState,
    TargetState,
) {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    let rest_before = target_state(&mut db, 0);
    let before = TargetState {
        seqno: db.engine().current_seqno(),
        ..rest_before
    };
    let outcome = db.restore(BackupFormat::Binary, &dump, options);
    let seqno_after = db.engine().current_seqno();
    let after = target_state(&mut db, seqno_after);
    (outcome, before, after)
}

/// A whole binary dump of one node: its manifest, its dictionary and the
/// node, which a restore writes.
fn one_node_dump() -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE (:User {name: 'Alice'})").unwrap();
    let mut buf = Vec::new();
    let snapshot = db.engine().snapshot();
    export::export_binary(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut buf).unwrap();
    buf
}

/// An edge type a dump brings is held to its own properties: one whose
/// resolved discriminator they no longer give is refused in both formats that
/// carry a schema, forced too, before the node ahead of it is written; the
/// same dump with the definition as it was resolved is restored whole.
#[test]
fn a_restore_refuses_an_edge_type_its_properties_do_not_identify() {
    use coordinode_core::schema::definition::{
        EdgeTypeSchema, PropertyDef, PropertyType, encode_edge_type_current_revision_key,
        encode_edge_type_schema_key,
    };

    let mut sound = EdgeTypeSchema::new("ASSERTS");
    sound.set_temporal(true);
    sound.add_property(PropertyDef::new("fact_id", PropertyType::Binary).not_null());
    sound.resolve_identity(Some("fact_id")).unwrap();
    let mut undeclared = sound.clone();
    undeclared.remove_property("fact_id");
    let mut retyped = sound.clone();
    retyped.add_property(PropertyDef::new("fact_id", PropertyType::String).not_null());
    let mut bounded = sound.clone();
    bounded.add_property(PropertyDef::new("valid_to", PropertyType::Binary));

    let dump_with = |format: BackupFormat, schema: &EdgeTypeSchema| -> Vec<u8> {
        if format == BackupFormat::Json {
            let node = r#"{"type":"node","id":1,"labels":["User"],"properties":{}}"#;
            let line = serde_json::json!({ "type": "edge_type_schema", "schema": schema });
            return format!("{node}\n{line}\n").into_bytes();
        }
        let mut dump = one_node_dump();
        dump.extend(encode_dump(&[
            export::BackupEntry::Schema {
                key: encode_edge_type_schema_key(&schema.name, schema.schema_revision),
                value: schema.to_msgpack().unwrap(),
            },
            export::BackupEntry::Schema {
                key: encode_edge_type_current_revision_key(&schema.name),
                value: schema.schema_revision.to_be_bytes().to_vec(),
            },
        ]));
        dump
    };

    for format in [BackupFormat::Json, BackupFormat::Binary] {
        for (schema, why) in [
            (&undeclared, "does not declare"),
            (&retyped, "another type"),
            (&bounded, "'valid_to' is a TIMESTAMP"),
        ] {
            for options in [RestoreOptions::default(), forced()] {
                let dir = tempfile::tempdir().unwrap();
                let mut db = Database::open(dir.path()).unwrap();
                let error = db
                    .restore(format, &dump_with(format, schema), &options)
                    .unwrap_err();
                assert!(
                    matches!(&error, restore::RestoreError::InvalidFormat(m) if m.contains(why)),
                    "{format:?} {why}: {error:?}"
                );
                assert!(!load_recorded(&db), "{format:?} {why}");
                assert_eq!(node_count(&mut db), 0, "{format:?} {why}");
                assert!(
                    db.edge_type_schemas().unwrap().is_empty(),
                    "{format:?} {why}"
                );
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.restore(
            format,
            &dump_with(format, &sound),
            &RestoreOptions::default(),
        )
        .unwrap();
        assert_eq!(node_count(&mut db), 1, "{format:?}");
        assert_eq!(
            db.edge_type_schemas().unwrap(),
            std::slice::from_ref(&sound),
            "{format:?}"
        );
    }
}

/// An edge instance whose full key is one byte past what the engine admits is
/// refused in every format, forced too, before the sound node ahead of it or
/// the record of the load is written; one filling the longest key is
/// restored whole and read back by its exact value.
#[test]
fn a_restore_refuses_an_edge_key_past_the_longest_before_writing() {
    use coordinode_core::graph::edge::{
        EdgeProperties, MAX_EDGEPROP_KEY_LEN, edgeprop_instance_key_len,
        encode_edgeprop_instance_key,
    };
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::graph::types::Value;
    use coordinode_modality::{EdgeStore as _, LocalEdgeStore};
    use coordinode_storage::engine::transaction::Transaction;

    let (a, b) = (NodeId::from_raw(1), NodeId::from_raw(2));
    let dump_with = |format: BackupFormat, discriminator: &[u8]| -> Vec<u8> {
        let hex = export::hex::encode(discriminator);
        match format {
            BackupFormat::Json => format!(
                "{}\n{}\n",
                r#"{"type":"node","id":1,"labels":["User"],"properties":{}}"#,
                serde_json::json!({
                    "type": "edge",
                    "source": 1,
                    "target": 2,
                    "edge_type": "ASSERTS",
                    "discriminator": hex,
                    "properties": {},
                })
            )
            .into_bytes(),
            BackupFormat::Cypher => format!(
                "CREATE (n1:User);\nCREATE (n1)-[:ASSERTS]->(n2){} {hex}\n",
                restore::CYPHER_DISCRIMINATOR
            )
            .into_bytes(),
            _ => {
                let mut dump = one_node_dump();
                dump.extend(encode_dump(&[export::BackupEntry::EdgeProp {
                    key: encode_edgeprop_instance_key("ASSERTS", a, b, discriminator),
                    value: EdgeProperties::new().to_msgpack().unwrap(),
                }]));
                dump
            }
        }
    };
    let room = MAX_EDGEPROP_KEY_LEN - edgeprop_instance_key_len("ASSERTS", 0);
    let longest = vec![7_u8; room];
    let longer = vec![7_u8; room + 1];

    for format in [
        BackupFormat::Json,
        BackupFormat::Cypher,
        BackupFormat::Binary,
    ] {
        for options in [RestoreOptions::default(), forced()] {
            let dir = tempfile::tempdir().unwrap();
            let mut db = Database::open(dir.path()).unwrap();
            let error = db
                .restore(format, &dump_with(format, &longer), &options)
                .unwrap_err();
            assert!(
                matches!(&error, restore::RestoreError::InvalidFormat(m)
                    if m.contains("65536 bytes")),
                "{format:?}: {error:?}"
            );
            assert!(!load_recorded(&db), "{format:?}");
            assert_eq!(node_count(&mut db), 0, "{format:?}");
        }

        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.restore(
            format,
            &dump_with(format, &longest),
            &RestoreOptions::default(),
        )
        .unwrap();
        assert_eq!(node_count(&mut db), 1, "{format:?}");
        let oracle = db.engine().oracle().expect("a clock");
        let txn = Transaction::begin(db.engine(), Some(&oracle), oracle.next());
        assert_eq!(
            LocalEdgeStore
                .get_props_for(&txn, "ASSERTS", a, b, &Value::Binary(longest.clone()))
                .unwrap(),
            Some(EdgeProperties::new()),
            "{format:?}"
        );
    }
}

/// An empty input is no dump: it has no manifest, so it is refused as one
/// that lacks it, and nothing is written.
#[test]
fn binary_restore_refuses_an_empty_input() {
    let (outcome, before, after) = restore_into_fresh(&[], &RestoreOptions::default());
    assert!(
        matches!(outcome, Err(restore::RestoreError::IncompatibleVersion(_))),
        "an empty input must be refused as missing its manifest, got {outcome:?} \
         (target before {before:?}, after {after:?})"
    );
    assert_eq!(after, before, "the refused restore wrote into its target");
}

/// Forcing lets whole entries without a manifest in, not an input with no
/// entry at all: even an empty database exports its manifest and its
/// dictionary, so an empty input is refused, forced too, and writes
/// nothing.
#[test]
fn binary_restore_refuses_an_empty_input_even_forced() {
    let (outcome, before, after) = restore_into_fresh(&[], &forced());
    assert!(
        matches!(outcome, Err(restore::RestoreError::InvalidFormat(_))),
        "a forced empty input must be refused as holding no dump, got {outcome:?} \
         (target before {before:?}, after {after:?})"
    );
    assert_eq!(after, before, "the refused restore wrote into its target");
}

/// A dump cut inside the four-byte length of an entry is damaged, not
/// ended: whatever whole entries precede the cut, the restore is refused,
/// forced or not, and writes nothing, not even the record of its load.
#[test]
fn binary_restore_refuses_a_dump_cut_inside_an_entry_length() {
    let whole = one_node_dump();
    // The whole dump restores: the cut, not its records, is refused below.
    let (outcome, before, after) = restore_into_fresh(&whole, &RestoreOptions::default());
    assert!(
        outcome.is_ok(),
        "the whole dump did not restore: {outcome:?}"
    );
    assert_eq!(after.nodes, before.nodes + 1, "the whole dump's node");

    let mut failures = Vec::new();
    for cut in 1..=3usize {
        for (forced_restore, options) in [(false, RestoreOptions::default()), (true, forced())] {
            let mut dump = whole.clone();
            // The first `cut` bytes of the next entry's length, little-endian.
            dump.extend_from_slice(&64u32.to_le_bytes()[..cut]);
            let (outcome, before, after) = restore_into_fresh(&dump, &options);
            let refused = matches!(outcome, Err(restore::RestoreError::InvalidFormat(_)));
            if !refused || after != before {
                failures.push(format!(
                    "cut after {cut} length byte(s), forced {forced_restore}: {outcome:?}, \
                     target before {before:?}, after {after:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The type of an edge a text dump brings is known in the target, defined or
/// not: a read over any type finds the edge and deleting its node takes it.
#[test]
fn a_text_restore_makes_the_types_of_its_edges_known() {
    let json = concat!(
        r#"{"type":"node","id":1,"labels":["User"],"properties":{}}"#,
        "\n",
        r#"{"type":"node","id":2,"labels":["User"],"properties":{}}"#,
        "\n",
        r#"{"type":"edge","source":1,"target":2,"edge_type":"KNOWS","properties":{}}"#,
        "\n",
    );
    let cypher = "CREATE (n1:User {});\nCREATE (n2:User {});\nCREATE (n1)-[:KNOWS {}]->(n2);\n";
    for (format, dump) in [(BackupFormat::Json, json), (BackupFormat::Cypher, cypher)] {
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.restore(format, &dump.as_bytes(), &RestoreOptions::default())
            .unwrap();
        assert_eq!(db.edge_type_names().unwrap(), ["KNOWS"], "{format:?}");
        let any = "MATCH ()-[r]->() RETURN r";
        assert_eq!(db.execute_cypher(any).unwrap().len(), 1, "{format:?}");
        db.execute_cypher("MATCH (n:User) DETACH DELETE n").unwrap();
        assert_eq!(db.execute_cypher(any).unwrap().len(), 0, "{format:?}");
    }
}

/// A dump whose definition of a type identifies its edges otherwise than the
/// target stores them is refused in both formats that carry a schema, forced
/// too, before anything is written and with no load left recorded.
#[test]
fn a_restored_definition_the_stored_edges_do_not_fit_is_refused() {
    use coordinode_core::schema::definition::{
        EdgeTypeSchema, encode_edge_type_current_revision_key, encode_edge_type_schema_key,
    };

    let mut schema = EdgeTypeSchema::new("KNOWS");
    schema.set_temporal(true);
    schema.resolve_identity(None).unwrap();
    let json = format!(
        "{}\n",
        serde_json::json!({ "type": "edge_type_schema", "schema": schema })
    )
    .into_bytes();
    let mut binary = one_node_dump();
    binary.extend(encode_dump(&[
        export::BackupEntry::Schema {
            key: encode_edge_type_schema_key("KNOWS", 1),
            value: schema.to_msgpack().unwrap(),
        },
        export::BackupEntry::Schema {
            key: encode_edge_type_current_revision_key("KNOWS"),
            value: 1u64.to_be_bytes().to_vec(),
        },
    ]));
    for (format, dump) in [(BackupFormat::Json, &json), (BackupFormat::Binary, &binary)] {
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.execute_cypher("CREATE (:User)-[:KNOWS]->(:User)")
            .unwrap();
        let refused = db.restore(format, dump, &forced()).unwrap_err();
        assert!(
            matches!(&refused, restore::RestoreError::SchemaMismatch(m) if m.contains("KNOWS")),
            "{format:?}: {refused:?}"
        );
        assert!(!load_recorded(&db), "{format:?}");
        assert!(db.edge_type_schemas().unwrap().is_empty(), "{format:?}");
        let any = "MATCH ()-[r:KNOWS]->() RETURN r";
        assert_eq!(db.execute_cypher(any).unwrap().len(), 1, "{format:?}");
    }
}

/// The edges of a database as rows of ends and `w`, for one type.
fn edges_of(db: &mut Database, edge_type: &str) -> Vec<(i64, i64, Option<i64>)> {
    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher(&format!(
            "MATCH (a)-[r:`{edge_type}`]->(b) RETURN id(a) AS a, id(b) AS b, r.w AS w"
        ))
        .unwrap();
    let mut found: Vec<_> = rows
        .iter()
        .map(|row| match (row.get("a"), row.get("b"), row.get("w")) {
            (Some(Value::Int(a)), Some(Value::Int(b)), w) => {
                let w = match w {
                    Some(Value::Int(w)) => Some(*w),
                    _ => None,
                };
                (*a, *b, w)
            }
            other => panic!("{edge_type}: {other:?}"),
        })
        .collect();
    found.sort_unstable();
    found
}

/// A database of the nodes `ids`, loaded under those ids.
fn nodes_with_ids(ids: &[u64]) -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    let nodes: String = ids
        .iter()
        .map(|id| format!(r#"{{"type":"node","id":{id},"labels":["N"],"properties":{{}}}}"#) + "\n")
        .collect();
    db.restore(
        BackupFormat::Json,
        &nodes.as_bytes(),
        &RestoreOptions::default(),
    )
    .unwrap();
    (db, dir)
}

/// Every edge comes through every format, whatever bytes the id of its source
/// has and whatever its type is named, and each is counted, as the edge it is
/// and not as the list it is stored in.
/// Bug prevented: an edge whose source id had a byte over 127 was left out of
/// a text dump without a word, and no count told it.
#[test]
fn a_dump_holds_every_edge_whatever_its_source_and_type() {
    use coordinode_core::graph::types::Value;
    const TYPES: [&str; 5] = ["KNOWS", "KNOWS:CLOSE", "to {x} ]->(n1)", "a`b", ")-["];
    let (mut source, _keep) = nodes_with_ids(&[1, 128, 200, 0x3A3A]);
    for (w, edge_type) in TYPES.into_iter().enumerate() {
        let edge = |from: u64, to: u64, properties: &str| {
            format!(
                r#"{{"type":"edge","source":{from},"target":{to},"edge_type":{},"properties":{properties}}}"#,
                serde_json::Value::from(edge_type)
            ) + "\n"
        };
        let dump = edge(128, 1, &format!(r#"{{"w":{w}}}"#))
            + &edge(128, 200, "{}")
            + &edge(0x3A3A, 1, "{}")
            + &edge(1, 128, r#"{"note":"]->(n1) {x} )-["}"#);
        source
            .restore(
                BackupFormat::Json,
                &dump.as_bytes(),
                &RestoreOptions::default(),
            )
            .unwrap();
    }
    source
        .execute_cypher("MATCH (n:N) WHERE id(n) = 1 SET n.note = ')-[ ]->(n1) {x}'")
        .unwrap();

    for format in OWN_FORMATS {
        let mut buf = Vec::new();
        let snapshot = source.engine().snapshot();
        let interner = source.interner().unwrap();
        let export = match format {
            BackupFormat::Json => export::export_json,
            BackupFormat::Cypher => export::export_cypher,
            _ => export::export_binary,
        };
        let exported = export(source.engine(), &interner, 1, &snapshot, &mut buf).unwrap();
        assert_eq!(exported.edges, 20, "{format:?}");

        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        let restored = db
            .restore(format, &buf, &RestoreOptions::default())
            .unwrap();
        assert_eq!((restored.nodes, restored.edges), (4, 20), "{format:?}");
        let mut names = db.edge_type_names().unwrap();
        names.sort_unstable();
        let mut used = TYPES;
        used.sort_unstable();
        assert_eq!(names, used, "{format:?}");
        let note = db
            .execute_cypher("MATCH (n:N) WHERE id(n) = 1 RETURN n.note AS note")
            .unwrap();
        assert_eq!(
            note[0].get("note"),
            Some(&Value::String(")-[ ]->(n1) {x}".into())),
            "{format:?}"
        );
        for (w, edge_type) in ["KNOWS", "KNOWS:CLOSE"].into_iter().enumerate() {
            let expected = [
                (1, 128, None),
                (128, 1, Some(w as i64)),
                (128, 200, None),
                (0x3A3A, 1, None),
            ];
            assert_eq!(edges_of(&mut db, edge_type), expected, "{format:?}");
        }
    }
}

/// A label that is no plain identifier is one label after a cypher dump too;
/// a name a line of it cannot hold fails the export.
#[test]
fn a_cypher_dump_quotes_the_names_that_need_it() {
    let (mut db, _keep, _) = people(&["Ada"]);
    db.execute_cypher("CREATE (:`Two:Parts` {k: 1})").unwrap();
    let buf = dump(&db, BackupFormat::Cypher);
    let text = String::from_utf8(buf.clone()).unwrap();
    assert!(
        text.contains(":`Two:Parts` {") && text.contains(":Person {"),
        "{text}"
    );
    let dir = tempfile::tempdir().unwrap();
    let mut restored = Database::open(dir.path()).unwrap();
    restored
        .restore(BackupFormat::Cypher, &buf, &RestoreOptions::default())
        .unwrap();
    for (label, count) in [("`Two:Parts`", 1), ("Two", 0), ("Parts", 0), ("Person", 1)] {
        let found = restored
            .execute_cypher(&format!("MATCH (n:{label}) RETURN n"))
            .unwrap();
        assert_eq!(found.len(), count, "{label}");
    }

    let (db, _keep) = nodes_with_ids(&[1, 2]);
    let edge = r#"{"type":"edge","source":1,"target":2,"edge_type":"two\nlines","properties":{}}"#;
    db.restore(
        BackupFormat::Json,
        &edge.as_bytes(),
        &RestoreOptions::default(),
    )
    .unwrap();
    let mut out = Vec::new();
    let snapshot = db.engine().snapshot();
    let refused =
        export::export_cypher(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut out);
    assert!(
        matches!(&refused, Err(export::ExportError::Serialization(m)) if m.contains("line break")),
        "{refused:?}"
    );
}

/// Pieces of a cypher dump that name no edge or no node are refused whole.
#[test]
fn malformed_cypher_names_are_refused() {
    for line in [
        "CREATE (n1)-[:`OPEN]->(n2);",
        "CREATE (n1)-[:A:B]->(n2);",
        "CREATE (n1)-[]->(n2);",
        "CREATE (n1)-[:A {w: 1]->(n2);",
        "CREATE (n1:`Open {w: 1});",
        "CREATE (n:User);",
        "CREATE (n1:User w: 1});",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path()).unwrap();
        let refused = db.restore(
            BackupFormat::Cypher,
            &line.as_bytes(),
            &RestoreOptions::default(),
        );
        assert!(
            matches!(refused, Err(restore::RestoreError::InvalidFormat(_))),
            "{line}: {refused:?}"
        );
    }
}

/// The binary dump of `1 -> 2` and `1 -> 200` under a type known only by its
/// use, only the first with the properties `first`.
fn undefined_edges_dump(edge_type: &str, first: &str) -> Vec<u8> {
    undefined_edges_dump_among(&[1, 2, 200], edge_type, first)
}

/// The records stored in `part` under `prefix`, whether or not a query can
/// name the labels of their nodes.
fn records_under(
    db: &Database,
    part: coordinode_storage::engine::partition::Partition,
    prefix: &[u8],
) -> usize {
    let engine = db.engine();
    let records = engine.snapshot_prefix_scan(&engine.snapshot(), part, prefix);
    records.unwrap().len()
}

/// The node records stored.
fn node_rows(db: &Database) -> usize {
    use coordinode_storage::engine::partition::Partition;
    records_under(db, Partition::Node, b"node:")
}

/// [`undefined_edges_dump`] of a database of the nodes `ids`.
fn undefined_edges_dump_among(ids: &[u64], edge_type: &str, first: &str) -> Vec<u8> {
    let (source, _keep) = nodes_with_ids(ids);
    let edges: String = [(2, first), (200, "{}")]
        .map(|(to, properties)| {
            format!(
                r#"{{"type":"edge","source":1,"target":{to},"edge_type":"{edge_type}","properties":{properties}}}"#
            ) + "\n"
        })
        .concat();
    source
        .restore(
            BackupFormat::Json,
            &edges.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap();
    dump(&source, BackupFormat::Binary)
}

/// A binary dump whose edges do not fit the definition their type has in the
/// target is refused before anything of it is written, forced too: an edge
/// without the property every one must have, a value of another type, and an
/// edge that is the only one of its pair where the definition tells several
/// apart.
/// Bug prevented: the postings and the records were written as they were and
/// the target held edges its own definition forbids.
#[test]
fn a_binary_dump_is_held_to_the_definitions_of_the_target() {
    use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
    let defined = |name: &str, change: &dyn Fn(&mut EdgeTypeSchema), by: Option<&str>| {
        let mut schema = EdgeTypeSchema::new(name);
        change(&mut schema);
        schema.resolve_identity(by).unwrap();
        schema
    };
    let int = || PropertyDef::new("w", PropertyType::Int);
    let required: &dyn Fn(&mut EdgeTypeSchema) = &|s| s.add_property(int().not_null());
    let optional: &dyn Fn(&mut EdgeTypeSchema) = &|s| s.add_property(int());
    let by_c: &dyn Fn(&mut EdgeTypeSchema) =
        &|s| s.add_property(PropertyDef::new("c", PropertyType::String).not_null());
    let temporal: &dyn Fn(&mut EdgeTypeSchema) = &|s| s.set_temporal(true);

    let cases: [(EdgeTypeSchema, &str, Option<&[&str]>); 10] = [
        (
            defined("KNOWS", required, None),
            "{}",
            Some(&["node:1 -> node:2:", "NOT NULL violation: 'w'"]),
        ),
        (
            defined("KNOWS", required, None),
            r#"{"w":1}"#,
            Some(&["node:1 -> node:200:", "NOT NULL violation: 'w'"]),
        ),
        (
            defined("KNOWS", required, None),
            r#"{"w":"x"}"#,
            Some(&["node:1 -> node:2:", "type mismatch for 'w'"]),
        ),
        (
            defined("KNOWS", optional, None),
            r#"{"w":"x"}"#,
            Some(&["node:1 -> node:2:", "type mismatch for 'w'"]),
        ),
        (
            defined("KNOWS", by_c, Some("c")),
            "{}",
            Some(&["node:1 -> node:2:", "identifies relationships"]),
        ),
        (
            defined("KNOWS", by_c, Some("c")),
            r#"{"c":"x"}"#,
            Some(&["node:1 -> node:2:", "identifies relationships"]),
        ),
        (
            defined("KNOWS", temporal, None),
            "{}",
            Some(&["node:1 -> node:2:", "identifies relationships"]),
        ),
        // What a definition admits, and what it says nothing of.
        (
            defined("KNOWS", optional, None),
            r#"{"w":1,"note":"n"}"#,
            None,
        ),
        (defined("KNOWS:CLOSE", required, None), "{}", None),
        (defined("KNOW", by_c, Some("c")), "{}", None),
    ];
    for (definition, first, broken) in cases {
        let what = format!("{} {first} {:?}", definition.name, definition.properties);
        let input = undefined_edges_dump("KNOWS", first);
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        db.define_edge_type(definition).unwrap();
        let outcome = db.restore(BackupFormat::Binary, &input, &forced());
        let edges = db.execute_cypher("MATCH ()-[r]->() RETURN r").unwrap();
        match broken {
            Some(broken) => {
                assert!(
                    matches!(&outcome, Err(restore::RestoreError::SchemaMismatch(m))
                        if m.contains("edge type 'KNOWS'")
                            && broken.iter().all(|part| m.contains(part))),
                    "{what}: {outcome:?}"
                );
                assert_eq!((node_count(&mut db), edges.len()), (0, 0), "{what}");
                assert!(!load_recorded(&db), "{what}");
            }
            None => {
                assert_eq!(outcome.expect(&what).edges, 2, "{what}");
                assert_eq!((node_count(&mut db), edges.len()), (3, 2), "{what}");
            }
        }
    }
}

/// A dump whose postings do not decode, or are out of the order an export
/// writes, is refused before anything of it is written.
#[test]
fn a_binary_dump_with_unreadable_postings_is_refused() {
    use coordinode_core::graph::edge::{PostingList, encode_adj_key_forward};
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
    let posting = |source: u64| export::BackupEntry::Adj {
        key: encode_adj_key_forward("KNOWS", NodeId::from_raw(source)),
        value: PostingList::from_sorted(vec![9]).to_bytes().unwrap(),
    };
    let unnamed = export::BackupEntry::Adj {
        key: b"adj:KNOWS".to_vec(),
        value: PostingList::new().to_bytes().unwrap(),
    };
    let garbled = export::BackupEntry::Adj {
        key: encode_adj_key_forward("KNOWS", NodeId::from_raw(1)),
        value: b"\xc1".to_vec(),
    };
    for (what, entries) in [
        ("names no edge type", vec![unnamed]),
        ("adjacency posting", vec![garbled]),
        ("key order", vec![posting(2), posting(1)]),
    ] {
        let mut input = one_node_dump();
        input.extend(encode_dump(&entries));
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        // Of another type: the order is that of the whole dump.
        let mut schema = EdgeTypeSchema::new("LIKES");
        schema.add_property(PropertyDef::new("w", PropertyType::Int).not_null());
        schema.resolve_identity(None).unwrap();
        db.define_edge_type(schema).unwrap();
        let refused = db.restore(BackupFormat::Binary, &input, &forced());
        assert!(
            matches!(&refused, Err(restore::RestoreError::InvalidFormat(m)) if m.contains(what)),
            "{what}: {refused:?}"
        );
        assert_eq!(node_count(&mut db), 0, "{what}");
        assert!(!load_recorded(&db), "{what}");
    }
}

/// What a database of one node and one edge stores of each, by name, read
/// from the records themselves.
type StoredProperties = std::collections::BTreeMap<String, coordinode_core::graph::types::Value>;

fn stored_properties(db: &Database) -> (StoredProperties, StoredProperties) {
    use coordinode_core::graph::edge::decode_edge_props;
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_storage::engine::partition::Partition;
    let interner = db.interner().unwrap();
    let only = |part, prefix: &[u8]| {
        let mut rows: Vec<Vec<u8>> = db
            .engine()
            .prefix_scan(part, prefix)
            .unwrap()
            .map(|row| row.into_inner().unwrap().1.to_vec())
            .collect();
        assert_eq!(rows.len(), 1, "{part:?}");
        rows.remove(0)
    };
    let name = |id: u32| interner.resolve(id).unwrap().to_string();
    let node = NodeRecord::from_msgpack(&only(Partition::Node, b"node:")).unwrap();
    let edge = decode_edge_props(&only(Partition::EdgeProp, b"edgeprop:")).unwrap();
    (
        node.props
            .into_iter()
            .map(|(id, v)| (name(id), v))
            .collect(),
        edge.into_iter().map(|(id, v)| (name(id), v)).collect(),
    )
}

/// `source` through a dump in `format`, in a database of its own.
fn through_dump(source: &Database, format: BackupFormat) -> (Database, tempfile::TempDir) {
    let input = dump(source, format);
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    db.restore(format, &input, &RestoreOptions::default())
        .unwrap_or_else(|e| panic!("{format:?}: {e:?}"));
    (db, dir)
}

/// Every stored value comes through every format as the value it is, of a
/// node and of an edge, by itself and within others.
/// Bug prevented: a BINARY and a BLOB came back from a text dump as a MAP of
/// their hex, a VECTOR as an ARRAY, an infinite FLOAT as nothing, and a MAP
/// that merely has the field `_timestamp` as a TIMESTAMP.
#[test]
fn a_dump_keeps_the_type_and_the_bytes_of_every_value() {
    use coordinode_core::graph::types::{GeoValue, Value};
    const BYTES: [u8; 4] = [0x00, 0x80, 0xff, 0x3a];
    let text = |s: &str| rmpv::Value::String(s.into());
    let map = |fields: &[(&str, Value)]| {
        Value::Map(
            fields
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
        )
    };
    let hex = || Value::String("ff".into());
    let values = [
        ("binary", Value::Binary(BYTES.to_vec())),
        ("binary_empty", Value::Binary(Vec::new())),
        ("blob", Value::Blob(BYTES.to_vec())),
        ("blob_empty", Value::Blob(Vec::new())),
        ("vector", Value::Vector(vec![0.1, -2.0, f32::MAX])),
        (
            "multi_vector",
            Value::MultiVector(vec![vec![0.1], vec![2.0]]),
        ),
        ("time", Value::Timestamp(-5)),
        (
            "place",
            Value::Geo(GeoValue::Point {
                lat: 1.5,
                lon: -2.5,
            }),
        ),
        ("whole_float", Value::Float(3.0)),
        ("infinite", Value::Float(f64::NEG_INFINITY)),
        (
            "within_array",
            Value::Array(vec![
                Value::Binary(BYTES.to_vec()),
                Value::Array(vec![Value::Blob(BYTES.to_vec()), Value::Binary(Vec::new())]),
            ]),
        ),
        ("map_like_binary", map(&[("_binary", hex())])),
        (
            "map_beside",
            map(&[("_binary", hex()), ("other", Value::Int(1))]),
        ),
        (
            "map_like_time",
            map(&[("_timestamp", Value::Int(1)), ("other", Value::Int(2))]),
        ),
        ("map_like_blob", map(&[("_blob_ref", hex())])),
        (
            "maps_within",
            Value::Array(vec![
                map(&[("_binary", hex())]),
                map(&[("_map", map(&[("_document", Value::Int(1))]))]),
            ]),
        ),
        (
            "document",
            Value::Document(rmpv::Value::Map(vec![
                (text("z"), rmpv::Value::Binary(BYTES.to_vec())),
                (text("a"), rmpv::Value::Binary(Vec::new())),
                (text("large"), rmpv::Value::from(u64::MAX)),
                (text("single"), rmpv::Value::F32(0.1)),
                (text("infinite"), rmpv::Value::F64(f64::INFINITY)),
                (rmpv::Value::from(7), text("by number")),
                (
                    text("like"),
                    rmpv::Value::Array(vec![rmpv::Value::Map(vec![(text("_binary"), text("ff"))])]),
                ),
            ])),
        ),
    ];
    let pattern = values
        .iter()
        .map(|(name, _)| format!("{name}: ${name}"))
        .collect::<Vec<_>>()
        .join(", ");
    let dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(dir.path()).unwrap();
    source
        .execute_cypher_with_params(
            &format!("CREATE (n:N {{{pattern}}})-[:T {{{pattern}}}]->(n)"),
            values
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
        )
        .unwrap();
    let written = stored_properties(&source);
    for (kind, stored) in [("node", &written.0), ("edge", &written.1)] {
        assert_eq!(stored.len(), values.len(), "{kind}");
        for name in ["binary", "binary_empty", "blob", "blob_empty", "vector"] {
            let value = values.iter().find(|(n, _)| *n == name).map(|(_, v)| v);
            assert_eq!(stored.get(name), value, "{kind} {name}");
        }
    }

    for format in OWN_FORMATS {
        let (restored, _keep) = through_dump(&source, format);
        let found = stored_properties(&restored);
        for (kind, stored, written) in [
            ("node", &found.0, &written.0),
            ("edge", &found.1, &written.1),
        ] {
            let changed: Vec<_> = written
                .iter()
                .filter(|(name, value)| stored.get(*name) != Some(value))
                .map(|(name, value)| (name, value, stored.get(name)))
                .collect();
            assert!(changed.is_empty(), "{format:?} {kind}: {changed:#?}");
            assert_eq!(stored.len(), written.len(), "{format:?} {kind}");
        }
    }
}

/// A property keeps its exact name through every format, of a node and of an
/// edge; a name a line of a cypher dump cannot hold fails that export.
/// Bug prevented: a cypher dump wrote the names as they were, so `a:b` broke
/// its restore and ` w ` came back as `w`.
#[test]
fn a_dump_keeps_the_name_of_every_property() {
    use coordinode_core::graph::types::Value;
    const NAMES: [&str; 14] = [
        "w",
        " w ",
        "a:b",
        "a,b",
        "a`b",
        "`",
        "``",
        "a}",
        "{a",
        "[",
        "say \"a: 1, b\"",
        "1st",
        "имя",
        "]->(n1)",
    ];
    let properties: serde_json::Map<String, serde_json::Value> = NAMES
        .iter()
        .zip(1i64..)
        .map(|(name, i)| ((*name).to_owned(), serde_json::json!(["a, b: `", i])))
        .collect();
    let node = serde_json::json!(
        {"type": "node", "id": 1, "labels": ["N"], "properties": properties}
    );
    let edge = serde_json::json!({
        "type": "edge", "source": 1, "target": 1, "edge_type": "T", "properties": properties,
    });
    let dir = tempfile::tempdir().unwrap();
    let source = Database::open(dir.path()).unwrap();
    let input = format!("{node}\n{edge}\n");
    source
        .restore(
            BackupFormat::Json,
            &input.as_bytes(),
            &RestoreOptions::default(),
        )
        .unwrap();
    let written: StoredProperties = NAMES
        .iter()
        .zip(1i64..)
        .map(|(name, i)| {
            let value = Value::Array(vec![Value::String("a, b: `".into()), Value::Int(i)]);
            ((*name).to_owned(), value)
        })
        .collect();
    let written = (written.clone(), written);
    assert_eq!(stored_properties(&source), written);
    for format in OWN_FORMATS {
        let (restored, _keep) = through_dump(&source, format);
        assert_eq!(stored_properties(&restored), written, "{format:?}");
    }

    let (db, _keep) = nodes_with_ids(&[1, 2]);
    let edge =
        r#"{"type":"edge","source":1,"target":2,"edge_type":"T","properties":{"two\nlines":1}}"#;
    db.restore(
        BackupFormat::Json,
        &edge.as_bytes(),
        &RestoreOptions::default(),
    )
    .unwrap();
    let mut out = Vec::new();
    let snapshot = db.engine().snapshot();
    let refused =
        export::export_cypher(db.engine(), &db.interner().unwrap(), 1, &snapshot, &mut out);
    assert!(
        matches!(&refused, Err(export::ExportError::Serialization(m)) if m.contains("line break")),
        "{refused:?}"
    );
}

/// A text dump whose properties are no value a dump holds is refused before
/// anything of it is written, by what is wrong with it.
#[test]
fn unreadable_properties_of_a_text_dump_are_refused() {
    let json = |value: &str| {
        let line = |id: u64, properties: &str| {
            format!(r#"{{"type":"node","id":{id},"labels":["N"],"properties":{properties}}}"#)
        };
        // The first node is whole: it must not be written either.
        line(1, "{}") + "\n" + &line(2, &format!(r#"{{"v":{value}}}"#))
    };
    let cypher = |properties: &str| format!("CREATE (n1:N);\nCREATE (n2:N {{{properties}}});\n");
    for (format, input, why) in [
        (BackupFormat::Json, json(r#"{"_binary":"abc"}"#), "_binary"),
        (BackupFormat::Json, json(r#"{"_binary":7}"#), "_binary"),
        (
            BackupFormat::Json,
            json(r#"{"_blob_ref":"zz"}"#),
            "_blob_ref",
        ),
        (
            BackupFormat::Json,
            json(r#"{"_timestamp":"now"}"#),
            "_timestamp",
        ),
        (
            BackupFormat::Json,
            json(r#"{"_vector":[1,"x"]}"#),
            "_vector",
        ),
        (
            BackupFormat::Json,
            json(r#"{"_multi_vector":[[1],[1,2]]}"#),
            "_multi_vector",
        ),
        (BackupFormat::Json, json(r#"{"_float":"many"}"#), "_float"),
        (BackupFormat::Json, json(r#"{"_map":1}"#), "_map"),
        (BackupFormat::Json, json(r#"{"_new_kind":1}"#), "_new_kind"),
        (
            BackupFormat::Json,
            json(r#"[{"_document":{"_binary":"abc"}}]"#),
            "_binary",
        ),
        (BackupFormat::Cypher, cypher("`open: 1"), "unterminated"),
        (BackupFormat::Cypher, cypher("a 1"), "a 1"),
        (BackupFormat::Cypher, cypher("a: 1 b: 2"), "b: 2"),
        (BackupFormat::Cypher, cypher("a: 1,"), "a: 1,"),
        (BackupFormat::Cypher, cypher("a: open"), "open"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        let refused = db.restore(format, &input.as_bytes(), &RestoreOptions::default());
        assert!(
            matches!(&refused, Err(restore::RestoreError::InvalidFormat(m)
                | restore::RestoreError::Deserialization(m)) if m.contains(why)),
            "{input}: {refused:?}"
        );
        assert_eq!(node_count(&mut db), 0, "{input}");
        assert!(!load_recorded(&db), "{input}");
    }
}

/// A map of another product's export is the map it says, whatever its fields
/// are called: only a dump of this one writes the types of its values.
#[test]
fn a_map_of_an_import_is_no_value_of_another_type() {
    use coordinode_core::graph::types::Value;
    let input = concat!(
        r#"{"type":"node","id":"1","labels":["N"],"properties":{"m":{"_timestamp":5}}}"#,
        "\n",
        r#"{"type":"relationship","id":"1","label":"T","start":{"id":"1"},"end":{"id":"1"},"#,
        r#""properties":{"m":{"_binary":"ff"}}}"#,
    );
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    db.restore(
        BackupFormat::ApocJson,
        &input.as_bytes(),
        &RestoreOptions::default(),
    )
    .unwrap();
    let (node, edge) = stored_properties(&db);
    let map = |name: &str, value| Value::Map([(name.to_owned(), value)].into());
    assert_eq!(node.get("m"), Some(&map("_timestamp", Value::Int(5))));
    assert_eq!(
        edge.get("m"),
        Some(&map("_binary", Value::String("ff".into())))
    );
}

/// A definition activated while a binary load stands interrupted binds the
/// edges the load has yet to write: its rerun is refused before it writes one
/// and completes once the definition admits them.
/// Bug prevented: a rerun did not ask the definitions, and whole postings are
/// written past the check of a commit, so an edge without its required
/// property became visible.
#[test]
fn a_resumed_binary_load_is_held_to_the_definitions_made_since() {
    use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
    let input = undefined_edges_dump("KNOWS", r#"{"w":1}"#);
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    // Interrupted before the first posting: the record of the load is there.
    record_load(&db, &input, 0);
    let define = |property: PropertyDef| {
        let mut schema = EdgeTypeSchema::new("KNOWS");
        schema.add_property(property);
        schema.resolve_identity(None).unwrap();
        db.create_edge_type_schema(schema).unwrap();
    };
    define(PropertyDef::new("w", PropertyType::Int).not_null());
    let refused = db.restore(BackupFormat::Binary, &input, &RestoreOptions::default());
    assert!(
        matches!(&refused, Err(restore::RestoreError::SchemaMismatch(m))
            if m.contains("'KNOWS': node:1 -> node:200: NOT NULL violation: 'w'")),
        "{refused:?}"
    );
    assert!(
        load_recorded(&db),
        "what the load began is still unfinished"
    );

    define(PropertyDef::new("w", PropertyType::Int));
    let restored = db
        .restore(BackupFormat::Binary, &input, &RestoreOptions::default())
        .unwrap();
    assert_eq!((restored.nodes, restored.edges), (3, 2));
    assert!(!load_recorded(&db));
    assert_eq!(
        edges_of(&mut db, "KNOWS"),
        [(1, 2, Some(1)), (1, 200, None)]
    );
}

/// Where the first entry of the binary dump `input` that `wanted` tells
/// starts.
fn entry_offset(input: &[u8], wanted: impl Fn(&export::BackupEntry) -> bool) -> usize {
    let mut rest = input;
    loop {
        let at = input.len() - rest.len();
        let entry = restore::read_binary_entry(&mut rest).unwrap();
        if wanted(&entry.expect("the entry looked for")) {
            return at;
        }
    }
}

/// An input whose pass `pass` does `act` once it has been read up to `at`,
/// before it hands out more.
struct Interposed<'d> {
    input: &'d [u8],
    at: usize,
    pass: usize,
    opened: std::cell::Cell<usize>,
    act: &'d dyn Fn() -> std::io::Result<()>,
}

impl restore::RestoreSource for Interposed<'_> {
    fn open(&self) -> std::io::Result<Box<dyn std::io::BufRead + '_>> {
        use std::io::Read as _;
        self.opened.set(self.opened.get() + 1);
        if self.opened.get() != self.pass {
            return Ok(Box::new(self.input));
        }
        let (before, after) = self.input.split_at(self.at);
        Ok(Box::new(before.chain(After {
            act: Some(self.act),
            rest: after,
        })))
    }
}

/// The rest of an [`Interposed`] input.
struct After<'d> {
    act: Option<&'d dyn Fn() -> std::io::Result<()>>,
    rest: &'d [u8],
}

impl std::io::Read for After<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        use std::io::BufRead as _;
        self.fill_buf()?;
        self.rest.read(out)
    }
}

impl std::io::BufRead for After<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if let Some(act) = self.act.take() {
            act()?;
        }
        Ok(self.rest)
    }

    fn consume(&mut self, amount: usize) {
        self.rest = &self.rest[amount..];
    }
}

/// A definition activated while a binary load writes, after the input was
/// checked against the target: no posting is written under it that was not
/// checked against it, whether it comes between two batches of the load or
/// while one is being staged. The load stays recorded with what it has
/// written and completes once the definition admits its edges.
/// Bug prevented: a batch begun after the definition carried a whole posting
/// the commit does not judge, so an edge without its required property became
/// visible.
#[test]
fn a_binary_load_writes_no_posting_under_a_definition_it_was_not_checked_against() {
    use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
    use coordinode_storage::engine::partition::Partition;
    let definition = |property: PropertyDef| {
        let mut schema = EdgeTypeSchema::new("KNOWS");
        schema.add_property(property);
        schema.resolve_identity(None).unwrap();
        schema
    };
    // The nodes fill the first batch: the posting begins the second one, or
    // comes to it after its first node.
    for nodes in [restore::BATCH_RECORDS, restore::BATCH_RECORDS + 1] {
        let ids: Vec<u64> = (1..=nodes as u64).collect();
        let input = undefined_edges_dump_among(&ids, "KNOWS", r#"{"w":1}"#);
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        let written_before = std::cell::Cell::new(false);
        let refused = db.restore(
            BackupFormat::Binary,
            &Interposed {
                input: &input,
                at: entry_offset(&input, |entry| {
                    matches!(entry, export::BackupEntry::Adj { .. })
                }),
                // A target without definitions is asked for nothing more
                // between the survey and the write.
                pass: 2,
                opened: std::cell::Cell::new(0),
                act: &|| {
                    db.define_edge_type(definition(
                        PropertyDef::new("w", PropertyType::Int).not_null(),
                    ))
                    .unwrap();
                    written_before.set(true);
                    Ok(())
                },
            },
            &RestoreOptions::default(),
        );
        assert!(written_before.get(), "{nodes}: defined during the write");
        // For the definition that changed, whichever of the two met it: the
        // batch that read it, or the commit of the one begun before.
        assert_eq!(
            refused.expect_err("refused").to_string(),
            restore::RestoreError::definition_changed("KNOWS").to_string(),
            "{nodes}"
        );
        // The names of the nodes' labels come with the catalog, after them,
        // so no query answers for the nodes or between them yet.
        let edge_records = |db: &Database| {
            [
                records_under(db, Partition::Adj, b"adj:KNOWS:"),
                records_under(db, Partition::EdgeProp, b"edgeprop:KNOWS:"),
            ]
        };
        assert_eq!(edge_records(&db), [0, 0], "{nodes}");
        assert_eq!(
            node_rows(&db),
            restore::BATCH_RECORDS,
            "{nodes}: the batch before the posting is in"
        );
        assert!(load_recorded(&db), "{nodes}");

        // The same input is refused for the edge itself while it breaks the
        // definition, and completes once that asks less.
        let again = db.restore(BackupFormat::Binary, &input, &RestoreOptions::default());
        assert!(
            matches!(&again, Err(restore::RestoreError::SchemaMismatch(m))
                if m.contains("node:1 -> node:200: NOT NULL violation: 'w'")),
            "{nodes}: {again:?}"
        );
        db.create_edge_type_schema(definition(PropertyDef::new("w", PropertyType::Int)))
            .unwrap();
        let restored = db
            .restore(BackupFormat::Binary, &input, &RestoreOptions::default())
            .unwrap();
        assert_eq!((restored.nodes, restored.edges), (nodes as u64, 2));
        assert!(!load_recorded(&db), "{nodes}");
        assert_eq!(
            edges_of(&mut db, "KNOWS"),
            [(1, 2, Some(1)), (1, 200, None)],
            "{nodes}"
        );
        // The count of none above looked where they are stored.
        assert!(edge_records(&db).iter().all(|&n| n > 0), "{nodes}");
    }
}

/// A binary load interrupted between the batches of its own definitions
/// completes when it is rerun, in whichever order the input lists them: a
/// definition is made current only once its body is in.
/// Bug prevented: a dump names the current revisions ahead of the bodies, and
/// a load cut between the two left a definition nobody could read, the rerun
/// of the load included.
#[test]
fn a_binary_load_interrupted_among_its_definitions_completes() {
    use coordinode_core::schema::definition::{
        EDGE_TYPE_NAME_KEY_PREFIX, EdgeTypeSchema, PropertyDef, PropertyType,
        encode_edge_type_current_revision_key, encode_edge_type_schema_key,
    };
    let mut schema = EdgeTypeSchema::new("KNOWS");
    schema.add_property(PropertyDef::new("w", PropertyType::Int));
    schema.resolve_identity(None).unwrap();
    let body_key = encode_edge_type_schema_key("KNOWS", schema.schema_revision);
    let pointer_key = encode_edge_type_current_revision_key("KNOWS");
    let pointer = (
        pointer_key.clone(),
        schema.schema_revision.to_be_bytes().to_vec(),
    );
    let body = (body_key.clone(), schema.to_msgpack().unwrap());
    for (first, second) in [(&pointer, &body), (&body, &pointer)] {
        // Enough records between the two for a batch to end there.
        let between = (0..restore::BATCH_RECORDS).map(|n| {
            let name = [EDGE_TYPE_NAME_KEY_PREFIX, format!("T{n}").as_bytes()].concat();
            (name, Vec::new())
        });
        let entries: Vec<_> = core::iter::once(first.clone())
            .chain(between)
            .chain([second.clone()])
            .map(|(key, value)| export::BackupEntry::Schema { key, value })
            .collect();
        let mut input = one_node_dump();
        input.extend(encode_dump(&entries));

        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        let cut = db.restore(
            BackupFormat::Binary,
            &Interposed {
                input: &input,
                at: entry_offset(&input, |entry| {
                    matches!(entry, export::BackupEntry::Schema { key, .. } if *key == second.0)
                }),
                pass: 2,
                opened: std::cell::Cell::new(0),
                act: &|| Err(std::io::Error::other("cut")),
            },
            &forced(),
        );
        assert!(
            matches!(&cut, Err(restore::RestoreError::Io(e)) if e.to_string() == "cut"),
            "{cut:?}"
        );
        assert!(load_recorded(&db));
        assert_eq!(node_count(&mut db), 1, "the batch before the cut is in");
        assert_eq!(db.edge_type_schemas().unwrap(), [], "none is current yet");

        db.restore(BackupFormat::Binary, &input, &forced()).unwrap();
        assert!(!load_recorded(&db));
        assert_eq!(
            db.edge_type_schemas().unwrap(),
            core::slice::from_ref(&schema)
        );
    }
}

/// A binary load cut after a type was made current, before the label it
/// implies was, leaves the implication known: an ordinary definition of that
/// label the type does not fit is refused, and the load completes. The same
/// when a body takes the place of the one at its revision, which is in force
/// without its record being written again.
/// Bug prevented: which types imply a label was recorded once the whole
/// catalog was in, so until then any definition of the label was accepted.
#[test]
fn a_binary_load_interrupted_after_an_implying_type_keeps_its_implication() {
    use coordinode_core::schema::definition::{
        EDGE_TYPE_NAME_KEY_PREFIX, LabelSchema, PlacementPolicy, PropertyDef, PropertyType,
        encode_label_current_revision_key, encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{
        BindingState, IMPLIED_BY_KEY_PREFIX, LabelBinding, LabelId, decode_implied_by_key,
        label_id_key,
    };
    use coordinode_storage::engine::partition::Partition;

    let id = |raw| LabelId::new(raw).unwrap();
    let [task, thing, other] = [id(70), id(80), id(90)];
    // Task implies `implied`; both labels it may imply have no definition.
    let load = |implied: &str| {
        let mut schema = LabelSchema::new("Task", PlacementPolicy::NodeId);
        schema.add_property(PropertyDef::new("title", PropertyType::String));
        schema.set_implies(vec![implied.to_string()]);
        let binding = |name, id, revision, state| {
            let binding = LabelBinding {
                id,
                revision,
                state,
            };
            (
                encode_label_current_revision_key(name),
                binding.encode().to_vec(),
            )
        };
        let names = [("Task", task), ("Thing", thing), ("Other", other)];
        let last = binding("Thing", thing, 0, BindingState::Implicit);
        let between = (0..restore::BATCH_RECORDS).map(|n| {
            let name = [EDGE_TYPE_NAME_KEY_PREFIX, format!("T{n}").as_bytes()].concat();
            (name, Vec::new())
        });
        let revision = schema.schema_revision;
        let entries: Vec<_> = names
            .map(|(name, id)| (label_id_key(id).to_vec(), name.as_bytes().to_vec()))
            .into_iter()
            .chain([
                (
                    encode_label_schema_key(task, revision),
                    schema.to_msgpack().unwrap(),
                ),
                binding("Task", task, revision, BindingState::Declared),
            ])
            // Enough records for a batch to end before the labels implied.
            .chain(between)
            .chain([
                last.clone(),
                binding("Other", other, 0, BindingState::Implicit),
            ])
            .map(|(key, value)| export::BackupEntry::Schema { key, value })
            .collect();
        let empty = tempfile::tempdir().unwrap();
        let mut input = dump(&Database::open(empty.path()).unwrap(), BackupFormat::Binary);
        input.extend(encode_dump(&entries));
        (input, last.0)
    };
    let implications = |db: &Database| -> Vec<_> {
        db.engine()
            .prefix_scan(Partition::Schema, IMPLIED_BY_KEY_PREFIX)
            .unwrap()
            .map(|guard| decode_implied_by_key(&guard.into_inner().unwrap().0).unwrap())
            .collect()
    };

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    // The second load finds the type in force at the same revision.
    for (implied, parent) in [("Thing", thing), ("Other", other)] {
        let (input, last) = load(implied);
        let cut = db.restore(
            BackupFormat::Binary,
            &Interposed {
                input: &input,
                at: entry_offset(
                    &input,
                    |entry| matches!(entry, export::BackupEntry::Schema { key, .. } if *key == last),
                ),
                pass: 2,
                opened: std::cell::Cell::new(0),
                act: &|| Err(std::io::Error::other("cut")),
            },
            &forced(),
        );
        assert!(
            matches!(&cut, Err(restore::RestoreError::Io(e)) if e.to_string() == "cut"),
            "{implied}: {cut:?}"
        );
        assert!(load_recorded(&db), "{implied}");
        let current = db.label_schemas().unwrap();
        let current = current.iter().find(|schema| schema.name == "Task");
        assert_eq!(
            current
                .expect("in force")
                .implications()
                .into_keys()
                .collect::<Vec<_>>(),
            [implied]
        );

        let unfit = db.execute_cypher(&format!("CREATE NODE TYPE {implied} WITH (due: INT)"));
        assert!(
            matches!(&unfit, Err(crate::DatabaseError::CatalogRefused(why))
                if why.contains("Task")),
            "{implied}: {unfit:?}"
        );
        assert_eq!(implications(&db), [(parent, task)], "{implied}");

        db.restore(BackupFormat::Binary, &input, &forced()).unwrap();
        assert!(!load_recorded(&db), "{implied}");
        assert_eq!(implications(&db), [(parent, task)], "{implied}");
    }
    // Nothing implies the first label any more.
    db.execute_cypher("CREATE NODE TYPE Thing WITH (due: INT)")
        .unwrap();
}

/// The definitions of `db`, none of which disagrees with one it implies.
fn agreeing_schemas(
    db: &Database,
    when: &str,
) -> std::collections::BTreeMap<String, coordinode_core::schema::definition::LabelSchema> {
    let schemas: std::collections::BTreeMap<_, _> = db
        .label_schemas()
        .unwrap()
        .into_iter()
        .map(|schema| (schema.name.clone(), schema))
        .collect();
    for child in schemas.values() {
        for parent in schemas.values() {
            let conflict =
                coordinode_core::schema::labels::direct_implication_conflict(child, parent);
            assert_eq!(conflict, None, "{when}");
        }
    }
    schemas
}

/// Ordinary DDL giving a label the dump already made current a property the
/// type implying it lacks, between the batches of a binary load: the batch
/// bringing the type is refused, so the two are never in force together, the
/// load stays recorded and completes when rerun. A property the type has, and
/// any change of a label no type implies, stop nothing.
/// Bug prevented: the batch wrote the type and its reverse record without
/// asking what the label had become since the first batch.
#[test]
fn a_binary_load_publishes_no_type_the_label_it_implies_outgrew() {
    binary_load_over_a_changed_label("due", false, Some("due"));
    binary_load_over_a_changed_label("note", false, None);
}

/// The same where the label comes to imply the type, each agreeing with the
/// other: the batch bringing the type is refused, and closes no cycle.
/// Bug prevented: asked only whether the two agree, the batch closed it.
#[test]
fn a_binary_load_closes_no_cycle_with_a_label_changed_meanwhile() {
    binary_load_over_a_changed_label("note", true, Some("implies itself"));
}

/// The same change coming into force once the batch bringing the type is
/// staged and before it commits: the load accepted it as a candidate, and
/// goes on over it in force.
/// Bug prevented: the batch was refused for the revision the change came into
/// force at, though the search for a cycle had counted with either outcome.
#[test]
fn a_binary_load_outlives_a_label_change_coming_into_force() {
    let (db, _dir, loaded) = binary_load_while_a_change_settles(None);
    loaded.unwrap();
    assert!(!load_recorded(&db));
    let after = agreeing_schemas(&db, "loaded");
    assert_eq!(after["Task"].implies(), ["Thing"]);
    assert!(after["Thing"].candidate().is_none());
    assert!(after["Thing"].get_property("note").is_some());
}

/// The label changed once more in that same moment, to one the type does not
/// fit: the batch is refused whole and the load stays recorded.
#[test]
fn a_binary_load_is_refused_for_what_a_label_became_after_it_settled() {
    let (db, _dir, loaded) = binary_load_while_a_change_settles(Some(("due", &[])));
    assert!(
        matches!(&loaded, Err(restore::RestoreError::SchemaMismatch(why))
            if why.contains("Task") && why.contains("due")),
        "{loaded:?}"
    );
    assert!(!agreeing_schemas(&db, "due").contains_key("Task"));
    assert!(load_recorded(&db));
}

/// The label coming to imply the type in that same moment: the batch is
/// refused for the cycle it would close, found by the commit alone, since the
/// search before it had seen none.
#[test]
fn a_binary_load_closes_no_cycle_with_what_a_label_became_after_it_settled() {
    let (db, _dir, loaded) = binary_load_while_a_change_settles(Some(("title", &["Task"])));
    assert!(
        matches!(&loaded, Err(restore::RestoreError::SchemaMismatch(why))
            if why.contains("implies itself") && why.contains("Thing")),
        "{loaded:?}"
    );
    let after = agreeing_schemas(&db, "a cycle");
    assert_eq!(after["Thing"].implies(), ["Task"]);
    assert!(!after.contains_key("Task"));
    assert!(load_recorded(&db));
}

/// Load the dump of [`thing_then_task`], `Thing` gaining the property `note`
/// between the batches as a candidate, which comes into force once the last
/// record of the second batch is staged. `then` is what `Thing` is declared
/// with right after, before that batch commits: a property and the labels it
/// implies.
fn binary_load_while_a_change_settles(
    then: Option<(&str, &[&str])>,
) -> (
    Database,
    tempfile::TempDir,
    Result<restore::RestoreStats, restore::RestoreError>,
) {
    use crate::{Intent, LabelDeclaration, SchemaPackage};
    use coordinode_core::schema::definition::{PropertyDef, PropertyType};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    const WAIT: Duration = Duration::from_secs(30);

    // The identity the target gives `Task` where `Thing` comes to imply it
    // first: the one after the newest it has, the last of the first batch.
    let (input, task_begins) = thing_then_task(|last| last + 1);
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    let declare = |property: &str, implies: &[&str]| {
        let mut schema = agreeing_schemas(&db, property)["Thing"].clone();
        let expected_revision = schema.schema_revision;
        schema.add_property(PropertyDef::new(property, PropertyType::String));
        schema.set_implies(implies.iter().map(ToString::to_string).collect());
        db.publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema,
                intent: Intent::Change { expected_revision },
            }],
            ..SchemaPackage::default()
        })
        .unwrap()
    };
    let settled = |published: &crate::SchemaPublication| {
        let readiness = db.await_schema(published, WAIT).unwrap();
        assert!(readiness.all_ready(), "{readiness:?}");
    };

    // The first change to be proved waits there until released.
    let (proved, proof) = channel();
    let (release, released) = channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        proved.send(()).expect("the load waits for the proof");
        released.recv_timeout(WAIT).expect("released");
    }));
    let changed = std::cell::RefCell::new(None);
    let loaded = db.restore(
        BackupFormat::Binary,
        &Settling {
            input: &input,
            at: task_begins,
            opened: std::cell::Cell::new(0),
            between: &|| {
                changed.replace(Some(declare("note", &[])));
                proof.recv_timeout(WAIT).expect("the change is proved");
                assert!(agreeing_schemas(&db, "held")["Thing"].candidate().is_some());
                Ok(())
            },
            at_end: &|| {
                release.send(()).expect("the proof waits");
                settled(&changed.take().expect("changed between the batches"));
                if let Some((property, implies)) = then {
                    settled(&declare(property, implies));
                }
                Ok(())
            },
        },
        &forced(),
    );
    (db, dir, loaded)
}

/// An input whose second pass does `between` once it has been read up to
/// `at`, and `at_end` once all of it has been.
struct Settling<'d> {
    input: &'d [u8],
    at: usize,
    opened: std::cell::Cell<usize>,
    between: &'d dyn Fn() -> std::io::Result<()>,
    at_end: &'d dyn Fn() -> std::io::Result<()>,
}

impl restore::RestoreSource for Settling<'_> {
    fn open(&self) -> std::io::Result<Box<dyn std::io::BufRead + '_>> {
        use std::io::Read as _;
        self.opened.set(self.opened.get() + 1);
        if self.opened.get() != 2 {
            return Ok(Box::new(self.input));
        }
        let (before, after) = self.input.split_at(self.at);
        let after = After {
            act: Some(self.between),
            rest: after,
        };
        let end = After {
            act: Some(self.at_end),
            rest: &[],
        };
        Ok(Box::new(before.chain(after).chain(end)))
    }
}

/// A binary dump of `Thing`, and of `Free` beside it, filling one batch of a
/// load, then of `Task` implying `Thing`, under the identity `task_id` gives
/// it for the last of the first batch; and where the records of `Task` begin.
fn thing_then_task(task_id: impl FnOnce(u32) -> u32) -> (Vec<u8>, usize) {
    use coordinode_core::schema::definition::{
        EDGE_TYPE_NAME_KEY_PREFIX, LabelSchema, PlacementPolicy, PropertyDef, PropertyType,
        encode_label_current_revision_key, encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId, label_id_key};

    let of = |name: &str, properties: &[&str], implies: &[&str]| {
        let mut schema = LabelSchema::new(name, PlacementPolicy::NodeId);
        for property in properties {
            schema.add_property(PropertyDef::new(*property, PropertyType::String));
        }
        schema.set_implies(implies.iter().map(ToString::to_string).collect());
        schema
    };
    // The identity's name, the body, and the pointer making it current.
    let records = |schema: &LabelSchema, raw| {
        let id = LabelId::new(raw).unwrap();
        let binding = LabelBinding {
            id,
            revision: schema.schema_revision,
            state: BindingState::Declared,
        };
        [
            (label_id_key(id).to_vec(), schema.name.clone().into_bytes()),
            (
                encode_label_schema_key(id, schema.schema_revision),
                schema.to_msgpack().unwrap(),
            ),
            (
                encode_label_current_revision_key(&schema.name),
                binding.encode().to_vec(),
            ),
        ]
    };
    const LAST: u32 = 90;
    let first: Vec<_> = records(&of("Thing", &["title"], &[]), LAST - 10)
        .into_iter()
        .chain(records(&of("Free", &["title"], &[]), LAST))
        .collect();
    let between = (first.len()..restore::BATCH_RECORDS).map(|n| {
        let name = [EDGE_TYPE_NAME_KEY_PREFIX, format!("T{n}").as_bytes()].concat();
        (name, Vec::new())
    });
    let task = records(&of("Task", &["title", "note"], &["Thing"]), task_id(LAST));
    let task_begins = task[0].0.clone();
    let entries: Vec<_> = first
        .clone()
        .into_iter()
        .chain(between)
        .chain(task)
        .map(|(key, value)| export::BackupEntry::Schema { key, value })
        .collect();
    let empty = tempfile::tempdir().unwrap();
    let mut input = dump(&Database::open(empty.path()).unwrap(), BackupFormat::Binary);
    input.extend(encode_dump(&entries));
    let at = entry_offset(
        &input,
        |entry| matches!(entry, export::BackupEntry::Schema { key, .. } if *key == task_begins),
    );
    (input, at)
}

/// Load a binary dump of `Thing` and of `Task` implying it in two batches,
/// `Thing` gaining the property `gained` between them, and implying `Task`
/// when `implies`. Refused, `refused_for` is in what the refusal says.
fn binary_load_over_a_changed_label(gained: &str, implies: bool, refused_for: Option<&str>) {
    use crate::{Intent, LabelDeclaration, SchemaPackage};
    use coordinode_core::schema::definition::{PropertyDef, PropertyType};

    let (input, task_begins) = thing_then_task(|_| 70);
    let fits = refused_for.is_none();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    let changed = std::cell::RefCell::new(None);
    let loaded = db.restore(
        BackupFormat::Binary,
        &Interposed {
            input: &input,
            at: task_begins,
            pass: 2,
            opened: std::cell::Cell::new(0),
            act: &|| {
                let in_force = agreeing_schemas(&db, "the first batch");
                let labels = [("Thing", gained), ("Free", "due")]
                    .map(|(name, property)| {
                        let mut schema = in_force[name].clone();
                        let expected_revision = schema.schema_revision;
                        schema.add_property(PropertyDef::new(property, PropertyType::String));
                        if implies && name == "Thing" {
                            schema.set_implies(vec!["Task".into()]);
                        }
                        LabelDeclaration {
                            schema,
                            intent: Intent::Change { expected_revision },
                        }
                    })
                    .to_vec();
                let package = SchemaPackage {
                    labels,
                    ..SchemaPackage::default()
                };
                let published = db.publish_schema(package).unwrap();
                changed.replace(Some(published));
                Ok(())
            },
        },
        &forced(),
    );
    // Both read before the load goes on.
    let between = agreeing_schemas(&db, gained);
    assert_eq!(between.contains_key("Task"), fits, "{loaded:?}");
    assert_eq!(load_recorded(&db), !fits);
    let published = changed.take().expect("changed between the batches");
    let readiness = db
        .await_schema(&published, std::time::Duration::from_secs(30))
        .unwrap();
    assert!(readiness.all_ready(), "{readiness:?}");
    let after = agreeing_schemas(&db, gained);
    assert!(after["Thing"].get_property(gained).is_some());
    let implied: &[&str] = if implies { &["Task"] } else { &[] };
    assert_eq!(after["Thing"].implies(), implied);
    assert!(after["Free"].get_property("due").is_some());
    let Some(refused_for) = refused_for else {
        loaded.unwrap();
        assert_eq!(after["Task"].implies(), ["Thing"]);
        return;
    };
    assert!(
        matches!(&loaded, Err(restore::RestoreError::SchemaMismatch(why))
            if why.contains("Task") && why.contains(refused_for)),
        "{loaded:?}"
    );

    // The input brings its own definition of the label.
    db.restore(BackupFormat::Binary, &input, &forced()).unwrap();
    assert!(!load_recorded(&db));
    let whole = agreeing_schemas(&db, "loaded");
    assert_eq!(whole["Task"].implies(), ["Thing"]);
    assert_eq!(whole["Thing"].get_property(gained), None);
    assert!(whole["Thing"].implies().is_empty());
}

/// The same for a JSON dump, of a type implying a label the dump does not
/// define and the target comes to define while the load writes: the type is
/// refused, the target's definition untouched, until that fits it.
#[test]
fn a_json_load_publishes_no_type_the_label_it_implies_contradicts() {
    json_load_over_a_label_defined_meanwhile("due", &[], "due");
}

/// The same where the label comes to be defined implying the type, each
/// agreeing with the other: the type is refused until it no longer does.
/// Bug prevented: asked only whether the two agree, the load closed the
/// cycle.
#[test]
fn a_json_load_closes_no_cycle_with_a_label_defined_meanwhile() {
    json_load_over_a_label_defined_meanwhile("title", &["Task"], "implies itself");
}

/// Load a JSON dump of `Task` implying `Thing`, which the target defines with
/// `property` and implying `implies` before the load writes `Task`.
/// `refused_for` is in what the refusal says.
fn json_load_over_a_label_defined_meanwhile(property: &str, implies: &[&str], refused_for: &str) {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
    let source_dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(source_dir.path()).unwrap();
    source
        .execute_cypher("CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)")
        .unwrap();
    let input = dump(&source, BackupFormat::Json);
    let text = std::str::from_utf8(&input).unwrap();
    let at = text
        .split_inclusive('\n')
        .take_while(|line| !line.contains("\"label_schema\""))
        .map(str::len)
        .sum();
    assert!(at < input.len(), "{text}");
    let thing = |property, implies: &[&str]| {
        let mut schema = LabelSchema::new_node_id("Thing");
        schema.add_property(PropertyDef::new(property, PropertyType::String));
        schema.set_implies(implies.iter().map(ToString::to_string).collect());
        schema
    };

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path()).unwrap();
    let refused = db.restore(
        BackupFormat::Json,
        &Interposed {
            input: &input,
            at,
            pass: 2,
            opened: std::cell::Cell::new(0),
            act: &|| {
                db.define_label(thing(property, implies)).unwrap();
                Ok(())
            },
        },
        &RestoreOptions::default(),
    );
    let between = agreeing_schemas(&db, refused_for);
    assert_eq!(between.keys().collect::<Vec<_>>(), ["Thing"], "{refused:?}");
    assert!(between["Thing"].get_property(property).is_some());
    assert_eq!(between["Thing"].implies(), implies);
    // Met again while the definition stands.
    let again = db.restore(BackupFormat::Json, &input, &RestoreOptions::default());
    for refused in [refused, again] {
        assert!(
            matches!(&refused, Err(restore::RestoreError::SchemaMismatch(why))
                if why.contains("Task") && why.contains(refused_for)),
            "{refused:?}"
        );
    }
    assert!(!agreeing_schemas(&db, "again").contains_key("Task"));
    assert!(load_recorded(&db));

    db.create_label_schema(thing("title", &[])).unwrap();
    db.restore(BackupFormat::Json, &input, &RestoreOptions::default())
        .unwrap();
    assert!(!load_recorded(&db));
    let whole = agreeing_schemas(&db, "loaded");
    assert_eq!(whole["Task"].implies(), ["Thing"]);
    assert!(whole["Thing"].implies().is_empty());
}

/// A type declared to imply a label while a load gives that label the dump's
/// identity:the batch is refused whole, leaving the label and the records
/// of the types implying it as they were, and the load recorded. Loaded
/// again, every type implying the label goes over with it, and a definition
/// contradicting the late one is refused.
/// Bug prevented: the late type's record stayed under the identity the label
/// lost, so the label could be defined against it.
#[test]
fn a_type_declared_while_a_load_rebinds_its_label_keeps_its_implication() {
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::{
        BindingState, IMPLIED_BY_KEY_PREFIX, LabelBinding, LabelId, decode_implied_by_key,
        label_id_key,
    };
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    use coordinode_storage::engine::partition::Partition;

    let becomes = LabelId::new(80).unwrap();
    let binding = |name: &str, raw| {
        let binding = LabelBinding {
            id: LabelId::new(raw).unwrap(),
            revision: 0,
            state: BindingState::Implicit,
        };
        (
            encode_label_current_revision_key(name),
            binding.encode().to_vec(),
        )
    };
    let after = binding("Unrelated", 81);
    let entries: Vec<_> = [("Thing", 80), ("Unrelated", 81)]
        .map(|(name, raw)| {
            let key = label_id_key(LabelId::new(raw).unwrap()).to_vec();
            (key, name.as_bytes().to_vec())
        })
        .into_iter()
        .chain([binding("Thing", 80), after.clone()])
        .map(|(key, value)| export::BackupEntry::Schema { key, value })
        .collect();
    let empty = tempfile::tempdir().unwrap();
    let mut input = dump(&Database::open(empty.path()).unwrap(), BackupFormat::Binary);
    input.extend(encode_dump(&entries));

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    // Fits the definition refused at the end, which only `Child` does not.
    db.execute_cypher("CREATE NODE TYPE Own IMPLIES (Thing) WITH (title: STRING, note: INT)")
        .unwrap();
    let id = |db: &Database, name: &str| {
        LocalSchemaStore::new(db.engine())
            .label_id(name)
            .unwrap()
            .expect("bound")
    };
    let recorded = |db: &Database| -> Vec<_> {
        db.engine()
            .prefix_scan(Partition::Schema, IMPLIED_BY_KEY_PREFIX)
            .unwrap()
            .map(|guard| decode_implied_by_key(&guard.into_inner().unwrap().0).unwrap())
            .collect()
    };
    let was = id(&db, "Thing");
    assert_ne!(was, becomes);

    let refused = db.restore(
        BackupFormat::Binary,
        &Interposed {
            input: &input,
            // The label's change is staged, its batch not yet committed.
            at: entry_offset(
                &input,
                |entry| matches!(entry, export::BackupEntry::Schema { key, .. } if *key == after.0),
            ),
            pass: 2,
            opened: std::cell::Cell::new(0),
            act: &|| {
                db.execute_cypher_shared(
                    "CREATE NODE TYPE Child IMPLIES (Thing) WITH (title: STRING, note: STRING)",
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                Ok(())
            },
        },
        &forced(),
    );
    assert!(
        matches!(&refused, Err(restore::RestoreError::Storage(why))
            if why.contains("ImplyingTypesComplete")),
        "{refused:?}"
    );
    assert!(load_recorded(&db));
    let types = [id(&db, "Own"), id(&db, "Child")];
    assert_eq!(id(&db, "Thing"), was);
    assert_eq!(recorded(&db), types.map(|child| (was, child)));

    db.restore(BackupFormat::Binary, &input, &forced()).unwrap();
    assert!(!load_recorded(&db));
    assert_eq!(id(&db, "Thing"), becomes);
    assert_eq!(recorded(&db), types.map(|child| (becomes, child)));
    let unfit = db.execute_cypher("CREATE NODE TYPE Thing WITH (note: INT)");
    assert!(
        matches!(&unfit, Err(crate::DatabaseError::CatalogRefused(why)) if why.contains("Child")),
        "{unfit:?}"
    );
}

/// A batch refused for a reservation of another commit in flight is no
/// mismatch of the input and the schema: no definition changed. The load
/// completes once the reservation is gone.
/// Bug prevented: every condition a commit was refused by was reported as a
/// definition the input does not fit.
#[test]
fn a_binary_load_refused_beside_a_commit_in_flight_names_no_schema_mismatch() {
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimSet};
    use coordinode_storage::engine::transaction::Transaction;
    let input = undefined_edges_dump("KNOWS", r#"{"w":1}"#);
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    let held = {
        let oracle = db.engine().oracle().expect("a clock");
        let publisher = Transaction::begin(db.engine(), Some(&oracle), oracle.next());
        let mut publication = ClaimSet::new();
        publication.insert(Claim::new(
            publisher.edge_type_schema_scope("KNOWS"),
            ClaimPredicate::SchemaActivated { revision: 1 },
            publisher.schema_generation(),
        ));
        db.engine()
            .claim_registry()
            .reserve_attempt(&publication)
            .unwrap()
    };
    let refused = db.restore(BackupFormat::Binary, &input, &RestoreOptions::default());
    assert!(
        matches!(&refused, Err(restore::RestoreError::Storage(_))),
        "{refused:?}"
    );
    assert_eq!(edges_of(&mut db, "KNOWS"), []);
    assert!(load_recorded(&db));

    drop(held);
    db.restore(BackupFormat::Binary, &input, &RestoreOptions::default())
        .unwrap();
    assert!(!load_recorded(&db));
    assert_eq!(
        edges_of(&mut db, "KNOWS"),
        [(1, 2, Some(1)), (1, 200, None)]
    );
}

/// A dump is of one instant, in every format: definitions, indexes and names
/// made after its snapshot are not in it, and its manifest is of the catalog
/// it lists.
/// Bug prevented: the records were of the snapshot and the schema, or the
/// manifest over it, of the time of the export, so a target holding exactly
/// the dumped schema was refused.
#[test]
fn a_dump_is_of_its_snapshot_in_every_format() {
    use coordinode_core::schema::definition::EdgeTypeSchema;
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE NODE TYPE City WITH (name: STRING)")
        .unwrap();
    db.define_edge_type(EdgeTypeSchema::new("KNOWS")).unwrap();
    db.execute_cypher("CREATE (:City {name: 'a'})-[:KNOWS]->(:City {name: 'b'})")
        .unwrap();
    let snapshot = db.engine().snapshot();
    let before = OWN_FORMATS.map(|format| dump_at(&db, format, snapshot));

    db.define_edge_type(EdgeTypeSchema::new("LATER")).unwrap();
    db.execute_cypher("CREATE NODE TYPE Town WITH (name: STRING, later: INT)")
        .unwrap();
    db.execute_cypher("CREATE INDEX later ON :City(name)")
        .unwrap();
    db.execute_cypher("CREATE (:Town {name: 'c', later: 1})")
        .unwrap();
    for (format, before) in OWN_FORMATS.into_iter().zip(before) {
        assert!(
            dump(&db, format) != before,
            "{format:?}: the database changed"
        );
        assert!(
            dump_at(&db, format, snapshot) == before,
            "{format:?}: the dump of the snapshot changed with it"
        );
    }
}

/// A target holding exactly the schema a binary dump was made under takes it,
/// whatever was defined in the source after the snapshot.
#[test]
fn a_target_of_the_dumped_schema_takes_a_dump_made_before_a_definition() {
    use coordinode_core::schema::definition::EdgeTypeSchema;
    let source_dir = tempfile::tempdir().unwrap();
    let source = Database::open(source_dir.path()).unwrap();
    source
        .define_edge_type(EdgeTypeSchema::new("KNOWS"))
        .unwrap();
    let snapshot = source.engine().snapshot();
    let schema_alone = dump(&source, BackupFormat::Binary);
    source
        .define_edge_type(EdgeTypeSchema::new("LATER"))
        .unwrap();
    let input = dump_at(&source, BackupFormat::Binary, snapshot);

    let dir = tempfile::tempdir().unwrap();
    let target = Database::open(dir.path()).unwrap();
    let options = RestoreOptions::default();
    target
        .restore(BackupFormat::Binary, &schema_alone, &options)
        .unwrap();
    target
        .restore(BackupFormat::Binary, &input, &options)
        .unwrap();
    let names: Vec<String> = target
        .edge_type_schemas()
        .unwrap()
        .into_iter()
        .map(|schema| schema.name)
        .collect();
    assert_eq!(names, ["KNOWS"]);
}

/// A binary dump lists what makes the revisions of its definitions current
/// after every other record.
/// Bug prevented: listed by key, a current revision led its body.
#[test]
fn a_binary_dump_lists_current_revisions_last() {
    use coordinode_core::schema::definition::{
        CURRENT_REVISION_KEY_PREFIX, EdgeTypeSchema, encode_edge_type_current_revision_key,
        encode_label_current_revision_key,
    };
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.execute_cypher("CREATE NODE TYPE City WITH (name: STRING)")
        .unwrap();
    db.define_edge_type(EdgeTypeSchema::new("KNOWS")).unwrap();
    let input = dump(&db, BackupFormat::Binary);

    let mut rest = input.as_slice();
    let mut keys = Vec::new();
    while let Some(entry) = restore::read_binary_entry(&mut rest).unwrap() {
        if let export::BackupEntry::Schema { key, .. } = entry {
            keys.push(key);
        }
    }
    let is_current = |key: &Vec<u8>| key.starts_with(CURRENT_REVISION_KEY_PREFIX);
    let first = keys.iter().position(is_current).unwrap();
    assert!(keys[first..].iter().all(is_current), "{keys:?}");
    for name in [
        encode_edge_type_current_revision_key("KNOWS"),
        encode_label_current_revision_key("City"),
    ] {
        assert_eq!(keys.iter().filter(|key| **key == name).count(), 1);
    }
}

/// A dump whose current revision names nothing, or a body the dump does not
/// hold or holds unreadable, is refused before anything is written, and the
/// target takes the corrected dump: also a target that has the definition,
/// whose body is none of the dump's.
/// Bug prevented: a missing body was found once the nodes were in, and the
/// target then took neither that input again nor another.
#[test]
fn a_dump_missing_the_body_of_a_current_revision_leaves_the_target_as_it_was() {
    use coordinode_core::schema::definition::{
        EdgeTypeSchema, LabelSchema, PlacementPolicy, encode_edge_type_current_revision_key,
        encode_edge_type_schema_key, encode_label_current_revision_key, encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};

    let mut knows = EdgeTypeSchema::new("KNOWS");
    knows.resolve_identity(None).unwrap();
    let knows_pointer = (
        encode_edge_type_current_revision_key("KNOWS"),
        knows.schema_revision.to_be_bytes().to_vec(),
    );
    let knows_body = (
        encode_edge_type_schema_key("KNOWS", knows.schema_revision),
        knows.to_msgpack().unwrap(),
    );
    let city = LabelSchema::new("City", PlacementPolicy::NodeId);
    let city_id = LabelId::new(9).unwrap();
    let city_binding = LabelBinding {
        id: city_id,
        revision: city.schema_revision,
        state: BindingState::Declared,
    };
    let city_pointer = (
        encode_label_current_revision_key("City"),
        city_binding.encode().to_vec(),
    );
    let city_body = (
        encode_label_schema_key(city_id, city.schema_revision),
        city.to_msgpack().unwrap(),
    );
    /// What the dump is refused for, by the text its error holds.
    #[derive(Debug, Clone, Copy)]
    enum Refusal {
        /// The dump says what no dump does.
        Format(&'static str),
        /// The body of this kind is unreadable.
        Body(&'static str),
    }
    let malformed = |key: &[u8]| (key.to_vec(), vec![1, 2]);
    let mut nameless = knows_body.clone();
    nameless.1.clear();
    let names_none = Refusal::Format("names no revision");
    let holds_none = Refusal::Format("names a revision the dump does not hold");
    for (records, why, corrected, defined_in_target) in [
        (
            vec![malformed(&knows_pointer.0)],
            names_none,
            [&knows_body, &knows_pointer],
            false,
        ),
        (
            vec![malformed(&city_pointer.0)],
            names_none,
            [&city_body, &city_pointer],
            false,
        ),
        (
            vec![knows_pointer.clone()],
            holds_none,
            [&knows_body, &knows_pointer],
            false,
        ),
        // A record that only names the type is no body.
        (
            vec![nameless, knows_pointer.clone()],
            holds_none,
            [&knows_body, &knows_pointer],
            false,
        ),
        (
            vec![city_pointer.clone()],
            holds_none,
            [&city_body, &city_pointer],
            false,
        ),
        (
            vec![knows_pointer.clone()],
            holds_none,
            [&knows_body, &knows_pointer],
            true,
        ),
        (
            vec![malformed(&knows_body.0), knows_pointer.clone()],
            Refusal::Body("edge type"),
            [&knows_body, &knows_pointer],
            false,
        ),
        (
            vec![malformed(&city_body.0), city_pointer.clone()],
            Refusal::Body("label"),
            [&city_body, &city_pointer],
            false,
        ),
    ] {
        let with = |records: &[(Vec<u8>, Vec<u8>)]| {
            let entries: Vec<_> = records
                .iter()
                .cloned()
                .map(|(key, value)| export::BackupEntry::Schema { key, value })
                .collect();
            let mut input = one_node_dump();
            input.extend(encode_dump(&entries));
            input
        };
        let dir = tempfile::tempdir().unwrap();
        let mut db = Database::open(dir.path()).unwrap();
        if defined_in_target {
            db.define_edge_type(EdgeTypeSchema::new("KNOWS")).unwrap();
            let stored = db
                .engine()
                .get(
                    coordinode_storage::engine::partition::Partition::Schema,
                    &knows_pointer.0,
                )
                .unwrap();
            assert_eq!(stored.as_deref(), Some(&*knows_pointer.1));
        }
        let before = db.edge_type_schemas().unwrap();

        let refused = db.restore(BackupFormat::Binary, &with(&records), &forced());
        let as_expected = match (&refused, why) {
            (Err(restore::RestoreError::InvalidFormat(m)), Refusal::Format(text)) => {
                m.contains(text)
            }
            (Err(restore::RestoreError::Deserialization(m)), Refusal::Body(kind)) => {
                m.starts_with(&format!("{kind}: "))
            }
            _ => false,
        };
        assert!(as_expected, "{why:?}: {refused:?}");
        assert_eq!(db.edge_type_schemas().unwrap(), before);
        assert_eq!(node_rows(&db), 0, "{why:?}");
        assert!(!load_recorded(&db), "{why:?}");

        let corrected = with(&corrected.map(Clone::clone));
        db.restore(BackupFormat::Binary, &corrected, &forced())
            .unwrap();
        assert_eq!(node_count(&mut db), 1);
        assert!(!load_recorded(&db));
    }
}

/// A dump whose catalog takes more memory to check than a statement may use is
/// refused before anything is written, and restored once the limit admits it.
#[test]
fn a_dump_checked_past_the_memory_limit_leaves_the_target_as_it_was() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::schema::definition::EdgeTypeSchema;
    let source_dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(source_dir.path()).unwrap();
    source
        .define_edge_type(EdgeTypeSchema::new("KNOWS"))
        .unwrap();
    source.execute_cypher("CREATE (:City {name: 'a'})").unwrap();
    let input = dump(&source, BackupFormat::Binary);

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    let limit = db.query_memory_limit();
    db.set_query_memory_limit(64).unwrap();
    let refused = db.restore(BackupFormat::Binary, &input, &RestoreOptions::default());
    assert!(
        matches!(
            &refused,
            Err(restore::RestoreError::Budget(BudgetStop::Memory {
                limit: 64,
                ..
            }))
        ),
        "{refused:?}"
    );
    db.set_query_memory_limit(limit).unwrap();
    assert_eq!(node_count(&mut db), 0);
    assert!(!load_recorded(&db));

    db.restore(BackupFormat::Binary, &input, &RestoreOptions::default())
        .unwrap();
    assert_eq!(node_count(&mut db), 1);
}

/// A type of a dump reaching more of the target's implications than the
/// memory limit admits is not published: the refusal names the limit, the
/// batch commits nothing, and the load, still recorded, finishes once the
/// limit is raised.
#[test]
fn a_load_past_the_memory_limit_publishes_no_type_it_could_not_check() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::schema::definition::LabelSchema;
    const LIMIT: u64 = 64 << 10;
    let source_dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(source_dir.path()).unwrap();
    source
        .execute_cypher("CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)")
        .unwrap();
    let input = dump(&source, BackupFormat::Json);

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    let mut thing = LabelSchema::new_node_id("Thing");
    thing.set_implies((0..500).map(|n| format!("Implied{n}")).collect());
    db.define_label(thing).unwrap();
    let limit = db.query_memory_limit();
    db.set_query_memory_limit(LIMIT).unwrap();
    let refused = db.restore(BackupFormat::Json, &input, &RestoreOptions::default());
    assert!(
        matches!(
            &refused,
            Err(restore::RestoreError::Budget(BudgetStop::Memory {
                limit: LIMIT,
                ..
            }))
        ),
        "{refused:?}"
    );
    db.set_query_memory_limit(limit).unwrap();
    assert!(!agreeing_schemas(&db, "refused").contains_key("Task"));
    assert!(load_recorded(&db));

    db.restore(BackupFormat::Json, &input, &RestoreOptions::default())
        .unwrap();
    assert_eq!(agreeing_schemas(&db, "loaded")["Task"].implies(), ["Thing"]);
    assert!(!load_recorded(&db));
}

/// A node of a VALIDATED label keeps its properties, the declared and those
/// it does not declare, through every format; the undeclared ones stay by
/// name, and give a target that has the definition no field id.
/// Bug prevented: the text dumps left out what a VALIDATED label does not
/// declare, without a word.
#[test]
fn a_dump_keeps_the_undeclared_properties_of_a_validated_label() {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{
        LabelSchema, PlacementPolicy, PropertyDef, PropertyType, SchemaMode,
    };
    use coordinode_storage::engine::partition::Partition;
    let define = |db: &Database| {
        let mut schema = LabelSchema::new("Reading", PlacementPolicy::NodeId);
        schema.set_mode(SchemaMode::Validated);
        schema.add_property(PropertyDef::new("unit", PropertyType::String));
        db.define_label(schema).unwrap();
    };
    let read = |db: &mut Database| {
        let rows = db
            .execute_cypher("MATCH (r:Reading) RETURN r.unit AS unit, r.raw AS raw, r.`a:b` AS odd")
            .unwrap();
        assert_eq!(rows.len(), 1);
        ["unit", "raw", "odd"].map(|name| rows[0].get(name).cloned())
    };
    let raw = Value::Binary(vec![0x00, 0x80, 0xff, 0x3a]);
    let written = [
        Some(Value::String("bar".into())),
        Some(raw.clone()),
        Some(Value::Int(7)),
    ];

    let dir = tempfile::tempdir().unwrap();
    let mut source = Database::open(dir.path()).unwrap();
    define(&source);
    source
        .execute_cypher_with_params(
            "CREATE (:Reading {unit: 'bar', raw: $raw, `a:b`: 7})",
            [("raw".to_owned(), raw.clone())].into(),
        )
        .unwrap();
    assert_eq!(read(&mut source), written);

    for format in OWN_FORMATS {
        let input = dump(&source, format);
        let dir = tempfile::tempdir().unwrap();
        let mut restored = Database::open(dir.path()).unwrap();
        // A cypher dump carries no definitions.
        if format == BackupFormat::Cypher {
            define(&restored);
        }
        restored
            .restore(format, &input, &RestoreOptions::default())
            .unwrap();
        assert_eq!(read(&mut restored), written, "{format:?}");

        let mut records = restored
            .engine()
            .prefix_scan(Partition::Node, b"node:")
            .unwrap();
        let (_, record) = records.next().unwrap().into_inner().unwrap();
        let record = NodeRecord::from_msgpack(&record).unwrap();
        assert_eq!(record.get_extra("raw"), Some(&raw), "{format:?}");
        assert_eq!(record.props.len(), 1, "{format:?}");
        for undeclared in ["raw", "a:b"] {
            let id = restored.interner().unwrap().lookup(undeclared);
            assert_eq!(id, None, "{format:?} {undeclared}");
        }
    }
}

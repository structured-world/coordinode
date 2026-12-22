use super::*;

/// Namespace `raw` of the tests.
fn ns(raw: u64) -> NamespaceId {
    NamespaceId::from_raw(raw)
}

/// A live table renders one sample per family; a removed one renders none,
/// and with no table left nothing at all, so no family header is orphaned.
#[cfg(feature = "columnar")]
#[test]
fn a_removed_table_leaves_no_series() {
    let metrics = TableMetrics::default();
    let tables = metrics.of_namespace(ns(1));
    tables.set("trades", 2, 4096);
    tables.set("orders", 0, 0);
    let mut out = String::new();
    metrics.render(&mut out);
    assert!(out.contains(
        "coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"trades\"} 2\n"
    ));
    assert!(out.contains(
        "coordinode_storage_table_compaction_debt_bytes{namespace=\"1\",table=\"trades\"} 4096\n"
    ));
    assert!(out.contains(
        "coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"orders\"} 0\n"
    ));

    tables.remove("trades");
    let mut out = String::new();
    metrics.render(&mut out);
    assert!(!out.contains("trades"), "{out}");
    assert!(out.contains("table=\"orders\""), "{out}");

    tables.remove("orders");
    let mut out = String::new();
    metrics.render(&mut out);
    assert!(out.is_empty(), "{out}");
}

/// Tables of one name in two namespaces have a series each, and removing one
/// leaves the other's.
#[cfg(feature = "columnar")]
#[test]
fn tables_of_one_name_in_two_namespaces_have_their_own_series() {
    let metrics = TableMetrics::default();
    metrics.of_namespace(ns(1)).set("trades", 2, 4096);
    metrics.of_namespace(ns(2)).set("trades", 0, 7);
    let mut out = String::new();
    metrics.render(&mut out);
    for line in [
        "coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"trades\"} 2\n",
        "coordinode_storage_table_backpressure_tier{namespace=\"2\",table=\"trades\"} 0\n",
        "coordinode_storage_table_compaction_debt_bytes{namespace=\"1\",table=\"trades\"} 4096\n",
        "coordinode_storage_table_compaction_debt_bytes{namespace=\"2\",table=\"trades\"} 7\n",
    ] {
        assert!(out.contains(line), "{line:?} in {out}");
    }

    metrics.of_namespace(ns(1)).remove("trades");
    let mut out = String::new();
    metrics.render(&mut out);
    assert!(!out.contains("namespace=\"1\""), "{out}");
    assert!(
        out.contains(
            "coordinode_storage_table_backpressure_tier{namespace=\"2\",table=\"trades\"} 0\n"
        ),
        "{out}"
    );
}

/// A later verdict replaces the earlier one: one sample per table.
#[test]
fn a_table_has_one_sample_per_family() {
    let metrics = TableMetrics::default();
    metrics.of_namespace(ns(1)).set("trades", 1, 10);
    metrics.of_namespace(ns(1)).set("trades", 0, 3);
    let mut out = String::new();
    metrics.render(&mut out);
    assert_eq!(
        out,
        "# HELP coordinode_storage_table_backpressure_tier Write-pressure tier of a STORAGE \
         COLUMNAR table: 0 none, 1 slowdown, 2 stop.\n\
         # TYPE coordinode_storage_table_backpressure_tier gauge\n\
         coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"trades\"} 0\n\
         # HELP coordinode_storage_table_compaction_debt_bytes Bytes compaction still owes a \
         STORAGE COLUMNAR table's tree.\n\
         # TYPE coordinode_storage_table_compaction_debt_bytes gauge\n\
         coordinode_storage_table_compaction_debt_bytes{namespace=\"1\",table=\"trades\"} 3\n"
    );
}

/// The largest namespace id and value render with every digit.
#[test]
fn the_largest_numbers_render_whole() {
    let metrics = TableMetrics::default();
    metrics
        .of_namespace(ns(u64::MAX))
        .set("trades", 0, u64::MAX);
    let mut out = String::new();
    metrics.render(&mut out);
    assert!(
        out.contains(
            "{namespace=\"18446744073709551615\",table=\"trades\"} 18446744073709551615\n"
        ),
        "{out}"
    );
}

/// A label value is escaped as the exposition format requires.
#[test]
fn a_table_name_is_escaped() {
    let metrics = TableMetrics::default();
    metrics.of_namespace(ns(1)).set("a\"b\\c\nd", 0, 0);
    let mut out = String::new();
    metrics.render(&mut out);
    assert!(
        out.contains("{namespace=\"1\",table=\"a\\\"b\\\\c\\nd\"} 0\n"),
        "{out}"
    );
}

/// A sample replaces the last one whole: a label missing from it, its last
/// node gone, has no series any more.
#[test]
fn a_label_without_nodes_loses_its_series() {
    let counts = NodeCounts::default();
    counts.replace([("Project".to_owned(), 3), ("Task".to_owned(), 5)].into());
    let mut out = String::new();
    counts.render(&mut out);
    assert!(
        out.contains("coordinode_graph_nodes_total{label=\"Project\"} 3\n"),
        "{out}"
    );
    assert!(
        out.contains("coordinode_graph_nodes_total{label=\"Task\"} 5\n"),
        "{out}"
    );

    counts.replace([("Task".to_owned(), 4)].into());
    let mut out = String::new();
    counts.render(&mut out);
    assert!(!out.contains("Project"), "{out}");
    assert!(
        out.contains("coordinode_graph_nodes_total{label=\"Task\"} 4\n"),
        "{out}"
    );

    counts.replace(BTreeMap::new());
    let mut out = String::new();
    counts.render(&mut out);
    assert!(out.is_empty(), "{out}");
}

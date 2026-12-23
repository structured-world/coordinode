use super::*;
use crate::index::{IndexDelta, TextIndexConfig};
use tempfile::TempDir;

fn test_config() -> TextIndexConfig {
    TextIndexConfig {
        fields: HashMap::new(),
        default_language: "english".to_string(),
        language_override_property: "_language".to_string(),
    }
}

/// The text index `name` as the index numbered `raw`, serving from
/// generation `raw`: the registry is driven without a catalog here.
fn text(
    raw: u64,
    name: &str,
    label: &str,
    properties: Vec<String>,
    config: TextIndexConfig,
) -> IndexDefinition {
    crate::index::IndexDescriptor::text(name, label, properties, config).bind(
        crate::index::IndexId::from_raw(raw),
        crate::index::GenerationId::from_raw(raw),
    )
}

#[test]
fn register_and_lookup() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    let def = text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    );
    reg.register(def).unwrap();

    assert!(reg.has_index("Article", "body"));
    assert!(!reg.has_index("Article", "title"));
    assert!(!reg.has_index("User", "body"));
    assert_eq!(reg.len(), 1);
}

/// Every label with an index over a property is named, and none that has one
/// over another property only.
#[test]
fn labels_indexing_names_every_label_with_an_index_of_the_property() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    for (raw, label, property) in [
        (1, "Post", "title"),
        (2, "Post", "body"),
        (3, "Page", "body"),
    ] {
        let name = format!("{label}_{property}");
        reg.register(text(
            raw,
            &name,
            label,
            vec![property.into()],
            test_config(),
        ))
        .unwrap();
    }
    let mut over = reg.labels_indexing("body");
    over.sort();
    assert_eq!(over, ["Page", "Post"]);
    assert_eq!(reg.labels_indexing("title"), ["Post"]);
    assert!(reg.labels_indexing("absent").is_empty());
}

/// While another label's index is being built again, holding its lock, a
/// reader that only may search it takes the others and answers from them; a
/// search of that one then fails as not ready, naming it, and one of an index
/// never installed finds none. Bug prevented: a statement waited for the
/// whole build of an index it never came to search.
#[test]
fn an_index_being_rebuilt_holds_up_no_reader_that_only_may_search_it() {
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;

    let dir = TempDir::new().unwrap();
    let engine = StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().join("data"),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .unwrap();
    let reg = TextIndexRegistry::new(dir.path().join("text"));
    for (raw, label) in [(1, "Post"), (2, "Page")] {
        let name = format!("{label}_body");
        reg.register(text(raw, &name, label, vec!["body".into()], test_config()))
            .unwrap();
        reg.on_text_written(label, NodeId::from_raw(raw), "body", "fox");
        // Built for a label no type implies, as the reader below sees it.
        reg.get(label, "body").unwrap().write().unwrap().held = Held::built(None);
    }

    let page = reg.get("Page", "body").unwrap();
    let under_way = page.rebuild();
    let held = page.write().unwrap();

    let read = Transaction::new(
        &engine,
        None,
        coordinode_core::txn::timestamp::Timestamp::ZERO,
        None,
    );
    let budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 30));
    let mut meter = coordinode_core::budget::BatchedWork::new(&budget);
    let target = |label, required| TextTarget {
        label,
        property: "body",
        carriers: None,
        required,
    };
    let mut view = reg
        .view_of(
            &[target("Post", true), target("Page", false)],
            (&read, 1, &[0]),
            || Ok(FieldInterner::new()),
            || Ok(IndexDelta::Nodes(Default::default())),
            &budget,
            &mut meter,
        )
        .unwrap();
    let mut find = |label| {
        let request = TextRequest::Terms {
            query: "fox",
            language: None,
            snippets: false,
        };
        view.find((label, "body", 0), request, Matches::All, &mut meter)
            .map(|hits| hits.map(|hits| hits.iter().map(|hit| hit.node_id).collect::<Vec<_>>()))
    };
    assert_eq!(find("Post"), Ok(Some(vec![1])));
    let rebuilt = find("Page");
    assert!(
        matches!(&rebuilt, Err(FindError::NotReady { label, property, .. })
            if label == "Page" && property == "body"),
        "{rebuilt:?}"
    );
    assert_eq!(find("Absent"), Ok(None));
    // An instant the view was not taken for has no answer, not another's.
    let request = TextRequest::Terms {
        query: "fox",
        language: None,
        snippets: false,
    };
    let elsewhen = view.find(("Post", "body", 1), request, Matches::All, &mut meter);
    assert!(
        matches!(&elsewhen, Err(FindError::Failed(reason)) if reason.contains("valid time 1")),
        "{elsewhen:?}"
    );

    drop(held);
    drop(under_way);
    assert!(!page.being_rebuilt(), "told of until it ended");
}

/// Reading the transaction's own writes again refuses the view when one of
/// those nodes holds a version from a commit that was in flight as the
/// transaction began, since the rest of that commit may be missing from the
/// view, and not when only another node does. Texts read before are not paid
/// for any more once they are read again. Bugs prevented: half of a commit
/// searched beside the state before it; a charge growing with every write of
/// one node.
#[test]
fn own_writes_over_a_commit_that_was_in_flight_refuse_the_view() {
    use crate::index::membership::LabelCarriers;
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_core::txn::write_concern::Journal;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;

    const SHARD: u16 = 1;
    let dir = TempDir::new().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().join("data"),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    // With a journal, as a commit is applied only once it is logged.
    let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).unwrap();
    let reg = TextIndexRegistry::new(dir.path().join("text"));
    reg.register(text(
        1,
        "post_body",
        "Post",
        vec!["body".into()],
        test_config(),
    ))
    .unwrap();
    let post = LabelId::new(7).unwrap();
    let carriers = LabelCarriers::stored_only(post);
    reg.get("Post", "body").unwrap().write().unwrap().held = Held::built(Some(carriers.clone()));

    let mut names = FieldInterner::new();
    let body = names.intern("body");
    let put = |id: u64, words: &str| {
        let mut record = NodeRecord::new(post);
        record.set(body, Value::String(words.into()));
        Mutation::Put {
            partition: PartitionId::Node,
            key: coordinode_core::graph::node::encode_node_key(SHARD, NodeId::from_raw(id)),
            value: record.to_msgpack().unwrap(),
        }
    };
    let commit = |writes: Vec<Mutation>, at: u64| {
        let unit = coordinode_storage::engine::scope::store_unit(writes);
        engine.commit_logged(&unit, at, Journal::Cache).unwrap();
    };
    commit(
        vec![put(1, "fox"), put(2, "hen"), put(3, "owl")],
        oracle.next().as_raw(),
    );

    let (stamped, in_flight) = engine
        .pending_commits()
        .admit_direct(|| oracle.next().as_raw());
    let view = oracle.next();
    let txn = Transaction::new(&engine, Some(oracle.as_ref()), view, Some(view.as_raw()));
    let budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 30));
    let mut meter = coordinode_core::budget::BatchedWork::new(&budget);
    let target = TextTarget {
        label: "Post",
        property: "body",
        carriers: Some(&carriers),
        required: true,
    };
    let mut taken = reg
        .view_of(
            &[target],
            (&txn, SHARD, &[0]),
            || Ok(&names),
            || Ok(IndexDelta::Nodes(Default::default())),
            &budget,
            &mut meter,
        )
        .unwrap();

    let own = |id: u64| [NodeId::from_raw(id)];
    let mut read = |id: u64| taken.read_own((&txn, SHARD), &own(id), &names, &mut meter);
    assert_eq!(read(1), Ok(true), "the commit has not landed");
    let once = budget.memory_used();
    assert_eq!(read(1), Ok(true));
    assert_eq!(budget.memory_used(), once, "the same text, paid once");

    commit(vec![put(1, "hen"), put(2, "fox")], stamped);
    drop(in_flight);
    assert_eq!(read(3), Ok(true), "no node of that commit");
    assert_eq!(read(1), Ok(false), "one of its nodes");
}

/// Nodes read in place of the index are charged whole while each is read,
/// whatever the search needs of them, and let go before the next: with a
/// little text beside a large property, a limit below one node refuses the
/// view, and one below them all does not, whether the nodes to read are named
/// or the shard is walked. The versions of one temporal node are held
/// together, those of two are not. Bug prevented: only the ids and texts were
/// charged, so a query took any number of large records past its limit.
#[test]
fn nodes_read_for_a_search_are_charged_one_at_a_time() {
    use crate::index::membership::LabelCarriers;
    use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
    use coordinode_core::graph::node::{encode_node_key, encode_temporal_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_core::txn::write_concern::Journal;
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;

    const SHARD: u16 = 1;
    const LARGE: usize = 256 << 10;
    const LIMIT: u64 = 3 * LARGE as u64;
    let post = LabelId::new(7).unwrap();
    let carriers = LabelCarriers::stored_only(post);
    let mut names = FieldInterner::new();
    let (body, other) = (names.intern("body"), names.intern("other"));
    // The versions of each node, or none for one without a timeline.
    let plain: &[&[i64]] = &[&[], &[], &[], &[]];
    let versions_of_four: &[&[i64]] = &[&[0], &[0], &[0], &[0]];
    let versions_of_one: &[&[i64]] = &[&[-3, -2, -1, 0]];
    for (nodes, fits) in [
        (plain, true),
        (versions_of_four, true),
        (versions_of_one, false),
    ] {
        let dir = TempDir::new().unwrap();
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path().join("data"),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).unwrap();
        let reg = TextIndexRegistry::new(dir.path().join("text"));
        let of = vec!["body".into()];
        reg.register(text(1, "post_body", "Post", of, test_config()))
            .unwrap();
        reg.get("Post", "body").unwrap().write().unwrap().held =
            Held::built(Some(carriers.clone()));

        let mut record = NodeRecord::new(post);
        record.set(body, Value::String("fox".into()));
        record.set(other, Value::String("x".repeat(LARGE)));
        let value = record.to_msgpack().unwrap();
        let mut writes = Vec::new();
        let ids: Vec<NodeId> = (1..=nodes.len() as u64).map(NodeId::from_raw).collect();
        for (id, versions) in ids.iter().zip(nodes) {
            let rows = if versions.is_empty() {
                vec![(PartitionId::Node, encode_node_key(SHARD, *id))]
            } else {
                let key = |from: &i64| encode_temporal_node_key(SHARD, *id, *from);
                let keys = versions.iter().map(key);
                keys.map(|key| (PartitionId::NodeHistory, key)).collect()
            };
            writes.extend(rows.into_iter().map(|(partition, key)| Mutation::Put {
                partition,
                key,
                value: value.clone(),
            }));
        }
        let unit = coordinode_storage::engine::scope::store_unit(writes);
        engine
            .commit_logged(&unit, oracle.next().as_raw(), Journal::Cache)
            .unwrap();

        let view = oracle.next();
        let txn = Transaction::new(&engine, Some(oracle.as_ref()), view, Some(view.as_raw()));
        let target = TextTarget {
            label: "Post",
            property: "body",
            carriers: Some(&carriers),
            required: true,
        };
        let take = |delta: &IndexDelta, budget: &Arc<QueryBudget>| {
            let mut meter = BatchedWork::new(budget);
            reg.view_of(
                &[target],
                (&txn, SHARD, &[0]),
                || Ok(&names),
                || Ok(delta.clone()),
                budget,
                &mut meter,
            )
        };
        let named = IndexDelta::Nodes(ids.iter().copied().collect());
        for delta in [named, IndexDelta::Unknown] {
            // Under a limit a view is taken or refused for its memory; any
            // other failure is neither.
            for (limit, fits) in [(LARGE as u64, false), (LIMIT, fits)] {
                match (take(&delta, &Arc::new(QueryBudget::new(limit))), fits) {
                    (Ok(_), true) => {}
                    (Err(FindError::Budget(BudgetStop::Memory { .. })), false) => {}
                    (Ok(_), false) => panic!("{nodes:?} by {delta:?} taken within {limit}"),
                    (Err(e), _) => panic!("{nodes:?} by {delta:?} within {limit}: {e:?}"),
                }
            }

            // Making the documents searchable takes a writer of its own, far
            // past that limit.
            let budget = Arc::new(QueryBudget::new(1 << 30));
            let mut view = take(&delta, &budget).unwrap();
            let mut meter = BatchedWork::new(&budget);
            let request = TextRequest::Terms {
                query: "fox",
                language: None,
                snippets: false,
            };
            let mut found: Vec<u64> = view
                .find(("Post", "body", 0), request, Matches::All, &mut meter)
                .unwrap()
                .unwrap()
                .iter()
                .map(|hit| hit.node_id)
                .collect();
            found.sort_unstable();
            let all: Vec<u64> = ids.iter().map(|id| id.as_raw()).collect();
            assert_eq!(found, all, "{nodes:?} by {delta:?}");
        }
    }
}

/// A commit landing while a view is read takes the text out of every node the
/// view had read it from: none of them is found, and the room their texts
/// were in stays charged for as long as the view owns it, until a search has
/// no use for it. Bug prevented: the places of the dropped texts returned to
/// the query while the list still held them.
#[test]
#[allow(clippy::disallowed_types)] // subscribes to the node tree as a worker does
fn room_of_texts_a_later_commit_took_away_stays_charged() {
    use crate::index::coverage::IndexCoverage;
    use crate::index::membership::LabelCarriers;
    use coordinode_core::budget::{BatchedWork, QueryBudget};
    use coordinode_core::graph::node::encode_node_key;
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_core::txn::write_concern::Journal;
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;

    const SHARD: u16 = 1;
    const NODES: u64 = 200;
    // A text's place in the list: the node, the text and the instants.
    let room = NODES * size_of::<(NodeId, String, core::ops::Range<usize>)>() as u64;

    let dir = TempDir::new().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().join("data"),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).unwrap();
    let reg = TextIndexRegistry::new(dir.path().join("text"));
    for (raw, property) in [(1, "body"), (2, "title")] {
        let name = format!("post_{property}");
        let of = vec![property.into()];
        reg.register(text(raw, &name, "Post", of, test_config()))
            .unwrap();
    }
    // Only the first tells what it holds: for the second the shard is walked,
    // once the nodes named were read for the first.
    let post = LabelId::new(7).unwrap();
    let carriers = LabelCarriers::stored_only(post);
    reg.get("Post", "body").unwrap().write().unwrap().held = Held::built(Some(carriers.clone()));

    let mut names = FieldInterner::new();
    let body = names.intern("body");
    let commit = |text: Option<&str>, at: u64| {
        let writes = (1..=NODES).map(|id| {
            let mut record = NodeRecord::new(post);
            if let Some(text) = text {
                record.set(body, Value::String(text.into()));
            }
            Mutation::Put {
                partition: PartitionId::Node,
                key: encode_node_key(SHARD, NodeId::from_raw(id)),
                value: record.to_msgpack().unwrap(),
            }
        });
        let unit = coordinode_storage::engine::scope::store_unit(writes);
        engine.commit_logged(&unit, at, Journal::Cache).unwrap();
    };
    commit(Some("fox"), oracle.next().as_raw());
    let followed = engine.subscribe_applied_retained(
        coordinode_storage::engine::partition::Partition::Node,
        1 << 10,
    );
    reg.set_coverage(Arc::new(IndexCoverage::new(followed.position())));

    // Below the view, and applied as the names are asked for the walk.
    let late = oracle.next().as_raw();
    let view = oracle.next();
    let txn = Transaction::new(&engine, Some(oracle.as_ref()), view, Some(view.as_raw()));
    let target = |property| TextTarget {
        label: "Post",
        property,
        carriers: Some(&carriers),
        required: true,
    };
    let budget = Arc::new(QueryBudget::new(1 << 30));
    let mut asked = 0;
    let mut taken = reg
        .view_of(
            &[target("body"), target("title")],
            (&txn, SHARD, &[0]),
            || {
                asked += 1;
                if asked == 2 {
                    commit(None, late);
                }
                Ok(&names)
            },
            || {
                let all = (1..=NODES).map(NodeId::from_raw);
                Ok(IndexDelta::Nodes(all.collect()))
            },
            &budget,
            &mut BatchedWork::new(&budget),
        )
        .unwrap();
    assert_eq!(asked, 3, "read, walked, and read again");
    let held = budget.memory_used();
    assert!(held >= room, "{held} of at least {room} charged");

    let request = TextRequest::Terms {
        query: "fox",
        language: None,
        snippets: false,
    };
    let found = taken
        .find(
            ("Post", "body", 0),
            request,
            Matches::All,
            &mut BatchedWork::new(&budget),
        )
        .unwrap()
        .unwrap();
    assert!(found.is_empty(), "{found:?}");
    let left = budget.memory_used();
    assert!(left < room, "{left} still charged for room of {room}");
}

/// Two paths can register one new definition: the statement that created it
/// and the member's follower of applied definitions. The second registration
/// of the same generation leaves the index as it is, and says it did not
/// register it, so only the first rebuilds. Recreating it instead emptied
/// the index the first had just filled and, run beside that rebuild,
/// removed the files it was writing.
#[test]
fn registering_the_same_generation_again_keeps_the_index() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    let def = text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    );
    assert!(reg.register(def.clone()).unwrap(), "the first registers it");
    reg.on_text_written(
        "Article",
        NodeId::from_raw(1),
        "body",
        "Rust graph database engine",
    );

    let second = reg.register(def).unwrap();
    let results = reg.search("Article", "body", "rust", 10).unwrap();
    assert_eq!(results.len(), 1, "the index keeps what it held");
    assert!(!second, "the second finds it registered");
}

#[test]
fn index_and_search() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    let def = text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    );
    reg.register(def).unwrap();

    reg.on_text_written(
        "Article",
        NodeId::from_raw(1),
        "body",
        "Rust graph database engine",
    );
    reg.on_text_written(
        "Article",
        NodeId::from_raw(2),
        "body",
        "Python machine learning framework",
    );
    reg.on_text_written(
        "Article",
        NodeId::from_raw(3),
        "body",
        "Rust async runtime tokio",
    );

    let results = reg.search("Article", "body", "rust", 10).unwrap();
    assert_eq!(results.len(), 2);
    // Both rust docs should be found
    let ids: Vec<u64> = results.iter().map(|r| r.node_id).collect();
    assert!(ids.contains(&1));
    assert!(ids.contains(&3));
}

#[test]
fn delete_document() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    let def = text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    );
    reg.register(def).unwrap();

    reg.on_text_written(
        "Article",
        NodeId::from_raw(1),
        "body",
        "Rust graph database",
    );
    let results = reg.search("Article", "body", "rust", 10).unwrap();
    assert_eq!(results.len(), 1);

    reg.on_text_deleted("Article", NodeId::from_raw(1), "body");
    let results = reg.search("Article", "body", "rust", 10).unwrap();
    assert_eq!(results.len(), 0);
}

#[test]
fn unregister() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    let def = text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    );
    reg.register(def).unwrap();
    assert!(reg.has_index("Article", "body"));

    reg.unregister("Article", "body");
    assert!(!reg.has_index("Article", "body"));
    assert_eq!(reg.len(), 0);
}

#[test]
fn no_index_search_returns_none() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    assert!(reg.search("Article", "body", "rust", 10).is_none());
}

/// Multi-field index: same tantivy handle registered under all properties.
#[test]
fn multi_field_register_all_properties() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());

    let mut fields = HashMap::new();
    fields.insert(
        "title".to_string(),
        crate::index::TextFieldConfig {
            analyzer: "english".to_string(),
        },
    );
    fields.insert(
        "body".to_string(),
        crate::index::TextFieldConfig {
            analyzer: "english".to_string(),
        },
    );
    let config = TextIndexConfig {
        fields,
        default_language: "english".to_string(),
        language_override_property: "_language".to_string(),
    };
    let def = text(
        1,
        "article_text",
        "Article",
        vec!["title".into(), "body".into()],
        config,
    );
    reg.register(def).unwrap();

    // Both properties should be registered.
    assert!(reg.has_index("Article", "title"));
    assert!(reg.has_index("Article", "body"));
    // Two entries in the HashMap but one underlying index.
    assert_eq!(reg.len(), 2);

    // Write + search on second property should work.
    reg.on_text_written("Article", NodeId::from_raw(1), "body", "Rust graph engine");
    let results = reg.search("Article", "body", "rust", 10).unwrap();
    assert_eq!(results.len(), 1);
}

#[test]
fn indexes_for_label() {
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    reg.register(text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    ))
    .unwrap();
    reg.register(text(
        2,
        "article_title",
        "Article",
        vec!["title".into()],
        test_config(),
    ))
    .unwrap();
    reg.register(text(
        3,
        "user_bio",
        "User",
        vec!["bio".into()],
        test_config(),
    ))
    .unwrap();

    assert!(reg.has_index("Article", "body"));
    assert!(reg.has_index("Article", "title"));
    assert!(reg.has_index("User", "bio"));
    assert_eq!(reg.len(), 3);
}

/// A write lands and the index's reader cannot follow it. Searches refuse
/// rather than answer from the older commit, and only the owner's repair
/// moves the reader; the worker maintaining the indexes runs it.
#[test]
fn a_lagging_reader_is_caught_up_by_its_owner_alone() {
    use core::sync::atomic::Ordering::SeqCst;
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    reg.register(text(
        1,
        "article_body",
        "Article",
        vec!["body".into()],
        test_config(),
    ))
    .unwrap();
    reg.with_index("Article", "body", |index, _| {
        index.inner().hooks.fail_reloads.store(1, SeqCst);
        Ok(())
    })
    .unwrap();
    reg.on_text_written(
        "Article",
        NodeId::from_raw(1),
        "body",
        "Rust graph database engine",
    );
    assert!(reg.any_lagging());
    assert!(
        reg.search("Article", "body", "rust", 10).is_none(),
        "a search refuses"
    );
    assert!(reg.any_lagging(), "and does not repair the reader");

    assert!(reg.catch_up_lagging());
    assert!(!reg.any_lagging());
    let results = reg.search("Article", "body", "rust", 10).unwrap();
    assert_eq!(results.len(), 1, "the landed write is answered");
}

/// A step on an index that is dropped and recreated while the step runs
/// changes the dropped installation alone: the step holds the old index's
/// lock, the drop and the new registration go through meanwhile, and once
/// the step returns the new index still holds no interpretation, under a
/// revision the step's never equals. Before, the interpretation lived in a
/// map by name beside the index, and the returning step wrote its own over
/// the new installation's.
#[test]
fn a_step_on_a_dropped_index_never_writes_over_the_new_one() {
    use crate::index::membership::LabelCarriers;
    use crate::index::selection::Held;
    use std::sync::Barrier;
    let dir = TempDir::new().unwrap();
    let reg = TextIndexRegistry::new(dir.path());
    let def = |raw| {
        text(
            raw,
            "thing_title",
            "Thing",
            vec!["title".into()],
            test_config(),
        )
    };
    reg.register(def(1)).unwrap();
    let thing = coordinode_core::schema::label_id::LabelId::new(7).expect("nonzero");
    let stepped = Held::built(Some(LabelCarriers::stored_only(thing)));
    let (inside, resume) = (Barrier::new(2), Barrier::new(2));

    let old_revision = std::thread::scope(|s| {
        let step = s.spawn(|| {
            reg.with_index_at("Thing", "title", None, |_, held| {
                inside.wait();
                resume.wait();
                *held = stepped.clone();
                Ok(())
            })
            .unwrap()
            .expect("the old index was registered when the step began")
            .1
        });
        inside.wait();
        reg.unregister("Thing", "title");
        assert!(reg.register(def(2)).unwrap(), "recreated");
        resume.wait();
        step.join().unwrap()
    });

    let (held, revision) = reg.held_at("Thing", "title").expect("the new index");
    assert_eq!(held, Held::default(), "the new index holds nothing yet");
    assert_ne!(
        revision, old_revision,
        "no step bound to the old one matches"
    );
}

---
layout: home
titleTemplate: false
description: "Graph + Vector + Full-Text retrieval in a single MVCC transaction. OpenCypher-compatible. Built in Rust."
head:
  - - meta
    - name: keywords
      content: graph database, vector database, full-text search, OpenCypher, GraphRAG, Rust, embedded database, hybrid retrieval

hero:
  name: CoordiNode
  text: Graph + Vector + Text in one engine
  tagline: Graph traversal, vector similarity, and full-text retrieval in a single MVCC transaction. OpenCypher-compatible. Built in Rust.
  actions:
    - theme: brand
      text: Get Started
      link: /guide/
    - theme: alt
      text: Quick Start
      link: /QUICKSTART
    - theme: alt
      text: GitHub
      link: https://github.com/structured-world/coordinode

features:
  - icon: "🔗"
    title: Graph + Vector + Text — one query
    details: Traverse a knowledge graph, filter by semantic similarity, rank by full-text relevance. One query, one transaction. No glue code.
  - icon: "⚡"
    title: Zero GC. Predictable P99.
    details: Built in Rust with an LSM-tree storage engine. No JVM pauses, no garbage collector. Consistent tail latency under load.
  - icon: "🔐"
    title: MVCC with Snapshot Isolation
    details: Every read gets a consistent snapshot. Optimistic concurrency control. Time-travel queries with 7-day retention.
  - icon: "📐"
    title: OpenCypher-compatible
    details: Standard Cypher syntax extended with vector_distance(), text_match(), and point.distance(). EXPLAIN SUGGEST built in.
  - icon: "🔍"
    title: Vector search on nodes and relationships
    details: Native vector search over both node and relationship properties, integrated with graph traversal and transactional query execution.
  - icon: "🧩"
    title: Replication included, not upsold
    details: Raft replication, follower reads and mutual TLS between nodes ship in the open-source edition, with no per-node licensing.
  - icon: "🏠"
    title: Single binary. Embedded mode.
    details: One binary, three ports (gRPC, REST, metrics). Add coordinode-embed to your Rust project — no separate process.
  - icon: "🧬"
    title: Entity resolution as a Cypher clause
    details: MERGE NODES collapses duplicates in one MVCC transaction, with property merge rules and edge re-pointing. No plugin to install, no cluster caveat.
---

## The Magic Moment

```cypher
MATCH (topic:Concept {name: "machine learning"})-[:RELATED_TO*1..3]->(related)
MATCH (related)<-[:ABOUT]-(doc:Document)
WHERE vector_distance(doc.embedding, $question_vector) < 0.4
  AND text_match(doc.body, "transformer attention mechanism")
RETURN doc.title,
       vector_distance(doc.embedding, $question_vector) AS relevance,
       text_score(doc.body, "transformer attention mechanism")  AS text_rank
ORDER BY relevance LIMIT 10
```

Today this query requires Neo4j + Pinecone + Elasticsearch + custom glue code. **With CoordiNode — one query.**

## Quick Install

::: code-group

```bash [Docker]
# Local development: every caller trusted, ports on loopback only
docker run -p 127.0.0.1:7080:7080 -p 127.0.0.1:7081:7081 -p 127.0.0.1:7084:7084 \
  ghcr.io/structured-world/coordinode:latest \
  serve --addr [::]:7080 --data /data --client-access trusted
```

```toml [Embedded (Cargo.toml)]
[dependencies]
coordinode-embed = "0.19"
```

:::

See the [Quick Start guide](/QUICKSTART) for a complete walkthrough with seed data and example queries.

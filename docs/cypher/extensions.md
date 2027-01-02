---
description: "CoordiNode Cypher extensions — vector search, full-text search, spatial queries, document operations, encrypted search, and time-travel reads."
---

# CoordiNode Extensions

CoordiNode extends OpenCypher with native support for vector search, full-text search, spatial queries, time-travel reads, document operations, and encrypted search. All extensions compose with standard Cypher — any combination works in a single query.

## Vector Search

### Schema (DDL) 📋

::: info Not yet available
Schema DDL (`CREATE LABEL`, `CREATE EDGE_TYPE`) is planned. In this release, schemas are created via the programmatic API (`LabelSchema`). Nodes can be created without pre-declared schemas.
:::

```cypher
-- Planned DDL syntax:
CREATE LABEL Product (
  name        STRING NOT NULL,
  description STRING,
  embedding   VECTOR(384, cosine)     -- dimensions, distance metric
)

-- Supported metrics: cosine, l2 (euclidean), dot, l1 (manhattan)
CREATE LABEL Image (
  pixels VECTOR(2048, l2)
)

-- Vectors on edges (unique to CoordiNode)
CREATE EDGE_TYPE SIMILAR (
  score           FLOAT,
  joint_embedding VECTOR(768, cosine)
)
```

### Vector Index ✅

```cypher
-- HNSW index (approximate nearest neighbor)
CREATE VECTOR INDEX product_embedding ON :Product(embedding)
  OPTIONS { m: 16, ef_construction: 200, metric: "cosine", dimensions: 384 }

-- Flat brute-force (exact, best for < 100K vectors)
CREATE VECTOR INDEX product_flat ON :Product(embedding)
  OPTIONS { metric: "cosine", dimensions: 384 }

DROP VECTOR INDEX product_embedding
```

| Option | Default | Description |
|--------|---------|-------------|
| `m` | 16 | Bi-directional links per HNSW node |
| `ef_construction` | 200 | Dynamic list size during build |
| `metric` | `"cosine"` | Distance metric: `cosine`, `euclidean`, `dot` |
| `dimensions` | none | Vector dimensionality: every vector the index takes has it. Without it, the vectors already stored fix it, or, over none, the first commit that brings one (see [An index without declared dimensions](#an-index-without-declared-dimensions)) |
| `quantization` | `"none"` | In-RAM codec: `none`, `sq8`, `rabitq`, `rabitq-2bit`, `rabitq-3bit`, `rabitq-4bit` |
| `ef_search` | 200 | Dynamic candidate-list size during search. Raise for higher recall (especially with low-bit quantization or sparsely connected data) at a latency cost |
| `rerank_candidates` | 100 | Approximate candidates re-scored exactly (binary64 over the stored values) before returning the top-k |
| `online_during_build` | `"block"` | Reader behaviour while the index backfills (see below) |

#### Online-during-build policy

`CREATE VECTOR INDEX` returns immediately after persisting the definition;
the HNSW graph is populated by a background backfill thread. Writes do not
wait for the graph, and every vector written during the backfill ends up in
the index, including writes replicated from another member. Only for an index
declared without `dimensions` may a write wait, until the stored vectors have
been read (see [below](#an-index-without-declared-dimensions)). Each member of a
cluster builds its own copy of the graph in the background once the
definition reaches it. Queries that arrive before the backfill finishes are
governed by `online_during_build`:

| Value | Behaviour |
|-------|-----------|
| `"block"` (default) | Reader waits until the index on the member serving it holds everything the store held when its build began, then proceeds; if the wait runs out first it gets an error. When the index is dropped or replaced meanwhile, the reader goes by what took its place, within the same wait. The caller decides how long (see below). Writes that landed during the build are folded in right after; a reader that must see its own write compares the index's `indexed_hlc` with that write's timestamp. |
| `"partial-recall"` | Reader hits the partial HNSW graph immediately. Recall improves as the backfill writes more vectors; useful when search latency matters more than completeness. |
| `"offline"` | Reader gets an error so it can pick a fallback path (e.g. brute force, alternative index, or queueing). |

How long a `"block"` reader waits is the caller's choice, most specific
first:

```cypher
-- This query only: wait up to 5 seconds, then fail.
MATCH (p:Product)
RETURN p.name, vector_distance(p.embedding, $q) AS d
ORDER BY d LIMIT 10 /*+ vector_build_wait('5s') */

-- Every later query of this session that names no bound.
SET vector_build_wait = '250ms'
```

Values are a whole number with a unit: `ms`, `s` or `m`; `'0ms'` refuses a
building index at once. A malformed value is an error, not a hint quietly
dropped. Without either, the wait is the server's `vector_build_wait_ms`
(default 30 seconds; see [Configuration](../guide/configuration.md)). `SET`
applies to an embedded database and to a client's Session stream, each of
which is one session; a unary call has none and names its bound in the hint
or in its request (see [Session settings](./reference.md#session-settings-set)).
The deadline of the call and its cancellation end the wait earlier, each with
its own error; the build goes on and serves the next reader.

A backfill that aborts (panic, write error) lands the index in the `Failed`
state, and a search that goes to the index is an error regardless of policy. So
does a backfill that meets a stored vector the index cannot take (see below):
it names the node and the reason instead of leaving the node out of an index
that would then report complete. A ranking that evaluates the nodes themselves
(by another metric, of the few rows a selective filter leaves, or with
`vector_consistency` `exact`) does not depend on the index and is still
answered. A subsequent engine reopen rebuilds the
HNSW from on-disk vectors and resets the state to `Ready` automatically.

#### Vectors an index takes

An index takes a vector its metric can evaluate: nonempty, every component
finite, of the index's dimensionality, and for `cosine` not all zeros (a
zero vector has no direction; a tiny nonzero one does). A write that would
give an index any other vector, whether by `CREATE`, `SET`, `MERGE` or a
statement of an explicit transaction, is refused before it commits and
nothing of it lands: over gRPC `INVALID_ARGUMENT` with `ErrorInfo.reason`
`VECTOR_REFUSED` and the `label`, `property`, `element_id` and `problem`
metadata, over the PostgreSQL wire SQLSTATE `22000`. A property no vector
index covers stores any nonempty finite vector, a zero vector included; a
vector parameter that is empty or has a NaN or infinite component is refused
as the statement starts (`VECTOR_DOMAIN`). Search results are scored
exactly, by the same evaluation as the
[vector functions](./functions.md#vector-functions).

#### An index without declared dimensions

An index created without `dimensions` takes one dimension, once, and keeps it:

- **Vectors already stored.** The build that `CREATE` starts reads them and
  fixes their dimension. If they have more than one, the new index is
  withdrawn: its build ends `FAILED` naming the dimensions, and its name is
  free again.
- **None stored.** The index stays free until the first commit that brings it a
  vector. That commit fixes the dimension together with its data, before any
  member's graph holds the vector. A transaction whose first vectors differ is
  refused, and of concurrent commits with different dimensions one lands and
  the others are refused with `VECTOR_REFUSED`. A commit that is rolled back or
  refused fixes nothing.

Until the stored vectors have been read, a commit bringing the index a vector
may wait for the outcome, within its own deadline and cancellation; it does not
wait for the graph. If that build fails without being able to record an
outcome, the commit is refused with the operation's number instead of waiting;
the build is taken up again at the next start or change of leader. The build is
listed by `db.indexBuilds()` and can be
[awaited or cancelled](./reference.md#create-index--drop-index-) until its outcome.
Cancelling it withdraws the new index.

The dimension belongs to the index, not to the vectors it holds: it stays after
the last vector is deleted, and through a restart and a rebuild of the graph.
Only `DROP VECTOR INDEX` lets it go; an index created afterwards is free. A
change of `IMPLIES` that brings a free index its first vectors fixes the
dimension when it comes into force, and is refused if they differ from each
other or from the dimension taken meanwhile.

Withdrawal is about the declaration, the same on every member. A graph one
member could not fill for another reason, a stored zero vector under `cosine`
or a read that failed, leaves the index in place and its health `Failed` with
the reason, as described above. Declare `dimensions` when the model that makes
the vectors is known: no write then waits, and vectors of another dimension
stored before the index do not withdraw it.

The CREATE response row includes a `state` field (`"building" | "ready" |
"failed"`) so clients can poll for completion or surface the status in a
control plane.

#### Searching while writing

A ready index keeps serving searches while vectors are inserted, updated and
removed: writes do not wait for searches, and searches do not wait for
writes. Each node's neighbour list is replaced whole, so a search always
walks a complete list, old or new. Two steps still take the index for a
moment: the one-time calibration of a quantized index, which re-encodes
every vector when the index first reaches its calibration size, and, while a
backfill runs, each batch it folds in from the writes that landed meanwhile.

When a node is deleted, or loses its vector property or the indexed label,
it leaves the index once that change is committed; until then the query
reads the committed data and never returns it. The links around a removed
node are repaired from its own neighbours, and its slot is reused by a later
insert, so an index under steady deletes and inserts does not grow without
bound. An update builds the node anew and retires the old one the same way.

A search keeps the lists replaced after it began until it finishes. The
server's `vector_retired_bytes_budget` (default 256 MiB, see
[Configuration](../guide/configuration.md)) bounds that memory per index:
past it, writes hold off until running searches finish. They are slowed,
never dropped.

#### Graph predicate pushdown

When a query combines a vector top-K sort with a sibling label or simple
property filter, the planner pushes the predicate down into the HNSW
traversal so the search prunes non-matching candidates while it walks the
graph instead of returning a wider top-K that the executor then filters
post-hoc. Two examples:

```cypher
-- Label-only pushdown: only Item nodes are considered by HNSW.
MATCH (n:Item)
WHERE vector_similarity(n.embedding, $q) > 0.7
RETURN n ORDER BY vector_distance(n.embedding, $q) LIMIT 10;

-- Label + property pushdown: HNSW skips any candidate whose
-- `category` is not "electronics".
MATCH (n:Item)
WHERE n.category = 'electronics'
RETURN n ORDER BY vector_distance(n.embedding, $q) LIMIT 10;
```

What pushes down today:

- `:Label` from the MATCH pattern → `LabelEq(label)`.
- `var.prop = literal` (or `literal = var.prop`) → `PropertyEq`.
- `var.prop CMP literal` (or `literal CMP var.prop`) where CMP is one of
  `>`, `>=`, `<`, `<=` and the literal is numeric → `PropertyCmp`. The
  reversed form `100 <= n.id` flips automatically to `n.id >= 100`.
- All leaves above combined via top-level `AND`.

What does NOT push down (stays as a post-filter):

- `BETWEEN` (use the two-sided `>=` AND `<=` form instead).
- `IS NULL` / `IS NOT NULL`.
- `OR`-branches (only top-level `AND` is decomposed).
- Cross-variable predicates (`n.x = m.y`).
- Parameter literals on the literal side (`$param`); deferred to a
  later optimisation that resolves params at plan time.
- Non-numeric inequalities (`n.name > "M"`).

Pushdown is transparent: it never changes the result set, only the
search-time cost. The post-filter still runs and would catch any
mis-pushdown as a correctness backstop.

### Vector Query Functions ✅

```cypher
-- Euclidean (L2) distance — KNN pattern
MATCH (p:Product)
RETURN p.name, vector_distance(p.embedding, $query_vector) AS dist
ORDER BY dist LIMIT 10

-- Cosine similarity filter
MATCH (p:Product)
WHERE vector_similarity(p.embedding, $query_vector) > 0.7
RETURN p.name

-- Dot product
MATCH (a:Article)
WHERE vector_dot(a.embedding, $q) > 0.8
RETURN a.title

-- Manhattan (L1) distance
MATCH (n:Point)
RETURN vector_manhattan(n.coords, $target) AS l1_dist
```

#### Threshold filters are exact; top-k is approximate

The two shapes above answer different questions, and only one of them is served by the approximate index:

- **`ORDER BY vector_distance(...) LIMIT k`** asks for a ranking. It uses the HNSW index, and "the nearest k" may vary within the index's recall. That is the trade an approximate index exists to make. The ranking is the same whether the distance is returned (`RETURN p.name, vector_distance(p.embedding, $q) AS d ORDER BY d LIMIT 10`) or only ordered by (`RETURN p.name ORDER BY vector_distance(p.embedding, $q) LIMIT 10`); both are served from the index, equal distances in node order. A row without a vector, or every row when the query vector is NULL, has a NULL key and keeps its place as in any `ORDER BY`: after every score ascending, before every score descending. To rank only rows that hold a vector, keep the ones whose key is not NULL: `WHERE vector_similarity(p.embedding, $q) IS NOT NULL` (the same call as the ordering; `p.embedding IS NOT NULL` is not enough, a value that is not a vector passes it). An ascending ordering (`vector_distance`, `vector_manhattan`) is answered from the index either way; a descending one (`vector_similarity`, `vector_dot`) is answered from the index alone only with that filter, and otherwise also reads the label's nodes, since the index cannot tell which nodes have no vector. The `VectorService` search API applies the filter itself. The index answers for one query vector, written in the call as a literal or a parameter. A query vector read from a row (`vector_distance(n.a, n.b)`, or a variable an earlier clause bound) and a limit over `DISTINCT` distances are answered exactly, by scoring and sorting every row.
- **`WHERE vector_similarity(...) > 0.7`** asks for a set: every row that passes the threshold. It is evaluated exactly against each candidate row, so the result never depends on whether a vector index exists, and no row that passes the threshold is ever missing.

The practical consequence is about cost, not correctness: a threshold filter scores every row the pattern produces, so narrow the pattern first (a label, a traversal, another predicate) rather than expecting the vector index to shrink it. When a threshold query really must be index-bound, express it as a top-k query and filter the result.

### Vector Consistency Hint 🔷

Override the consistency mode for a single query:

```cypher
/*+ vector_consistency('exact') */
MATCH (p:Product)
RETURN p.name, vector_distance(p.embedding, $query_vector) AS dist
ORDER BY dist LIMIT 10
```

| Mode | Description |
|------|-------------|
| `current` | Reads the index's latest state. Fastest; the default for a query that touches vectors only |
| `snapshot` | Reads the index and drops candidates not visible at the query's snapshot. The default for a query that also touches graph or text |
| `exact` | Evaluates every vector of the label at the query's snapshot, without the index. 100% recall; cost grows with the label. The only vector mode a time-travel read accepts on an indexed label |

Without a hint, the mode follows `read_consistency`; a session `SET vector_consistency = '...'` replaces that, and the hint wins over both. See the consistency hints in the [Cypher reference](./reference).

### Graph + Vector Combination ✅

```cypher
-- Traverse graph, then filter by vector similarity
MATCH (user:User {id: $uid})-[:PURCHASED]->(bought:Product)
MATCH (similar:Product)
WHERE similar <> bought
  AND vector_distance(similar.embedding, bought.embedding) < 0.2
RETURN DISTINCT similar.name,
       min(vector_distance(similar.embedding, bought.embedding)) AS score
ORDER BY score LIMIT 10
```

### Multi-Vector Property (ColBERT / Late Interaction) ✅

A multi-vector property stores an ordered list of per-token f32 vectors with identical dimensionality on a single node. This is the data model that ColBERT-style late-interaction retrieval expects: instead of pooling each document down to one dense vector, the encoder emits one vector per token and scoring is the MaxSim aggregate across that matrix.

Properties of multi-vector type:

- Stored in-line in the node's MessagePack record. No dedicated DDL is required; the type is inferred from the value shape (a list of equal-width f32 vectors).
- A construction-time invariant enforces equal row width. Mixed-width inputs (e.g. `[[1.0, 0.0], [1.0]]`) are rejected at the value-building boundary; the field stays unset rather than partially written.
- Scored via [`maxsim_score`](functions.md#late-interaction-scoring-maxsim--colbert) in `RETURN` or `ORDER BY`.

```cypher
-- Store a document with its per-token matrix (here a tiny 2-token, 3-dim example)
CREATE (d:Doc {
  id: 1,
  token_embeddings: [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6]
  ]
})

-- Brute-force late-interaction top-K
MATCH (d:Doc)
RETURN d.id, maxsim_score(d.token_embeddings, $query_tokens) AS s
ORDER BY s DESC LIMIT 10
```

Current implementation runs brute-force across all rows that reach the operator. A PLAID-style centroid index that prunes the document set before scoring is a planned optimisation. Storage stays in-line for now; a dedicated keyspace will land when typical per-document footprints (e.g. `220 tokens * 128 dim * 4 bytes = ~112 KB`) make the SST block-size pressure on the node partition worth a separate tier.

---

## Full-Text Search

### Text Index ✅

```cypher
-- Single property with language
CREATE TEXT INDEX doc_body ON :Document(body) LANGUAGE "english"

-- Multi-property with per-field analyzers and per-node language override
CREATE TEXT INDEX article_idx ON :Article {
  title:   { analyzer: "english" },
  body:    { analyzer: "auto_detect" },
  summary: { analyzer: "english" }
} DEFAULT LANGUAGE "english" LANGUAGE OVERRIDE "lang"

DROP TEXT INDEX doc_body
```

**Temporal labels.** On a `TEMPORAL` node type a search matches each node by its state valid at the instant the query reads it at, the same state a plain `MATCH` returns: the statement's current instant, or the one `temporal_active_at(n, t)` names. A version that has ended, one not valid yet and one whose validity runs out with no later write are not matched, and BM25 scores use the corpus of the states valid at that instant. The index keeps each node's state valid when it last took it, with the interval that state holds over; a search at an instant outside that interval reads the node from its timeline instead, and the index takes the next state by itself once valid time passes the end of the interval.

### Query Syntax ✅

```cypher
-- BM25 text search with score
MATCH (doc:Document)
WHERE text_match(doc.body, "distributed consensus algorithm")
RETURN doc.title, text_score(doc.body, "distributed consensus algorithm") AS relevance
ORDER BY relevance DESC LIMIT 10

-- Fuzzy: words within N edits (N from 0 to 2; `konsensus~` means 2)
WHERE text_match(doc.body, "konsensus~2")

-- Phrase: exact word sequence; "…"~N allows N positions of slop
WHERE text_match(doc.body, '"raft consensus"')
WHERE text_match(doc.body, '"raft algorithm"~1')

-- Boolean operators
WHERE text_match(doc.body, "raft AND (consensus OR paxos) NOT zookeeper")

-- Prefix wildcard
WHERE text_match(doc.body, "distribut*")

-- Per-term boosting
WHERE text_match(doc.body, "name^3 OR description^1")
```

Words side by side are alternatives (`raft paxos` is `raft OR paxos`); `AND` binds tighter than `OR`, `NOT` excludes the word or group after it, and the operators are upper case (`and` is searched as a word). Words and phrases go through the index's language pipeline, so `systems` finds documents stored with `system`. A fuzzy or prefix word is lower-cased but not stemmed, as in Lucene: the distance counts edits between the typed word and the stored one. An edit is an insertion, a deletion, a substitution or a swap of neighbouring letters. A malformed query (an unclosed parenthesis or quote, an operator with nothing after it, a distance above 2) is refused with an error rather than searched as plain words.

The query is a string literal or a parameter, `text_match(doc.body, $text)`, and each call searches for the text it binds. A `NULL` query, like a node without the text, makes the predicate `NULL`: neither `text_match(...)` nor `NOT text_match(...)` holds. Missing parameters and other non-string values raise an error.

Use the same field and search argument in `text_score` as in the matching predicate. Each score comes from its own search, even if both searches use the same field. For example, the following query returns both scores and ranks the documents by the first one.

```cypher
MATCH (doc:Document)
WHERE text_match(doc.body, $topic) AND text_match(doc.body, $detail)
RETURN doc.title, text_score(doc.body, $topic) AS relevance,
       text_score(doc.body, $detail) AS detail
ORDER BY relevance DESC
```

### Supported Languages {#supported-languages}

**Single-word stemming (30+ languages):** Arabic, Armenian, Basque, Catalan, Danish, Dutch, English, Finnish, French, German, Greek, Hindi, Hungarian, Indonesian, Irish, Italian, Lithuanian, Nepali, Norwegian, Portuguese, Romanian, Russian, Serbian, Spanish, Swedish, Tamil, Turkish, Ukrainian, Yiddish.

**CJK (tokenizer feature flags):** Chinese (jieba-rs), Japanese (lindera), Korean (lindera).

**Special:** `auto_detect` detects the language of each text, or of the query when `text_match` names it; `none` splits and lower-cases words without stemming.

**Which language a text is read in**, the first that applies:

1. The analyzer named for its field, other than `auto_detect`.
2. The language the node itself names in the property `LANGUAGE OVERRIDE` declares (`_language` when the index declares none). A value that is not a string names nothing.
3. The language detected in the text.
4. The default language of the index.

```cypher
CREATE TEXT INDEX note_text ON :Note(body) LANGUAGE OVERRIDE "lang"
CREATE (:Note {body: "running late", lang: "english"})
```

Changing or removing that property alone re-reads the node's text: the writing transaction finds it by the new words at once, others once it commits. The property is not searched as text unless it is an indexed field itself.

**Which language a query is read in**, the first that applies:

1. The language named by the third argument of `text_match`, a string literal or a parameter: `text_match(n.body, "Kindern", "german")`. With `"auto_detect"` it is detected in each word outside quotes, and in each quoted phrase as a whole, on its own: more words beside it do not help, and the language of one word is a guess. What is of no language detected is not stemmed. Name the language instead where it is known.
2. The analyzer named for the field, other than `auto_detect`.
3. The default language of the index: `DEFAULT LANGUAGE`, or `LANGUAGE` after a single property; `english` when the index declares none.

The language of a query does not follow that of the texts. A query read in English finds a German text only by the words both analyzers make the same, so search texts of several languages with the language of the query named.

### Graph + Vector + Full-Text ✅

```cypher
-- All three retrieval modes in one query
MATCH (topic:Concept)-[:RELATED_TO*1..2]->(related)
MATCH (related)<-[:ABOUT]-(doc:Document)
WHERE vector_distance(doc.embedding, $query_vec) < 0.4
  AND text_match(doc.body, "attention mechanism")
RETURN doc.title,
       vector_distance(doc.embedding, $query_vec)        AS semantic_score,
       text_score(doc.body, "attention mechanism")       AS text_score
ORDER BY semantic_score LIMIT 10
```

---

## Spatial Queries

Spatial support uses WGS84 lat/lon coordinates with Haversine great-circle distance.

### Spatial Functions ✅

```cypher
-- Create a point literal
point({latitude: 40.7128, longitude: -74.0060})

-- Distance in meters (Haversine)
point.distance(r.location, point({latitude: 40.7128, longitude: -74.0060}))
```

### Spatial Queries ✅

```cypher
-- Restaurants within 2 km
MATCH (r:Restaurant)
WHERE point.distance(r.location, point({latitude: 40.7128, longitude: -74.0060})) < 2000
RETURN r.name, point.distance(r.location, point({latitude: 40.7128, longitude: -74.0060})) AS dist_m
ORDER BY dist_m

-- Social graph + spatial: places recommended by friends nearby
MATCH (me:User {id: $uid})-[:FOLLOWS]->(friend)-[rev:REVIEWED]->(place:Restaurant)
WHERE point.distance(place.location, $my_location) < 5000
  AND rev.rating >= 4
RETURN place.name, avg(rev.rating) AS score, count(friend) AS endorsements
ORDER BY score DESC LIMIT 10
```

::: info Spatial index
Point R-tree index is planned (v1.0 milestone). Currently, spatial queries perform a full scan with distance filter. For small datasets (< 100K nodes), performance is acceptable; for large datasets, pre-filter by label and bounding box manually until the spatial index is available.
:::

---

## Time-Travel Queries

Read historical data as it was at any point within the 7-day retention window.

### AS OF TIMESTAMP 🔷

```cypher
-- Read data at a specific timestamp
MATCH (u:User {id: 42})
RETURN u.name, u.email
AS OF TIMESTAMP '2026-03-15T10:00:00Z'

-- RFC 3339, zone offset required: '2026-03-15T10:00:00Z', '2026-03-15T13:00:00+03:00'
-- T, t or a space between date and time: '2026-03-15 10:00:00Z'
-- Microsecond precision: '2026-03-15T10:00:00.123456Z' (further digits are dropped)
-- Or the raw HLC value (microseconds since the Unix epoch) as an integer
```

The `AS OF TIMESTAMP` clause applies to the entire query. All MATCH patterns read from the MVCC snapshot at the given timestamp. A string that is not an RFC 3339 timestamp is refused rather than read as the current state: a bare date, a missing zone offset, an offset without its colon or minutes, the ISO 8601 basic format, a decimal comma, a year of more than four digits, or a bracketed zone name (RFC 9557) after the offset. A leap second (`23:59:60`) is read as the last instant of its minute.

A time before the Unix epoch is refused: no commit is that old. A time the store's clock has not reached yet is refused as not ready (`READ_NOT_READY`), since a commit can still be stamped at or before it; it is never answered with the current state. A time already reached, with a commit it covers still landing or being synced on the member answering, is waited for within the statement's time (see the [transactions guide](../guide/transactions.md)).

**Retention:** 5 minutes by default (`retention_window_secs`, server and embedded alike). A query older than the retention horizon is refused with `OUT_OF_RANGE` (reason `OUTSIDE_RETENTION`, metadata `oldest_readable_ts`) rather than answered from partially collected history.

**Temporal types keep their history.** Every committed version of a node of a `TEMPORAL` type, and every binding of the catalog that interprets it (which labels a type implies), is kept apart from the row versions the horizon collects. A query older than the horizon is therefore answered when every node it reads is one of these: a scan of labels whose every possible carrier at that time is a temporal type, with filters, projections, aggregation, ordering, `SKIP` and `LIMIT` over those rows; it is read in one statement, not through a server-side cursor. Its result is what was known at that timestamp, under the implications in force then; a later correction, deletion or `ALTER NODE TYPE ... SET IMPLIES` does not change it. Such a query reads by exact scan of the retained versions, not through indexes. A query that also reads anything else (an edge, a label a non-temporal type can carry, a full-text or vector search, a write) is refused with `OUTSIDE_RETENTION` as before, and so is a label not bound at that timestamp. A history the store should hold but does not is refused with `FAILED_PRECONDITION` (reason `HISTORY_UNCOVERED`), never answered from the current state.

**The history belongs to its deployment.** Retained history is recorded under the identity of the deployment that wrote it, the one cluster status and the startup log name: recorded when the group forms, or by the first temporal write or the first repair checkpoint of a store that has none yet. A `snapshot` backup carries the history with that identity, and `coordinode restore --format snapshot` installs the image into an empty directory as a new store, its deployment and history included, so the restored store answers the same reads past the horizon, under the same implications at each timestamp. A member installs a snapshot only of its own deployment: an image recording another deployment's history, or history without the deployment that recorded it, is refused and the member's store is left as it was. A store that holds history but no longer records its deployment refuses new temporal writes rather than start a second history beside the first.

**Vector and full-text search at a timestamp.** A vector or full-text index holds the current state, and a time-travel query is still answered through it: every node written after the timestamp (found from the stored version history) is left out of the index's answer and read from the snapshot instead, its text matched or its vector ranked as it was then, and full-text scores use the corpus as it stood at the timestamp. The answer is the snapshot's, at any timestamp in the retention window; the cost grows with the number of nodes written since the timestamp. The same applies to `ReadConcern.at_timestamp`.

- `/*+ vector_consistency('exact') */` (or `SET vector_consistency = 'exact'` for the session) evaluates every vector of the label at the timestamp without the index; it gives the same nodes for a vector top-k, with a cost that grows with the label instead.
- A vector top-k over a label **without** a vector index is always evaluated exactly.

```cypher
MATCH (d:Doc)
WITH d, vector_distance(d.embedding, $q) AS dist
ORDER BY dist LIMIT 10
RETURN d.title
AS OF TIMESTAMP '2026-03-15T10:00:00Z'
```

---

## Encrypted Search (SSE)

Searchable symmetric encryption — query encrypted fields without the server seeing plaintext. Uses HMAC-SHA256 tokens.

### Encrypted Index ✅

```cypher
CREATE ENCRYPTED INDEX patient_ssn ON :Patient(ssn)
DROP ENCRYPTED INDEX patient_ssn
```

### Encrypted Query ✅

```cypher
-- $encrypted_token is an HMAC-SHA256 token computed by the client
MATCH (p:Patient)
WHERE encrypted_match(p.ssn, $encrypted_token)
RETURN p.id, p.name
```

The function may stand in any expression. What it answers and what it refuses is in the [function reference](/cypher/functions).

The server stores and compares HMAC tokens — it never sees the plaintext values. The client library (`coordinode-client`) provides `encrypt_field(key, plaintext)` to generate tokens.

---

## Document Operations

Nested document properties use MessagePack encoding with merge-operator-based mutations: a nested write stores its change alone, never the document rewritten.

### Nested Document Properties ✅

```cypher
-- Create node with nested document property
CREATE (device:Device {
  name: 'Router-A',
  config: {
    network:  { ssid: 'office', channel: 6 },
    security: { protocol: 'WPA3', key_rotation: 3600 }
  }
})

-- Dot-notation access at any depth
MATCH (d:Device {name: 'Router-A'})
RETURN d.config.network.ssid, d.config.security.protocol

-- Partial update via dot-notation: only the change is written, not the document
MATCH (d:Device {name: 'Router-A'})
SET d.config.network.ssid = 'home'

-- Remove nested key
MATCH (d:Device {name: 'Router-A'})
REMOVE d.config.security.key_rotation

-- A number in a path is a position where the path stands in a list
-- (and a field's name where it stands in a map)
MATCH (d:Device {name: 'Router-A'})
SET d.config.ports.`0`.speed = 1000
```

A write makes the maps down to what it writes where nothing stands, and
nothing else. What stands in its way decides the rest, and a stored `null` is
a value there, not an absence:

| Where the path leads | `SET n.a.b = v` | `doc_push`, `doc_add_to_set` | `doc_pull` | `doc_inc` |
|---|---|---|---|---|
| nothing stands at the field | makes it | makes a list of the value | changes nothing | makes the number |
| a scalar or `null` on the way (`n.count.unit` where `count` is `3`) | `PATH_NOT_TRAVERSABLE` | `PATH_NOT_TRAVERSABLE` | `PATH_NOT_TRAVERSABLE` | `PATH_NOT_TRAVERSABLE` |
| nothing named in a list (a position past its end, a name) | `PATH_NOT_TRAVERSABLE` | `PATH_NOT_TRAVERSABLE` | changes nothing | `PATH_NOT_TRAVERSABLE` |
| a value of another kind where it ends (`null` included) | replaces it | `PATH_TYPE_MISMATCH` unless a list | `PATH_TYPE_MISMATCH` unless a list | `PATH_TYPE_MISMATCH` unless a number |

A refused write is refused before anything is written: what stands there stays
as it was, and a later `SET` in the same statement does not make the write
valid. The node is read through the transaction to judge this, so a
concurrent change of it refuses the commit. `REMOVE` of a path that leads
nowhere removes nothing; `REMOVE` of a position removes that element, the ones after
it moving down. `doc_pull` and `doc_add_to_set` find a value by what it is: a
number by its value (`1` is `1.0`), a map by its fields in any order.

### Document Equality ✅

`=` and `<>` compare a document by what it holds:

- the fields of a map by name, in whatever order either side holds them;
- a list position by position;
- a number by the value it represents (`1` and `1.0` are one number, compared
  exactly), any other scalar by its type and value, a binary payload by its
  bytes.

```cypher
-- true whichever order $candidate lists its fields in
MATCH (d:Device {name: 'Router-A'})
RETURN d.config = $candidate
```

A label can declare a list inside a document property as *unordered
members*: such a list equals another holding the same members in any order,
and a member it would hold twice is refused. Both sides of a comparison with
that property follow its declaration, so one parameter can compare by
membership with one property and by position with another. The declaration
is made with the label's definition (see
[Declaring the Schema](../guide/embedded#unordered-members-of-a-document)).
A comparison follows it where the statement reads the property of a node,
under whatever name the node is bound (`n.body = $x`, `n.body.ops = $x`,
`(n {body: $x})`, `WITH n AS m ... m.body = $x`), and where it compares a value
taken out of such a property (`WITH n.body AS b WHERE b = $x`, `b.ops = $x`).
A list computed anew (a comprehension, a function's result, a value merged
by `DISTINCT` or an aggregation) has no declaration and compares as any
document.

### Array Mutation Functions ✅ 🔷

Concurrent-safe array mutations using LSM merge operators. Multiple writers can append/remove simultaneously without conflicts.

```cypher
-- Append to array
MATCH (n:Bag) SET doc_push(n.data.items, 'new_item')

-- Remove from array (all matching values)
MATCH (n:Bag) SET doc_pull(n.data.items, 'old_item')

-- Append only if not already present (set semantics)
MATCH (n:Bag) SET doc_add_to_set(n.data.tags, 'unique_tag')

-- Atomic increment / decrement
MATCH (n:Stats) SET doc_inc(n.data.view_count, 1)
MATCH (n:Stats) SET doc_inc(n.data.score, -0.5)
```

| Function | Syntax | Behavior |
|----------|--------|---------|
| `doc_push` | `SET doc_push(n.path, value)` | Append value to array |
| `doc_pull` | `SET doc_pull(n.path, value)` | Remove the first occurrence of value |
| `doc_add_to_set` | `SET doc_add_to_set(n.path, value)` | Append if not present |
| `doc_inc` | `SET doc_inc(n.path, delta)` | Add delta to numeric value |

### DETACH DOCUMENT ✅ 🔷

Promote a nested document property to a separate graph node + edge in a single
atomic transaction. Useful when previously-embedded data outgrows its container
and needs its own relationships.

```cypher
-- Simple form: `n.address` → a new :Address node, linked back to n
MATCH (n:User {id: $uid})
DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n)
RETURN a

-- Multi-segment path: promote a nested key
MATCH (n:User)
DETACH DOCUMENT n.meta.shipping AS (s:ShippingAddress)-[:HAS_SHIPPING]->(n)

-- Re-point existing edges onto the new node in the same transaction
MATCH (n:User {id: $uid})
DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n)
  TRANSFER EDGES ON n TO a WHERE type(r) IN ['SHIPS_TO', 'LIVES_AT']
```

**Semantics (single MVCC transaction):**

1. Read the DOCUMENT value at the given path.
2. `CREATE` the target node with the document's top-level keys as properties
   (shallow — nested maps/arrays remain as DOCUMENT on the new node).
3. `CREATE` the connecting edge. The canonical form
   `(a:Label)-[:TYPE]->(n)` stores the edge as `target → source`; the mirror
   form `(n)<-[:TYPE]-(a:Label)` is equivalent.
4. Remove the source property via a document merge operand — O(1) write, no
   read-modify-write.
5. If `TRANSFER EDGES` is specified, each matching edge on the source node is
   atomically re-pointed onto the new target via posting-list merge operators
   (no OCC conflicts, even on high-degree vertices).

**Default edge type:** if the relationship pattern omits a type (e.g. `-[]->`),
the engine derives `HAS_<UPPER_SNAKE(last_path_segment)>` — so
`n.sensorConfig` defaults to `HAS_SENSOR_CONFIG`.

**TRANSFER EDGES WHERE:** supports `type(r) IN [...]` (list of string literals)
or `type(r) = '...'` (single type). More complex predicates are rejected.

**Errors:**
- property does not exist on the source node
- property value is `null` or not a DOCUMENT/MAP
- source variable not bound by a prior `MATCH`

### ATTACH DOCUMENT ✅ 🔷

The inverse of `DETACH DOCUMENT`: demote a graph node back into a nested
DOCUMENT property on another node, atomically and in a single transaction.

```cypher
-- Simple form: the whole Address node becomes u.address
ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address

-- Nested target path
ATTACH (a:Shipping)-[:HAS_SHIPPING]->(u:User) INTO u.meta.shipping

-- Transfer out-of-band edges before the source node is deleted
ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address
  TRANSFER EDGES ON a TO u WHERE type(r) = 'SHIPS_TO'

-- Overwrite an existing target property
ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address
  ON CONFLICT REPLACE

-- Abort if any edges on the source would otherwise be cascade-deleted
ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address
  TRANSFER EDGES ON a TO u WHERE type(r) IN ['SHIPS_TO', 'LIVES_AT']
  ON REMAINING FAIL
```

**Semantics (single MVCC transaction):**

1. Match the inline pattern — builds its own `MATCH` (no prior `MATCH` needed).
2. Read all of the source node's properties and package them as a DOCUMENT map.
3. Write the DOCUMENT onto the target's property path via a `DocDelta::SetPath`
   merge operand — O(1) write, no read-modify-write. Single-segment target
   paths replace `props[root]` wholesale; multi-segment paths navigate into
   the existing DOCUMENT.
4. Delete the connecting edge (both adjacency halves + edge properties).
5. If `TRANSFER EDGES` is given, selected edges are re-pointed from source
   to target via posting-list merges before the source is removed.
6. Cascade-delete the source node and any untransferred edges — unless
   `ON REMAINING FAIL` was specified, in which case the query aborts when
   any untransferred edges remain.

**Options:**

| Clause | Default | With clause |
|--------|---------|-------------|
| `ON CONFLICT` | error if `target.path` already exists | `ON CONFLICT REPLACE` overwrites |
| `ON REMAINING` | cascade-delete remaining edges | `ON REMAINING FAIL` errors if any remain |
| `TRANSFER EDGES WHERE` | none — no edges are moved | supports `type(r) IN [...]` / `type(r) = '...'` |

**Errors:**
- source or target node not found
- target property exists and `ON CONFLICT REPLACE` was not specified
- `TRANSFER EDGES` predicate uses an unsupported shape
- `ON REMAINING FAIL` with untransferred edges

---

## Atomic Operations

### UPSERT MATCH 🔷

Atomic match-or-create. Avoids the TOCTOU race condition inherent in `MERGE`.

Of two `UPSERT`s of the same key running at once, one creates the node and the other matches it, on any member and without a unique index. The key is the pattern: its labels, its property names and their values, in whatever order they are written, within one namespace. `UPSERT`s of different keys do not exclude each other by this key; they can still meet on a unique index covering both, or on a node both write. Two `UPSERT`s that look for one node by different properties (`{email: $e}` and `{email: $e, tenant: $t}`) have different keys: running at once, both can create it. Look the node up by the same properties everywhere, or declare the value unique. A relationship pattern is one key as a whole: its nodes, relationship types, directions, lengths and properties, from whichever end it is written. A list is a value with its order, unless the property is declared unordered; a `MAP` is the same whatever order its fields are written in.

`MERGE` and `UPSERT` both create only while no match of the pattern has been committed since the state they read, whether a new node completed it, a new relationship between nodes that existed before, or a changed property. When one has, a statement run on its own runs again and matches it (see [Conflict Semantics](../guide/transactions.md#conflict-semantics)). A property the pattern takes from an expression that gives another value each time (`randomUUID()`) is computed once, for the match and the node created. Two `MERGE`s still running side by side can each create a match, unless a unique index covers the value.

```cypher
UPSERT MATCH (u:User {email: $email})
ON MATCH  SET u.login_count = u.login_count + 1, u.last_login = now()
ON CREATE CREATE (u:User {email: $email, login_count: 1, created: now()})
```

`ON CREATE CREATE` takes any pattern list a `CREATE` does and creates the same: relationships with their properties and direction, between named or unnamed nodes. It runs because nothing matched, so a name that only the `UPSERT MATCH` pattern gives stands for no node in it. The whole statement is one step: when a relationship is refused, none of the pattern's nodes stay. Nodes and relationships of `TEMPORAL` types, and relationships `DISCRIMINATED BY` a property, are refused here; use a `CREATE`.

After a clause that gives rows (`MATCH`, `UNWIND`, `WITH`), `UPSERT` runs once for each row, in their order, and not at all when there is none. Its pattern, `ON MATCH` and `ON CREATE` read the values of the row; a node the row binds is that very node in the pattern, so the key holds it too: `UPSERT`s of one pattern for different nodes do not exclude each other. A row matches what the rows before it created. A row that is refused fails the statement, and nothing of the other rows stays.

```cypher
UNWIND $visits AS visit
MATCH (u:User {email: visit.email}), (p:Page {url: visit.url})
UPSERT MATCH (u)-[v:VISITED]->(p)
ON MATCH  SET v.times = v.times + 1
ON CREATE CREATE (u)-[:VISITED {times: 1}]->(p)
```

### MERGE ALL 🔷

Creates relationships between ALL matching source-target pairs.

```cypher
-- Link all matching tags to all matching articles
MATCH (tag:Tag), (article:Article)
WHERE article.content CONTAINS tag.name
MERGE ALL (tag)-[:APPEARS_IN]->(article)
```

### MERGE NODES ✅ 🔷

Native node-merge for entity resolution and deduplication. Collapses two
matched nodes into one in a single atomic transaction — property merge,
edge re-pointing, and source deletion happen together. Equivalent in intent
to Neo4j APOC's `apoc.refactor.mergeNodes()` but without the plugin and with
correct behaviour under replication.

```cypher
-- Default: surviving node `a` keeps its properties on collision.
MATCH (a:User {email: 'alice@example.com'}),
      (b:User {email: 'alice@example.org'})
MERGE NODES (a, b) INTO a
  TRANSFER EDGES FROM b TO a
```

Property conflict resolution (`ON CONFLICT`):

| Strategy | Effect |
|----------|--------|
| `KEEP FIRST` (default) | Target's value wins. Source fills only missing keys. |
| `KEEP LAST` | Source's value overwrites target. |
| `COALESCE` | Source fills `NULL` / missing target keys only. |
| `SET <exprs>` | Per-property expressions referencing `a` and `b`. |

Duplicate-edge handling (`ON DUPLICATE`, requires `TRANSFER EDGES`): applied
when `target↔peer` and `source↔peer` exist with the same edge type and
direction.

| Strategy | Effect |
|----------|--------|
| `KEEP BOTH` (default) | Both edges preserved (parallel edges). |
| `MERGE PROPERTIES` | Single edge; edge facets coalesced (non-null from source fills null/missing on target). |
| `KEEP TARGET` | Target's edge wins; source's edge dropped. |

```cypher
-- Entity enrichment: fill missing fields from a duplicate record,
-- consolidate edges, merge edge properties on collision.
MATCH (a:Person {ssn: $ssn}), (b:Person {ssn: $ssn})
WHERE id(a) <> id(b)
MERGE NODES (a, b) INTO a
  ON CONFLICT COALESCE
  TRANSFER EDGES FROM b TO a
  ON DUPLICATE MERGE PROPERTIES
```

Idempotent: re-running with a non-surviving node already gone is a no-op
(the `MATCH` simply binds zero rows).

**Schema enforcement:** when the target's label is in `STRICT` mode, a merge
that would introduce an undeclared property is rejected before any mutation
commits. `VALIDATED` mode rejects type mismatches on declared properties but
allows source-only props into the `extra` overflow map. `FLEXIBLE` accepts
the merge unconditionally.

### CLONE NODE ✅ 🔷

Native node-clone for template instantiation, snapshot creation, and test-data
generation. Deep-copies a matched node into a freshly-allocated node in a single
atomic transaction. Equivalent in intent to Neo4j APOC's
`apoc.refactor.cloneNodes()` but without the plugin and with correct behaviour
under replication.

```cypher
-- Copy a node's labels and properties into a new node `b`.
MATCH (a:Template {name: 'default'})
CLONE NODE a AS b
```

The clone goes through the same write path as `CREATE`, so it is registered in
every index (b-tree, vector, full-text, spatial), reuses BlobStore content
addressing for large values (a cloned embedding references the same blob — no
copy), enforces the label's schema mode, and fires `CREATE` triggers. `COMPUTED`
properties are never copied — they are derived on read, so the clone recomputes
them from its own values.

Modifiers:

| Clause | Effect |
|--------|--------|
| `WITH PROPERTIES` (default) | Copy the source's stored properties to the clone. |
| `WITH EDGES` | Also clone every incident edge — outgoing `a→x` becomes `b→x`, incoming `x→a` becomes `x→b`, and the self-loop `a→a` becomes `b→b` — with its edge type and properties, via posting-list merge operators. |
| `SET <exprs>` | Override properties on the clone after the copy (`a` and `b` are both in scope). |

```cypher
-- Instantiate a template, clone its edges, and rename the copy.
MATCH (a:Template {name: 'default'})
CLONE NODE a AS b
  WITH EDGES
  SET b.name = 'Clone of ' + a.name
```

The clone is always a new node with its own id; the original is untouched.

**Temporal labels:** cloning a node on a `TIMESERIES` / bitemporal label is not
yet supported. The system-time (transaction-time) axis is engine-assigned and is
never copied — copying it would forge the audit record. Cloning the current
valid-version into a fresh node is planned.

### REDIRECT EDGES ✅ 🔷

Native edge re-pointing — moves a node's edges onto another node in a single
atomic transaction via posting-list merge operators (no read-modify-write). A
graph-refactoring building block: bulk-rewire a deprecated node onto its
replacement, consolidate duplicates, or restructure a subgraph.

```cypher
-- Move every edge off `old` onto `new`.
MATCH (old:Account {id: $deprecated}), (new:Account {id: $canonical})
REDIRECT EDGES FROM old TO new
```

Outgoing `a→x` becomes `b→x`, incoming `x→a` becomes `x→b`. A self-loop `a→a`
re-points by direction: `BOTH` ⇒ `b→b`, `OUTGOING` ⇒ `b→a`, `INCOMING` ⇒ `a→b`.
Adjacency is a set, so re-pointing onto an edge the destination already has is
idempotent. Edge properties move with their edge.

Modifiers:

| Clause | Effect |
|--------|--------|
| `WHERE type(r) IN ['T1', 'T2']` | Restrict to the listed edge types (default: all types). The edge variable `r` is a placeholder. |
| `DIRECTION OUTGOING \| INCOMING \| BOTH` | Restrict to outgoing or incoming edges (default `BOTH`). |

```cypher
-- Re-point only outgoing KNOWS / FOLLOWS edges.
MATCH (a:User {id: $a}), (b:User {id: $b})
REDIRECT EDGES FROM a TO b
  WHERE type(r) IN ['KNOWS', 'FOLLOWS']
  DIRECTION OUTGOING
```

Both `a` and `b` must be bound by a preceding `MATCH`; the clause introduces no
new variables and leaves node properties untouched (it moves only edges).

**Temporal edges:** redirecting a temporal edge type is not yet supported —
per-version re-pointing is planned.

### Native Triggers ✅ 🔷

CoordiNode extension. Triggers are a first-class Cypher clause, not a
plugin — definitions persist in the schema partition, replicate via Raft,
and survive backups. Neo4j's equivalent (APOC) ships as a separate JAR and
breaks under clustering (eventually-consistent propagation, no failover
guarantees, doesn't survive `neo4j-admin restore`).

```cypher
-- Audit log without writing a single line of application code
CREATE TRIGGER audit
  ON :User CREATE | UPDATE | DELETE
  AFTER COMMIT
  EXECUTE
    CREATE (e:AuditEntry {
      action: $event,
      node_id: $after.id,
      ts: datetime(),
      before: $before,
      after: $after
    })
  ON ERROR RETRY 3 WITH BACKOFF 1000

-- Validation that rejects bad writes synchronously
CREATE TRIGGER reject_anonymous_user
  ON :User CREATE
  BEFORE COMMIT
  EXECUTE
    MATCH (u:User {id: $after.id})
    WHERE u.email IS NULL
    SET u.__rejected__ = true
  ON ERROR PROPAGATE

SHOW TRIGGERS
ALTER TRIGGER audit DISABLE        -- pause without losing the definition
ALTER TRIGGER audit ENABLE
ALTER TRIGGER audit SET EXECUTE …  -- replace body without re-registering
DROP TRIGGER audit
```

**Targets — node labels and edge types:**

```cypher
-- Node trigger: fires when nodes with the given label are mutated.
CREATE TRIGGER user_audit ON :User CREATE BEFORE COMMIT EXECUTE ...

-- Edge trigger: fires when edges of the given type are mutated.
CREATE TRIGGER follow_audit ON [:FOLLOWS] CREATE BEFORE COMMIT EXECUTE ...
```

Edge triggers and node triggers occupy separate index namespaces:
`:User` and `[:User]` never collide even when they share a name.

**Events:**

| Event | Node — fires on | Edge — fires on |
|-------|-----------------|-----------------|
| `CREATE` | `CREATE (n:Label ...)`, `MERGE (n:Label)` create branch, `UPSERT MATCH ... ON CREATE`, `DETACH DOCUMENT` (promoted node) | `CREATE (a)-[:TYPE ...]->(b)`, `MERGE (a)-[:TYPE]->(b)` create branch, `UPSERT MATCH ... ON CREATE`, `DETACH DOCUMENT` (connecting edge) |
| `UPDATE` | `SET n.prop = ...`, `REMOVE n.prop`, `REMOVE n:Label`, `MERGE NODES (a, b) INTO target` (target's merged record) (one firing per mutation: several items of one clause that change the node bound in a row fire once, while each further row or clause that changes the node is a mutation of its own and fires again) | `SET r.prop = ...` (one firing per mutation, as for a node; `SET r += {...}` is a no-op in the current executor and does NOT fire) |
| `DELETE` | `DELETE n` / `DETACH DELETE n`, source node of `ATTACH DOCUMENT`, non-surviving node of `MERGE NODES` | `DELETE r`, every edge removed by `DETACH DELETE` on an endpoint, every orphan edge removed by `ATTACH DOCUMENT` source cleanup, every orphan edge on `MERGE NODES` non-survivor |

**Trigger body parameters:**

| Parameter | Node trigger | Edge trigger |
|-----------|--------------|--------------|
| `$event`   | `"CREATE" \| "UPDATE" \| "DELETE"` | same |
| `$before`  | Pre-mutation prop map (or `NULL` for CREATE) | Pre-mutation edge prop map (or `NULL` for CREATE) |
| `$after`   | Post-mutation prop map (or `NULL` for DELETE) | Post-mutation edge prop map (or `NULL` for DELETE) |
| `$node`    | NodeId of the affected node | — |
| `$src`     | — | Source NodeId |
| `$tgt`     | — | Target NodeId |
| `$edge_type` | — | Edge type name (`"FOLLOWS"`, ...) |

For temporal edges, `DELETE r` fires the DELETE trigger once per stored
version of the matched `(src, tgt)` pair — each firing's `$before` is
that version's property map. `SET r.x = ...` fires once for the matched
version (keyed on `valid_from`).

**Execution model:**

| Timing | Where it runs | Failure default | Failure mode |
|--------|---------------|-----------------|--------------|
| `BEFORE COMMIT` | Raft leader, synchronous within the mutation's proposal | `PROPAGATE` | Aborts the originating transaction (caller sees the error) |
| `AFTER COMMIT` | Raft leader, dispatched from a durable queue after the commit | `RETRY 3 WITH BACKOFF 1000` | Durable retry queue → dead-letter partition on exhaustion |

On a `BEFORE COMMIT` trigger, `RETRY` and `DEAD_LETTER` behave as
`PROPAGATE`: retrying inside the originating transaction would deadlock
against its own writes, and a dead-letter record written by a transaction
that is aborting would be rolled back with it.

An `AFTER COMMIT` body runs at least once: a crash between running the body
and removing its queue entry runs it again on recovery, so bodies should be
idempotent.

**Cycle protection (4 layers):**

- **L1** `CASCADE_LIMIT` — cumulative cascade depth across all triggers
  triggered by one originating user mutation. Per-trigger override; cluster
  default 10. Trips with the trigger chain attached for diagnostics.
- **L2** `CASCADE_FANOUT` — per-trigger fire count within one cascade root.
  Cluster default 100. Catches wide-but-shallow runaways (one trigger
  re-firing per row of a batch).
- **L3** Static cycle detection at `CREATE TRIGGER` *(planned)*.
  DFS over the `trigger.target_label → labels written by trigger body`
  graph; default warns, `WITH CYCLE_CHECK STRICT` rejects.
- **L4** Per-trigger auto-disable circuit breaker *(planned)*.
  When `trigger_errors_per_minute` or `cascade_overflow_count` exceeds
  thresholds, the trigger is automatically disabled until an operator
  re-enables it.

**Error handling — `ON ERROR { PROPAGATE | RETRY n [WITH BACKOFF ms] | DEAD_LETTER }`.**
Silent failure is impossible: every failed event lands in either
`trigger_pending:<name>:<seq>` (in-flight retry) or
`trigger_failures:<name>:<seq>` (dead-letter), inspectable via
`SHOW TRIGGER FAILURES` (planned).

**Replaces:** Neo4j APOC trigger plugin. CoordiNode's triggers are
native, replicated, and cluster-safe; CoordiNode's `CASCADE_LIMIT` /
`CASCADE_FANOUT` defaults catch runaways APOC silently lets through.

### SET ON VIOLATION SKIP 🔷

Skip rows whose change the declared schema refuses, and continue with the rest.

```cypher
// Update users; skip those whose age does not fit the type declared for it
MATCH (u:User)
WHERE u.imported = true
SET u.name = trim(u.name), u.age = u.raw_age ON VIOLATION SKIP
RETURN u.name
```

A skipped row is left as it was: none of the items of the clause is written for it, whichever of them was refused, and it is not returned. A value another node already holds under a UNIQUE index when the statement writes it is not skipped: the statement fails as a whole, as without the modifier, and an explicit transaction it is part of ends. A value a concurrent transaction takes first is refused at the commit.

---

## Computed Properties 📋

::: info Planned
Computed properties (DECAY, TTL) are defined in the schema API. Cypher DDL syntax is planned. They can be queried via standard property access in RETURN and WHERE once declared.
:::

```cypher
-- DECAY: value interpolated over time toward a target
-- Declared via: COMPUTED DECAY(initial: 1.0, target: 0.0, duration: '7d', anchor: created_at)
MATCH (m:Memory)
WHERE m.relevance > 0.5
RETURN m.content, m.relevance

-- TTL: auto-delete nodes/subtrees after a duration
-- Background reaper: every 60s, up to 1000 deletions per batch

-- Combining decay with vector search
MATCH (a:Article)
WHERE vector_similarity(a.embedding, $query) * a._recency > 0.5
RETURN a.title
```

Any numeric property of a node or relationship, a number or a parameter can weigh a vector score this way. The weight decides which rows pass; `hybrid_score` reads the score without it. An article without the anchor property has a NULL recency, so its weighted score is NULL and passes no threshold.

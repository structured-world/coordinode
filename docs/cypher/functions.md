---
description: "Every Cypher function CoordiNode implements: scalar, string, math, list, aggregation, vector, late-interaction, full-text, spatial, temporal and encrypted-search, with signatures and return types."
---

# Functions Reference

Every function on this page is implemented. Where one returns `null` it does so
for a documented reason, such as a conversion that cannot succeed on the given
input, and the notes column says which.

Function names are case-insensitive: `toUpper`, `TOUPPER` and `toupper` are
the same function. `CALL dbms.functions()` lists every function with its
signature, from the same table the evaluator dispatches from.

## Scalar Functions

Functions that compute a single value from their arguments.

### Implemented ✅

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `coalesce` | `coalesce(expr, ...)` | first non-null | Any number of arguments |
| `toString` | `toString(x)` | String | Converts Int, Float, Bool, String |
| `size` | `size(x)` | Integer | String → character count (Unicode scalar values, as Neo4j); Array, also one inside a `DOCUMENT` → element count; anything else → NULL |
| `type` | `type(r)` | String | Relationship type (e.g. `"KNOWS"`) |
| `labels` | `labels(n)` | List\<String\> | Returns list with one label string. Subscript access `labels(n)[0]` is supported |
| `now` | `now()` | Timestamp | Current timestamp (microseconds since epoch) |
| `id` | `id(n)` | Integer | Raw 64-bit node identifier. **Neo4j v4 driver compatibility only** — use `elementId` for new code |
| `elementId` | `elementId(n)` | String | 13-character Crockford base32 encoding of the node ID. Stable across schema changes; case-insensitive on input |
| `recordVersion` 🔷 | `recordVersion(n)` | Binary | The version of node `n` as this query read it. See [Record version](#record-version) |

`x[i]` is an element of a list and `x[from..to]` a part of it, also of a list
inside a `DOCUMENT`. A negative position counts from the end. Past the ends an
element is NULL, and the bounds of a part are cut to the list: `[1, 2, 3][1..99]`
is `[2, 3]` and `[1, 2, 3][5..9]` is empty. `x['key']` is an entry of a map.

A list inside a `DOCUMENT`, or a part of one, is taken as a list by `IN`, `+`,
`UNWIND`, `FOREACH`, list comprehensions, `reduce`, `all` / `any` / `none` /
`single`, `IS :: LIST`, and by `size`, `isEmpty`, `valueType`, `head`, `last`,
`tail`, `reverse`, `split` (its delimiters) and the `to…List` conversions.

### Record version ✅ 🔷

`recordVersion(n)` returns the version of the state of `n` the query read: the timestamp of the commit that wrote it, as eight bytes, most significant first. The version and the properties in one row belong to the same write, whatever commits while the query runs. It is the version a [conditional commit](../guide/transactions.md#writing-at-the-version-you-read) holds to.

```cypher
MATCH (d:Definition)-[:DEFINES]->(n:Item)
WHERE id(n) = $id
WITH n, d AS definition
RETURN n.state, recordVersion(n) AS item_version,
       definition.body, recordVersion(definition) AS definition_version
```

- The function takes one argument, a variable bound to a node, under any name `WITH` gives it. Each node has its own version. An id, a map, a relationship or a property is an error (`INVALID_ARGUMENT`), and so is a variable that `UNWIND`, `FOREACH` or a list expression binds to an element of a list: `MATCH` the node to read its version. Another number of arguments is refused before the query reads anything.
- It is `null` for a `null` node, such as an `OPTIONAL MATCH` without a match.
- Writing an equal value again is a new version. Adding or removing a relationship does not change the version of the nodes it connects.
- A node this transaction or statement created or changed has no version before the commit, and neither has a value no single commit is known to have written: a node of a `TEMPORAL` label, a row of a `STORAGE COLUMNAR` table, a historical state taken from the kept history. The query fails with `FAILED_PRECONDITION`, reason `REVISION_UNAVAILABLE`; no other version is substituted.
- Pass the value on as it is, or read it with the client's own function (`record_version` in the Rust client). Do not order or compute with it in Cypher.

The version comes with the read of the node: asking for it adds no lookup, and a query that does not ask pays nothing.

### Vector Functions ✅ 🔷

CoordiNode extensions. Operate on `Vector` or `Array` of Float/Int values.

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `vector_distance` | `vector_distance(a, b)` | Float | Euclidean (L2) distance |
| `vector_similarity` | `vector_similarity(a, b)` | Float | Cosine similarity, in [-1, 1] and independent of the vectors' scale |
| `vector_dot` | `vector_dot(a, b)` | Float | Dot product |
| `vector_manhattan` | `vector_manhattan(a, b)` | Float | Manhattan (L1) distance |

Every function accepts both `Vector` and `Array` of Float/Int; an argument that is `null` or not a vector answers `null`.

**Exact evaluation.** Each score is computed exactly in IEEE binary64 over the stored single-precision values: every component is widened before it is multiplied or subtracted, and the terms are summed by one fixed balanced tree over component order. The result does not depend on the CPU (scalar, AVX2 or NEON), on the plan (a scalar call, a `WHERE` threshold, an `ORDER BY`, an index search) or on where the query runs: the same inputs give the same bits everywhere. Products past the single-precision range (components around `1e20`) stay finite. Equal scores rank by node id.

**Domain errors.** Vectors the metric cannot evaluate fail the statement rather than answer a number, `0` or `null`:

| Case | Error |
|------|-------|
| Vectors of different widths | `dimension_mismatch` |
| A vector with no components | `empty` |
| A NaN or infinite component | `non_finite` |
| `vector_similarity` with a vector whose components are all zero (it has no direction) | `zero_vector_cosine` |

Over gRPC the status is `INVALID_ARGUMENT` with `ErrorInfo.reason` `VECTOR_DOMAIN` and the case in the `problem` metadata key (`left`/`right` carry the two widths, `index` the non-finite component); over the PostgreSQL wire it is SQLSTATE `22000`. A tiny nonzero vector has a direction: only an all-zero vector is refused under cosine.

```cypher
MATCH (p:Product)
WHERE vector_distance(p.embedding, $query) < 0.5
RETURN p.name, vector_similarity(p.embedding, $query) AS score
ORDER BY score DESC
LIMIT 10
```

### Late-Interaction Scoring (MaxSim / ColBERT) ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `maxsim_score` | `maxsim_score(doc_tokens, query_tokens)` | Float | ColBERT-style late-interaction score over two multi-vector matrices |

`maxsim_score` is the per-pair MaxSim primitive used by late-interaction retrieval models (ColBERT v2, ColBERTv2-PLAID, fastColBERT). Each argument is a multi-vector matrix: an ordered list of per-token f32 vectors with identical dimensionality. The score is

```text
maxsim_score(doc, query) = Sum over q in query_tokens of max over d in doc_tokens of dot(q, d)
```

Both arguments accept the native `MultiVector` value type or a plain `Array<Array<Float|Int>>` of the same shape (so that parameter literals from gRPC / JSON paths work without an explicit cast). A missing argument returns `null`. Pre-normalise rows to unit L2 norm if you want cosine semantics; the kernel itself is metric-agnostic and computes raw dot products.

Each dot product is the exact binary64 `vector_dot`, and the per-row maxima are summed by the same fixed tree, so the score has the same bits on every CPU and plan. An empty matrix or row, rows of different widths and a non-finite component are domain errors (`VECTOR_DOMAIN`, see [Vector Functions](#vector-functions)), never a score of `0.0`.

Typical ColBERT workloads run with `dim = 128`, `|query_tokens| ~ 32-64`, `|doc_tokens| ~ 100-220`. The kernel is `O(|q| * |d| * dim)` per call and dispatches the inner per-pair products through the AVX2 / NEON / scalar paths shared with `vector_dot`. A future centroid index (PLAID-style) will prune the `|d|` factor for large corpora; the current path is brute-force over the input rows.

```cypher
// Single document score
MATCH (d:Doc {id: 1})
RETURN maxsim_score(d.token_embeddings, $query_tokens) AS s

// Top-K late-interaction retrieval
MATCH (d:Doc)
RETURN d.id, maxsim_score(d.token_embeddings, $query_tokens) AS s
ORDER BY s DESC
LIMIT 10
```

### Full-Text Functions ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `text_match` | `text_match(field, query)` | Boolean | Whether the node's text matches; NULL without a text or for a NULL query |
| `text_score` | `text_score(field, query)` | Float | BM25 score from the WHERE filter pass |

`text_match` is a predicate wherever an expression may stand: a condition of its own in `WHERE`, a part of one under `OR`, `NOT` or `CASE`, a returned column, a sort key. Each call is answered for its own field and query. As a condition of its own (joined to others by `AND`) it can also select the access path: the rows then come from the text index, which `EXPLAIN` shows as `TextIndexScan`. Where another condition, such as an inline property filter, chooses the access path, the search filters the rows it brings (`TextFilter`). Elsewhere every row is kept and told the answer (`TextPredicate`).

```cypher
MATCH (p:Paper)
WHERE text_match(p.title, $text) OR p.pinned = true
RETURN p.title, text_match(p.title, $text) AS matched
```

The field is a property of a node bound by the query, and the query a literal or a parameter. Anything else, such as a computed query or a variable of a list comprehension, is refused when the statement is planned. The value of the query is a string or NULL, which gives NULL; a value of another type fails when the statement runs.

The items of one `SET` apply in turn, while the search answers about the texts as they were before the clause. So `SET n.title = $title, n.hit = text_match(n.title, $text)` is refused, and so is `text_match` on the node a `CLONE NODE` or `RETYPE NODE` makes or changes, in the `SET` of that clause. Ask in a `SET` clause after it:

```cypher
MATCH (n:Paper {id: $id})
SET n.title = $title
SET n.hit = text_match(n.title, $text)
```

`text_score` reads the score of a `text_match` that is a condition of its own in `WHERE`. Without a paired one it is an error, not a silent zero.

`text_match(field, query)` fails when the `(Label, property)` has no full-text index: `text_match() requires a full-text index on (:Label, property); create one with CREATE TEXT INDEX idx_name ON :Label(property)`. Create the index before invoking the predicate.

BM25 uses tantivy's default parameters (`k1 = 1.2`, `b = 0.75`) and is not runtime-configurable — the tantivy defaults are the accepted baseline for BM25 and avoid per-query tuning traps.

```cypher
MATCH (doc:Document)
WHERE text_match(doc.body, "raft consensus")
RETURN doc.title, text_score(doc.body, "raft consensus") AS relevance
ORDER BY relevance DESC
```

### Hybrid Scoring Helper ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `hybrid_score` | `hybrid_score(node, query [, weights])` | Float | Opinionated blend of vector + text scores cached on the row |

`hybrid_score` is sugar for the arithmetic pattern `w_vec · (1 - vector_distance) + w_text · text_score`. It reads the vector score cached by `VectorFilter` (from `WHERE vector_distance(...) < X` / `vector_similarity(...) >= $min`; the threshold is a number in the statement or a parameter) and the BM25 score cached by the `text_match` read (`TextIndexScan` or `TextFilter`, from `WHERE text_match(...)`), then blends them with default weights `{vector: 0.65, text: 0.35}` or an override map passed as the third argument.

Vector normalisation is automatic based on the metric used in `WHERE`:
- `vector_similarity` (cosine) → used raw (already bounded to `[-1, 1]` / `[0, 1]`)
- `vector_distance` (L2) → `1 - clamp(raw, 0, 1)` (lower distance ⇒ higher similarity)
- `vector_manhattan` (L1) → `1 / (1 + raw)` (asymptotic, always in `(0, 1]`)
- `vector_dot` → used raw (unbounded — verify your data is normalised)

```cypher
// Default blend — equivalent to (1 - vector_distance) * 0.65 + text_score * 0.35
MATCH (c:Chunk)
WHERE text_match(c.body, "rust consensus")
  AND vector_distance(c.embedding, $query_vec) < 0.6
RETURN c.text, hybrid_score(c, "rust consensus") AS score
ORDER BY score DESC
LIMIT 20
```

```cypher
// Vector-heavy blend — override via weights map
RETURN hybrid_score(c, $q, {vector: 0.9, text: 0.1}) AS score
```

```cypher
// Single-modality degenerate cases are supported — if only one filter ran,
// hybrid_score returns that side's normalised score alone (no blend).
MATCH (d:Doc) WHERE text_match(d.body, "rust")
RETURN hybrid_score(d, "rust") AS score    // text-only, returns text_score
```

`hybrid_score` requires at least one of `text_match(...)` or `vector_distance(...)` / `vector_similarity(...)` in `WHERE` against the same node — calling it on a plan with neither filter is a query-time error (no silent zeros).

### Document-Level Aggregate ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `doc_score` | `doc_score(doc, query [, α, β, γ])` or `doc_score(doc, query, {alpha, beta, gamma})` | Float | Document-level aggregate over `HAS_CHUNK` children |

`doc_score` computes `α·max_chunk + β·avg_chunk + γ·coverage` for a Document by traversing its outward `HAS_CHUNK` edges and scoring each Chunk's `embedding` property against the query vector with cosine similarity. Defaults: `α=0.5`, `β=0.3`, `γ=0.2`.

```cypher
// Rank documents by relevance to a query embedding
MATCH (d:Document)
RETURN d.title, doc_score(d, $query_vec) AS score
ORDER BY score DESC LIMIT 20
```

```cypher
// Override weights — pure max_chunk (peak relevance), ignore breadth and coverage
RETURN doc_score(d, $query_vec, 1.0, 0.0, 0.0) AS score
```

```cypher
// Override via map — equivalent, keyword form
RETURN doc_score(d, $query_vec, {alpha: 0.7, beta: 0.2, gamma: 0.1}) AS score
```

**Semantics:**
- `max_chunk` and `avg_chunk` are over chunks whose `embedding` property is a valid vector of the query's dimension. Chunks without an embedding are ignored in the aggregate.
- `coverage = matching_chunks / total_chunks` where `total_chunks` counts **all** `HAS_CHUNK` children (including those without an embedding) and `matching_chunks` counts only chunks with a non-negative cosine similarity to the query (topically aligned). Chunks with negative cosine — pointing away from the query — are not "matching".
- If the document has zero `HAS_CHUNK` children, `doc_score` returns `0.0` (not `null`, not an error).
- If none of the scored chunks are "matching" (all have `sim ≤ 0`), `coverage = 0` and only the max/avg terms contribute.

**Error conditions** (plan-time where possible):
- `doc_score(d)` — fewer than 2 arguments rejected.
- `doc_score(d, q, a, b)` — 4 arguments rejected (use 2, 3, or 5).
- `doc_score(d, q, a, b, c, d2)` — 6+ arguments rejected.
- `doc_score(42, q)` — first argument must be a bound variable, not a literal.
- `doc_score(d, q, {delta: 0.5})` — map keys other than `alpha`, `beta`, `gamma` rejected.
- `doc_score` inside a `WHERE` clause — rejected (it is a correlated aggregate, not a filter predicate).

### Reciprocal Rank Fusion ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `rrf_score` | `rrf_score([method_exprs...], {vector: ..., text: ...})` | Float | Reciprocal Rank Fusion over N scoring methods |
| `cc_score` | `cc_score([method_exprs...], {vector: ..., text: ...}, {vector: w_v, text: w_t})` | Float | Convex Combination: weighted sum of min-max normalised scores |
| `dbsf_score` | `dbsf_score([method_exprs...], {vector: ..., text: ...}, {vector: w_v, text: w_t})` | Float | Distribution-Based Score Fusion: weighted sum of z-score normalised scores |

#### Picking a fusion strategy

- **RRF** — rank-only, ignores raw score scale. Best default; robust when score distributions across methods are wildly different (BM25 vs cosine).
- **Convex Combination** — score-aware, min-max normalised then weighted sum. Best when you have a known weighting between methods and the score range is well-behaved over the materialised batch.
- **DBSF** — score-aware, z-score normalised then weighted sum. Best when scores within a method are roughly normally distributed and the batch is large enough (N ≥ ~20) for σ to be meaningful.

Score-aware variants take a weights map as the third argument. Weights are positive numeric literals keyed by method category (`vector` / `text`); they are NOT auto-normalised, so the caller controls the sum.

```cypher
// CC: 60% vector + 40% text, score-aware blending.
MATCH (c:Chunk)
RETURN c.text,
       cc_score([c.embedding, c.body],
                {vector: $query_vec, text: $query_text},
                {vector: 0.6, text: 0.4}) AS score
ORDER BY score DESC LIMIT 20
```

```cypher
// DBSF: equal-weight z-score blending — useful when both methods have
// roughly normal score distributions over the materialised batch.
MATCH (c:Chunk)
RETURN c.text,
       dbsf_score([c.embedding, c.body],
                  {vector: $query_vec, text: $query_text},
                  {vector: 0.5, text: 0.5}) AS score
ORDER BY score DESC LIMIT 20
```

`rrf_score` fuses multiple scoring methods (vector similarity, BM25 text match, edge vector) into one ranking by summing `1 / (60 + rank_i)` across methods. Rank is positional over the full result set, so this is a materialising operator — the planner inserts a `RankFuse` stage that scores every row, sorts per method, assigns 1-based competition ranks (ties share a rank), and writes the fused score to the row. The constant `k = 60` is the IR standard from Cormack et al. 2009 and is deliberately non-tunable — freezing `k` is part of the stable API contract.

```cypher
// Rank-fuse vector + text on the same chunks
MATCH (c:Chunk)
RETURN c.text,
       rrf_score([c.embedding, c.body], {vector: $query_vec, text: "raft consensus"}) AS score
ORDER BY score DESC
LIMIT 20
```

```cypher
// Node vector + edge vector + text in a single RRF
MATCH (u:User {id: $me})-[r:RATED]->(m:Movie)
RETURN m.title,
       rrf_score([m.embedding, r.context_emb, m.summary],
                 {vector: $query_vec, text: $query_text}) AS score
ORDER BY score DESC LIMIT 10
```

**Signature rules:**

- First argument is a non-empty list of property expressions. Each expression must resolve to either a vector property (HNSW index on `(Label, property)`, or an edge vector property) or a text property (full-text index on `(Label, property)`).
- A method ranks all its rows by one metric, in that metric's direction: cosine similarity and dot product highest first, L2 and L1 distance lowest first. The metric is the one the vector index of the matched label is created with. When the pattern does not name an indexed label, it is the metric shared by the indexes of the labels whose nodes hold a vector here; vectors without an index are ranked by cosine similarity. Nodes without a vector do not take part in the choice. Different methods of one call may use different metrics.
- Second argument is a map literal with the keys the methods need: `vector` when any method is a vector expression, `text` when any method is a text expression. Map parameters (`$q`) are accepted and shape-checked at execution time.
- Any third argument (including attempts to override `k`) is rejected at plan time.

**When RRF beats weighted sum:** vector similarity lives in `[0, 1]` while BM25 scores are unbounded, so a naïve weighted sum is dominated by whichever method has larger raw scores. RRF uses only ranks, so scale mismatches across methods cancel out — a document that is top-K on every method wins regardless of raw-score magnitude.

**Error conditions** (plan-time where possible):
- `rrf_score([...], query, {k: N})` — 3+ arguments rejected.
- `rrf_score([], ...)` — empty method list rejected.
- `rrf_score(..., {unknown: ...})` — map keys other than `vector` / `text` rejected.
- `rrf_score` inside a `WHERE` clause — rejected (rank is not defined pre-materialisation).
- Method `var.prop` with no HNSW vector index and no full-text index and no vector values — rejected at execute time with a message naming the offending method.
- Method `var.prop` whose vectors belong to labels with different metrics (`:A(emb)` indexed by cosine and `:B(emb)` by L2, matched together): rejected at execute time with a message naming the method and each label with its metric. Match one of the labels, or index the property by one metric. This holds for `cc_score` and `dbsf_score` too.

### Encrypted Search Function ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `encrypted_match` | `encrypted_match(node.property, token)` | Boolean | Whether the encrypted index holds the token for the node; `NULL` when the node does not have the property or the token is `NULL` |

```cypher
MATCH (p:Patient)
WHERE encrypted_match(p.ssn, $encrypted_token)
RETURN p.id, p.name
```

**Where it stands.** In any expression: under `OR`, `NOT` and `CASE`, in `WITH ... WHERE`, in a returned column, in `ORDER BY`, in a subquery. As a condition of its own in the `WHERE` of a `MATCH`, with the token a literal or a parameter, one read of the index answers for all rows; anywhere else each row costs one point read.

**Labels.** Each node is looked up in the index of its own label, so one call over several labels needs an index on the property of each.

**Token.** 32 bytes, given as binary or as 64 hexadecimal digits.

**Error conditions:**
- No encrypted index on the property of the node's label: rejected at execute time with the `CREATE ENCRYPTED INDEX` statement to run.
- A first argument that is not a property of a node variable: rejected.
- A token of another length or type: rejected. The message does not repeat the token.

### Temporal Edge Functions ✅ 🔷

For edge types declared `TEMPORAL` (see [Temporal edges](./temporal-edges)). Both take a bound edge variable `r` and timestamps in epoch milliseconds.

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `temporal_active_at` | `temporal_active_at(r, t)` | Bool | True iff `r.valid_from <= t AND (r.valid_to IS NULL OR r.valid_to > t)` |
| `temporal_overlaps`  | `temporal_overlaps(r, t0, t1)` | Bool | True iff the version's validity interval overlaps `[t0, t1)` |

```cypher
MATCH (a:Person {name: 'Alice'})-[r:WORKS_AT]->(c:Company)
WHERE temporal_active_at(r, 1710460800000)
RETURN c.name
```

A literal-argument call to `temporal_active_at` is pushed down by the planner into a bounded prefix scan; see EXPLAIN output for the `temporal_filter` block.

---

### Spatial Functions ✅ 🔷

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `point` | `point({latitude: f, longitude: f})` | Geo point | WGS84 coordinate |
| `point.distance` | `point.distance(p1, p2)` | Float (meters) | Haversine great-circle distance |

```cypher
MATCH (r:Restaurant)
WHERE point.distance(r.location, point({latitude: 40.7128, longitude: -74.0060})) < 2000
RETURN r.name
ORDER BY point.distance(r.location, point({latitude: 40.7128, longitude: -74.0060}))
```

---

### Type Conversion ✅

`toInteger`, `toFloat` and `toBoolean` return `null` when the input cannot be
converted. The `…OrNull` spellings are accepted as synonyms, and the `…List`
spellings apply the conversion to every element of a list.

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `toInteger` | `toInteger(x)` | Integer | Float truncates toward zero; unparseable String gives `null` |
| `toFloat` | `toFloat(x)` | Float | |
| `toBoolean` | `toBoolean(x)` | Boolean | Accepts `"true"` / `"false"`, case-insensitive |
| `toString` | `toString(x)` | String | Also `toStringOrNull(x)` |
| `toIntegerList` | `toIntegerList(list)` | List\<Integer\> | Element-wise; a failed element becomes `null` |
| `toFloatList` | `toFloatList(list)` | List\<Float\> | |
| `toBooleanList` | `toBooleanList(list)` | List\<Boolean\> | |
| `toStringList` | `toStringList(list)` | List\<String\> | |

### String ✅

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `toLower` | `toLower(x)` | String | Also spelled `lower` |
| `toUpper` | `toUpper(x)` | String | Also spelled `upper` |
| `trim` | `trim(x)` | String | Also `ltrim`, `rtrim`, `btrim` |
| `left` | `left(x, n)` | String | First `n` characters |
| `right` | `right(x, n)` | String | Last `n` characters |
| `substring` | `substring(x, start [, length])` | String | Zero-based start |
| `replace` | `replace(x, find, repl)` | String | Replaces every occurrence |
| `split` | `split(x, delimiter)` | List\<String\> | |
| `reverse` | `reverse(x)` | String or List | Works on both |
| `normalize` | `normalize(x [, form])` | String | Unicode normalisation; the form defaults to NFC |
| `char_length` | `char_length(x)` | Integer | Character count, the same as `size()` on a string; also spelled `character_length` and `charLength` |
| `isEmpty` | `isEmpty(x)` | Boolean | Empty string, list or map |

### Math ✅

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `abs` | `abs(x)` | Integer or Float | Preserves the input type |
| `ceil` / `floor` / `round` | `ceil(x)` | Float | |
| `sign` | `sign(x)` | Integer | -1, 0 or 1 |
| `sqrt` / `exp` / `log` / `log10` | `sqrt(x)` | Float | `log` is the natural logarithm |
| `sin` / `cos` / `tan` | `sin(x)` | Float | Radians |
| `asin` / `acos` / `atan` | `asin(x)` | Float | Radians |
| `atan2` | `atan2(y, x)` | Float | Quadrant-aware arc tangent |
| `cot` | `cot(x)` | Float | |
| `degrees` / `radians` | `degrees(x)` | Float | Angle conversion |
| `haversin` | `haversin(x)` | Float | Half the versine, for great-circle work |
| `isNaN` | `isNaN(x)` | Boolean | |
| `rand` | `rand()` | Float | `[0.0, 1.0)` |
| `pi` | `pi()` | Float | |
| `e` | `e()` | Float | |

### List and Graph ✅

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `head` / `last` | `head(list)` | any | First or last element, `null` on an empty list |
| `tail` | `tail(list)` | List | Everything after the first element |
| `range` | `range(start, end [, step])` | List\<Integer\> | Inclusive of `start` |
| `properties` | `properties(n)` | Map | Every property of a node or relationship |
| `keys` | `keys(n)` | List\<String\> | Property names |
| `nodes` / `relationships` | `nodes(path)` | List | The two sequences of a path |
| `length` | `length(path)` | Integer | Hop count on a path; character count on a string |
| `timestamp` | `timestamp()` | Integer | Milliseconds since the epoch, where `now()` returns microseconds |

---

## Aggregation Functions

Aggregation functions require a GROUP BY context (explicit or implicit via non-aggregated columns).

### Implemented ✅

| Function | Signature | Returns | Notes |
|----------|-----------|---------|-------|
| `count` | `count(*)` | Integer | All rows (ignores DISTINCT) |
| `count` | `count(x)` | Integer | Non-null values |
| `count` | `count(DISTINCT x)` | Integer | Distinct non-null values |
| `sum` | `sum(x)` | Int or Float | Null values skipped |
| `avg` | `avg(x)` | Float | Null values skipped |
| `min` | `min(x)` | same as x | Works on Int, Float, String, Timestamp |
| `max` | `max(x)` | same as x | Works on Int, Float, String, Timestamp |
| `collect` | `collect(x)` | List | Collects non-null values into array |
| `collect` | `collect(DISTINCT x)` | List | Distinct non-null values |
| `stDev` | `stDev(x)` | Float | Sample standard deviation |
| `stDevP` | `stDevP(x)` | Float | Population standard deviation |
| `percentileCont` | `percentileCont(x, p)` | Float | Interpolated percentile (linear interpolation). `p` in [0.0, 1.0] — literal or query parameter |
| `percentileDisc` | `percentileDisc(x, p)` | Float | Discrete percentile (nearest rank). `p` in [0.0, 1.0] — literal or query parameter |

A call with more or fewer arguments than its signature is an error (`INVALID_ARGUMENT`), and so is `*` in any function but `count`.

A relationship variable is grouped by, and counted by `DISTINCT`, as the relationship it is: its type, its source and target, and the property its type is `DISCRIMINATED BY`, or `valid_from` for a temporal type. `count(DISTINCT type(r))` counts the types.

The percentile functions accept a literal (`0.9`) or a named query parameter (`$p`) as the percentile argument. Out-of-range values are clamped to `[0.0, 1.0]`. Any other expression, and a parameter that holds no number, is an error (`INVALID_ARGUMENT`).

```cypher
// Literal percentile
MATCH (emp:Employee)
RETURN percentileCont(emp.salary, 0.9) AS p90_salary

// Query parameter — pass { p: 0.95 } from the driver
MATCH (emp:Employee)
RETURN percentileCont(emp.salary, $p) AS salary_percentile
```

```cypher
MATCH (dept:Department)<-[:WORKS_IN]-(emp:Employee)
RETURN dept.name,
       count(emp)                      AS headcount,
       avg(emp.salary)                 AS avg_salary,
       max(emp.salary)                 AS max_salary,
       stDev(emp.salary)               AS salary_spread,
       collect(emp.name)               AS team
ORDER BY headcount DESC
```

---
description: "OpenCypher language reference for CoordiNode — clauses, operators, data types, patterns, EXPLAIN SUGGEST."
---

# Language Reference

## Clauses

### Read Clauses

#### MATCH ✅

Matches graph patterns against stored nodes and edges.

```cypher
MATCH (n:User)
MATCH (a:User)-[:KNOWS]->(b:User)
MATCH (a)-[:LIKES*1..3]->(b)              -- variable-length: 1 to 3 hops
MATCH (a)-[:LIKES*]->(b)                  -- variable-length: 1 to max (capped at 10)
MATCH (a)-[r:LIKES|RATED]->(b)            -- multiple rel types (any of)
MATCH (a:User {email: $email})            -- inline property filter
MATCH p = (a)-[:KNOWS]->(b)              -- path variable: nodes(p), relationships(p), length(p)
```

A variable-length pattern gives one row per path, so a node several paths lead to is returned once for each of them; `DISTINCT` keeps one. A path crosses no relationship twice, though it may pass a node again, and one that returns to its start is a path like any other. See [Relationship Pattern](#relationship-pattern).

A variable is bound once per row. A pattern that names a node or a relationship already bound, by an earlier clause or by another pattern of the same MATCH, matches only that one, whether it repeats the label, gives the path a name or not:

```cypher
MATCH (a:User), (b:Post) WHERE id(a) = $a AND id(b) = $b
MATCH (a:User)-[r:LIKES]->(b)             // only relationships from this a to this b
DELETE r
```

Such a pattern starts from the nodes already bound, wherever in it they stand, instead of scanning for them again. It is still walked from its first node where that one has a label and a filter of its own, which an index may answer, where the pattern gives a named path, or where a variable-length relationship before the bound node has a name or may cross nothing.

Within one pattern a relationship is crossed once, whichever of its hops cross it: `(a)-[:KNOWS]-(b)-[:KNOWS]-(c)` does not come back to `a` over the relationship it left by, only over another one. So one name for two relationships of a pattern, as in `(a)-[r]->(b)-[r]->(c)`, is an error. Another pattern, after a comma or in another MATCH, may cross the same relationship again.

#### OPTIONAL MATCH ✅

Like MATCH but produces `null` for unmatched parts instead of dropping the row. A variable it left `null` stays bound: a later MATCH that names it matches nothing.

```cypher
MATCH (u:User {id: $id})
OPTIONAL MATCH (u)-[:CREATED]->(post:Post)
RETURN u.name, post.title
```

#### WHERE ✅

Filters rows. Supports all comparison, logical, and string operators. Can include pattern predicates.

```cypher
WHERE n.age > 18 AND n.active = true
WHERE n.email IS NOT NULL
WHERE n.name STARTS WITH 'A'
WHERE n.name ENDS WITH 'son'
WHERE n.bio CONTAINS 'engineer'
WHERE n.role IN ['admin', 'editor']
WHERE (a)-[:KNOWS]->(b)                   -- pattern predicate (single-hop, bound endpoints)
WHERE NOT (a)-[:BLOCKED]->(b)             -- negated pattern predicate
WHERE n.score > 0 XOR n.featured = true
```

**Pattern-predicate scope.** A pattern predicate is planned exactly like `EXISTS { MATCH <pattern> }`, so every shape MATCH accepts works here: multi-hop chains with an unbound intermediate (`WHERE (a)-[:R]->()-[:R]->(b)`), inline edge property filters (`WHERE (a)-[:R {weight: 5}]->(b)`, whether or not the relationship is named) and variable-length relationships, where a property map must hold on every hop.

#### RETURN ✅

Projects the result set.

```cypher
RETURN n.name, n.age
RETURN DISTINCT n.city
RETURN n.name AS name, n.age AS age
RETURN *                                  -- all bound variables
RETURN n { .name, .age }                  -- map projection
RETURN n { .name, tags: collect(t.name) } -- map projection with expression
```

#### WITH ✅

Passes results between query parts, enabling filtering and transformation mid-query.

```cypher
MATCH (u:User)-[:PURCHASED]->(p:Product)
WITH u, count(p) AS purchases
WHERE purchases > 5
RETURN u.name, purchases
ORDER BY purchases DESC
```

#### UNWIND ✅

Expands a list into individual rows.

```cypher
UNWIND [1, 2, 3] AS x RETURN x
UNWIND $ids AS id MATCH (n {id: id}) RETURN n
```

#### ORDER BY ✅

Sorts the result. Supports multiple sort keys, ASC (default) and DESC.

```cypher
RETURN n.name ORDER BY n.name
RETURN n.name, n.age ORDER BY n.age DESC, n.name ASC
RETURN n.name ORDER BY n.age                -- a variable the projection drops
RETURN n, n.total AS `n.age` ORDER BY n.age    -- the property
RETURN n, n.total AS `n.age` ORDER BY `n.age`  -- the alias
```

A key can read the projection's columns and aliases, and any variable bound
before the `RETURN` or `WITH` it follows. An unquoted `n.age` is always the
property; an alias with a dot in it is read quoted, as it is given. After
`DISTINCT` or an aggregation only the projected columns exist: ordering by
anything else is refused with an error naming the variable. Ordering by a
`rand()` / `randomUUID()` / `timestamp()` / `now()` alias together with a
variable the projection drops is refused too, since that value would be
computed a second time. Equal keys keep no defined order unless a later key
decides it.

#### SKIP and LIMIT ✅

Pagination. Both accept integer expressions or parameters.

```cypher
RETURN n SKIP 20 LIMIT 10
RETURN n SKIP $offset LIMIT $page_size
```

---

### Write Clauses

#### CREATE ✅

Creates nodes or relationships.

```cypher
CREATE (n:User {name: 'Alice', email: 'alice@example.com'})
CREATE (a)-[:KNOWS {since: 2024}]->(b)
CREATE (a:User {name: 'Bob'})-[:FOLLOWS]->(b:User {name: 'Carol'})
```

#### MERGE ✅

Matches a pattern; creates it if it doesn't exist. Supports `ON MATCH` and `ON CREATE` actions.

```cypher
MERGE (u:User {email: $email})
ON CREATE SET u.created = now(), u.login_count = 1
ON MATCH  SET u.login_count = u.login_count + 1
RETURN u
```

#### UPSERT MATCH 🔷

CoordiNode extension. Atomic match-or-create with separate ON MATCH and ON CREATE branches. Avoids the TOCTOU race condition in MERGE.

```cypher
UPSERT MATCH (u:User {email: $email})
ON MATCH SET u.login_count = u.login_count + 1
ON CREATE CREATE (u:User {email: $email, login_count: 1, created: now()})
```

After `MATCH`, `UNWIND` or `WITH` it runs once for each row, reading the row's values, and not at all when there is none. See [Extensions](./extensions.md#upsert-match-).

#### MERGE ALL 🔷

CoordiNode extension. Creates relationships between all matching `src × tgt` pairs (Cartesian product semantics).

```cypher
MATCH (a:Tag {name: 'rust'}), (b:Article)
WHERE b.tags CONTAINS 'rust'
MERGE ALL (a)-[:TAGS]->(b)
```

#### MERGE NODES ✅ 🔷

CoordiNode extension. Collapses two matched nodes into one in a single MVCC
transaction — property merge, edge re-pointing, and source deletion together.
Replaces Neo4j's `apoc.refactor.mergeNodes()` with a native, cluster-safe
clause. See [Cypher Extensions — MERGE NODES](extensions.md#merge-nodes-)
for the full strategy matrix.

```cypher
MATCH (a:User {email: 'alice@example.com'}),
      (b:User {email: 'alice@example.org'})
MERGE NODES (a, b) INTO a
  ON CONFLICT COALESCE
  TRANSFER EDGES FROM b TO a
  ON DUPLICATE MERGE PROPERTIES
```

#### CLONE NODE ✅ 🔷

CoordiNode extension. Deep-copies a matched node into a freshly-allocated node
in a single MVCC transaction, optionally cloning its edges. Replaces Neo4j's
`apoc.refactor.cloneNodes()` with a native, cluster-safe clause. See
[Cypher Extensions — CLONE NODE](extensions.md#clone-node-) for the full
modifier matrix.

```cypher
MATCH (a:Template {name: 'default'})
CLONE NODE a AS b
  WITH EDGES
  SET b.name = 'Clone of ' + a.name
```

#### RETYPE NODE ✅ 🔷

CoordiNode extension. Gives a bound node another type label, keeping its id,
its edges and its auxiliary labels. The node takes the new type and the labels
that type implies, and leaves the labels its old type implied. The `SET` and
`REMOVE` items make the property changes the new type needs; the complete
result is checked against the new type once all of them are applied, together
with the constraints and unique indexes of every label the node then carries.
Readers see the node under its old type or its new one, never a mix.

```cypher
MATCH (n:Thing {title: 'Ship'})
RETYPE NODE n TO Goal SET n.due = now()

MATCH (n:Goal {title: 'Ship'})
RETYPE NODE n TO Person SET n.name = 'Ship' REMOVE n.title, n.due
```

- The target must be a type label: an auxiliary label is refused.
- A node of a `TEMPORAL` type is not retyped, and no node is retyped into one:
  a node's history is not converted.
- Both types must be placed by node id (an undeclared type is): a node of a
  type placed by a property's value, or into one, would move to another
  shard, which is not available, and the statement is refused before any of
  it takes effect.
- A property the new type does not declare is refused under `STRICT`; remove
  it in the same statement. A required property of the new type must be set.
- `SET n:L` and `REMOVE n:L` never change a node's type; `RETYPE NODE` is the
  only write that does.

#### REDIRECT EDGES ✅ 🔷

CoordiNode extension. Moves a bound node's edges onto another bound node in a
single MVCC transaction, via posting-list merge operators — a graph-refactoring
building block. Optional type and direction filters. See
[Cypher Extensions — REDIRECT EDGES](extensions.md#redirect-edges-) for details.

```cypher
MATCH (old:Account {id: $deprecated}), (new:Account {id: $canonical})
REDIRECT EDGES FROM old TO new
  WHERE type(r) IN ['KNOWS', 'FOLLOWS']
  DIRECTION OUTGOING
```

#### DELETE / DETACH DELETE ✅

Deletes nodes or relationships. `DETACH DELETE` removes all connected edges before deleting the node.

```cypher
MATCH (n:Temp) DELETE n                   -- fails if node has edges
MATCH (n:Temp) DETACH DELETE n            -- removes edges first
MATCH (a)-[r:KNOWS]->(b) DELETE r         -- delete relationship only
```

#### DETACH DOCUMENT ✅ 🔷

CoordiNode extension. Promotes a nested DOCUMENT property to a separate graph
node + edge atomically. See
[Cypher Extensions — DETACH DOCUMENT](extensions.md#detach-document) for
semantics, `TRANSFER EDGES`, default edge-type derivation, and error cases.

```cypher
MATCH (n:User)
DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n)
```

#### ATTACH DOCUMENT ✅ 🔷

CoordiNode extension. The inverse of `DETACH DOCUMENT`: demote a graph node
back into a nested DOCUMENT property on another node. See
[Cypher Extensions — ATTACH DOCUMENT](extensions.md#attach-document) for
`TRANSFER EDGES`, `ON CONFLICT REPLACE`, `ON REMAINING FAIL`, and error cases.

```cypher
ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address
```

#### SET ✅

Sets properties and labels.

```cypher
SET n.name = 'Alice'
SET n.config.network.ssid = 'home'        -- nested document property
SET n += {name: 'Alice', age: 30}         -- merge (add/update, no delete)
SET n = {name: 'Alice'}                   -- replace all properties
SET n:Premium                             -- add an auxiliary label
SET n.updated = now() ON VIOLATION SKIP   -- skip nodes that violate schema
```

Items are applied in the order they are written, and an item sees what the ones before it set in its row: `SET n.a = 1, n.b = n.a + 1` stores `2` in `n.b`. A node the row binds under two names shows the change under both: after `MATCH (a:P {k: 1}), (b:P {k: 1})`, `SET a.n = 1, b.n = b.n + 1` stores `2`. A subquery in an item (`COUNT { ... }`, `EXISTS { ... }`, `COLLECT { ... }`) reads the graph, and the row it is given, as they were before the clause, for every row. With `s.tens` at `1` and items numbered 1 and 2:

```cypher
MATCH (s:Sum)
SET s.tens = 10,
    s.outside = s.tens,                                            // 10
    s.inside = COUNT { MATCH (x:Item) WHERE x.i <= s.tens }        // 1
WITH s
RETURN COUNT { MATCH (x:Item) WHERE x.i <= s.tens }                // 2
```

A label added with `SET` must be auxiliary or implied by the node's type: a node keeps one type label ([label kinds](#label-kinds-type-implied-and-auxiliary-labels--)).

#### REMOVE ✅

Removes properties and labels.

```cypher
REMOVE n.temp_flag
REMOVE n.config.old_key                   -- nested document key
REMOVE n:Pending                          -- remove an auxiliary label
```

The type label and the labels it implies cannot be removed.

---

### DDL Clauses

The name of a label, a relationship type, a property, an index, a constraint or a trigger is at most 65407 bytes of UTF-8. In a relationship type a `:` counts for two. A longer name is refused, and nothing of the statement is applied.

A `STORAGE COLUMNAR` table keeps its files in a directory of its own, so its name is at most 200 bytes, where an ASCII character other than a letter, a digit, `_`, `-` or `@` counts for three.

#### CREATE / DROP / SHOW NAMESPACE ✅

A namespace is what a database is inside a PostgreSQL or MySQL server: its
own schema, indexes and data in a deployment that holds several. The
statements change and list the deployment's catalog, whichever namespace the
session issuing them works in:

```cypher
CREATE NAMESPACE tenant_a                 -- refused if the name is taken
CREATE NAMESPACE tenant_a IF NOT EXISTS   -- succeeds doing nothing if it is
SHOW NAMESPACES                           -- name, state ('live' | 'dropping')
DROP NAMESPACE tenant_a                   -- refused if there is none
DROP NAMESPACE tenant_a IF EXISTS
```

- `CREATE` and `DROP` return one row: `namespace` and `changed` (`false`
  when the existence guard found the state already so).
- A taken name is refused with `NAMESPACE_EXISTS` (gRPC `ALREADY_EXISTS`,
  SQLSTATE `42P04`), an unknown one with `UNKNOWN_NAMESPACE` (`NOT_FOUND`,
  `3D000`), a name no namespace may have with `NAMESPACE_REFUSED`
  (`INVALID_ARGUMENT`, `42602`).
- A session does not drop the namespace it works in (`NAMESPACE_IN_USE`,
  `FAILED_PRECONDITION`, `55006`), as PostgreSQL does not drop the database
  a connection is open on.
- A dropped namespace's data goes with it; its name is free, and a namespace
  created again under it starts empty.
- The SQL frontend takes the same statements in MySQL's word order:
  `CREATE NAMESPACE [IF NOT EXISTS] name`, `DROP NAMESPACE [IF EXISTS] name`,
  `SHOW NAMESPACES`.

Each namespace may set its own data-block compression:

```cypher
CREATE NAMESPACE archive WITH (compression: 'lz4', cold_compression: 'zstd:9', dictionaries: true)
ALTER NAMESPACE archive SET STORAGE (compression: 'zstd:3')   -- changes only what it names
```

- `compression` is the codec of the hot levels, `cold_compression` of the
  cold ones (the deployment's `cold_level_threshold` separates them): `none`,
  `lz4`, `zstd` (level 3) or `zstd:<level>`, `-128` to `22`. `dictionaries`
  switches the per-label zstd dictionaries for the namespace's eligible
  output.
- A setting the namespace does not set inherits the deployment's (the
  partition's override, else its hot or cold codec). `SHOW NAMESPACES`
  reports `compression`, `cold_compression` and `dictionaries`, null where
  the deployment's apply.
- A change applies to what the namespace writes next: each tree's next flush
  or compaction, on every member. Nothing is rewritten for it; existing
  tables read back with the codec they recorded, and compaction moves data
  to the new codec as it rewrites it.
- The SQL frontend takes the same `WITH (...)` and `ALTER NAMESPACE ... SET
  STORAGE (...)`.

<a id="access-control"></a>
#### GRANT / REVOKE / TRANSFER and roles ✅

Who may read, write and administer each namespace. Each statement is one
change to the deployment's grant catalog, made for the principal the session
acts for and decided where the change applies, so a change and the writes
around it are ordered by the log on every member.

A principal is named by two string literals, its subject and the trust scope
(issuer) it belongs to; both are taken exactly as they decode, case and
slashes included. A role is named by its name and its home namespace, which
qualifies it even when it gets rights on another namespace:

```cypher
GRANT writer ON NAMESPACE shared TO ROLE publisher IN NAMESPACE newsroom
GRANT reader ON NAMESPACE reports TO PRINCIPAL 'editor/1' IN 'https://id.example/team'
REVOKE writer ON NAMESPACE shared FROM ROLE publisher IN NAMESPACE newsroom
REVOKE ALL ON NAMESPACE a, b FROM PRINCIPAL 'p' IN 'https://id.example'
TRANSFER writer ON NAMESPACE a FROM PRINCIPAL 'p' IN 's' TO PRINCIPAL 'q' IN 's'

CREATE ROLE readers IN NAMESPACE newsroom [HELD BY PRINCIPAL 'p' IN 's']
CREATE ROLE coordinator IN NAMESPACE person
  EXCLUSIVE AMONG (PRINCIPAL 'm1' IN 's', PRINCIPAL 'm2' IN 's') HELD BY PRINCIPAL 'm1' IN 's'
ALTER ROLE coordinator IN NAMESPACE person SET ELIGIBLE (PRINCIPAL 'm2' IN 's')
DROP ROLE readers IN NAMESPACE newsroom
GRANT ROLE readers IN NAMESPACE newsroom TO PRINCIPAL 'p' IN 's'
REVOKE ROLE readers IN NAMESPACE newsroom FROM PRINCIPAL 'p' IN 's'
TRANSFER ROLE coordinator IN NAMESPACE person
  FROM PRINCIPAL 'm1' IN 's' TO PRINCIPAL 'm2' IN 's'

GRANT CREATE NAMESPACE TO PRINCIPAL 'p' IN 's'
GRANT admin ON DEPLOYMENT TO PRINCIPAL 'root' IN 's'
REVOKE CREATE NAMESPACE FROM PRINCIPAL 'p' IN 's'
REVOKE admin ON DEPLOYMENT FROM PRINCIPAL 'root' IN 's'
```

- Levels: `reader` reads; `writer` also creates, sets and deletes; `admin`
  also changes the schema and indexes, grants and revokes on the namespace,
  and drops it. Granting a level replaces the grantee's level there.
- `REVOKE <level>` removes the direct grant only while its stored level is
  still the one named where it applies: a grant an earlier change replaced
  with another level survives. `REVOKE ALL ON NAMESPACE a, b` removes the
  grantee's direct grants on every namespace named in one change, and needs
  admin on each of them; without admin on one, none is removed.
- `TRANSFER` moves a level or a role only while its source holds it there; of
  two concurrent transfers exactly one wins, and one whose condition no longer
  holds writes nothing.
- An exclusive role is held by exactly one principal of its eligible set,
  named with `HELD BY` when it is created; any principal of the set may
  transfer the role to itself. `ALTER ROLE ... SET ELIGIBLE` replaces the set
  (its home's admin only); a holder left out loses the role in the same
  change, and `SET ELIGIBLE ()` takes it from everyone. `GRANT ROLE` does not
  take `EXCLUSIVE AMONG`: the set is the role's, named and changed as above.
- `CREATE NAMESPACE` right lets its holder create namespaces and list them
  (`SHOW NAMESPACES`), becoming admin of each it creates; it gives no right
  on any other namespace. `admin ON DEPLOYMENT` reaches every namespace.
- The catalog statements (`CREATE`, `ALTER`, `DROP`, `SHOW NAMESPACES` and
  the access statements above) need only the right each names, not a right
  on the namespace the session works in: a principal holding only the right
  to create namespaces creates them, and one that is only in a role's
  eligible set takes the role. A principal with no role on a namespace is
  refused a change to it the same way whether it exists or not.
- Inside an explicit transaction these statements commit with its other
  writes, in one change at one timestamp: removing a principal from a role's
  eligible set and deleting the data only it could read happen together or
  not at all.
- A statement acting for a principal without the right the change needs is
  refused with `ACCESS_REFUSED` naming the principal and the level or
  deployment right it lacked; nothing changes, and in a transaction none of
  its other writes are applied either. The ACL words are not reserved:
  a property or variable called `role` or `admin` reads as before.

#### CREATE NODE TYPE / CREATE EDGE TYPE ✅ 🔷

CoordiNode extension. Declares a label or edge-type schema upfront so the engine knows the property contract (and, for `TEMPORAL` types, the bitemporal storage layout). Both forms accept an optional `TEMPORAL` modifier and an optional `WITH (...)` property declaration block.

```cypher
-- Non-temporal: point-in-time label, current MVCC-only semantics.
CREATE NODE TYPE User WITH (name: STRING NOT NULL, email: STRING)

-- Bitemporal: per-version storage keyed on valid_from, full AS OF
-- queries on both valid-time and system-time axes.
CREATE NODE TYPE Person TEMPORAL WITH (
  name:       STRING NOT NULL,
  valid_from: TIMESTAMP NOT NULL,
  valid_to:   TIMESTAMP
)

-- Edge counterpart: one stored version per valid_from.
CREATE EDGE TYPE WORKS_AT TEMPORAL WITH (
  role: STRING,
  valid_from: TIMESTAMP NOT NULL,
  valid_to:   TIMESTAMP
)

-- Edge identity: the declared property that, with the two endpoints,
-- identifies one edge, so one endpoint pair can hold several.
CREATE EDGE TYPE KNOWS WITH (
  context:   STRING NOT NULL,
  intensity: FLOAT
) DISCRIMINATED BY (context)

-- Identity and temporality are independent: a temporal type may name its
-- own discriminator, before or after WITH (...).
CREATE EDGE TYPE ASSERTS TEMPORAL DISCRIMINATED BY (assertion_key) WITH (
  assertion_key: STRING NOT NULL
)

-- An application's own binary identifier, kept byte for byte.
CREATE EDGE TYPE CITES WITH (
  fact_id: BINARY NOT NULL
) DISCRIMINATED BY (fact_id)
```

- `TEMPORAL` opts the type into bitemporal semantics. On `CREATE`, every instance must supply `valid_from`. The engine auto-populates `__ingestion_ts__` (HLC commit-ts, user-readable, immutable). See [Temporal Edges](./temporal-edges.md) for the full bitemporal model.
- `DISCRIMINATED BY (col)` names the property that, with the endpoints, identifies an edge. The column must be declared in `WITH (...)` as `NOT NULL` with type `INT`, `FLOAT`, `BOOL`, `TIMESTAMP`, `STRING`, `BINARY` or `BLOB`; anything else is refused when the type is created, and nothing is written. Two edges are the same edge exactly when their discriminator values are equal: `-0.0` and `0.0` are one value, `NaN` is not accepted, and a `BLOB` is compared by its whole value.
- A `BINARY` discriminator is any bytes, for example an application's own identifier. Two values are equal when they have the same length and the same bytes; the empty value is a value, not a missing one, and nothing is read into the bytes (eight of them are not a time, sixteen are not a UUID). Values are ordered as unsigned bytes, a prefix before what extends it. A value is stored whole, never shortened: the edge's stored key, which holds the type's name, the two endpoints and the value, takes at most 65535 bytes.
- `valid_from` and `valid_to` of a `TEMPORAL` type, when declared, are each a `TIMESTAMP` or an `INT` of Unix microseconds, whichever property identifies its edges. In a type that is not `TEMPORAL` they are ordinary properties.
- A `TEMPORAL` type that names no discriminator is identified by `valid_from`. The resolved discriminator is returned by the statement as `discriminator` and by the schema API.
- An edge type does not have to be declared: the first edge written with a type makes its name known, and any number of transactions can be the first at once without conflicting over it. Rolling that edge back can leave the name known; it stores nothing and does not stop the type from being declared.
- A type already in use can be declared when its stored edges fit the definition:

  ```cypher
  CREATE (:Person {name: 'Ann'})-[:LIKES {score: 5}]->(:Person {name: 'Bo'})
  CREATE EDGE TYPE LIKES WITH (score: INT)                       -- accepted
  CREATE EDGE TYPE LIKES                                         -- refused: already defined
  ```

  - The definition is refused, naming what does not fit, when it is `TEMPORAL` or `DISCRIMINATED BY` and any edge of the type is stored, even one without properties: those edges were stored without that identity. It is also refused when a stored value is not of the declared type, or when an edge lacks a `NOT NULL` property. A refusal changes neither the catalog nor the data. Edges already deleted do not count.
  - A write of that type committed at the same time is met by the declaration. Whichever commits second gives way: the declaration is checked against the edges the write added, and a transaction that wrote edges of the type before the definition was published is refused at its commit and can be run again under it.
  - Checking reads the stored edges of the type, so declaring over a large type takes time in proportion to them. A definition without property rules or an identity reads none.
- Every write of an edge is held to the properties its type declares, whichever statement makes it (`CREATE`, `MERGE`, `UPSERT`, `SET`, `REMOVE`, an edge moved to another node) and through every API:

  ```cypher
  CREATE EDGE TYPE RATED WITH (stars: INT NOT NULL)
  MATCH (a:Person {name: 'Ann'}), (b:Person {name: 'Bo'}) CREATE (a)-[:RATED]->(b)                          -- refused: no stars
  MATCH (a:Person {name: 'Ann'}), (b:Person {name: 'Bo'}) CREATE (a)-[:RATED {stars: 'five'}]->(b)          -- refused: not an INT
  MATCH (a:Person {name: 'Ann'}), (b:Person {name: 'Bo'}) CREATE (a)-[:RATED {stars: 5, note: 'ok'}]->(b)   -- accepted
  MATCH (:Person {name: 'Ann'})-[r:RATED]->() REMOVE r.stars                                                -- refused, the edge keeps it
  ```

  - A `NOT NULL` property has to be there and not be `NULL`; a value has to be of the declared type. Properties the type does not declare are accepted as they are.
  - What counts is what the transaction leaves: an edge created without a required property may get it from a later `SET` of the same transaction, or be deleted again. A transaction that leaves an edge breaking the definition is refused at its commit with a schema violation that names the edge and the property, and nothing it wrote is applied.
  - Only the edges the transaction wrote are checked. No other edge is read.
- What identifies an edge is fixed when the type is created; migration is "create new type, copy data, drop old".
- Edges of a type that is not `TEMPORAL` and names a discriminator are created, matched, changed and deleted one by one, whether the pattern names the type or ranges over every type:

  ```cypher
  MATCH (a:Doc {id: 1}), (b:Doc {id: 2})
  CREATE (a)-[:CITES {fact_id: $first, page: 3}]->(b), (a)-[:CITES {fact_id: $second}]->(b)

  MATCH (a:Doc {id: 1})-[r:CITES]->(b) RETURN r.fact_id, r.page       -- two rows
  MATCH (:Doc)-[r:CITES]->(:Doc) WHERE r.fact_id = $first SET r.page = 4
  MATCH (:Doc)-[r:CITES]->(:Doc) WHERE r.fact_id = $first DELETE r    -- the other edge stays
  ```

  - `CREATE` requires the discriminator, not null and of the declared type; without it the whole statement is refused. Creating an edge whose endpoints and discriminator are those of an existing one writes that edge anew, with the properties given, and adds no second one.
  - `SET` and `REMOVE` never change the discriminator: an assignment to it is refused, as a map containing it is, and `SET r = {...}` keeps it. To give an edge another value, delete it and create one.
  - The two nodes stay neighbors until the last edge between them is deleted. `DETACH DELETE` of a node deletes every edge it has.
  - A path tells such edges apart: two of them between one pair make two paths. Each element of `relationships(p)` has the value under `discriminator`; an edge of any other type has no such key.
  - `MERGE` and `UPSERT` of such an edge, and `CLONE NODE ... WITH EDGES`, `MERGE NODES`, `REDIRECT EDGES`, `DETACH DOCUMENT` and `ATTACH DOCUMENT` that would create or move one, are refused before they change anything.
- A `TEMPORAL` type that names its own discriminator can be declared, but its edges cannot be written or read yet: a statement naming the type is refused, and one ranging over every type has none of them to return.
- Non-temporal and temporal labels coexist in the same database out of the box — non-temporal pays zero per-node storage overhead.
- The `TEMPORAL` flag is immutable: re-`CREATE` of an existing label/type is rejected. Migration path is "create new type, copy data, drop old".
- Reserved engine-managed property names rejected at DDL time: `__ingestion_ts__`, `__src__`, `__tgt__`, `__type__`. `valid_from` and `valid_to` are user-supplied bitemporal axis fields (declarable, not reserved).
- Property types in `WITH (...)`: `STRING`, `INT`, `FLOAT`, `BOOL`, `TIMESTAMP`, `BLOB`, `MAP`, `GEO`, `BINARY`, `DOCUMENT`. Modifier `NOT NULL`.

**Temporal-node mutation semantics** (all routes through the close-current + open-new dance, see [Temporal Edges → Writing temporal nodes](./temporal-edges.md#writing-temporal-nodes)):

- `SET n.<flat>` / `SET n.<nested.path>` / `SET n += {...}` / `SET n = {...}` / `SET doc_push(...)` / `doc_pull` / `doc_add_to_set` / `doc_inc`: close+open. Multi-item SET in one clause = one new version, whichever names its rows bind the node by. A later row or clause of the statement that changes the version matched again changes the version already opened.
- `SET n.valid_to = …` — in-place close, no new version. `SET n.valid_from = …` — rejected.
- `REMOVE n.<flat>` / `REMOVE n.<nested.path>` / `REMOVE n:Label` — close+open with the property/label dropped. `REMOVE n.valid_from` / `REMOVE n.valid_to` — rejected.
- `DELETE n` — positive bitemporal tombstone (`__deleted__: true` at `valid_from = NOW`); current open version closed; history preserved.
- `DETACH DOCUMENT n.<path> AS (t:Target)-[:E]->(n)` — close+open on the source, property promoted to a new node (temporal-aware CREATE). `TRANSFER EDGES` on a temporal source: rejected.
- `ATTACH (s:Source)-[:E]->(t:Temp) INTO t.<path>` — close+open on the target. Temporal source on ATTACH: rejected.
- Reads (`MATCH (n:Temp)`, index lookups, traversal `MATCH (a)-[:E]->(b:Temp)`, pattern predicate `WHERE (a)-[:E]->(:Temp)`) see each node's state valid at the statement's `NOW`: at most one row per node, none for a deleted, ended or not-yet-valid node. `WHERE temporal_active_at(n, t)` reads the state at `t` instead. See [Temporal Edges → Reading temporal nodes](./temporal-edges.md#reading-temporal-nodes).
- B-tree indexes on temporal labels hold an entry per version; a `UNIQUE` constraint there holds a value to at most one node at each instant of valid time (half-open intervals, past and future included), checked on the state a transaction leaves. See [Temporal Edges](./temporal-edges.md).
- Not yet supported on temporal labels: `MERGE`, `UPSERT ON CREATE`, enumerating every version in one `MATCH`, the `AS OF VALID_TIME` clause.

#### Label kinds: type, implied and auxiliary labels ✅ 🔷

A node may carry several labels, but exactly one of them is its **type label**: its definition gives the node's schema, mode and placement. Which label is the type is decided by what each label is, not by the order a statement writes them in.

```cypher
CREATE NODE TYPE Thing WITH (title: STRING NOT NULL)
CREATE NODE TYPE Goal IMPLIES (Thing) WITH (title: STRING NOT NULL, due: TIMESTAMP)
CREATE LABEL Activity AUXILIARY

CREATE (:Activity:Goal {title: 'Ship'})   -- OK: type Goal, the node also gets :Thing
CREATE (:Extra:Goal {title: 'x'})         -- ERROR: two type labels (Extra is undeclared)
CREATE (:Activity)                        -- ERROR: no type label
CREATE (:Goal {title: 'x', note: 1})      -- ERROR: note is not in Goal's schema
```

- **Type label.** Any label declared with `CREATE NODE TYPE`, and any label used without a declaration (an undeclared label is a `FLEXIBLE` type label). A node carries exactly one; a node with none, or with two that do not imply each other, is refused.
- **Implied labels.** `IMPLIES (L, ...)` names the labels every node of the type carries with it, transitively. The node stores only its type and auxiliary labels; the implied ones follow from the type, and label scans and indexes find the node under each of them, so `MATCH (n:Thing)` finds every `Goal`. They do not count as a second type. Every property an implied label declares must be declared by the implying type with the same type, so the type's schema is the node's complete property list. A type cannot imply itself or an auxiliary label.
- **Auxiliary labels.** `CREATE LABEL <name> AUXILIARY` declares a label that only classifies (a scope, a role, a tag). It declares no properties, is not `TEMPORAL`, and is never a node's only label.
- The rule holds on every write that sets a node's labels or opens a new temporal version: `CREATE`, `MERGE`, `SET n:L`, `REMOVE n:L`, `MERGE NODES`.
- `SET` of another type label, or `REMOVE` of the type label, is refused: a node's type changes only through [RETYPE NODE](#retype-node--). A label the type implies cannot be removed. Auxiliary labels are added and removed freely.
- `labels(n)` returns the type label first, then the implied and auxiliary labels in name order.
- An index or a constraint declared on a label covers every node carrying it, whether the label is the node's type, implied by it or auxiliary: an index on `:Thing(title)` finds `Goal` nodes too, and a `UNIQUE` on `:Thing(title)` holds across `Thing` and `Goal`. A node joins a label's indexes when it gains the label and leaves them when it loses it. The constraints of every label a node carries hold together; the type's schema, mode, placement and expiry stay the type's alone, and a label's own property declarations, defaults and expiry are not inherited by the nodes that carry it implied. A node its type expires leaves the indexes of every label it carries.

```cypher
CREATE LABEL Policy AUXILIARY
CREATE CONSTRAINT policy_owner FOR (n:Policy) REQUIRE n.owner IS NOT NULL
CREATE INDEX thing_title ON :Thing(title)

CREATE (:Rule:Policy {name: 'a'})                -- ERROR: owner is required on :Policy
CREATE (:Rule:Policy {name: 'a', owner: 'ops'})  -- OK: Rule is an undeclared FLEXIBLE type
CREATE (:Goal {title: 'b'})
MATCH (n:Thing {title: 'b'}) RETURN n            -- finds the Goal through thing_title
```
- Whether a label is a type or auxiliary is fixed when the label is created: declaring a label auxiliary when stored nodes carry it as their type is refused. What a type implies changes with `ALTER NODE TYPE ... SET IMPLIES`, below; `CREATE NODE TYPE ... IMPLIES` over a label that already types stored nodes is refused, since those nodes would carry the new labels before the change reconciled them. The same holds for a name that other types implied before it was declared: its first `CREATE NODE TYPE ... IMPLIES` is refused while a stored node of such a type would come to carry a label through it. Declare it without `IMPLIES` and give it the implication with `ALTER NODE TYPE`, which covers those nodes. A declaration that brings no stored node a new label is accepted.
- A label is held to the types implying it, whether or not nodes of either exist: declaring an implied name for the first time, or changing the properties of an implied label, is refused while a type implying it (or about to, by a change still being proved) does not declare each of its properties with the same type. Change the type first, or both in one schema package, which puts the two in force together. A table some type implies cannot be dropped until no type implies it; a table created again under the name is another label, implied only by types that name it anew. Declarations of different types implying one label do not conflict with each other.
- The schema API carries the same declarations: `Label.kind` and `Label.implies`, and the `kind` and `implies` fields of `CreateLabelRequest` and of a `PublishSchema` label. A label whose `implies` differs from the one in force is changed as `ALTER NODE TYPE ... SET IMPLIES` changes it; a package changing several types' implications puts them in force together. While the change is proved, `LabelCandidate.implies` holds the implication it proposes.

#### ALTER NODE TYPE ... SET IMPLIES ✅ 🔷

Changes the labels a type implies, over the nodes already stored.

```cypher
ALTER NODE TYPE Task SET IMPLIES (Thing)   -- tasks become things
ALTER NODE TYPE Task SET IMPLIES ()        -- and stop being things
```

- The new implication is checked as a declaration is: every property of an implied label must be declared by the type with the same type, and the type can imply neither itself, an auxiliary label nor a label that implies it.
- The change is published as the type's candidate and proved over the stored nodes of the type and of every type implying it before it is put in force: a node breaking an explicit constraint of a label it would come to carry, a `UNIQUE` value it would share with another carrier of that label, or a vector that a vector index on that label cannot take (one of another dimension, for example), refuses the change and is named in the error. A refused change leaves the implication, the label scans, the indexes and the constraints as they were. Writes made while the change is proved are held to both the implication in force and the proposed one.
- Label scans, counts and B-tree indexes of the labels whose carriers move find exactly the nodes of the implication in force at each statement's snapshot, before, during and after the change: the stored nodes are reconciled in the background, without rewriting a node record, and the change takes effect in one commit. The statement answers with the implication in force and, while the proof runs past the statement wait, the operation proving it.
- Two changes overlap when, for some type and some label, both decide whether the type's nodes carry the label: making `Device` stop implying `Asset` and making `Asset` imply `Owner` do, since together they decide whether a `Device` is an `Owner`. A change overlapping one still being proved is refused at once, naming it: wait for the earlier one or cancel it. One overlapping a change already in force or cancelled waits, within the statement wait, until the indexes have taken that change in. Changes that only share labels neither of them affects, such as two types implying the same unchanged label, go on side by side. To change several types at once, publish them in one schema package, which is one change.
- The result row has `label`, `implies`, `changed` (`false` when the implication was already the one asked for) and `operation`.
- Change streams receive the change as one scope change per type whose implied labels it moves, delivered to subscribers of each label gained or lost and of the type itself, with no event per stored node; node events committed before the change keep the labels they were committed with.
- A full-text index on a label whose carriers the change moves answers each search with the implication in force at the search's snapshot, before, during and after the change, ranked as an index holding exactly those carriers. A vector index on such a label does the same: while the change is proved it keeps the nodes of both implications in one graph, and a search returns only nodes of its own, the others still leading the traversal on, so it finds as many nearest nodes as an index of exactly those carriers would hold. A search whose implication the index does not hold yet, such as one at a timestamp before the last change, ranks the stored nodes exactly instead.
- The change is put in force only once this member's full-text and vector indexes on the moved labels hold the new implication, so a search right after it is the index's own. A member that applied the change before its indexes followed it (a replica receiving it from the member that proved it) answers a full-text search of the new implication with `UNAVAILABLE` (reason `TEXT_INDEX_NOT_READY`, retryable) until they do, and a vector search under the index's `online_during_build` policy, as during a build: `"partial-recall"` answers with the nodes the index holds so far, never one the change removed, and a `VectorSearch` answered so reports the index as rebuilding with an `indexed_hlc` of 0, `"block"` waits up to the statement's `vector_build_wait`, `"offline"` refuses.
- One change moving the carriers of a label at a time: a second one is refused at once while the first is still being proved. Once the first has answered, the index entries it kept apart are folded into one scope again in the background, which waits for the commits still in flight below the change. A second change overlapping it waits for that fold by itself, within the statement wait (`index_build_statement_wait_secs`) that also covers its own proof, and is then made against the catalog as it stands; past the wait it is refused, saying the earlier change is not folded yet, having changed nothing. A change of other labels does not wait, and neither wait keeps other statements out. A change cancelled while it waits for the fold is not made; one cancelled while it is being proved stands, and its proof goes on.

#### CREATE INDEX / DROP INDEX ✅

B-tree index on a single property. Optional: `UNIQUE`, `SPARSE` (skip nulls), `WHERE` predicate (partial index).

```cypher
CREATE INDEX user_email ON :User(email)
CREATE UNIQUE INDEX user_handle ON :User(handle)
CREATE SPARSE INDEX article_deleted ON :Article(deleted_at)
CREATE INDEX active_users ON :User(name) WHERE n.active = true
DROP INDEX user_email
DROP CONSTRAINT user_handle   -- a unique index goes with its constraint
```

- **Where a lookup uses it.** An equality on the indexed property
  (`{email: $e}`, `WHERE n.email = k`) reads the index wherever it stands:
  at the top of a query, on the right of a join keyed by an earlier row
  (`MATCH (s:S) MATCH (u:User) WHERE u.email = s.owner`), and inside a
  subquery keyed by its outer row (`EXISTS { MATCH (u:User {email: a.owner}) }`,
  `COUNT { … }`, `COLLECT { … }`, a pattern comprehension). The key may come
  from the outer row, a `WITH` alias, or an enclosing join; the key must not
  read the matched node itself.
- **Entries commit with the data.** An index entry is written by the same
  transaction as the node it indexes: a failed or rolled-back statement leaves
  none, a crash keeps both or neither, and every replica holds the same
  entries. A member that takes over as leader enforces the same unique
  indexes.
- **Unique.** A write that gives a unique index's value a second node fails
  with `unique constraint violated`, naming the node that holds the value
  (gRPC `ALREADY_EXISTS` with reason `DUPLICATE_KEY`; SQLSTATE `23505` over the
  PostgreSQL wire). Two concurrent writers of one value: exactly one commits.
  A node without the property holds NULL, and NULL is a value, so a unique
  index allows one such node; declare it `SPARSE` to skip them.
- **A unique index is a constraint.** `CREATE UNIQUE INDEX name ...` creates
  the uniqueness constraint `name`, owning the index of the same name, as
  `CREATE CONSTRAINT name ... IS UNIQUE` does, keeping the `SPARSE` and
  maintenance options the statement states. It is listed with the other
  constraints, a `CREATE CONSTRAINT ... IF NOT EXISTS` over the same property
  finds it instead of building a second index, `DROP INDEX` refuses it and
  `DROP CONSTRAINT` removes both. A partial unique index (`WHERE`) is the
  uniqueness among the nodes its predicate admits: the constraint carries the
  predicate as its scope (listed in the `scope` column, gRPC
  `Constraint.scope`), only nodes in scope are compared, and a uniqueness over
  every node of the label is a different constraint. The predicate is one of
  `n.prop = <string | integer | boolean literal>` or `n.prop IS NOT NULL`;
  any other `WHERE` is refused, never widened to every node.
- **Building.** `CREATE INDEX` publishes the index and admits its build in one
  commit, then waits for the build, which indexes the nodes already stored,
  and returns once the index is ready. The answer waits for one journal sync
  covering the publication and the build's bookkeeping, so a power cut after
  `CREATE INDEX` returns cannot take the index back to building; a read at a
  timestamp before the index was published does not use it. The build runs
  on the engine, not on the statement: a client that times out or disconnects leaves it running, a
  restart resumes it, and after a change of leader the new leader resumes it.
  Writes made meanwhile maintain the index themselves. The build first waits
  for transactions opened before the index existed to end, then indexes the
  stored nodes a page at a time; a page that read a node a writer changed is
  read again.
- **Unique values while building.** A unique index protects its values from
  the commit that publishes it, before the build reaches the stored nodes. A
  write taking a value that a stored node holds fails with `unique constraint
  violated`, naming that node, even though the build has not indexed it yet.
  To tell, the commit reads the stored nodes the build has not reached; when
  that would read more than `index_build_unique_read_limit` nodes, the write
  fails with `unique index ... is still being built` instead (gRPC
  `UNAVAILABLE` with reason `UNIQUENESS_UNRESOLVED`, SQLSTATE `53000`): the
  value may well be free, and the same write succeeds once the build is done.
  The limit bounds what one commit reads per index, however many values it
  takes. Which nodes the build has reached is known to the member running it;
  after a change of leader the read starts from the first node again until
  the resumed build covers them, so on a large label writes of new values can
  be refused as unresolved for that while.
  A transaction that wrote to the label before a partial unique index existed
  is refused at its commit and retried under the new index.
- **Values an index cannot hold.** An entry's key holds the indexed
  values, escaped (each zero byte takes two bytes), with the index and the
  node it belongs to, and is at most 65535 bytes long; the lists among the
  values of a node make one entry per combination of their elements, at
  most 4194304 per node and index. A write that would give an index an
  entry past either limit fails before anything of it is written, with gRPC
  `INVALID_ARGUMENT`, reason `INDEX_ENTRY_REFUSED` and metadata
  `key_length` (the entry's length) or `fan_out` (the limit);
  `DatabaseError::IndexEntry` in the embedded API. A `CREATE INDEX`, a
  constraint's index or an `ALTER NODE TYPE ... SET IMPLIES` that would place
  such a stored value fails the same way and leaves the stored nodes, and
  what the type implies, as they were; the build or certification record
  keeps the refusal. The same limits apply on every member. A value no index
  reads is not bound by them.
- **An entry found wrong.** A lookup checks every node its index names
  against that node's record. An entry naming a node that does not hold the
  value shows the index wrong: the lookup answers from the records of the
  label instead, exactly as the index should have, and a check of the index
  starts in the background and repairs it. The answer from the records runs
  within the statement's memory limit, deadline and cancellation like every
  other read, so it is the exact answer or one of those stops, never a
  partial result. Every operator a statement can place over a lookup counts
  its work and memory; one that cannot (an extension operator) is refused
  before the records are read, with gRPC `UNAVAILABLE`, reason
  `INDEX_UNRESOLVED` (metadata `label`, `property`, `operator`) and retry
  advice: the same statement succeeds once the check has repaired the index.
  A write to the node the repair is fixing, committing while the repair does,
  is refused as a write conflict and succeeds when retried.
- **Build failure and cancellation.** `CREATE UNIQUE INDEX` over data that
  already has a duplicate fails and leaves no index. A build of a new index
  that fails or is cancelled withdraws the index (and the constraint owning
  it); a rebuild of an existing one keeps it, marked failed. `DROP INDEX`
  during a build ends the build without writing more entries. How many
  builds run at once and how long a build waits for older transactions are
  server settings (`index_build_max_running`,
  `index_build_older_transactions_wait_secs`).
- **Builds are operations.** A build belongs to the engine, not to the
  statement that admitted it. `CREATE INDEX`, `CREATE UNIQUE INDEX` and
  `CREATE CONSTRAINT` return its `operation` and wait for it up to
  `index_build_statement_wait_secs` (60 by default). Nobody else waits with
  them: other statements, schema changes included, run meanwhile. A statement
  that outwaits it returns with the build still running: the index
  `BUILDING`, a uniqueness or key constraint `VALIDATING` and already
  enforced on every write. The build goes on, and its outcome makes the
  constraint `ACTIVE` or withdraws it. A statement cancelled during the wait,
  or out of its own time before the wait ends, fails with `CANCELLED` or
  `DEADLINE_EXCEEDED`; the index or the constraint it created stands and the
  build goes on, listed by `db.indexBuilds()`. `CREATE CONSTRAINT ... IF NOT EXISTS` while the constraint
  validates (as after a lost reply) returns the same constraint and
  operation, admitting no second build. The operation is inspected, awaited
  and cancelled with procedures:

  ```cypher
  CALL db.indexBuilds()                  // every build
  CALL db.indexBuild(operation, waitMs)  // one build, after waiting up to waitMs
  CALL db.cancelIndexBuild(operation)    // cancel; an outcome already reached stays
  ```

  Each build row has `operation`, `index`, `label`, `state` (`ACCEPTED`,
  `RUNNING`, `PUBLISHED`, `FAILED`, `CANCELLED`), `phase`
  (`AWAITING_SEAT`, `AWAITING_OLDER_TRANSACTIONS`, `INDEXING` while running
  on this member), `indexed` and `failure`. The build of a vector index
  declared without `dimensions`, which finds out the dimension of the stored
  vectors, is listed too. Waiting cancels nothing.
  A call out of its statement's own time fails with
  `DEADLINE_EXCEEDED`, the build going on. The
  embedded API has the same calls (`Database::index_build_status`,
  `Database::index_build`, `Database::cancel_index_build`), and gRPC has
  `SchemaService.ListIndexBuilds`, `GetIndexBuild` and `CancelIndexBuild`; a
  `CreateConstraint` names its own wait in `wait`.
- **Repairing duplicates while building.** Without a clause, a unique build
  over stored duplicates fails. `ON DUPLICATE RENAME p` lets the build end
  each duplicate it meets by appending `_` and eight random base-36 characters
  to the string property `p` of the holder it reaches second:

  ```cypher
  CREATE UNIQUE INDEX user_email ON :User(email) ON DUPLICATE RENAME email
  CREATE CONSTRAINT user_email FOR (u:User) REQUIRE u.email IS UNIQUE
    ON DUPLICATE RENAME u.email
  ```

  `p` must be one of the properties the uniqueness covers, and a string:
  a property declared with another type, a computed one, a temporal label
  (its versions keep every value they held) and a COLUMNAR table are refused
  before anything is created. Each repair is an ordinary write of that node
  (every index, constraint and change stream sees it), conditioned on the
  node still holding the old value, committed on its own and visible at
  once. A suffix another node holds is redrawn. A repair that committed
  stays whatever the build's outcome: cancelling or failing the build undoes
  none. A duplicate value that is not a string fails the build. The clause
  belongs to the build: once the index is ready, a duplicate write is refused
  as always. `CALL db.indexBuildRepairs(operation)` lists the repairs (node,
  property, `oldValue`, `newValue`), and `db.indexBuild` reports
  `renameProperty` and how many were `repaired`; the embedded API has
  `Database::index_build_repairs` and `ConstraintDeclaration::on_duplicate_rename`,
  gRPC `CreateConstraint.on_duplicate_rename` and `ListIndexBuildRepairs`.
- **Member-local indexes.** A full-text index and a vector index are built by
  every member from the data it holds; their definitions replicate, their
  readiness is each member's own. A full-text index's backfill runs on the
  same engine builds as the others. A full-text search never answers from an
  older state of its index than the index's last write: while the member has
  not brought the index in line with that write, or cannot tell whether it
  landed, the search is refused with gRPC `UNAVAILABLE`, reason
  `TEXT_INDEX_NOT_READY` (metadata `label`, `property`) and retry advice
  (`DatabaseError::TextIndexNotReady` in the embedded API). A write whose
  outcome on the index is unknown keeps it refused until the index is opened
  again, as a restart of the member does.
- **Lists.** A list value is indexed by each element, so a unique index keeps
  an element to one node. An equality on the property still means the whole
  value: `n.tags = 'x'` does not match a node whose `tags` is `['x', 'y']`.
- **Values with no key.** A map, a vector or `NaN` is not indexed; an
  equality on such a value is answered by scanning the label. An equality
  with `NULL` matches nothing, as everywhere in Cypher.

**Maintenance profile.** How a write carries its index changes to the log
that replication and crash recovery read. Both profiles hold the same entries
and answer the same queries; they differ in what the log records.

| Profile | The log records | Suits |
|---------|-----------------|-------|
| `RESOLVED` (default) | the index entries themselves | members that should apply entries without reading the record |
| `DERIVED` | the index change and its exact inputs; every member derives the entries when it applies the write | smaller log entries, wide or many indexes |

```cypher
CREATE INDEX user_email ON :User(email) OPTIONS { maintenance: 'derived' }
ALTER INDEX user_email SET MAINTENANCE RESOLVED   -- or DERIVED, or INHERIT
ALTER NAMESPACE SET INDEX MAINTENANCE DERIVED     -- default for new indexes
```

- An index without `OPTIONS { maintenance: ... }` takes the namespace
  default when it is created and keeps it: changing the default later does
  not move existing indexes. `ALTER INDEX ... SET MAINTENANCE INHERIT` binds
  an index to the current default.
- `ALTER INDEX` changes the profile under a new maintenance epoch without
  rewriting any entry. A transaction that staged index changes under the
  previous epoch is refused at commit as a write conflict (retryable, like
  any conflict), and succeeds when retried; a single statement outside a
  transaction is retried by the engine itself. The same holds for a write
  that meets a build publishing, a rebuild or a drop of an index it writes.
  Only a built B-tree index can be altered.
- `CREATE INDEX` and `ALTER INDEX` return `maintenance` (`RESOLVED` or
  `DERIVED`), `maintenance_source` (`OVERRIDE`, or `NAMESPACE@<revision>`
  for an index bound to the namespace default) and `maintenance_epoch`;
  `ALTER INDEX` also returns `previous_epoch`. `ALTER NAMESPACE` returns
  `index_maintenance_default` and its `revision`.
- A `DERIVED` index enforces uniqueness, reads its own writes inside a
  transaction and rolls back with it exactly as a `RESOLVED` one does. Its
  entries are not change events: a change stream carries the node writes
  they follow.
- A transaction whose `DERIVED` index changes exceed 4,194,304 entries is
  refused at commit; nothing is written.
- An unknown option, or a profile other than `resolved` / `derived`, is
  refused.

#### REINDEX and index checks ✅

A B-tree index is derived from the records it covers. The engine checks it
against them and repairs it; `REINDEX` rebuilds it outright.

```cypher
REINDEX user_email                         -- rebuild into a fresh generation
REINDEX user_email ON :User                -- the same, refused if not on :User

CALL db.checkIndex('user_email')           -- check against the records, by name
CALL db.checkIndex(12)                     --   ... or by index id
CALL db.indexChecks()                      -- every generation's integrity
CALL db.indexCheck(operation, waitMs)      -- one check, after waiting up to waitMs
CALL db.cancelIndexCheck(operation)        -- stop a check; its repairs stay
CALL db.reindex('user_email', waitMs)      -- REINDEX as a procedure, by name or id
```

`db.reindex` starts one rebuild for each row it is called for and waits for it
up to `waitMs`, as `db.indexBuild` does. A rebuild it started goes on whatever
ends the wait. `db.indexCheck` waits the same way: a call out of its
statement's own time fails with `DEADLINE_EXCEEDED`, a cancelled one with
`CANCELLED`, and the check goes on.

- **What a check does.** It reads every record of the label for the entries
  its values give it (each list element, each version of a temporal node,
  the sparse and partial rules), then every entry for a record holding its
  value. Each disagreement is repaired while the record and the entry are
  still as the check read them and the index still serves from the checked
  generation, so a write, a drop or a rebuild arriving meanwhile wins. A pass
  that finds nothing marks the generation `VERIFIED`. More disagreements
  than `index_check_max_repairs`, or a third pass still finding some,
  rebuild the index instead (`rebuiltInto` names the new generation).
- **What starts one.** A read or a write that meets an entry its record does
  not back marks the generation `SUSPECT` and starts a check at once; every
  B-tree index is also checked every `index_check_interval_secs`. A missing
  entry gives no sign on any read, so only a check finds it. The member that
  takes writes runs checks.
- **While an index is suspect** its lookups answer from the records, so a
  query never returns a wrong or short result for a damaged entry, and a
  value taken in a unique index is proved free from the records when the
  write commits: the real holder is reported as the duplicate, and a proof
  that would read more than `index_build_unique_read_limit` records is
  refused as unresolved, to be retried. An entry naming a node that does not
  hold its value never makes the value free nor counts as a duplicate.
- **Each member's own copy.** Every member keeps its own copy of an index,
  and a finding is about that copy. A member uses a copy as evidence only
  after it has durably recorded that the copy is in use; it does this once
  per copy per run, and lookups after that write nothing. A clean stop
  clears these records. A member that stops without one (a crash, a kill,
  a power loss) may have found damage it never recorded, so when it opens
  again every copy it was using answers from the records until a check
  verifies it. Copies it was not using serve at once. A member that takes no
  writes checks its own copy against its own records and writes nothing
  shared. A copy that agrees serves again. A copy damaged on that member
  alone is replaced from a peer's copy of the same generation. If the peer
  sends the proof it keeps of its own copy, the replacement serves at once;
  otherwise it is checked before it serves. A standalone member answers from its records until
  its copy is checked or rebuilt. These records are written even when the
  disk is below its free-space reserve. A member that cannot write one keeps
  the copy out of use and answers from its records. `CALL db.indexCopies()`
  shows the state of each copy on the member that runs it.
- **Copies a member receives.** A checksum proves the bytes of a snapshot
  and its log position proves the entries applied, but neither proves an
  index. A member keeps the proof of each copy that a check or a completed
  build verified. A snapshot carries those proofs for the copies it holds,
  minus any copy the sender found wrong, including after the snapshot was
  taken. The receiver uses a proved copy at once and checks every other
  copy, an empty index's too, before using it. A copy of the index
  partition taken from a peer, and a restore from a backup, carry no proofs,
  so every copy they bring is checked first.
- **Records breaking a unique index.** Two records holding one value cannot
  be represented by any entry: a check reports them (`conflicts`), changes
  neither, and the generation stays `SUSPECT` until the records are fixed.
- `REINDEX` returns like `CREATE INDEX`: `state` (`READY`, or `BUILDING` when
  the statement's wait ran out), `operation` (the build, which
  `db.indexBuild` inspects) and `nodes_indexed`. Writers maintain the new
  generation at once; a constraint the index enforces stays enforced.
- `db.indexChecks()` and `db.indexCheck` return `operation` (the generation
  checked), `indexId`, `integrity` (`UNCHECKED`, `SUSPECT`, `VERIFIED`),
  `state`, `passes`, `checked`, `mismatches`, `repaired`, `conflicts`,
  `rebuiltInto` and `failure`. A string argument names an index, an integer
  is its id.
- Over gRPC the same operations are `SchemaService.CheckIndex`,
  `ListIndexChecks`, `GetIndexCheck`, `CancelIndexCheck` and `Reindex`,
  selecting an index by `index_id` or `index_name`. A missing index or
  check answers `NOT_FOUND`; an index that is not a ready B-tree index
  answers `FAILED_PRECONDITION`; a member that takes no writes refuses
  `CheckIndex` as not the leader.

#### CREATE CONSTRAINT / DROP CONSTRAINT ✅

Named constraints on the nodes of a label.

```cypher
CREATE CONSTRAINT user_email FOR (u:User) REQUIRE u.email IS UNIQUE
CREATE CONSTRAINT FOR (u:User) REQUIRE u.email IS NOT NULL
CREATE CONSTRAINT person_key FOR (p:Person) REQUIRE (p.first, p.last) IS NODE KEY
CREATE CONSTRAINT item_qty FOR (i:Item) REQUIRE i.qty IS :: INTEGER
CREATE CONSTRAINT item_name IF NOT EXISTS FOR (i:Item) REQUIRE i.name IS TYPED STRING
DROP CONSTRAINT user_email
DROP CONSTRAINT user_email IF EXISTS
```

| Requirement | Properties | A node breaks it when |
|-------------|------------|-----------------------|
| `IS UNIQUE` | one or more | another node of the label holds the same values; a node missing any of them is not constrained |
| `IS NOT NULL` | one | the property is missing or null |
| `IS NODE KEY` | one or more | any property is missing or null, or another node holds the same values |
| `IS :: <type>` / `IS TYPED <type>` | one | the property holds a value of another type; a missing property is allowed |

Type names: `INTEGER` / `INT` / `BIGINT`, `FLOAT`, `STRING`, `BOOLEAN`,
`TIMESTAMP`, `BLOB`, `BINARY`, `POINT` / `GEO`, `MAP`, `DOCUMENT`. A value
must have exactly that type: a float is not an `INTEGER`.

- **Every write path.** `CREATE`, `MERGE`, `SET`, `REMOVE`, `SET n = {...}`,
  nested-path `SET n.a.b = ...`, `MERGE NODES`, document operations, SQL and
  the gRPC write services are held to the same constraints, in every schema
  mode (`STRICT`, `VALIDATED`, `FLEXIBLE`) and on properties the schema never
  declared. Every version of a temporal node is held to them.
- **Judged at commit.** A node is checked as the transaction leaves it, not
  at each step of building it: `CREATE (u:User) SET u.email = $e` passes a
  `NOT NULL` on `email`, and so does an interactive transaction that creates
  the node in one statement and sets the property in a later one. A node
  still breaking a constraint when the transaction commits fails the commit,
  and nothing of the transaction is written.
- **Violations.** A missing, null or mistyped value fails the statement with
  `constraint ... violated`, naming the constraint, the label, the property
  and the node; nothing of the statement is written (gRPC
  `FAILED_PRECONDITION` with reason `CONSTRAINT_VIOLATION` and metadata
  `constraint`, `kind`, `label`, `property`, `element_id`; SQLSTATE `23502`,
  or `23514` for a type, over the PostgreSQL wire). A second holder of a
  unique or key value fails as a unique index does: `unique constraint
  violated`, gRPC `DUPLICATE_KEY`, SQLSTATE `23505`.
- **Creating over stored data.** A stored node that breaks the constraint
  fails the statement, naming that node, and the constraint is removed. A
  transaction that wrote a node of the label before the constraint existed
  is waited for when it is already committing, and refused at commit
  otherwise; retried, it runs under the constraint.
- **Index.** A `UNIQUE` or `NODE KEY` constraint owns a unique index with the
  constraint's name. It answers lookups like any index; `DROP INDEX` refuses
  it, `DROP CONSTRAINT` removes it together with the constraint.
- **Validating.** A constraint is published as validating, and enforced on
  every write from then on, while the stored nodes are checked in the
  background: a `UNIQUE` or `NODE KEY` constraint by building its index, a
  presence or type constraint by one pass over the nodes of the label.
  Writes to the label are not held back meanwhile. It becomes active when
  the check finishes; the statement waits for that up to the statement
  wait, and past it returns the constraint validating, with its
  `operation` to wait for or cancel. Stored data that breaks it removes
  it (with its index), and a statement still waiting fails. A check cut
  short (the server stopped mid-way) is finished when the database next
  opens, on the leader in a cluster: the constraint becomes active, or, if
  the stored data breaks it, it is removed and the event is logged. While
  a validation is in progress, `CREATE CONSTRAINT ... IF NOT EXISTS`
  naming it fails saying the validation did not finish, and so does
  another constraint on the same label while a presence or type check of
  it is running.
- **Names.** Constraint and index names share one namespace across all
  labels. A constraint created without a name is named
  `<Label>_<properties>_<unique|not_null|node_key|type>`. `IF NOT EXISTS`
  makes the statement a no-op (`created` is `false`) when the constraint
  asked for exists: one of that name with the same requirement on the same
  properties of the same label, or, under another name, one with the same
  requirement. A name holding a different constraint is a conflict, not a
  no-op: gRPC `FAILED_PRECONDITION`, reason `CATALOG_OBJECT_DIFFERS`.
  `DROP CONSTRAINT ... IF EXISTS` returns `dropped: false` for a missing
  constraint; without it, a missing one fails.
- **Results.** `CREATE CONSTRAINT` returns `constraint`, `label`,
  `properties`, `kind`, `created` and `operation` (null once active), plus
  `nodes_indexed` for a unique or key constraint. `DROP CONSTRAINT` returns the same columns with `dropped`.
- **Fits the definition.** A constraint that could never hold under the
  label's definition is refused: a type other than the property's declared
  type, a property that is computed, or a presence requirement on a property
  a `STRICT` label does not declare. Changing a definition later (its mode,
  or its properties through the schema API) is refused the same way while a
  constraint it would break exists.
- **Refusals.** A name already taken fails with gRPC `ALREADY_EXISTS`, reason
  `CATALOG_OBJECT_EXISTS` (SQLSTATE `42710`); a missing constraint with
  `NOT_FOUND`, reason `CATALOG_OBJECT_NOT_FOUND` (SQLSTATE `42704`); a
  constraint the definition contradicts, or one still validating, with
  `FAILED_PRECONDITION`, reason `CATALOG_CHANGE_REFUSED` (SQLSTATE `55000`).
  The metadata of the first two carries `object` and `name`.
- **Usable once answered.** A schema statement that reports its definition in
  force answers once the next statement can use it. An earlier write still
  committing in the namespace is waited out within the statement's deadline;
  one that runs out there fails with `DEADLINE_EXCEEDED`, and the definition
  stands.
- **Schema API.** `coordinode.v2.graph.SchemaService` creates, drops and lists
  the same constraints (`CreateConstraint`, `DropConstraint`,
  `ListConstraints`, or `/v2/graph/schema/constraints` over REST); each one
  reports its state and the index it owns. A label definition there carries no
  uniqueness: a unique property is a constraint. `PublishSchema` declares
  labels, edge types and constraints together in one catalog change and
  answers with each object's readiness and a causal receipt; its
  `ready_wait` waits a bounded time for the work putting them in force, and
  `AwaitSchema` follows work left running from any connection (see
  [Embedded: declaring the schema](../guide/embedded#declaring-the-schema)
  for the semantics, which are the same).
- A `COLUMNAR` table cannot take a constraint: constraints are enforced on
  node records, and its rows are stored apart from them. A table that has a
  constraint cannot be dropped until its constraints are.

#### CREATE VECTOR INDEX / DROP VECTOR INDEX ✅

HNSW approximate nearest-neighbor index.

```cypher
CREATE VECTOR INDEX product_emb ON :Product(embedding)
  OPTIONS { m: 16, ef_construction: 200, metric: "cosine", dimensions: 384 }
DROP VECTOR INDEX product_emb
```

Supported metrics: `cosine` (default), `euclidean`, `dot`.

`DROP` stops a build still filling the index; it does not wait for the build
to finish. Inside a transaction, `DROP VECTOR INDEX` and `DROP TEXT INDEX`
take effect with its `COMMIT`: until then the index serves and its build goes
on. After a `ROLLBACK`, or a commit that is refused, the index stays.

#### CREATE TEXT INDEX / DROP TEXT INDEX ✅

Full-text BM25 index using tantivy. Single-property or multi-property.

```cypher
-- Simple syntax
CREATE TEXT INDEX doc_body ON :Document(body) LANGUAGE "english"

-- Multi-property with per-field analyzers
CREATE TEXT INDEX article_idx ON :Article {
  title:   { analyzer: "english" },
  body:    { analyzer: "auto_detect" },
  summary: { analyzer: "english" }
} DEFAULT LANGUAGE "english" LANGUAGE OVERRIDE "lang_field"

DROP TEXT INDEX doc_body
```

The statement returns once this member has indexed the stored texts. A call
whose deadline passes, or that is cancelled, before then ends with that error;
the index it published stays, and its build goes on.

`LANGUAGE OVERRIDE` declares the property a node names the language of its
`auto_detect` texts by, `_language` by default. See
[which language a text is read in](./extensions#supported-languages).

Supported language values: `english`, `russian`, `french`, `german`, `spanish`, `chinese_jieba`, `japanese_lindera`, `none`, and [30+ more](./extensions#supported-languages).

#### CREATE ENCRYPTED INDEX / DROP ENCRYPTED INDEX ✅

Searchable symmetric encryption (SSE) index. Clients query via HMAC tokens without exposing plaintext.

```cypher
CREATE ENCRYPTED INDEX patient_ssn ON :Patient(ssn)
DROP ENCRYPTED INDEX patient_ssn
```

#### CREATE / DROP / SHOW / ALTER TRIGGER ✅ 🔷

CoordiNode extension. First-class trigger DDL — definitions live in the
schema partition, replicate via Raft, and survive backups. Replaces Neo4j
APOC triggers (which break in clusters) with cluster-safe native semantics.

```cypher
-- Audit log every User mutation, retry transient errors, dead-letter on exhaustion
CREATE TRIGGER audit
  ON :User CREATE | UPDATE | DELETE
  AFTER COMMIT
  EXECUTE
    CREATE (e:AuditEntry {action: $event, ts: datetime()})
  ON ERROR RETRY 3 WITH BACKOFF 1000

-- Validation trigger — aborts the originating transaction if it errors
CREATE TRIGGER validate_email
  ON :User CREATE | UPDATE
  BEFORE COMMIT
  EXECUTE
    MATCH (u:User {id: $after.id}) SET u.valid = true
  ON ERROR PROPAGATE
  CASCADE_LIMIT 3

SHOW TRIGGERS
ALTER TRIGGER audit DISABLE
ALTER TRIGGER audit ENABLE
ALTER TRIGGER audit SET EXECUTE CREATE (e:NewAuditEntry)
ALTER TRIGGER audit SET ON ERROR DEAD_LETTER
DROP TRIGGER audit
```

| Clause / option | Effect |
|-----------------|--------|
| `ON :Label` | Fire on node mutations of the given label |
| `ON [:EdgeType]` | Fire on edge mutations of the given type |
| `CREATE \| UPDATE \| DELETE` | Event filter — any subset, joined by `\|` |
| `BEFORE COMMIT` | Synchronous on Raft leader; failure can abort the transaction |
| `AFTER COMMIT` | Asynchronous; dispatched on the Raft leader from a durable queue after the commit |
| `EXECUTE <clauses>` | Cypher body (single or multi-clause); re-parsed on firing |
| `CASCADE_LIMIT n` | Per-trigger override of L1 cascade depth (default 10) |
| `CASCADE_FANOUT n` | Per-trigger override of L2 unique-trigger fanout (default 100) |
| `MAXDEPTH n` | Deprecated alias for `CASCADE_LIMIT n` |
| `ON ERROR PROPAGATE` | Error aborts the transaction (BEFORE) or dead-letters (AFTER) |
| `ON ERROR RETRY n [WITH BACKOFF ms]` | Durable retry queue, exponential backoff |
| `ON ERROR DEAD_LETTER` | First failure lands in `trigger_failures` partition |

Cycle protection layers:
- **L1** cascade depth — cumulative across all triggers in one mutation root
- **L2** unique-trigger fanout — per-trigger fire count within one root
- **L3** static cycle detection at DDL time *(planned)*
- **L4** auto-disable circuit breaker *(planned)*

#### ALTER LABEL ✅

Change the schema mode of a label.

```cypher
ALTER LABEL Config SET SCHEMA FLEXIBLE
ALTER LABEL User   SET SCHEMA STRICT
ALTER LABEL Event  SET SCHEMA VALIDATED
```

| Mode | Behavior |
|------|----------|
| `STRICT` | Only declared properties, all interned. Rejects unknown properties |
| `VALIDATED` | Declared properties interned; unknown properties stored in overflow map |
| `FLEXIBLE` | All properties accepted, all interned. No schema enforcement |

The new mode governs the nodes already stored, not only later writes. Every
node whose primary (first) label is the altered one is checked against the new
mode when the statement commits; if one breaks it, the statement fails, names
the node and the property, and the label keeps its previous mode. Fix or move
the offending nodes, then alter again. The same check applies to a schema
published through the typed schema API (for example a property declared
`NOT NULL` that a stored node lacks).

A write is validated against the schema it read. A transaction that wrote
nodes of a label under one mode and commits after the label's schema changed
is refused and can be retried under the new mode; a transaction that only
read the label is unaffected.

#### ALTER LABEL ... SET history.layout ✅ 🔷

Change how the history of a `TEMPORAL` node type is stored. Every commit
that writes a version of a temporal node keeps what it asserted in the type's
history, which answers `AS OF TIMESTAMP` reads and keeps corrections apart
from what they corrected. The layout decides how that history lies on disk:

```cypher
ALTER LABEL Person SET history.layout = 'entity'   -- the default
ALTER LABEL Person SET history.layout = 'time'
ALTER LABEL Person SET history.layout = 'both'
```

| Layout | How the history lies | Suits |
|--------|----------------------|-------|
| `entity` | One node's history together: each commit's states of a node in compact blocks, later states stored as changes from earlier ones | Reading one node's history or its state at a past time; the smallest history |
| `time` | Each state stored whole on its own, ordered by when it becomes valid | Reading many nodes over one stretch of valid time |
| `both` | `entity`, plus an index ordered by valid time | Both kinds of reads, for the space of the index |

The layout changes storage only: every query returns the same rows before,
during and after the change, at every valid instant and every `AS OF`
timestamp. The new layout is published first, so every write from then on
uses it; the statement then moves the stored history in batches of nodes, each
its own commit, while reads and writes go on. It returns `label`,
`history_layout`, `version` (the schema revision) and `moved`, the number of
stored states it moved. A statement stopped partway leaves a history that
still reads the same; running it again completes the move and moves only what
is left. Running it with the layout already in force moves nothing.

The history of one node is held in memory while it moves, within the
statement's `query_memory_limit`; a batch ends early rather than exceed it, and
its memory is free for the next. A node whose history does not fit stops the
statement with `EXCEEDS_MEMORY_BUDGET`: the batches before it stay moved, and
the statement repeated with a higher limit moves the rest.

Only a `TEMPORAL` node type has a history layout: a label without a
definition, a type that is not temporal and a layout of another name are
refused. A new type starts in `entity`; to start it in another layout, run the
statement right after `CREATE NODE TYPE`, before any node is written. A JSON
backup carries the layout with the type's schema.

---

### Time-Travel Clause

#### AS OF TIMESTAMP 🔷

Read data as it was at a specific timestamp (microsecond precision). Retention window: 5 minutes by default (`retention_window_secs`).

```cypher
MATCH (u:User {id: 42})
RETURN u.name, u.balance
AS OF TIMESTAMP '2026-03-15T10:00:00Z'
```

The bound is inclusive: `AS OF TIMESTAMP T` sees every transaction with `commit_ts <= T` and nothing committed later. Every mutation of a transaction is applied at its single commit timestamp, so a read never observes a partially applied transaction. The `commit_ts` returned by an interactive transaction's commit receipt (embedded `CommitReceipt`, session `Committed`) is therefore the exact anchor for its own write: `AS OF TIMESTAMP <commit_ts>` sees it, `<commit_ts> - 1` does not. An integer literal is the raw HLC value in microseconds. A string literal must be an RFC 3339 timestamp with a zone offset (`'2026-03-15T10:00:00Z'`, `'2026-03-15T13:00:00+03:00'`), with `T`, `t` or a space between date and time; anything else, an RFC 9557 zone name after the offset included, is refused. A time before the Unix epoch, in any form, is refused; a time the store's clock has not reached yet is refused as not ready, never answered with the current state.

Vector and full-text searches answer a time-travel query as the snapshot does: the nodes written after the timestamp are read from the snapshot instead of the current index. See [Time-Travel Queries](./extensions#time-travel-queries).

---

### Query Advisor

#### EXPLAIN SUGGEST 🔷

Analyzes a query's logical plan and returns actionable optimization suggestions.

```cypher
EXPLAIN SUGGEST
MATCH (u:User)
WHERE u.email = $email
RETURN u
```

**Response** — list of suggestions, each with:

| Field | Type | Description |
|-------|------|-------------|
| `kind` | string | `CREATE INDEX`, `ADD DEPTH BOUND`, `ADD JOIN`, `CREATE VECTOR INDEX`, `ADD PRE-FILTER`, `BATCH REWRITE` |
| `severity` | string | `CRITICAL`, `WARNING`, `INFO` |
| `explanation` | string | Human-readable description of the problem |
| `ddl` | string? | Ready-to-run DDL statement (when applicable) |
| `rewritten_query` | string? | Suggested query rewrite (when applicable) |

**Built-in detectors:**

| Detector | Severity | Trigger |
|----------|----------|---------|
| `MissingIndex` | CRITICAL | Full label scan on a filtered property with no index |
| `UnboundedTraversal` | WARNING | Variable-length path `*..` without upper bound |
| `CartesianProduct` | WARNING | Two MATCH patterns with no variable in common (cross-join) |
| `KnnWithoutIndex` | WARNING | `ORDER BY vector_distance(...) LIMIT n` without a vector index |
| `VectorWithoutPreFilter` | INFO | Vector scan without graph narrowing — suggest pre-filtering with MATCH |

**Example response output:**

```
kind:        CREATE INDEX
severity:    CRITICAL
explanation: Full label scan on User.email — filtering User nodes by 'email'
             without an index requires scanning all User nodes
ddl:         CREATE INDEX user_email ON User(email)
```

#### EXPLAIN (logical plan) ✅

Returns the logical plan for a query without executing it. Available via the `CypherService.Explain` RPC.

Patterns that share variables are shown as `Join(on: h)`, naming what they are joined on, and an OPTIONAL MATCH as `LeftOuterJoin(on: a)`. `starting from a` after it means that the right side can read just the nodes `a` the left side has bound, instead of all that the `NodeScan` below it would match. Whether it does is settled when the query runs: a columnar label, a read of retained history and a query read page by page are still scanned whole and then joined. A pattern written with the bound node further on is walked from that node only when this gives the same rows; an inline property value that reads a variable the pattern binds before it, as in `MATCH (x)-[r]->(a {k: x.k})`, keeps the written order. `CartesianProduct` is shown only for patterns that share no variable.

#### Counting the nodes of one label ✅

`MATCH (n:Label) RETURN count(n)` and `count(*)` over a single label, with no
property filter, WHERE or grouping, are answered from a per-label node
counter instead of scanning the label; EXPLAIN shows
`NodeCountFromCounter(:Label AS column)`. The counter changes in the same
transaction as the nodes, so the answer is exact at the query's snapshot and
includes the transaction's own uncommitted creates and deletes.

The query is counted by scan instead, with the same result, while any
`TEMPORAL` node type exists (a temporal node keeps a row per version, which
the counter counts), for a read at a past timestamp, and for a columnar
label. Any other shape, such as `count(n.prop)` or a filtered match, counts
by scan as before.

#### Scanning the nodes of a label ✅

Every database keeps a built-in label lookup: one entry per node and label
it holds, written in the same transaction as the node. `MATCH (n:Label)`
reads the label's members from it, so the scan's cost follows the number of
nodes with the label, however much other data the database holds. With
several labels (`MATCH (n:A:B)`), the label with the fewest nodes drives the
scan and each node is checked for the others. Under a `LIMIT` (with or
without `SKIP` and `WHERE`), the scan stops once it has the rows the
`LIMIT` keeps, in node order, instead of reading the whole label. A
transaction's label scans
include its own uncommitted label changes, and server-side cursors page
through the members. A columnar label is scanned from its own column
store, as before.

A database written by an earlier version gets its lookup when it is opened,
built in the background from the stored nodes. Until the lookup is ready,
and for a read at a timestamp older than the moment it became ready, a label
scan reads every node instead, with the same result. EXPLAIN ends with a
`Label scans:` line saying which of the two a label scan does, and why,
followed by a line per scan naming its driving label and the candidates it
reads (that label's node count), for example
`:Wide:Narrow: driving :Narrow, ~2 candidates`. While a query runs, each
label scan logs at debug level under the `coordinode::label_scan` target
the candidates it read, the rows it kept and the bytes of the records it
read, or why it read every node instead.

---

### CALL (Procedures) ✅

Calls a named procedure. Every procedure has a signature: typed arguments,
some with defaults, and typed output columns. A call is checked against it
before anything runs: an unknown procedure, a surplus or missing argument,
an argument of the wrong type, or a YIELD of a column the procedure does not
produce is refused. An integer passed where a float is declared is widened;
`null` is accepted for any argument.

A CALL that is the whole query may omit YIELD (or write `YIELD *`) to return
every output column. Inside a larger query the call runs once per incoming
row, with its arguments evaluated against that row, and must name the
columns it binds with YIELD; `YIELD *` is refused there. A yielded column can
be renamed with `AS` and the yielded rows filtered with `WHERE`. A yielded
name may not reuse a variable already in scope.

```cypher
-- Standalone: every output column
CALL db.advisor.suggestions()

-- Inside a query: per-row arguments, renamed and filtered outputs
UNWIND ['0000000000000abc', '0000000000000def'] AS id
CALL db.advisor.dismiss(id) YIELD id AS fingerprint, dismissed WHERE dismissed
RETURN fingerprint
```

Built-in procedures:

| Procedure | Mode | Outputs |
|-----------|------|---------|
| `dbms.procedures()` | DBMS | `name`, `signature`, `description`, `mode` |
| `dbms.functions()` | DBMS | `name`, `signature`, `category`, `description`, `aggregating` |
| `db.advisor.suggestions()` | READ | `id`, `severity`, `kind`, `query`, `explanation`, `ddl`, `impact`, `sources` |
| `db.advisor.queryStats()` | READ | `fingerprint`, `query`, `count`, `avgTime`, `p99Time`, `plan`, `shardsUsed`, `sources` |
| `db.advisor.slowQueries(limit = 20, minTime = 100)` | READ | `query`, `p99Time`, `count`, `plan`, `sources` |
| `db.advisor.dismiss(id)` | DBMS | `id`, `dismissed` |
| `db.advisor.reset()` | DBMS | `status` |
| `db.checkIndex(index)` | SCHEMA | the check columns of [REINDEX and index checks](#reindex-and-index-checks-) |
| `db.indexChecks()` | READ | the check columns |
| `db.indexCheck(operation, waitMs = 0)` | READ | the check columns |
| `db.cancelIndexCheck(operation)` | SCHEMA | the check columns |
| `db.reindex(index, waitMs = 0)` | SCHEMA | `operation`, `state` |
| `db.indexCopies()` | READ | `generation`, `indexId`, `builtin`, `installation`, `inUse`, `unfit`, `findingStored`, `checking`: this member's own copy of each B-tree generation and of the built-in label lookup (`builtin`) |

`dbms.procedures()` lists every procedure the server answers, with its full
signature, for example
`db.advisor.slowQueries(limit = 20 :: INTEGER, minTime = 100 :: INTEGER) :: (query :: STRING, ...)`.
`dbms.functions()` lists every function an expression can call, the same
table the evaluator dispatches from, so a listed function always exists.

The mode says what a procedure touches: READ reads graph data, WRITE and
SCHEMA change it, DBMS reads or changes server state. A statement that calls
a WRITE or SCHEMA procedure is a write, including for the causal-session
write-concern check.

Over gRPC a refused call answers `INVALID_ARGUMENT` with reason
`UNKNOWN_PROCEDURE` (metadata `procedure`) or `PROCEDURE_CALL` (metadata
`procedure`, plus `argument` or `column` when one is at fault).

---

## Operators

### Comparison

| Operator | Description | Notes |
|----------|-------------|-------|
| `=` | Equality | Three-valued: `null = null` → `null` |
| `<>` | Inequality | |
| `<`, `<=`, `>`, `>=` | Ordered comparison | Works on Int, Float, String, Bool, Timestamp |

### Arithmetic

| Operator | Description |
|----------|-------------|
| `+` | Addition (numbers), concatenation (strings) |
| `-` | Subtraction |
| `*` | Multiplication |
| `/` | Division. Integer ÷ integer = integer |
| `%` | Modulo |

### Logical

| Operator | Description |
|----------|-------------|
| `AND` | Logical and (three-valued) |
| `OR` | Logical or (three-valued) |
| `NOT` | Logical not |
| `XOR` | Exclusive or |

### String Predicates

| Operator | Example |
|----------|---------|
| `STARTS WITH` | `n.name STARTS WITH 'Al'` |
| `ENDS WITH` | `n.name ENDS WITH 'son'` |
| `CONTAINS` | `n.name CONTAINS 'ali'` |

Case-sensitive. For case-insensitive search, use `text_match` with a text index.

### List and Null Predicates

| Operator | Example |
|----------|---------|
| `IN` | `n.role IN ['admin', 'editor']` |
| `IS NULL` | `n.deleted_at IS NULL` |
| `IS NOT NULL` | `n.email IS NOT NULL` |

---

## Data Types

| Type | Cypher literal | CoordiNode extension |
|------|---------------|---------------------|
| Integer | `42`, `-7` | |
| Float | `3.14`, `-0.5e2` | |
| Boolean | `true`, `false` | |
| String | `'hello'`, `"world"` | |
| Null | `null` | |
| List | `[1, 2, 3]` | |
| Map | `{key: value}` | |
| Point (WGS84) | `point({latitude: 0.0, longitude: 0.0})` | 🔷 |
| Timestamp | `'2026-03-15T10:00:00Z'` | Microsecond precision |
| Vector | `[0.1, 0.2, ...]` | 🔷 Up to 65536 dims |
| Blob | — | 🔷 Via BlobService |

---

## Names and Keywords

No word is reserved. Where the grammar expects a name, any word is one: a label,
a relationship type, a property after a dot, a map key, a parameter after `$`, a
column after `YIELD`, an alias after `AS`, the name of an index, a constraint, a
table or a trigger. A keyword is recognised as a whole word in any letter case;
a name keeps the case it is written in, so `n.end` and `n.End` are two
properties.

```cypher
CREATE NODE TYPE Return WITH (order: INT)
CREATE INDEX match ON :Return(order)
MATCH (n:Return) WHERE n.order = $where RETURN n.order AS label
CALL db.indexBuilds() YIELD label RETURN label
```

A name with any other character goes in backticks: `` `Unit Price` ``,
``n.`in-stock` ``. The backticks are not part of the name: `order` and
`` `order` `` are one property, and a definition written one way is used either
way. A dot inside them belongs to the name: ``n.`a.b` `` is one property, `n.a.b`
is the key `b` of the map `a`. A name cannot contain a backtick.

Where a word could be either, it is the keyword; write the name in backticks:

| Written | Read as | The name |
|---------|---------|----------|
| `true`, `false`, `null` as a value | the literal | `` `true` `` |
| `CASE WHEN n.when THEN n.end END` | the branches of CASE | ``CASE `when` WHEN 1 THEN 2 END`` |
| `NOT x`, `NOT (x)` | the negation of `x` | `` `not` `` |
| `RETURN DISTINCT x`, `count(DISTINCT x)` | the distinct values of `x` | `` `distinct` `` |
| `RETURN distinct AS x` | DISTINCT, then a syntax error | ``RETURN `distinct` AS x`` |
| `RETURN n AS OF TIMESTAMP t` | the time-travel clause | ``RETURN n AS `of` `` |

```cypher
WITH 7 AS `true` RETURN `true`, true   -- 7, true
```

---

## Graph Patterns

### Node Pattern

```
(variable:Label {prop: value})
```

- `variable` — optional. Binds the matched node for later use
- `:Label` — optional label filter. Multiple labels not yet supported
- `{prop: value}` — inline property equality filter

### Relationship Pattern

```
-[variable:TYPE {prop: value}]->
<-[variable:TYPE]-
-[variable:TYPE|OTHER_TYPE]-
-[variable:TYPE*min..max]->
```

- Direction: `->` outgoing, `<-` incoming, `-` undirected
- Multiple rel types: `-[:A|B|C]->` — matches any of A, B, C
- Variable-length: `*1..5` — 1 to 5 hops. `*` — 1 to 10 (default max)
- A variable-length relationship matches every path within its bounds, each giving a row of its own; within one path no relationship is crossed twice. In a densely connected graph the number of paths grows with every hop: bound the length, and use `RETURN DISTINCT b`, `count(DISTINCT b)` or `shortestPath` where only the nodes reached matter. A query that exceeds its memory or time limit fails with an error rather than returning some of the paths.

### Pattern Predicates

Patterns in WHERE context evaluate to boolean:

```cypher
WHERE (a)-[:KNOWS]->(b)           -- true if at least one path exists
WHERE NOT (a)-[:BLOCKED]->(b)     -- true if no path exists
```

---

## CASE WHEN ✅

Simple CASE (equality test) and searched CASE (boolean conditions):

```cypher
-- Simple CASE
RETURN CASE n.role
  WHEN 'admin' THEN 'Administrator'
  WHEN 'editor' THEN 'Editor'
  ELSE 'User'
END AS display_role

-- Searched CASE
RETURN CASE
  WHEN n.score >= 90 THEN 'A'
  WHEN n.score >= 80 THEN 'B'
  ELSE 'C'
END AS grade
```

---

## Optimizer Hints

Per-query optimizer hints in comment syntax:

```cypher
/*+ vector_consistency('snapshot') */
MATCH (n:Product)
WHERE vector_distance(n.embedding, $q) < 0.3
RETURN n
```

| Hint | Values | Default |
|------|--------|---------|
| `vector_consistency` | `'current'`, `'snapshot'`, `'exact'` | follows `read_consistency` |
| `read_consistency` | `'current'`, `'snapshot'`, `'exact'` | `'current'` single-modality, auto-promoted to `'snapshot'` for cross-modality |
| `vector_build_wait` | a whole number with `ms`, `s` or `m`, e.g. `'5s'` | the session's `SET vector_build_wait`, else the server's `vector_build_wait_ms` (30 s) |

A hint key the server does not know is ignored, so a query stays portable; a
known key with a value it cannot take is refused with a parse error rather than
silently dropped. The same characters inside a string, a name in backticks or
another comment are not a hint.

`vector_build_wait` bounds how long the query waits for a vector index still
being built, or following a change of what a type implies, under the `block`
online-during-build policy. A query that is cancelled or reaches its own
timeout stops waiting then, however long the bound; see
[Online-during-build policy](./extensions.md#online-during-build-policy).

### Session settings: `SET`

`SET vector_consistency = '...'`, `SET vector_build_wait = '...'` and
`SET query_memory_limit_mb = 512` change a setting of the session that sends
them, below the query's own hint. An embedded database is one session. On a
server the setting belongs to the client's Session stream and reaches only its
statements; the Session's `Configure` frame changes the same settings and
reports them. A unary `ExecuteCypher` call has no session, so it refuses a
`SET` with `FAILED_PRECONDITION`; it names the settings for that one statement
in its `vector_consistency`, `vector_build_wait_ms` and
`query_memory_limit_mb` fields instead.

`query_memory_limit_mb` is the memory, in MiB, each later statement may hold
at once; it starts at the server's `query_memory_limit_mb` (256). A value of
`0`, past the 4096 MiB ceiling, or not a whole number is refused with
`INVALID_ARGUMENT` naming the setting, and the limit stays as it was. A
statement that needs more fails with `RESOURCE_EXHAUSTED`, reason
`EXCEEDS_MEMORY_BUDGET`, and returns no rows. The limit covers everything the
statement holds: its operators' rows, the subqueries it runs per row (each
holding its rows only while it runs), index searches (vector, full-text,
encrypted) and the writes it stages. A statement also stops at the deadline
of its call, with `DEADLINE_EXCEEDED`, reason `QUERY_DEADLINE_EXCEEDED`, and
when cancelled, with `CANCELLED`, reason `QUERY_CANCELLED`; the deadline and
cancellation are checked as its work proceeds, inside index searches too.

### `read_consistency`

Governs whether graph, vector, full-text, document, and time-series reads inside a single query resolve against the **same HLC timestamp** `T`. Orthogonal to `read_concern` (which governs replication durability).

| Mode | Behaviour |
|------|-----------|
| `current` | Each modality reads its latest state. Lowest latency. Default for single-modality reads. |
| `snapshot` | All modalities answer at one `T`: the latest timestamp every commit at or below which is applied on the serving member, chosen from what is already published, never by waiting. A node written after `T` is read from the snapshot in place of what a vector or full-text index holds of it. **Auto-selected** when a query touches >1 modality. |
| `exact` | As `snapshot`, plus HNSW is bypassed (brute-force scan with MVCC filter). 100% recall, 10–100× slower vector path; use for audit / correctness-critical reads, and for vector search at an `AS OF TIMESTAMP`, which the current-state index cannot answer. |

**What counts as a "modality" for the auto-promotion rule:**

| Query shape | Modalities | Promoted? |
|-------------|-----------|-----------|
| `MATCH (n:T) WHERE n.prop = ... RETURN n` | graph | No — count = 1 |
| `MATCH (n:T) RETURN n ORDER BY vector_distance(n.emb, $q) LIMIT k` | vector | No — count = 1 (pure vector KNN, `NodeScan` is the row source, not a distinct modality) |
| `MATCH (n:T) WHERE text_match(n.body, 'q') RETURN n` | text | No — count = 1 |
| `MATCH (a)-[:R]->(b) WHERE vector_distance(b.emb, $q) < 0.3 RETURN a, b` | graph + vector | Yes — multi-hop traversal is genuine graph work |
| `... WHERE text_match(...) AND vector_distance(...) < ... ...` | text + vector | Yes |
| `... RETURN rrf_score([n.emb, n.body], {vector: $qv, text: $qt}) ...` | vector + text (via `RankFuse`) | Yes |

A bare `NodeScan`/`IndexScan` is treated as a carrier, not a distinct modality — so pure vector KNN and pure text search stay on the fast `current` default. Multi-hop graph patterns (`Traverse`, `ShortestPath`) count as genuine graph modality. Use an explicit `/*+ read_consistency('snapshot') */` hint to opt in to snapshot semantics on a single-modality query.

```cypher
-- Cross-modality auto-promotion: this query touches graph + text + vector,
-- so the planner picks read_consistency='snapshot' automatically.
MATCH (c:Chunk)
WHERE text_match(c.body, 'rust')
  AND vector_distance(c.embedding, $q) < 0.5
RETURN c

-- Explicit override of an auto-decision — e.g. accept potential
-- cross-modality skew to shave latency:
MATCH (c:Chunk)
WHERE text_match(c.body, 'rust')
  AND vector_distance(c.embedding, $q) < 0.5
RETURN c /*+ read_consistency('current') */

-- Force snapshot on a single-modality query (rare; usually for causal reads):
MATCH (n:Product)
WHERE vector_distance(n.embedding, $q) < 0.3
RETURN n /*+ read_consistency('snapshot') */
```

### `vector_consistency` as narrower override

When `read_consistency` and `vector_consistency` are both set, `vector_consistency` wins for the vector modality only — every other modality still follows `read_consistency`. A session `SET vector_consistency = '...'` replaces what `read_consistency` implies, but a query's own `vector_consistency` hint wins over the session. This lets power users pin the vector path to `exact` (brute-force) while keeping FTS + graph aligned via snapshot:

```cypher
MATCH (c:Chunk)
WHERE text_match(c.body, 'rust')
  AND vector_distance(c.embedding, $q) < 0.5
RETURN c /*+ vector_consistency('exact') */
-- planner still auto-promotes read_consistency='snapshot'; vector goes exact,
-- text + graph align at the same HLC T.
```

### What `snapshot` does not wait for

Under `snapshot` or `exact` the query never waits: `T` is below any commit still in flight, so a write acknowledged a moment ago can be outside it. A query that must see a particular write carries it as a causal bound (`ReadConcern.after_ts` / `after_position`, see [Causal reads](../guide/transactions#causal-reads)), or reads `linearizable`. A replicated member that has not yet learned which commits are complete (just joined or restarted) holds these queries until it has, within the statement's time, rather than answering from an empty state; a query that asked not to wait (`ReadConcern.readiness = READINESS_IMMEDIATE`) is refused with `UNAVAILABLE`, reason `READ_NOT_READY`, so the client retries or reads elsewhere.

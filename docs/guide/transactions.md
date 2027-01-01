---
description: "CoordiNode's transaction model: MVCC snapshot isolation, optimistic conflict detection, write concerns as two axes (how many members, how durably each), read concerns, causal sessions and how replication factor relates to each."
---

# MVCC Transactions

CoordiNode uses **Multi-Version Concurrency Control (MVCC)** with Snapshot Isolation. Every read sees a consistent point-in-time snapshot; writers never block readers.

## Key Properties

| Property | Behavior |
|----------|---------|
| **Isolation** | Snapshot Isolation — readers see a consistent snapshot of the database at transaction start |
| **Concurrency** | Optimistic — conflicts detected at commit, not at lock acquisition |
| **Writes** | Raft-replicated — a write is durable only after the leader commits it to the majority |
| **Timestamps** | Hybrid Logical Clock (HLC) — decentralized, monotonically increasing, no central oracle |

## Read Transactions

A read transaction opens a snapshot at the current HLC timestamp and keeps that view for its lifetime. Concurrent writes do not affect in-flight reads.

```cypher
-- This always sees a consistent graph, even while writers are active
MATCH (a:Person)-[:KNOWS]->(b:Person)
WHERE a.name = "Alice"
RETURN b.name
```

## Write Transactions

CoordiNode uses **Optimistic Concurrency Control (OCC)**:

1. Client buffers writes locally
2. At commit, the server checks for conflicts (another writer modified the same keys since the transaction's snapshot timestamp)
3. If no conflict → commit (Raft-replicated), timestamp advances
4. If conflict → abort, client retries

The retry is transparent for single-statement writes via the REST/gRPC API.

## Multi-Statement Transactions

Multi-statement explicit transactions are available via the **embedded API** (`coordinode-embed`) and on the **session stream** (`SessionService.Session` over gRPC, WebSocket or WebTransport). The unary `ExecuteCypher` call runs single statements only: a transaction's statements must run in the order they were sent, and one stream is where that order exists. A dedicated REST transaction endpoint is not yet implemented.

Every statement reads the snapshot pinned when the transaction began (repeatable read), sees its own uncommitted writes, and buffers them until commit. Commit validates the write set against concurrent committers (first committer wins), assigns one commit timestamp, and applies every buffered mutation as a single atomic proposal at exactly that timestamp: a snapshot read at the commit timestamp sees the whole transaction, a read one tick earlier sees none of it, in embedded and cluster mode alike. Rollback discards the buffer; nothing was durable, so there is nothing to undo.

For the embedded API:

```rust
let tx = db.begin_transaction()?;
db.execute_in_transaction(tx, "CREATE (alice:Person {name: 'Alice'})", None)?;
db.execute_in_transaction(tx, "CREATE (bob:Person {name: 'Bob'})", None)?;
db.execute_in_transaction(
    tx,
    "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'}) CREATE (a)-[:KNOWS]->(b)",
    None,
)?;
let receipt = db.commit_transaction(tx)?;
// receipt.commit_ts: the HLC commit timestamp every write of this
// transaction landed at. Because commit timestamps are storage sequence
// numbers, it is the snapshot anchor for `AS OF TIMESTAMP <commit_ts>` (sees
// this commit and nothing later) and a change-stream position: a changed-keys
// scan from `commit_ts` includes this commit, a consumer that has processed
// it resumes from `commit_ts + 1`.
// receipt.applied_index: the committed Raft index in cluster mode, `None`
// embedded (there is no Raft log to index).
```

**The transaction ID.** The client names a transaction with a random UUID (version 4) it draws itself, as a MongoDB driver draws its session ID, and sends it as 16 bytes: `txid` on the session's `Begin`, `Execute`, `Commit` and `Rollback`. The `Begin` frame carries the ID and is not answered when it succeeds, so the client sends the statements right after it, without waiting a round trip; nothing is sent to the leader for it on its own either: the transaction's first statement carries it, and the leader opens the transaction and runs that statement in one step. A refusal of the start is therefore answered on that first statement, or on the `Begin` itself when the transaction's first command is its `Commit`. An ID that is open already is refused with `ALREADY_EXISTS`, `reason = TRANSACTION_ID_IN_USE`; bytes that are not 16 long with `INVALID_ARGUMENT`. The embedded API draws the ID for the host (`begin_transaction`) or takes one the host drew (`begin_transaction_as`).

**Settings belong to the session.** The read concern, the write concern and the timeout outcome (below) are set once on the session with `Configure`, as defaults for everything the session runs; `Begin` takes the values the session holds at that moment and the transaction keeps them to its end. Nothing is repeated per statement: a statement inside a transaction that names a read or write concern of its own is refused with `INVALID_ARGUMENT`. Embedded, the same settings are fields of `TransactionOptions` passed to `begin_transaction_with` or `begin_transaction_as`, defaulting to the database's.

**Who holds it.** The leader holds every transaction, and a client reaches it through any member: every member knows the leader and passes the transaction's commands on to it, and the answer comes back through the member the client reached. Commands for one transaction may go to different members, one after another, and still run in it. A transaction belongs to the leader, not to the connection: a stream closed between commands does not roll anything back, and another stream, to the same member or another, continues the transaction by its ID, with the same snapshot, its own writes and the settings fixed when it started. During an election, when no member leads, a start is refused with `FAILED_PRECONDITION`, `reason = NOT_LEADER` and no `leader_id`; retry once a leader is elected. When the leader changes before the commit, the transaction ends with nothing of it applied: the new leader never held it, and commands for it are refused with `NOT_FOUND`, `reason = UNKNOWN_TRANSACTION`, as MongoDB answers `NoSuchTransaction`. Run it again under a new ID. The same member becoming leader again later does not bring the old transaction back. A commit whose reply was lost is resolved by its operation (see below), not by this answer.

**Moving to the leader.** Every answer of a member that does not lead names the leader in the `x-coordinode-leader` response header: its node id, or `none` during an election. The address members reach each other at is internal and is not disclosed. A command that ran at another member also reports `x-coordinode-hops: 1`. The client keeps working where it is; one that can reach the leader directly saves a hop by moving there, and one that cannot (a remote site, a network where only some members are exposed) never has to. The leader's own answers carry no hint.

**Failures on the way to the leader.** A command the leader ran and refused is answered by the member the client reached exactly as the leader would have answered it: the same code, reason and metadata. Two failures belong to the hop itself. When the member could not reach the leader, or the leader refused the command before reading it, nothing ran: the answer is `UNAVAILABLE`, `reason = MEMBER_UNREACHABLE`, with the leader's id as `member` and a retry delay, and the same command may be sent again. When the command reached the leader and its answer was lost on the way back (the connection failed, the deadline passed, or the answer could not be read), the command may have run and a write may have committed: the answer is `UNAVAILABLE`, `reason = ROUTED_OUTCOME_UNKNOWN`, with `member` and `failure` (`TRANSPORT`, `DEADLINE` or `PROTOCOL`), and no retry advice. It is neither a refusal nor an abort; resolve a write by its operation (see below) rather than sending it again. A statement of a transaction whose answer was lost does not continue that transaction: roll it back (see "A lost answer" below).

**A write whose outcome is unknown.** A write the leader handed to its replication log, then could not see through, may still commit: the leader stepped down while the write waited for its quorum (another leader may commit it), the write was not seen committed after its retries, or its write concern's timeout ran out. Nothing rolls it back. The answer is `UNAVAILABLE`, `reason = WRITE_OUTCOME_UNKNOWN`, with `cause` (`LEADERSHIP_LOST`, `NOT_SEEN_COMMITTED` or `WRITE_CONCERN_TIMEOUT`), `transaction` when it was the commit of one, and no retry advice. The wait for the acknowledgement spends the statement's time too: a statement whose time runs out after its write was handed over is answered `DEADLINE_EXCEEDED`, `reason = WRITE_OUTCOME_UNKNOWN`, `cause = STATEMENT_DEADLINE`, while one that runs out before is answered with `QUERY_DEADLINE_EXCEEDED` and wrote nothing. Like a lost answer it is neither a refusal nor an abort: resolve the write by its operation, or read it back, rather than sending it again. The embedded API reports it as `DatabaseError::WriteOutcomeUnknown`.

**Order.** A client sends a transaction's next command, the commit included, only after a successful answer to the one before, as a MongoDB driver does with its transaction number: one command is outstanding per transaction, and commands of different transactions run side by side on the same stream and on others. The leader runs a transaction's commands one at a time, in the order they reach it; a `Begin` sent just before a command on the same stream opens the transaction first. One that arrives while another runs waits for its turn; past 64 waiting commands the next is refused with `ABORTED`, `reason = TRANSACTION_BUSY`, before it ran, and the transaction stays as it is. There are no statement numbers: a client that sends a transaction's commands over several streams at once without waiting for answers gets no promise of their order.

**A lost answer.** A statement stopped while it runs (a `Cancel`, its statement time, or its stream going away) fails, and the transaction ends with it (`end = STATEMENT_FAILED`). A statement that ran to its end stays in the transaction even when its answer does not reach the client whole: the answer ends with the original cause (`DEADLINE_EXCEEDED` or `CANCELLED`), or the stream goes away. That client cannot know what the statement did, so it does not continue the transaction: it rolls it back, and runs the work again under a new ID. A transaction whose commit may already have been made, by the client or by a `COMMIT` timeout outcome, is resolved by its operation rather than rolled back (see below). A stream that goes away between commands leaves the transaction open, as above.

**Ending.** A statement error aborts the transaction; later statements and the commit are refused with `TRANSACTION_ABORTED` (`end = STATEMENT_FAILED`), and the client runs the transaction again under a new ID. Buffered writes are capped by `interactive_txn_max_bytes` (default 256 MiB) because an open transaction pins an MVCC snapshot and leader memory.

**Idle timeout and its outcome.** A transaction nobody sends a command to for `interactive_txn_idle_timeout_secs` (default 30 s) ends with the session's timeout outcome. `ROLLBACK`, the default, discards it (`end = IDLE_EXPIRED`). `COMMIT` commits what it holds, for a client that would rather keep the work done so far than lose it to a stall; such a transaction must name its operation reference at `Begin` (`Begin.operation`), so that a client which never heard the commit can resolve it, and a start without one is refused with `INVALID_ARGUMENT`, `reason = OPERATION_REQUIRED`, before the statement carrying it runs. A commit the client sends later under another reference is refused with `OPERATION_DIFFERS`. The transaction ends once that commit's result is known; a command arriving meanwhile waits for it and is then told how it ended. A command reaching a transaction committed on timeout is refused with `FAILED_PRECONDITION`, `reason = TRANSACTION_COMMITTED_ON_TIMEOUT`, and `ResolveOperation` reports its commit timestamp. One whose commit was refused (a conflict, for example) applied nothing and is refused with `TRANSACTION_ABORTED`, `end = IDLE_COMMIT_REFUSED`. A commit answered before it was applied, as a write concern of `acks: 0` or `acks: 1` answers, has not proved it committed either. One whose commit failed, or was answered without proving it applied, is refused with `FAILED_PRECONDITION`, `reason = TRANSACTION_OUTCOME_UNKNOWN`: resolve its operation (with `exclude = true` for a final answer) rather than running it again. The same holds when the leader changes while that commit is in flight: later commands are refused with `UNKNOWN_TRANSACTION`, and the operation, not that answer, says whether the commit applied. A transaction a statement error has aborted is never committed on timeout. The server-wide default is `interactive_txn_timeout_outcome`; a session sets its own with `Configure.timeout_outcome`, and the embedded API with `TransactionOptions::timeout_outcome` or `Database::set_interactive_timeout_outcome`. An ID naming nothing open on the leader, or a transaction of another caller, is refused with `NOT_FOUND`, `reason = UNKNOWN_TRANSACTION`. `SHOW TRANSACTIONS` lists the transactions a member holds, with the session attached to each or none when no stream is, the timeout outcome and the time left before the timeout (`expires_in_ms`).

On the session stream the same receipt is `Committed { commit_ts, position }`: `position` is where the commit's entry is in its group's log, qualified by the deployment and group it counts entries of, and absent outside a replicated group. For a transaction that wrote, pass `commit_ts` as `ReadConcern.at_timestamp` (level `SNAPSHOT`) to read exactly the state this commit produced, or as `ReadConcern.after_ts` to read at or after it (see [Causal reads](#causal-reads)).

**A transaction that wrote nothing.** Its commit succeeds and returns, in `commit_ts`, the receipt of what it read: the latest commit its view saw that every member applying the same log can reach. It is a causal lower bound for the session's next operation, like a read's receipt (below): it covers the state the transaction read, but it is not a write's timestamp, it does not name the moment the transaction began, and it creates no change-stream entry. Nothing is proposed and no `position` is returned.

## Causal Reads

Every statement answers with a causal receipt (`QueryStats.receipt`), and every commit with one in `Committed.commit_ts`. A write's receipt is its own commit timestamp, and in a replicated group it also names the entry's `position`. The receipt of a schema change answered as in force also covers the commit that put it in force, so the next statement of the same client finds the change on any member; an answer under readiness `IMMEDIATE` promises no such thing, and its receipt may stop short of it. The receipt of a read, or of a transaction that wrote nothing, is the latest commit its view saw that every member applying the same log can reach: a causal lower bound for what follows. It covers the state that was read; it need not be any write's timestamp, and it does not name the moment the view was opened, which can be later than any commit.

**One client is one causal session.** The Rust client keeps the largest receipt it has received, from writes, reads and commits alike, and bounds each later statement and transaction of the same client by it, over a new connection too. Sequential calls therefore read their own writes and never read back in time, on the leader or on a follower, with nothing for the application to pass along:

```rust
use coordinode_client::CoordinodeClient;

let mut client = CoordinodeClient::builder("http://node2:7080")
    .namespace("app")
    .build()
    .await?;
client.execute_cypher("CREATE (n:Order {id: 1})").await?;
// Sees the order: the read is bounded by the write's receipt.
let rows = client
    .execute_cypher("MATCH (n:Order {id: 1}) RETURN n")
    .await?;
```

**A PostgreSQL connection is one causal session too.** The server keeps the largest receipt of each connection and bounds its later statements by it, since a PostgreSQL client cannot pass one along: a `SELECT` finds what the same connection inserted, waiting within its `statement_timeout` when an earlier commit is still landing. Another connection is another session and is not bound by it, so with a connection pool, run a read that must see a write on the connection that wrote.

**Carrying the dependency to another session.** Independent clients are independent sessions. When one must see what another wrote or read (a job handed to another process, a CDC consumer passing work on), the first hands over its bookmark and the second adopts it; the bookmark of a session that only read carries the state it observed, never a later point:

```rust
// In the session that wrote or read:
let bookmark = client.causal_bookmark();
// In the independent session that must see it:
other.advance_causal_bookmark(bookmark);
let rows = other.execute_cypher("MATCH (n:Order {id: 1}) RETURN n").await?;
```

On the wire, a client keeps the largest receipt `operation_time` it has received and passes it as `ReadConcern.after_ts` on its next read or `Begin`; the Rust client's `execute_causal_write` and `execute_causal_read` expose the same tokens explicitly.

A member serves the read only where every commit at or below `after_ts` is applied; a later clock on that member is not enough, so a follower that has not applied a write the session depends on does not answer from before it. `after_position` bounds the read by a log position instead; it must name the serving member's own history, and a position of another deployment or group, or one sent to a standalone server, is refused with `FAILED_PRECONDITION`.

An ordinary read waits for its bound. A bound the member does not meet yet holds the read until the member meets it, within the statement's time (its own `statement_timeout_ms`, its session's, or the server's, and an earlier gRPC deadline), which ends it with `DEADLINE_EXCEEDED`, reason `QUERY_DEADLINE_EXCEEDED`. A client that would rather not wait sets `ReadConcern.readiness` to `READINESS_IMMEDIATE`: the member checks once and refuses a bound not met with `UNAVAILABLE`, `reason = READ_NOT_READY`, so the client retries or reads elsewhere. Left unspecified, the readiness is the session's choice (`Configure.read_concern.readiness`), else the ordinary wait; `READINESS_AWAIT` returns a session to waiting. The read is never answered from before its bound. Ordinary reads with no bound are never held back by writes still in flight; only a replicated member that has not yet learned which commits are complete holds them (see [Reads at a view](#reads-at-a-view)).

**A member behind the bound passes the read on.** In a replicated group, a member whose view does not meet a causal read's bound sends the read once, before anything of it runs, to a member its read preference permits: the leader for `NEAREST`, `PRIMARY_PREFERRED` and `SECONDARY_PREFERRED`, another follower for `SECONDARY` (never the leader). That member checks its own role and view, waits what is left of the read's wait and statement time if it must (one budget for both members), and never passes the read on again; the answer comes back as the first member's, with `x-coordinode-hops: 1`, and so does its refusal. A zero wait still goes. When that member cannot be reached, or has no command place free for the read (it did not run), the read waits where it arrived, for what is left of its wait. A member whose view meets the bound serves the read where it arrives, however much newer the leader is, and asks no other member anything. A read of a linearizable concern is bounded by the prefix its leader proved, so a later commit not yet readable does not hold it back.

The Rust client picks where reads go from the endpoints it may use: `CoordinodeClientBuilder::endpoints` names the members besides the one it was built for, the client measures how fast each answers when it is built, and a read whose preference lets a follower serve it (`execute_cypher_with_read_preference`, `execute_causal_read_with_preference`) goes to the fastest. After an answer that took a hop and named the leader in `x-coordinode-leader`, a later read the leader may serve goes straight to it when the client reaches that endpoint; a member's own answer naming the leader moves nothing, a leader the client does not reach leaves it on the member it uses, and a direct route that stops answering is dropped. A client that knows one endpoint, or a load balancer, works the same through it. A change-stream consumer refreshing current state after an event reads with `after_ts` set to the event's commit time: any member's view at or after it answers, a later update or deletion included, and the consumer acknowledges its cursor once it has published the refreshed state; a refused refresh leaves the cursor where it was, and the stream redelivers from there.

A wait lasts no longer than its statement. Its time counts from when the server received it: the statement's timeout or an earlier call deadline ends it with `DEADLINE_EXCEEDED`, reason `QUERY_DEADLINE_EXCEEDED`, and cancelling the call or the session statement ends it with `CANCELLED`, reason `QUERY_CANCELLED`. A waiting read holds one of the member's command places for its whole wait. A command that finds every place taken waits for one too, within the same time and holding no thread, and is refused before it runs with `RESOURCE_EXHAUSTED`, reason `MEMBER_BUSY`, only when the places to wait are taken as well (see `commands_max` and `waiting_commands_max` in [Config-file-only settings](./configuration#config-file-only-settings-no-cli-flag)).

An interactive transaction takes the session's bound when it begins (`Configure.read_concern.after_ts`, `TransactionOptions::after_ts` embedded, `BeginOptions::after` in the Rust client): its snapshot is pinned no earlier than the bound, or the start is refused as not ready and nothing is opened, under the same wait rule. The start is a command like a read: a `Cancel` naming its `Begin` (or the first statement that carries it), or the session stream closing, ends its wait, and nothing is opened.

Constraints: a causal bound needs level `MAJORITY` or `SNAPSHOT` (`LOCAL` and `LINEARIZABLE` are refused with `FAILED_PRECONDITION`). A statement on a session that names `LINEARIZABLE` itself therefore takes no `after_ts` or `after_position` from the session's settings: it already sees every write whose commit was answered as successful before it began, so the session's bound would add nothing but the refusal; a bound the statement names itself is still refused. A causal bound excludes `at_timestamp`, and a write carrying one must be majority-journaled: a write answered earlier may still be lost and reports `operation_time = 0`, no dependency. The Rust client's `execute_causal_write` and `execute_causal_read` carry the token, `CoordinodeClientBuilder::statement_timeout` (or `no_statement_timeout`) sets the statement time, and `CoordinodeClientBuilder::immediate_reads` refuses at once instead of the ordinary wait; the embedded API takes the same bounds in `ReadConcern { after_ts, after_position, readiness }` (`Readiness::Await` by default, `Readiness::Immediate` to refuse at once) with the statement's time in `StatementOptions::statement_timeout` or `Database::set_statement_timeout`, and reports a read's receipt in `WriteStats::read_ts`.

## Time-Travel Queries

MVCC retains older versions of data for the configured retention window (`retention_window_secs`, default five minutes, in every deployment mode including embedded). You can query historical snapshots in two ways.

**Cypher in-line syntax** for ad-hoc queries:

```cypher
MATCH (n:Person {name: "Alice"})
RETURN n.age
AS OF TIMESTAMP '2024-06-01T12:00:00Z'
```

**gRPC `ReadConcern.at_timestamp`** for programmatic pinning. Set `level = SNAPSHOT` and `at_timestamp = <HLC microseconds since Unix epoch>` on `ExecuteCypherRequest.read_concern`. The query then reads as of that exact HLC timestamp.

Constraints:

- `at_timestamp` is only valid with `level = SNAPSHOT`. Combining it with `MAJORITY` / `LOCAL` / `LINEARIZABLE` returns `FAILED_PRECONDITION`.
- `at_timestamp` and a causal bound (`after_ts`, `after_position`) are mutually exclusive: a pin names one exact time, a bound accepts any eligible time after it.
- Reads older than the MVCC retention horizon return `OUT_OF_RANGE` with `ErrorInfo.reason = OUTSIDE_RETENTION` and `oldest_readable_ts` in the metadata: the earliest timestamp the same read succeeds at. The horizon is `now - retention_window_secs` (default five minutes), held further back only while a live snapshot pin still needs older history. The refusal is deliberate: history below the horizon may already be collected, and a read there could otherwise answer with a newer version or nothing. The same applies to `AS OF TIMESTAMP` in Cypher, with one exception: a Cypher read whose every node is of a `TEMPORAL` type is answered past the horizon from the history those types keep (see `AS OF TIMESTAMP` in the Cypher extensions); a store missing history it should hold refuses it with `FAILED_PRECONDITION`, reason `HISTORY_UNCOVERED` (`DatabaseError::HistoryUncovered` in the embedded API).

Typical use: auditing, debugging, time-aligned analytics across multiple queries that must observe the same database state.

In the embedded API the window is `StorageConfig::retention_window_secs` at open (`Database::open` uses the default), tunable at runtime with `Database::set_retention_window`; `Database::oldest_readable_timestamp` reports the current horizon, and a read below it fails with `DatabaseError::OutsideRetention`, whether it named the timestamp in `ReadConcern.at_timestamp` or `AS OF TIMESTAMP`.

What the window costs: the engine keeps every table a compaction consumed until the horizon passes the compaction, so history inside the window is served from the tree versions that were current at each point. Storage held by the window is therefore proportional to the write and compaction volume of the window, not to the number of rewritten keys. Size the window to the time travel you actually need.

## Conflict Semantics

Two concurrent write transactions conflict if they modify the **same node or edge**. Conflict resolution is first-writer-wins: the first transaction to commit succeeds; the second is aborted and must retry.

A single statement run without `BEGIN` is retried by the server itself. Its commit first waits for the commits already in flight on its keys to land, in turn behind other commits waiting on them, instead of being refused by them (a wait within the statement's own time, which its cancellation or statement timeout ends), and goes on as soon as the one it waited for has landed, whatever else is still in flight. If that commit changed what the statement read, the commit is refused, applied nothing, and the statement runs again once a snapshot can hold everything committed here by then (a slow commit stamped earlier, even of other records, holds every snapshot below it until it lands; one stamped later holds nothing up), by default up to six times with a backoff from 2 ms doubling per run (`autocommit_retry_attempts`, `autocommit_retry_backoff_ms`; `Database::set_autocommit_retry` when embedded), before the conflict is returned. A `MERGE` or `UPSERT` that created because it found nothing is refused the same way when another match of its pattern, a node or a whole path, was committed past its snapshot, although the two share no key; only this statement then waits, instead of the backoff, until a snapshot can hold that match: until every commit at or below it that the statement's namespace can see has landed (for a majority read, is durable too), and on a member of a group until its log has covered it. Waiting for a key and waiting for a match to become visible are thus two things: the first ends with the one commit holding the key, the second also needs the commits stamped below the match, and neither waits for a later commit or for one confined to another namespace. Both end with the statement's own deadline or cancellation. An immediate statement (`READINESS_IMMEDIATE`) waits for no snapshot: refused when none can hold yet what it met, it gets the conflict at once, and otherwise it is retried like any other. This covers contention with commits the client never issued, such as background index maintenance. A statement inside an explicit transaction, one pinned to a named timestamp and a cursor page are not retried: the transaction's earlier statements, the named snapshot and the cursor's position belong to the caller. Rows of a `STORAGE COLUMNAR` table are part of the commit like any other write: a refused or rolled back one leaves none of them, and a statement run again writes them once.

A read at a timestamp you name (`AS OF TIMESTAMP`, `ReadConcern.at_timestamp`) is answered at that timestamp and no other, and only once every commit at or below it is in place on the member answering: applied and durable and, in a replicated group, with no lower-stamped commit still on its way through the log. Until then an ordinary read waits for exactly that timestamp, holding no thread on a replicated member, within the statement's time: a member that cannot answer yet first sends it once to a member its read preference permits, the leader when that is allowed, and the leader completes the timestamp itself, with no further write needed. A time the clause takes from a parameter is routed by the value of each call, as one written in the text is. A read kept on a follower, because its preference permits no other member, waits there for the group's next entry. The wait ends with the statement's own deadline or cancellation. An immediate one (`READINESS_IMMEDIATE`) is refused instead with `UNAVAILABLE`, reason `READ_NOT_READY` (`DatabaseError::ReadNotReady` in the embedded API), naming the timestamp and the last one complete there. Two timestamps are refused at once by the member the read is kept on, whatever the read may wait and also while that member has no view yet: one the clock has not reached, with the same reason, and one whose history is already collected, with `OUTSIDE_RETENTION`. Each member collects its own history, so a read at a timestamp the member asked cannot answer goes first, once, to another member its read preference permits. The read is never answered from a state missing a write its own timestamp includes, and never quietly moved to a timestamp that happens to be ready, because that would answer a different question than the one asked.

<a id="reads-at-a-view"></a>A read that names no timestamp (a single statement, a transaction, a cursor, a text search, under any `read_consistency`) stands on one view, the latest one that is complete: a commit stamped higher can already be applied while a lower-stamped one is still in flight, and a view between them would hold one without the other. A commit landing while the read runs is in all of its answer or in none. The view is taken as it stands, with no wait for writes in flight, so it can leave out a write acknowledged a moment ago: standalone, while a lower-stamped commit is still landing; on a follower, until the group has marked the write complete, which it does on its own shortly after. A leader's view includes the writes it has acknowledged itself, except while a lower-stamped one that the read could see is still landing. A commit in flight that is confined to another namespace holds back neither. A read that must include a write carries it as its causal bound (see [Causal reads](#causal-reads)), and `linearizable` includes every write acknowledged before it. A replicated member that has not yet learned which commits are complete (it just joined or restarted, or a snapshot is being installed on it) has no view to answer from. A read arriving there goes on at once, by the rule for a member behind the bound (see [Causal reads](#causal-reads)): once, to a member its read preference permits, whether or not it carries a bound and whether or not it may wait. With no such member known or reachable, the read waits where it arrived until the member has a view, holding no thread, within the statement's time; so does a transaction start. An immediate one (`READINESS_IMMEDIATE`) is refused with `READ_NOT_READY` rather than answered from an empty or partial state.

Vector and full-text indexes hold the current state, and such a read still goes through them: the nodes written after the timestamp are found from the stored version history, left out of the index's answer and read from the snapshot instead, so a node deleted since is found, one created since is not, and text is matched and vectors ranked as they were then. Full-text scores use the corpus as it stood at the timestamp. The cost grows with the number of nodes written since the timestamp.

Searches at the current state follow the same rule for writes the indexes have not caught up with yet: the indexes are maintained in the background from committed writes, and a search never waits for them; the nodes those writes touched, and inside a transaction its own uncommitted writes, are read from the store and evaluated exactly beside the index. A read whose view is older than the indexes (a transaction begun before later commits, or a view chosen below a commit in flight) is answered the same way: each node written after the view is read from the view, so the index's newer state of it never leaks in.

A transaction is told about the conflict whether the other one has finished or is still landing. A commit registers the keys it is about to write before it validates them, so the second transaction is refused while the first is still being applied rather than being allowed through to overwrite it. For the same reason the snapshot of a transaction and of a single statement stops below the oldest commit still in flight. The write is checked against everything from that commit on, so if the commit touched the same key the statement is refused as a conflict rather than replacing an update it never observed.

Posting-list operations (adding/removing edges on a node) use **merge operators** — they are commutative and never conflict with each other, only with DELETE on the same node.

### Writing at the version you read

A record's **version** is the timestamp of the commit that last wrote it. It comes back four ways, all the same number:

- from a Cypher query, beside the values it returns: [`recordVersion(n)`](../cypher/functions.md#record-version), for every node of the row by itself (`record_version(&row, "column")` reads it in the Rust client);
- with the node you read (`Node.version` over gRPC, `Database::node_version` embedded), so a read gives you the value and the version together. Over gRPC every node a read returns (`GetNode`, `Traverse`, vector and hybrid search) carries the version of the very state returned, read on the snapshot the read chose; embedded, `Database::execute_cypher_shared_held` returns a statement's result with a `ReadHold` that keeps its snapshot readable, and `Database::node_version_held` gives a node's version on that snapshot;
- from the write that produced it (`QueryStats.commit_ts` on a statement that commits on its own, `CypherResult::commit_ts()` embedded), so after writing you already hold the version to condition your next write on, with no read in between;
- from the commit of an interactive transaction (`Committed.commit_ts` on the session), which is the timestamp every statement in it landed at. A statement *inside* such a transaction reports no timestamp of its own, because it has not committed yet; a read reports none either, having committed nothing.

A transaction can be committed on the condition that a node is still at the version you read. On the session that is `Commit.expect`; embedded it is `Database::expect_node_version` on the open transaction. An unset version means the node must **not** exist, which is the create-if-absent form of the same condition.

When the version has moved, the whole transaction is refused with `ABORTED` and `reason = REVISION_MISMATCH`, and the error metadata carries `expected_version` and `current_version`. Nothing of the transaction is applied. The current version travels with the refusal because your next move is computed from it: retry against what is there, merge, or stop. The server attaches no retry advice for this reason, unlike a write conflict: you named a version, so the decision is yours, and repeating a write whose premise was just disproved is rarely the right one.

Two uses follow from the same primitive.

**Read-modify-write without a lock.** Read the node and its version, compute, write on the condition of that version. First-writer-wins is a compare-and-set here, so the loser is told rather than silently overwritten.

**A fenced claim.** A lease or a claim is a record; holding it means having written it. A write done under the claim does two things: it states the claim record's version, and it writes the claim record too. The version catches a takeover that has already committed; writing the record puts the claim in the transaction's write set, so a takeover racing that very commit loses to first-writer-wins instead of interleaving with it. Either way the previous holder's write is refused on the claim rather than on the data, so the work it would have done never reaches the records the claim protects.

**A setting every writer is decided on.** When every commit conditions itself on one record (a maintenance level, a schema mode), the commit that changes that record competes with all of them at once: under steady writes some guarded commit is always in flight, and an ordinary commit of the change loses to it every time. On the session, commit the change with `Commit.overlap_wait_ms`; embedded, with `CommitOptions::overlap_wait` (a commit routed to the leader carries the same). The commit waits up to that long for the commits already in flight on its keys to land, and reserves its keys meanwhile. Commits admitted before it land under the old value; a guarded commit arriving while it waits is refused with `ABORTED`, `reason = TRANSACTION_CONFLICT`, and, retried, sees the new value and is refused with `REVISION_MISMATCH`. A wait that runs out with the earlier commit still in flight refuses the change the same way, applies nothing and gives the reservation back. The allowance is one for the whole turn: time spent waiting for a commit in flight on the same invariant conditions counts against it before the wait on keys. The wait is part of the commit command: it ends no later than the command's statement time (`statement_timeout`), whatever `overlap_wait_ms` asks for, and then fails with `DEADLINE_EXCEEDED`, `reason = QUERY_DEADLINE_EXCEEDED`; a command forwarded to the leader carries what is left of that time. A `Cancel` naming the commit (embedded, `CommitOptions::cancel`) stops it while it still waits, before it is submitted: it fails as cancelled, applies nothing and gives the reservation back, so a later writer can use the key at once. A commit past that point is not stopped, and a lost answer is resolved by its operation. Zero, or no wait, refuses at once on an overlap, as an ordinary commit always does.

**Retrying after an outcome you never heard.** If a commit's reply is lost, retry the same work against the version you originally read. If the first attempt landed, the version moved and the retry is refused, which is how you learn it succeeded; if it did not, the version is unchanged and the retry does the work. The blind retry, which applies the write twice, is what this avoids.

A version stays the commit that wrote the record for as long as the record is there: compaction past the retention window, a reopen, and a copy of the data installed on another member (a Raft snapshot, a repair from another copy) all keep it. Writing the same value again is another write with its own version, so a version read before it no longer matches. A record whose original commit is not known (it came from a store that did not keep it) still reads, but its version cannot be named: asking for it, or committing on the condition of one, is refused with `FAILED_PRECONDITION` and `reason = REVISION_UNAVAILABLE`, nothing applied, until a write replaces the record. No version is ever reported as zero.

Adjacency and counters carry no version. Their rows are folded from operands rather than replaced, so no single commit last wrote one, and a conditional write over them would be a condition on nothing. Asking for their version is refused rather than answered with "nothing is there", and so is conditioning a write on one. Edges added and removed, and counters incremented, are ordered by their merge operator and need no version to be safe under concurrency.

### Invariant refusals

Writing the same key is not the only way two transactions can be incompatible. Two of them can write entirely different keys and still, together, break a condition each of them checked on its own: an edge attached to a node the other is deleting, or a MERGE that created a relationship because it saw none while the other erased the last one. First-writer-wins cannot see either case, because there is no shared key to see it on.

So every mutation states the conditions its result depends on, and the server checks and reserves them before anything is applied. When one of those conditions no longer holds, the commit is refused with gRPC `ABORTED` and `reason = INVARIANT_REFUSED`, distinct from `TRANSACTION_CONFLICT` so that the cause is not misreported as a contended key. Nothing of the refused transaction is applied. The advised retry delay is zero, as for a conflict: re-running the transaction re-reads the state the condition is evaluated against, and waiting changes nothing. In the embedded API this is `DatabaseError::InvariantRefused`.

Conditions that agree do not exclude each other. Any number of transactions may attach edges to one node at the same time: they all state that the node keeps its identity, which is compatible with itself, so a popular node does not serialise the writes that reference it. Only a mutation that destroys the identity excludes them.

A unique index that is still being built is protected the same way. A transaction that takes one of its values has its commit read the stored nodes the build has not reached, and a node there holding the value refuses the commit as a duplicate naming that node (gRPC `ALREADY_EXISTS` / `DUPLICATE_KEY`; in the embedded API `DatabaseError::UniqueViolation`). That read is bounded by `index_build_unique_read_limit`; past it the commit is refused as unresolved, not as a duplicate (gRPC `UNAVAILABLE` / `UNIQUENESS_UNRESOLVED` with a retry delay; `DatabaseError::UniquenessUnresolved`), and the same transaction succeeds once the build is done. An interactive transaction is judged at its commit, as a single statement is.

The exclusion holds in both orders. An edge attached to a node another transaction is deleting is refused when the deletion committed first, and the deletion is refused when the edge committed first: the deleting transaction decided on the edges it saw, and an edge that reached the node after it read them is one it never accounted for. This applies to `DETACH DELETE` too, for an edge of any type, including a type that did not exist when it read the node, so no edge is ever left pointing at a node that is gone.

## Retrying a Write Safely

A write whose reply is lost (a dropped connection, a timeout, a client restart, a change of leader) may or may not have committed. Running it again blindly can apply it twice; giving it up can lose it. Numbering the write removes the guess: a write that carries an **operation reference** takes effect at most once, however often and wherever it is sent again, and the database tells you how it stands.

**Numbering.** A logical client (an *issuer*, 16 bytes you choose once and keep across restarts) is enrolled once per incarnation with `OperationService.EnrollIssuer` (`Database::enroll_issuer` embedded). The reply names the incarnation, the first number to use and the deployment. The client then numbers its writes itself, without a round trip: each new write takes the next number, and a retry keeps the number of the write it repeats. An `OperationRef` is the issuer, incarnation, number and deployment. To survive its own crash, a client persists the reference before sending the write, and the next number with it, and continues with `ResumeIssuer` after restarting. Numbers are an identity, not an order: writes with different numbers may run concurrently and finish in any order.

**Carrying it.** The reference goes on `ExecuteCypherRequest.operation` for a statement that commits on its own, on the session's `Execute.operation`, and for an interactive transaction on `Commit.operation` (or on `Begin.operation`, which the commit then uses when it names none), and on the typed `CreateNode`, `CreateNodesBatch` (one reference for the whole batch) and `CreateEdge`. Embedded, it is `StatementOptions::operation` and `Database::commit_transaction_as`. A statement inside a transaction carries none: the transaction's reference is named on its commit, and a reference on such a statement is refused with `INVALID_ARGUMENT`.

**A retry.** When the write already took effect, the retry runs nothing and is refused with `FAILED_PRECONDITION`, `reason = OPERATION_SETTLED`. The metadata carries `outcome` (`COMMITTED`, `ABORTED`, `UNKNOWN` or `RETIRED`), `commit_ts` for a committed write, and `intent_differs = "true"` when the number was used before for a different write (other query text or parameters), which is a client bug rather than a retry. A commit repeated after its reply was lost answers the same way, even though its transaction is gone: it does not need the old buffer or a replay of its statements.

**Finding out.** `ResolveOperation` reports how an operation stands: `COMMITTED` with its commit timestamp, `ABORTED`, `UNKNOWN` or `RETIRED`. `UNKNOWN` means nothing is recorded *yet*; an attempt may still be on its way, so it is not proof that the write never happened. Resolving with `exclude = true` gives that proof: an operation no attempt has committed is excluded through the log, so the answer is final, `COMMITTED` or `ABORTED`, and an attempt arriving later applies nothing. Exclude before giving the write up or running the work again under a new reference.

**Volatile journals.** A write under `journal: MEMORY` or `CACHE` carrying a reference records its operation in the same log entry as its effects, like any write: the two are durable together or lost together. A write lost with the unsynced end of the log leaves its operation unrecorded, so resolving with `exclude = true` proves it never takes effect, and a retry under the same reference applies once.

**Releasing outcomes.** The database keeps each outcome until you release it. `AcknowledgeOperations` releases the outcomes of chosen numbers you no longer need, in any order, without waiting for the numbers below them; `RetireOperations` releases every number below a bound, including numbers never used. A released number reads as `RETIRED` and admits nothing again. Acknowledging never declares a number nothing is recorded of complete. Each incarnation admits a bounded window of numbers above its retired prefix (`operation_admission_window`, 65 536 by default); a write numbered past it is refused with `OPERATION_SETTLED` and outcome `UNKNOWN`, runs nothing, and is admitted once outcomes below it are released. Release what you no longer need to keep the window open.

**Where the reference is valid.** A reference belongs to the deployment that enrolled it. Another database refuses it with `INVALID_ARGUMENT`, `reason = FOREIGN_OPERATION`, rather than treat it as a new write. A standalone database that grows into a replicated group keeps its deployment, so references issued before the growth stay valid, and any member resolves them after a change of leader; a call that changes records (enrollment, a bound write, an exclusion, an acknowledgement, a retirement) sent to a follower is carried to the leader. A store restored from a `raft-snapshot` backup answers the outcomes the backup holds, but admits nothing new under the incarnations it held: enroll a new one. A `json`, `cypher` or `binary` backup carries the data but no operation records, so the store it is restored into is a new deployment: references issued before the backup are refused there with `FOREIGN_OPERATION`, and its clients enroll again.

**Scope.** Operation references identify writes; they do not authenticate the client. Any client allowed to write to the database can resolve, acknowledge or retire any issuer's operations, so use operation identity within a trusted set of clients until the database authenticates its callers.

## Durability

A write concern is two independent parameters, as in MongoDB. `w` says how many members of the replica group must hold the write before the caller is answered; `journal` says what state each of those members holds it in.

**`w`: how many members**

| `w` | ACK after | Survives | Use for |
|-----|-----------|----------|---------|
| `acks: 0` | nothing is awaited (fire-and-forget) | what any committed write survives; the caller is simply not told whether it committed | non-critical metrics |
| `acks: 1` | the leader holds the write | leader crash only if the write was replicated in time | throughput-sensitive writes that can be lost with their leader |
| `acks: N` | `N` members hold the write, the leader included | the loss of `N - 1` members | a fixed guarantee that does not move with the group size |
| `mode: MAJORITY` (default) | `⌊RF / 2⌋ + 1` members hold the write | the loss of a minority | source-of-truth data, production writes |

A number is always a count of members and never a mode, so `acks: 3` means three members in a group of any size. Asking for more members than the group has is rejected with `INVALID_ARGUMENT`.

**`journal`: what state each counted member holds the write in**

| `journal` | The member counts once the write's log entry is | Survives | Latency |
|-----------|-------------------------------------|----------|---------|
| `JOURNAL` (default) | fsynced | process crash and power failure | the fsync |
| `CACHE` | handed to the operating system, synced later | process crash, not power loss before the sync | a write call |
| `MEMORY` | appended in the process, synced later | nothing before the sync | an in-memory append |

A write concern decides when the caller is answered, never whether or how the write is applied. Every write, `acks: 0` included, goes through the log and is applied on every replica in the same order; no concern writes to one node only.

`CACHE` and `MEMORY` defer the sync of the write's log entry, not the write itself, as MongoDB's `j: false` and PostgreSQL's `synchronous_commit = off` do. The write is validated, logged and applied exactly as under `JOURNAL`, schema changes and bound operations included; only the answer stops waiting for the sync. On a standalone node or an embedded database it is committed and visible to `local` reads the moment the statement returns, and the journal syncs it every `volatile_flush_interval_ms` (100 ms by default), sooner when a `JOURNAL` write or a table flush syncs everything before it. Reads under `majority`, `snapshot` or `linearizable` see it once it is synced: they read the latest state a crash cannot take back, without waiting or forcing a sync, and a read at a named timestamp that covers it is refused with `READ_NOT_READY` until then. In a replicated group the leader answers once its log holds the entry, before the sync, and the write commits once a majority holds it synced, as every write does. A crash before the sync loses the unsynced end of the log as a whole, in log order: never part of a write, and never a write whose successor survived. See [volatile writes](./configuration#volatile-writes). **Never select `CACHE` or `MEMORY` for data that you cannot reconstruct or afford to lose.** A volatile state cannot be confirmed across members, so these two are accepted only with `acks: 0` or `acks: 1`; combining them with a larger `w` is rejected with `INVALID_ARGUMENT`.

Neither axis is ever silently changed to satisfy the other. `acks: 0` is answered at once whatever `journal` says, and a `journal` the server cannot honour for the requested `w` is refused rather than rewritten.

The default is `w: MAJORITY, journal: JOURNAL`, in the embedded library and over every protocol alike: an acknowledged write survives the loss of a minority. Choose a weaker concern explicitly, per request, for writes you can afford to lose.

**After a crash.** A process that is killed (`kill -9`, power loss, a panic that aborts) leaves the journal segment it was writing without the footer a clean shutdown adds. The next start recovers it on its own: every entry that was fsynced, and therefore acknowledged, is kept; a write that was cut off mid-way was never acknowledged and is dropped; the segment is then sealed and the database opens. The log records it at `WARN` as `oplog: sealed a segment left open by an unclean shutdown`, with the number of entries kept and bytes dropped. Nothing needs to be deleted by hand. A damaged entry inside a segment that *was* sealed is different: that is corruption, not an interrupted write, and it is reported rather than cut away.

Replication factor (`RF`) is a deployment-time choice, independent of the write concern. The relationship between the two:

- **`RF` is the total number of replicas** holding a copy of each shard's log.
- **`MAJORITY` waits for `⌊RF / 2⌋ + 1` replicas** to acknowledge the entry before responding to the client.
- Raft tolerates `⌊RF / 2⌋` failed replicas while preserving liveness. So `RF=3` tolerates 1 failure (majority = 2 of 3), `RF=5` tolerates 2 failures, `RF=2` tolerates **zero** failures (majority = 2, cannot lose any), which makes `RF=2` strictly worse than `RF=1` for cluster mode.

A single-node deployment runs at `RF=1`, where `MAJORITY` is functionally equivalent to `acks: 1` because there is only one replica to hear from. Multi-node deployments choose `RF=3` as the smallest quorum-tolerant size, and that is where the distinction between `acks: 1` and `MAJORITY` starts to matter: `acks: 1` acknowledges once the leader has the write, `MAJORITY` waits for the write to survive the loss of the leader.

## Next Step

- [Hybrid Retrieval](./hybrid-retrieval) — multi-modal queries in a single transaction
- [Data Model](./data-model) — nodes, edges, labels, and indexes

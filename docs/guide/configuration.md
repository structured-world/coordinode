---
description: "Every CoordiNode setting: command-line flags, the YAML configuration file and the values that can be changed on a running database, each with its default and whether it needs a restart."
---

# Configuration

CoordiNode resolves its configuration from a single in-code gate that layers
three sources, lowest to highest precedence:

1. **Built-in defaults**, for every setting except `client_access`, which has
   none: the server refuses to start until the file or `--client-access`
   chooses it.
2. **The YAML config file** — `coordinode serve --config <path>`, if given.
3. **Command-line flags**, for the bootstrap-critical settings listed below.

So the command line overrides the config file, which overrides the defaults.
Every setting is a config-file key; only the settings a process needs to start
also have a flag. This page is the full reference for every
setting, the environment variables the binary reads directly, the packaged
config file, and the operating-system limits that matter in production.

## How configuration flows

Pass a config file and override individual values on the command line:

```bash
# File supplies the baseline; --node-id on the CLI wins over the file's value.
coordinode serve --config /etc/coordinode/coordinode.conf --node-id 2
```

A missing `--config` runs on built-in defaults plus any flags. A `--config` path
that cannot be read or contains an unknown key / malformed value is a startup
error — the server fails loud rather than silently falling back.

On a package install the systemd unit points `--config` at the shipped file:

```
/etc/coordinode/coordinode.conf   (YAML)
        |  --config
        v
coordinode.service ExecStart:
  coordinode serve --config /etc/coordinode/coordinode.conf
```

To override one value without editing the file, add a CLI flag through a systemd
drop-in (`systemctl edit coordinode`); the command line beats the file.

## `serve` flags

`coordinode serve` is the default subcommand (running `coordinode` with no
arguments is the same as `coordinode serve`).

The CLI carries only bootstrap-critical settings (bind addresses, identity, data
dir, peers, the TLS identity, the startup fd limit); every fine tunable is a
config-file key with no flag (see "Config-file-only settings" below). Each flag
below (except `--config` itself) has a YAML config-file key with the same name in
`snake_case` (for example `--ops-addr` is `ops_addr`, `--addr` is `grpc_addr`,
`--data` is `data_dir`). The defaults in the table are the built-in defaults that
apply when neither the config file nor a flag sets the value.

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | (none) | Path to a YAML config file. Absent = built-in defaults. A present-but-unreadable or malformed file is a startup error. Has no config-file key (it names the file). |
| `--mode` | `full` | Operational mode. The CE binary supports only `full`. `compute` and `storage` require the Enterprise binary and are rejected with a clear message. |
| `--node-id` | `1` | Numeric node ID, unique within a cluster. Single-node deployments always use `1`. Any value above `1` requires `--peers`. |
| `--addr` | `[::]:7080` | gRPC listen address. Carries the native API and inter-node Raft RPCs. A port already in use fails the start before storage is opened; so does a busy `--rest-addr` or `--ops-addr`. |
| `--advertise-addr` | same as `--addr` | Address other nodes use to reach this node. Set it when `--addr` binds `0.0.0.0` or `[::]` so peers learn the real host/IP. |
| `--rest-addr` | `[::]:7081` | REST/JSON listen address. Present only when built with the `rest-proxy` feature. A port already in use fails the start. Pass port `0` for an ephemeral port. |
| `--ops-addr` | `[::]:7084` | Operational HTTP address for `/metrics`, `/health` (200 while the process runs), `/ready` (200 while the gRPC server serves; 503 while starting, while a joining member waits for its group to add it and catch it up, and from the shutdown signal on), `POST /reload` (reads a cluster member's node identity files again, see [Node identity](#node-identity)), and `GET /blob-gc` / `POST /blob-gc/run` (orphan blob collection status and an immediate pass, see [Orphan blob collection](#orphan-blob-collection)). Bind it to an operators' network: whoever reaches it can read these and ask for a pass, though a pass cannot do more than the collector does by itself. Consensus that stops on a fatal error, such as a failed log write or sync, shuts the process down with a non-zero exit status: after a failed sync the unsynced pages may already be gone, so the node does not carry on; its supervisor restarts it and recovery replays the durable state, which holds every acknowledged write. Run the server under a supervisor that restarts it (`restart: unless-stopped` in Compose, `Restart=on-failure` in systemd). A port already in use fails the start, so a health check on this port can never be answered by another process. Pass port `0` to let the OS assign an ephemeral port (handy in tests). |
| `--pg-addr` | (disabled) | PostgreSQL wire-protocol listen address (for example `127.0.0.1:7085`). Unset = the Postgres frontend is off. Serves SQL over the Postgres Simple Query protocol with trust authentication (no password), so bind it to a trusted interface only. |
| `--data` | `./data` | Data directory. Holds the storage engine state. |
| `--peers` | (none) | Comma-separated peer addresses, for example `node2:7080,node3:7080`. Presence enables Raft consensus, and then the node needs a `node_identity` (see [Node identity](#node-identity)). |
| `--nofile` | hard limit | Open-file-descriptor soft limit requested at startup. Unset raises the soft limit to the hard limit. Unix only. |
| `--tls-cert` / `--tls-key` | (none) | PEM paths to the certificate and private key clients see on the gRPC and REST ports, on a standalone server and on a cluster member alike (the client TLS profile; pure-Rust crypto, no C FFI). Set both to serve clients over TLS 1.3 only; unset = plaintext (single-host dev). Independent of `node_identity`, under which only members are admitted. |
| `--tls-ca` | (none) | PEM path to the CA that issues client certificates. The server verifies a client certificate against it; a client may connect presenting none unless `--tls-require-client-auth` is set. Needs `--tls-cert`. Members are never verified against it: they prove their node identity. |
| `--tls-require-client-auth` | `false` | Require and verify a client certificate (mutual TLS) on incoming client connections. Needs `--tls-ca` and `--tls-cert`. |
| `--client-access` | (none: required) | `principals` or `trusted`: who a client request acts as. The server refuses to start until this flag or the file's `client_access` chooses; nothing chooses `trusted` in their place. See [Client access](#client-access). |

### Config-file-only settings (no CLI flag)

Fine tunables that are not needed to start the process have **no CLI flag** — the
command line is reserved for bootstrap-critical settings (its length is OS-bounded
by `ARG_MAX`). These keys live in the YAML config file only. Defaults apply when
the key is unset.

| Config key | Default | Mutability | Description |
|------------|---------|------------|-------------|
| `max_connections` | (unbounded) | restart | Maximum in-flight requests: on the gRPC port per client connection; on the REST port one shared limit for all transcoded requests together. Not a TCP connection count. |
| `max_request_size_mb` | `16` | restart | Maximum decoded request message size, in MiB. Guards against unbounded-allocation requests. |
| `request_timeout_secs` | (none) | restart | Per-request server-side timeout, in seconds. |
| `shutdown_grace_secs` | `15` | restart | On a stop (SIGTERM, Ctrl+C, a Windows console stop event), how long the server waits, from the stop signal, for open client connections to finish before it closes them, in seconds. A group member first stops its consensus instance (a leader hands its leadership over; the member stays in the group), then closes the connections other members hold to it; only client connections are waited for. The window bounds only that wait: stopping consensus and closing the store come on top of it and depend on the disk. Set it well below the service manager's stop timeout (systemd `TimeoutStopSec`, Kubernetes `terminationGracePeriodSeconds`) to leave them time; it cannot guarantee an exit in time on a disk that hangs. |
| `http2_keepalive_secs` | (none) | restart | HTTP/2 keepalive ping interval, in seconds. Detects half-open connections behind a load balancer. |
| `cache_size_mb` | `64` | restart (embedded: live, `StorageEngine::set_block_cache_bytes`) | Block cache size, in MiB. The read path serves hot blocks from this cache before touching disk. Size it to the blocks reads touch often: a working set larger than the cache is read and decompressed again on every access. An embedded host resizes the cache of a running store: shrinking evicts down to the new size at once, cold data before blocks read often and metadata; growing loads nothing, the cache fills as reads come. |
| `write_buffer_mb` | `64` | restart | Write buffer (memtable) size, in MiB. Larger buffers flush less often at the cost of memory. |
| `retention_window_secs` | `300` (5 minutes) | restart | MVCC time-travel / `AS OF TIMESTAMP` horizon, in seconds, enforced by the storage engine itself (embedded databases honour it too via `StorageConfig`). The GC watermark is held back to at least `now - this`, so history within the window stays queryable; a live snapshot pin can hold it back further, never less. A read older than the horizon is refused with `OUT_OF_RANGE` / `OUTSIDE_RETENTION`. Storage held by the window scales with the updates inside it: every version of a key written within the window is kept, plus the newest one below it. |
| `max_invariant_claims` | `100000` | restart | Ceiling on the invariant claims held by all in-flight write attempts on this node, together. A claim is what a mutation states its result depends on (an endpoint it needs to keep existing, a bound it decided, a pair it observed); a commit writing an edge type that declares a relationship cardinality constraint also holds one claim per pair of that type it changes, so a single transaction changing more pairs than this ceiling is refused. The guard holds one set per attempt until the attempt ends, and refuses a claim beyond this ceiling rather than letting the table grow with load. A refused attempt is answered with `ABORTED` / `INVARIANT_REFUSED` and retries cheaply. Raise it only for workloads that legitimately hold many conditions at once (large scans inside write transactions); reaching it otherwise points at attempts that never end. |
| `max_commits_in_flight` | `10000` | restart | Ceiling on the commits admitted and not yet applied on this node. A commit registers the keys it will write before it validates them and holds that registration until its writes are local state, so the table holds one entry per commit in flight: bounded by write concurrency, not by data size. At the ceiling a commit is refused as retryable backpressure (`RESOURCE_EXHAUSTED` / `WRITE_BACKPRESSURE`) rather than the table growing without limit. Reaching it means commits are not finishing (a stalled replication wait, a member that stopped acknowledging), not that the node is merely busy. |
| `snapshot_wait_ms` | `5` | live (`StorageEngine::set_snapshot_wait_ms`) | How long a read waits for commits that are still landing before it is answered from a view that stops behind them. A snapshot must not cover a commit that has not applied, or the reader sees neither the write nor any sign of it; waiting keeps the view fresh for the microseconds a commit needs to apply, stepping behind is instant but hands back a view older than the reader's own last write, which then conflicts with itself. Raise it to favour freshness under heavy write load, lower it to favour read latency. Zero is the step-behind-only behaviour, measured at 59% false conflicts between writers that shared no keys. |
| `min_free_bytes` | `1073741824` (1 GiB) | live (`SpaceGuard::set_reserve`) | Free disk space below which every write is refused before it reaches the disk, on any filesystem holding a durable data directory. A background monitor reads free space from the filesystem (everything on it counts, not only the database's files) every `free_space_check_ms`, every 250 ms while writes are paused, and sooner when writes under a hard limit have used half the room above the reserve; a write never reads it. The reserve lowers the risk of a full disk but cannot rule it out: another program can take the space between two readings. Below the reserve the node keeps serving reads; writes are answered `RESOURCE_EXHAUSTED` / `STORAGE_FULL` (PostgreSQL `53100 disk_full`); a follower takes no new log entries (heartbeats still pass, so it keeps following its leader) and catches up once space is freed; snapshots and periodic checkpoints wait. The node's own recovery records (index use guards, its consensus vote and log bounds) are still written down to half the reserve; the lower half is kept for the flushes that retire them from their journal. A write that reached a full disk would instead fail inside an fsync of the consensus log, which stops the node until it restarts. `coordinode_storage_free_bytes` and `coordinode_storage_writes_paused` report the state. |
| `resume_free_bytes` | `2147483648` (2 GiB) | live (`SpaceGuard::set_reserve`) | Free disk space every durable data directory needs before refused writes are admitted again; taken as at least `min_free_bytes`. The gap keeps a write that frees a little space from flipping writes on and off. |
| `free_space_check_ms` | `10000` | live (`SpaceGuard::set_check_interval_ms`) | How often, in ms, the background monitor reads free disk space when nothing makes it read sooner. Other programs fill the disk too, so this bounds how long a change they make goes unseen. While writes are paused it reads every 250 ms regardless. Lower it on a disk shared with fast writers; the reading is one statvfs per durable data directory, off the write path. |
| `membership_change_timeout_secs` | `30` | live (`RaftNode::set_membership_settle_timeout`) | How long a membership change (`admin node join`, the promotion that follows it, `admin node decommission`) waits for the previous change to commit before it is refused. Status shows a new member as soon as its change is proposed, before the change commits, and the cluster takes one change at a time, so a command issued the moment status shows the previous result waits here instead of failing. A change commits in one replication round, so running out of this means the cluster has lost the quorum to commit; the command is refused naming the change still in progress. |
| `join_readiness_lag_entries` | `1000` | live (`RaftNode::set_join_readiness_lag`) | How many log entries a joining member may still lack when it is promoted from learner to voter. Small enough that the rest replicates within a few heartbeats once it votes; `0` promotes only a member that holds everything. A member that has not answered at all is never promoted, whatever this is set to. |
| `join_timeout_secs` | `1800` | live, for joins started afterwards (`RaftNode::set_join_timeout`) | How long `admin node join` may take to catch the new member up before the join fails and reports it. Zero is refused. |
| `sole_voter_ready_timeout_secs` | `10` | restart (`MemberOptions::sole_voter_ready_timeout` in embedded mode) | How long the start waits for a node that is its group's only voter (a standalone node, or the first one of a new cluster) to be ready, in seconds. **Why:** such a node elects itself on every start, and until its vote is durable and the entry that opens its term is applied it would refuse its first writes as not the leader. **How:** one time covers the group's membership showing, the node leading by a confirmed vote and its log being applied to the end; it starts once the consensus runs and, on the start that forms a group around a store with data in it, once that data is published as the group's base. The start goes on the moment all three hold. When the time runs out the start fails, names the one that was missing, and leaves the data whole for the next start. **Affects:** only how late a stuck start is reported, never durability, reads, writes or the start of a ready node. **When to change:** raise it (30 to 60) where the disk can stall longer than this right after a start: busy shared storage, a host waking from sleep. Lower it to let a supervisor act on a stuck disk sooner. It changes no election timing, does not bound `admin node join`, and a node of a group with other voters is not waited for. Zero is refused. |
| `raft_snapshot_entries` | `10000` | restart | Entries applied since the last Raft snapshot that trigger the next. A snapshot lets the log before it be dropped: taking one flushes every partition's memtables so the applied entries are on disk, and copies, links and serializes nothing. A member far behind gets the store itself, its files pinned in place and streamed while it is sent, so a busy node snapshots every `entries / write rate` seconds: raise it to flush less often, at the cost of a longer log to keep and to replay after a restart. Zero is refused. |
| `raft_snapshot_log_bytes` | `268435456` (256 MiB) | restart | Bytes the Raft log's segments grow by since the last snapshot that trigger the next, so a few large entries compact the log as a count of small ones would. Sized every second. Zero is refused. |
| `raft_snapshot_min_interval_secs` | `60` | restart | Shortest time between two Raft snapshots the entry count or the log size asks for, however fast the log grows. Time alone never takes a snapshot: a node whose log stays below both thresholds takes none, unless a hard limit refuses a write and a snapshot gives room back, which does not wait for this interval. Zero is refused. |
| `commands_max` | `512` | restart (`MemberOptions::routing` in embedded mode) | Commands that run on this member at once, from every source together: its own clients' unary calls and session commands, statements over the PostgreSQL wire, and the commands other members route here (writes and transactions their clients send, which run here as the leader). A command holds its place from before it runs until it ends, a causal wait it asked for included. A command that finds every place taken waits for one (see `waiting_commands_max`) within its statement time, holding no thread, and places go to waiting commands in the order they began to wait. A command whose time runs out first ends with `DEADLINE_EXCEEDED` / `QUERY_DEADLINE_EXCEEDED` and did not run; one that finds no waiting place either is refused before anything of it runs with `RESOURCE_EXHAUSTED` / `MEMBER_BUSY` and a retry delay, and a member that routed it answers its client the same way, so it is safe to retry. Over the PostgreSQL wire the same refusal is SQLSTATE `53000`. A command routed here with no time limit is refused at once rather than wait. A rollback takes none of these places, so a busy member still runs it; one session runs at most `session_commands_max` rollbacks at once. The default matches the number of threads commands run on. Zero is refused. |
| `session_commands_max` | `256` | restart (`MemberOptions::routing` in embedded mode) | Commands of one session that run at once: one client's session or PostgreSQL wire connection, or the session another member routes its commands here on, so a single busy client or member leaves room for the others. As many more of one session may wait, for a place or for an earlier command of their transaction (which holds no place while it waits for its turn). A command keeps its place, or its waiting place, until its last answer has room in the session's stream, so a client that stops reading its answers stops at these bounds and gets the rest in order once it reads again. Refused past them as above. It also bounds the replies a member may leave unread: past `session_commands_max × (routed_frames_ahead + 4)` the member's routing session is ended with `RESOURCE_EXHAUSTED`, and what still ran for it is stopped, as when the session is lost. Zero is refused. |
| `waiting_commands_max` | `512` | restart (`MemberOptions::routing` in embedded mode) | Commands that may wait on this member at once for a place among `commands_max`, from every source together. A waiting command holds only its request, no thread, and stops waiting when a place frees, its statement time runs out, it is cancelled or its client goes away. A command past it is refused at once as above. Zero turns waiting off: every command past `commands_max` is refused at once. |
| `routed_frames_ahead` | `4` | restart (`MemberOptions::routing` in embedded mode) | Batches of a routed statement's rows sent ahead of the member that routed it taking them. A member that reads slowly holds the statement back rather than its rows piling up here; raise it for large results across links with a long round trip. Zero is refused. |
| `routed_row_batch_bytes` | `1048576` (1 MiB) | restart (`MemberOptions::routing` in embedded mode) | Encoded size a batch of a routed statement's rows grows to before it is sent; a single larger row is sent in a batch of its own. With `routed_frames_ahead` it bounds what one routed answer holds in memory. Zero is refused. |
| `election_profile` | `rack` | restart (`MemberOptions::timing` in embedded mode) | Election and heartbeat timing of the group. `rack`, for servers in one rack or data centre, sends a heartbeat every 150 ms and starts an election after 300 to 600 ms without one, so a failover takes under a second. `personal_fleet`, for members on laptops, phones and home links that sleep, roam and lose packets for seconds, sends one every 2 s and waits 20 to 40 s, so a short outage does not depose the leader. Give every member of a group the same profile. A member cut off from its leader asks the others whether they would vote before it raises the term (pre-vote), so its return never deposes a leader the rest still follow. |
| `election_heartbeat_ms` | the profile's | restart | Replaces the profile's heartbeat interval, in ms. A start whose timing would let a healthy group keep electing (a heartbeat not well below the shortest election timeout, or an empty election window) is refused. Zero is refused. |
| `election_timeout_min_ms` | the profile's | restart | Replaces the profile's shortest election timeout, in ms. Zero is refused. |
| `election_timeout_max_ms` | the profile's | restart | Replaces the profile's longest election timeout, in ms. Zero is refused. |
| `election_preference` | `ordinary` | restart (`MemberOptions::preference` in embedded mode) | When this member stands for election. `ordinary` campaigns once its election timeout expires; `last` waits past every ordinary member's timeout (two to three times the longest), so it leads only when no ordinary member can, and once it leads it hands leadership to an ordinary member as soon as one has caught up. For a phone or a member behind a slow link. |
| `planner_stats_ttl_secs` | `60` | restart (`Database::set_stats_ttl` in embedded mode) | How long the query planner reuses its storage statistics (node counts per label, edge fan-out) before reading them again. Shorter keeps estimates closer to fresh writes at the cost of a counter read and a bounded adjacency sample on each refresh. The statistics steer the choice of plan, never its result. When they cannot be read because a counter or an adjacency list is damaged, the failure is logged as an error naming the key and remembered for the same time, and queries plan with defaults until the next refresh. |
| `index_feed_capacity` | `16384` | restart | Committed writes each text and vector index worker holds until it has folded them into its index. Searches never wait for a worker: the nodes those writes touched are read from the store and evaluated exactly beside the index. Past this many the queue drops, the worker rebuilds its indexes from the store, and until it has, a search reads the whole label from the store (correct, slower). Raise it for write bursts larger than the workers keep up with; each held write costs its written keys in memory. |
| `text_index_batch` | `256` | restart | Committed writes the text index worker folds into its indexes in one step, and node rows one step of its passes writes (while a change of what a type implies is followed). It bounds how long one step holds an index's write lock, which searches of that index wait on, and how much one index commit carries. Zero is refused. |
| `text_index_retry_ms` | `1000` | restart | How often, in ms, the text index worker retries what it could not finish: bringing a text index whose reader could not follow its last write back in line, and refolding temporal states whose fold failed. Searches of such an index are refused with `UNAVAILABLE`, reason `TEXT_INDEX_NOT_READY`, until it is in line; a write whose outcome on the index is unknown keeps it refused until the member restarts. Zero is refused. |
| `temporal_node_copies` | `true` | restart | Copies of temporal node states (TEMPORAL labels only). **What:** the first read of a temporal node's current state rebuilds it from the node's history and keeps a copy beside the node; later reads of the same state take the copy, plus a check of the node's newest history revision, instead of rebuilding. **Why:** a repeated "state now" read of a node with a long history otherwise reads and decodes the whole history every time; with copies its cost no longer grows with the history. **Correctness:** a copy names the history revision it was built from, and a read uses it only when its snapshot sees exactly that revision; a newer commit to the node makes the copy stale, and the next read drops it and rebuilds. A read inside a transaction that itself wrote the node reads the history and builds no copy. Query results never change with this setting. Copies are written locally by each member, never replicated, and not part of backups. With `false` copies are neither read, built nor dropped; copies kept earlier are ignored and stay on disk. **Effect:** one extra small local write the first time a state is read and after each change of the node. The copies of a namespace are held to a bounded working set (64 MiB of copies): the oldest filled are dropped first, also when nobody reads them again, and a copy the store has no room for is not kept. **When to change:** `false` when temporal nodes are written much more often than read (copies go stale before they are read again, so the writes buy nothing) or when disk space matters more than temporal read latency; otherwise leave `true`. |
| `slow_query_ms` | `100` | restart | A Cypher statement that runs at least this long, in milliseconds, is logged at info level under the target `coordinode::slow_query` with its kind (read, write, failed), duration, rows returned and text (the first 2 KiB); parameter values are not logged. `0` logs every statement. Silence it with the log filter `coordinode::slow_query=off`. |
| `auto_advisory` | `true` | restart (`Database::set_auto_advisory` in embedded mode, at any time) | Whether every statement's run is recorded for the query advisor: its count and latency, the plan it last ran with (rendered again only when that plan changes) and, when the client names its call site, N+1 detection. A cursor counts once, at its first page. `false` runs statements without advisor work: `db.advisor.*` then reports only what was recorded before, and `EXPLAIN SUGGEST` still advises on the statement it is given. Query metrics and the slow statement log are not affected. |
| `vector_build_wait_ms` | `30000` | restart (`Database::set_vector_build_wait` in embedded mode; a client changes it for its own Session with `SET vector_build_wait`) | How long a query waits for a vector index still being built, under the `block` online-during-build policy, before it is refused. It is the default for queries that name no bound: a query's own `/*+ vector_build_wait('5s') */` hint overrides it, so a query that can wait longer, or should not wait at all, says so itself. `0` refuses a building index at once. |
| `query_memory_limit_mb` | `256` | restart (`Database::set_query_memory_limit` live in embedded mode; a client changes it for its own Session with `SET query_memory_limit_mb`, and a unary request for itself with its `query_memory_limit_mb` field) | Memory limit of each statement, in MiB: what its operators, index access paths and buffered results may hold at once. Memory is reserved before it is used, so a statement that would need more fails with `RESOURCE_EXHAUSTED`, reason `EXCEEDS_MEMORY_BUDGET` (metadata `requested_bytes`, `used_bytes`, `limit_bytes`), returns no partial result and writes nothing; it is never answered by a slower path that holds less. The administrative ceiling is 4096: a value of `0` or past it is refused at start, and a session or request naming one is refused with `INVALID_ARGUMENT`. A statement also stops at the gRPC deadline of its call (`DEADLINE_EXCEEDED`) and when cancelled (`CANCELLED`). |
| `vector_retired_bytes_budget` | `268435456` (256 MiB) | restart (`Database::set_vector_retired_bytes_budget` live in embedded mode) | Bytes of replaced neighbour lists each vector index lets wait for reclamation. Inserts, updates and removals publish a new list in place of an old one while searches run; a search keeps every list replaced after it began until it finishes, so a slow search holds that memory. Past the budget, a write holds off until running searches release it, and then goes ahead: writes are slowed, never dropped. Per `{label, property}` the server exports the held memory (`coordinode_vector_index_retired_bytes`, `coordinode_vector_index_retired_lists`), the age of the oldest running operation (`coordinode_vector_index_oldest_operation_seconds`), the writes held off and for how long (`coordinode_vector_index_admission_waits_total`, `coordinode_vector_index_admission_wait_microseconds_total`), publications recomputed after losing to a concurrent writer (`coordinode_vector_index_lost_cas_total`), and slot reuse (`coordinode_vector_index_retired_nodes`, `coordinode_vector_index_free_slots`). |
| `index_build_max_running` | `2` | live (`Database::set_index_build_config`; the server applies it at startup) | Index builds this node fills at once. Builds run on the engine, not on the connection of the statement that created the index; the others wait for a seat with their builds accepted, and inspection shows them waiting. Raising it seats waiting builds at once; lowering it lets running builds finish and seats no more until fewer run. Zero is refused. |
| `index_build_older_transactions_wait_secs` | `60` | live, for builds that start afterwards (`Database::set_index_build_config`) | How long an index build waits for the transactions opened before its index existed to end. Such a transaction decided what to maintain without the new index, so the build reads no data until it ends. A build that outwaits this fails: a new index is withdrawn, a rebuilt one kept failed, and the failure names the open transactions. Cancelling a change of what a type implies waits as long for the entries it kept apart to be folded back; past it the cancellation holds, its answer says they are not folded back yet, and they are folded in the background. |
| `index_build_unique_read_limit` | `100000` | live (`Database::set_index_build_config`; the server applies it at startup) | While a unique index is being built, the stored nodes its build has not reached yet have no entries, so a missing entry does not prove a value free. A write that takes a value of such an index has its commit read those nodes, as they stand when the commit is decided, and refuses the write when another node holds the value. This bounds the stored node rows one such commit reads. Past it the write is refused as unresolved, never as a duplicate: the value may be free, and the same write succeeds once the build is done. A larger limit admits more writes during a build at the cost of a longer commit. The same proof, over every node of the label, is made for a unique index whose entries were found disagreeing with their records, until a check verifies or rebuilds it. |
| `index_check_interval_secs` | `86400` | live (`Database::set_index_build_config`; the server applies it at startup) | How often every B-tree index is checked against the records it is derived from, even when no read or write found it wrong. A check reads every record of the label for the entries its values give it and every entry for a record holding its value, repairs each disagreement only while the record and the entry are still as it read them, and marks the index verified once a complete pass finds nothing. A missing entry gives no sign on any read (the lookup just does not find the record), so only a check finds it. A disagreement a read or a write meets starts a check at once, whatever this says; meanwhile lookups in that index answer from the records and its unique values are proved free from them. The member that takes writes runs the checks. `0` checks only on reports and requests (`Database::check_index`). |
| `index_check_repair_batch` | `512` | live (`Database::set_index_build_config`; the server applies it at startup) | The most disagreements one repair commit of an index check writes. Zero is refused. |
| `index_check_memory_mb` | `64` | live (`Database::set_index_build_config`; the server applies it at startup) | Memory, in MiB, one pass of index checks holds the expected entries in. A pass reads every record of the store once for all the indexes being checked, at one snapshot, and compares each index's entries with what the records expect, both sorted, so it never looks an entry or a record up one by one. Past this memory it writes sorted runs to unnamed scratch files under `index-check/` in the data directory, which vanish with the process. A check whose scratch files cannot be written fails with that cause and concludes nothing: it is never verified by a partial comparison, and an index found wrong keeps answering from the records. A check interrupted by a restart reads everything again. A scratch file that reads back shorter or altered fails the check the same way. One record's entries are made all at once and must fit this memory too: a record whose lists make more entries than that fails the check with that cause. The same memory bounds the re-reads and repairs that follow a check. Zero is refused. What the passes cost is exported as counters (`coordinode_index_check_source_rows_total` and `_source_bytes_total` for every record read, `_decoded_rows_total` and `_decoded_bytes_total` for the records of checked labels, `_expected_entries_total`, `_stored_entries_total`, `_spilled_runs_total`, `_spilled_bytes_total`) and the seconds of each phase (`coordinode_index_check_phase_seconds{phase="scan"|"sort"|"compare"|"record"}`). |
| `index_check_max_repairs` | `10000` | live (`Database::set_index_build_config`; the server applies it at startup) | The most disagreements one check repairs entry by entry. Past it, or when a third pass still finds disagreements, the damage is taken as wide and the index is rebuilt into a fresh generation (`REINDEX`), which writers maintain at once and lookups use once it is built. Two records holding one value of a unique index are reported and left as they are: no entry can represent them, and no check changes a record. |
| `index_implication_page` | `512` | live (`Database::set_index_build_config`; the server applies it at startup) | Stored node rows one commit reads while a change of what a type implies (`ALTER NODE TYPE ... SET IMPLIES`, or a schema package changing `implies`) is proved, placing the entries of the nodes the change moves in every index it affects. A smaller page holds a commit's locks shorter and is refused less often by concurrent writers; a larger one finishes in fewer commits. Zero is refused. |
| `index_fold_page` | `512` | live (`Database::set_index_build_config`; the server applies it at startup) | Index entries one commit moves back into an index's own entries once such a change has been put in force or withdrawn; each part of the change it drops from the index counts as one entry. Readers stay exact while the fold runs, and it takes turns, a page at a time, with other such changes being made or concluded. A write overlapping a commit that drops parts is refused as a conflict to retry, so a larger page, which drops more of them together, refuses fewer writes; a smaller one keeps each commit shorter. Zero is refused. |
| `index_maintenance_page_mb` | `64` | live (`Database::set_index_build_config`, as `maintenance_page_bytes`; the server applies it at startup) | Memory one commit of that placement or folding may hold: the rows it reads, the writes it stages and the scratch it grows, each charged before the memory is taken. A page that does not fit is halved and tried again from the same row, committing nothing of the larger one; a single node or entry that alone does not fit stops the work and leaves it to be done, readers staying exact: the statement fails with `RESOURCE_EXHAUSTED`, reason `EXCEEDS_MEMORY_BUDGET` (`DatabaseError::Budget` in the embedded API), and the change's record keeps that refusal. Zero is refused. |
| `index_build_statement_wait_secs` | `60` | live (`Database::set_index_build_config`; the server applies it at startup) | How long a statement or call creating an index or a constraint waits for the index's build, or for the proof of a presence or type constraint or of a label definition over the stored nodes, when it names no bound of its own (a gRPC `CreateConstraint` names one in `wait`; a gRPC schema package names its own in `ready_wait` and waits not at all without one). Past it, the statement returns with the work still running: the index `BUILDING`, the constraint `VALIDATING` and enforced on writes, and the `operation`. The work goes on without the statement and is inspected, awaited and cancelled through that operation (`db.indexBuild`, `db.cancelIndexBuild`; gRPC `GetIndexBuild`, `CancelIndexBuild`). `0` returns once the build is admitted. A statement or call whose own time ends before this wait fails with `DEADLINE_EXCEEDED`, and the work goes on all the same. The same bound covers a change of what a type implies, a schema package's included, that overlaps an earlier change whose index entries are not folded back yet: it waits for them first, and when the bound comes before they are folded it is refused, having changed nothing (`0`: at once). |
| `node_shard` | `0` | restart | The shard whose node rows this engine holds. Node keys carry the shard ahead of the id, and the invariant guard is the one place inside the engine that resolves a node from its id alone, so it needs this to find the row. It must match the shard the statements above run against; the embedded database sets it from its own handle. |
| `registry_heartbeat_ms` | `1000` | restart | Consumer-registry heartbeat coalescing window, in ms. The first heartbeat buffered opens a window, and the window's heartbeats flush as one Raft proposal; a larger window trades freshness for fewer proposals on busy shards. Nothing buffered, nothing runs. Heartbeats come only from a consumer's explicit heartbeat call, never from a change stream reading; they show that the consumer is alive and never end or extend a registration. A scrape of `/metrics` shows each live consumer's `registry_consumer_lag_seqno`, `registry_consumer_lag_age_seconds`, `registry_consumer_heartbeat_age_seconds` and `registry_consumer_retained_bytes` (MVCC consumers are not measured and show NaN), and per space (`log`, `mvcc`) `registry_retained_bytes`: the history kept from the lowest `STRICT` checkpoint, counted once however many consumers share it. Lag age is the age of the oldest committed entry the consumer has not acknowledged; log entries that carry no commit (the entry a leader appends to close a burst of commits, the first entry of its term, a membership change) are not owed. |
| `cdc_batch_size` | `256` | restart | Most entries a CDC change stream reads and sends per poll. Larger batches cut per-poll overhead for a reader far behind; smaller ones keep each poll short. `0` is refused. |
| `cdc_buffer_bytes` | `67108864` (64 MiB) | restart (embedded: live) | Memory for decoded log entries the store holds for its change feeds, across its logs: CDC streams at the head and catching up, session subscriptions and embedded change reads all read through it. Each entry is decoded once while held and shared by every reader, and keeps its own position. Readers of the same interest (the same labels, relationship types, blob choice and namespace, however their lists are ordered) share what that interest selects of each unit too: CDC streams do so while they are open, an embedded reader while it holds a `ChangeFollower` from `Database::follow_changes`. Those selections are held in the same memory, let go with their segment, and dropped when the last reader of the interest leaves; a reader of an interest nobody else follows selects its events itself. Only the entries a read needs are decoded, with a small read-ahead; entries stay held after readers pass them, and when room is needed the oldest segments of the log, in the order they were written, are let go first. An entry a reader still holds stays counted until it lets go. An entry that does not fit is decoded within the reading stream's own room instead. The same size bounds what one stream holds at a time: the events of one read together with the batch they are encoded into for the wire, until the transport takes that batch. A stream reads its next batch only then, so a client that reads slowly holds one batch, and each subscription of a session one. A transaction with more events than fit is sent in fragments, the stream's cursor continuing inside it. Embedded hosts change the held size on a live database with `StorageEngine::set_change_feed_cache_bytes`; a lower size lets go of held entries at once. Retention of the log on disk is unaffected: it still follows the consumers' acknowledgements, and a held entry never makes a position the log let go of readable. |
| `default_read_concern` | `local` | restart | Read concern of a statement that names none and whose session set none: `local`, `majority`, `linearizable` or `snapshot`. A statement's own setting wins, then its session's, then this. A causal read (one that names an index to wait for) needs `majority` or `snapshot`, so with `local` here every causal read must name its level. |
| `default_read_preference` | `primary` | restart | Which member serves a read that names no preference and whose session set none: `primary`, `primary_preferred`, `secondary`, `secondary_preferred` or `nearest`. A `primary` read that reaches a follower is forwarded to the leader. |
| `default_write_concern` | `{ w: majority, journal: journal, timeout_ms: 0 }` | restart | When a write that names no concern, and whose session set none, is acknowledged. `w` is `majority` or a member count, the leader included (`0` answers at once); `journal` is the state each of those members holds the write's log entry in: `journal` (fsynced), `cache` (handed to the operating system, synced later) or `memory` (in the process, synced later). `cache` and `memory` are honoured for `w: 1` only; any other combination with them fails the start. `timeout_ms` bounds the wait for `w` (`0` = none); a write that times out is not rolled back and may still commit. A causal session refuses writes under anything weaker than `w: majority, journal: journal`, including this default. |
| `statement_timeout_ms` | `60000` | restart (embedded host: live, `StatementExecutor::set_statement_timeout`) | How long a statement that names no timeout, on a session that set none, may run, in ms, counted from when this node received it: its wait for a command place, for the state its read needs (an applied log entry, a causal bound, a commit still landing) and, for a write on a member just elected, for what earlier leaders committed, routing to another member, execution and acknowledgement together. `0` sets no limit. A statement names its own with `statement_timeout_ms` on `ExecuteCypherRequest` or a Session `Execute`, and a session with `Configure`; a unary call's gRPC deadline still ends it first when earlier. A statement past its limit ends with `DEADLINE_EXCEEDED`, reason `QUERY_DEADLINE_EXCEEDED`; on a Session only that statement ends. A session's stream sets no limit of its own. The typed node and edge writes of `GraphService` run under this limit too, and under the call's gRPC deadline when earlier. Over the PostgreSQL wire a connection sets its own with `SET statement_timeout` (milliseconds, or a quoted value with a unit: `'2s'`, `'1min'`; `0` for none), returns to this one with `RESET statement_timeout` or `SET statement_timeout TO DEFAULT`, and reads it with `SHOW statement_timeout`; `SET LOCAL` outside a transaction block changes nothing, as in PostgreSQL. Each statement of a multi-statement Simple Query has its own timer, and one past its limit ends with SQLSTATE `57014` (`query_canceled`, "canceling statement due to statement timeout"), ending the message there. |
| `interactive_txn_idle_timeout_secs` | `30` | restart | Idle timeout for an interactive transaction (one started and left open without commit/rollback), in seconds. An open transaction pins an MVCC snapshot and buffers writes; one idle this long ends with its timeout outcome. |
| `interactive_txn_max_bytes` | `268435456` (256 MiB) | restart | Max buffered (uncommitted) bytes per interactive transaction. A transaction whose accumulated writes exceed this is aborted, capping leader memory a client can hold without committing. |
| `interactive_txn_timeout_outcome` | `rollback` | restart (a session sets its own with `Configure.timeout_outcome`; embedded: `Database::set_interactive_timeout_outcome` live, `TransactionOptions::timeout_outcome` per transaction) | What an interactive transaction left idle past its timeout becomes, when its session set nothing: `rollback` discards it, `commit` commits what it holds. A transaction that commits on timeout must name its operation reference when it begins, so its client can learn the outcome (see [transactions](./transactions#multi-statement-transactions)); a statement error aborts a transaction for good, so a failed one is never committed. |
| `autocommit_retry_attempts` | `6` | restart | Runs, in all, of a statement executed without `BEGIN` whose commit is refused for contention, before the conflict is returned. A refused run applied nothing, so the server runs it again from a fresh snapshot. At least `1`; `1` returns the first refusal. Statements of an explicit transaction, ones pinned to a named timestamp and cursor pages always run once. |
| `autocommit_retry_backoff_ms` | `2` | restart | Wait before the second run of a refused auto-commit statement, in ms; each later run waits twice as long as the one before. A commit in flight on the statement's keys does not refuse it: its commit waits for that one to land, in turn behind other commits waiting on the same keys, so a slow one (a catalog change synced through a slow disk) is outwaited rather than met again; only a write that landed past the statement's view refuses it. The next run then waits until a view can hold that write, so for any slower commit stamped before it, and for this backoff on top; a statement with `READINESS_IMMEDIATE` is not held for that view and gets the conflict when there is none yet. The waits belong to the statement: its cancellation or its statement time ends them, and the statement with them. |
| `operation_admission_window` | `65536` | restart | How many client operations an issuer incarnation enrolled from now on may hold above its retired prefix (see [safe retries](./transactions#retrying-a-write-safely)). A bound write numbered past the window is refused, and runs nothing, until the client acknowledges or retires outcomes below it. It bounds the operation records one client can make the database keep, about 100 bytes each. An incarnation keeps the window it was enrolled with. Zero is refused. Embedded: `Database::set_operation_admission_window`. |
| `peer_connect_timeout_ms` | `5000` | restart | How long a member's dial to a peer may take, the TCP connection and the TLS handshake together, in ms. A dial that runs out fails, and the call that needed it fails with it; the next call dials again. Raise it on distant or lossy links where a handshake takes longer. Zero is refused. |
| `peer_call_timeout_ms` | `30000` | restart | How long one call from a member to a peer (a consensus message, a version handshake, a segment piece, a client's BEGIN, COMMIT or ROLLBACK passed to the member that runs it) may take, in ms, before it fails. A client's statement passed on streams its answer back, so the bound covers only the wait for it to start; the client's own deadline bounds the rest. A snapshot sent to a member that is behind is bounded only until that member accepts it (one dial and one call): receiving it, waiting for room and installing it take what the member's disk takes, and the transfer ends early only when the leader changes, either member stops or the connection is lost. A slow disk is therefore no reason to raise it; a slow or distant link is. Zero is refused. |
| `peer_handshake_timeout_ms` | `10000` | restart | How long a connection accepted on a member's gRPC port has to complete its TLS handshake, in ms. A connection that opens one and stalls is dropped at this bound, freeing what it held. Zero is refused. |
| `tcp_keepalive_idle_secs` | `300` | restart | TCP keepalive on every connection the server accepts or makes, to clients and to peers: the longest a connection sits idle before it is probed, in seconds. A peer or client that vanished without closing (a crash, a dropped route) is found within minutes instead of the system's default two hours. On Linux a connection a member made to a peer is also closed once data sent on it stays unacknowledged for as long as an idle one would take to be given up, so a snapshot being sent to a member that vanished lets its data go then. It only lowers the system's setting: a host configured to probe sooner keeps its own. Every connection also sends small messages at once, without the Nagle delay. Zero is refused. |
| `tcp_keepalive_interval_secs` | `1` | restart | The longest between TCP keepalive probes once they start, in seconds; the system's probe count decides how many go unanswered before the connection is closed. Only lowers the system's setting. Zero is refused. |
| `wire_compression_level` | `3` | restart | Inter-node gRPC transport zstd compression level (C-zstd `1`..=`22`). Default `3` is zstd's standard default (~9x reduction on Raft batches); raise on a bandwidth-constrained link. Independent of the on-disk codec. |
| `scrub_enabled` | `false` | restart | Whether the background integrity scrub runs (each node verifies its own on-disk block checksums). A pass reads every block, so it is off unless enabled. |
| `scrub_interval_secs` | `604800` (7 days) | restart | Seconds between background scrub cycles. |
| `scrub_throttle_ms` | `50` | restart | Pause between SST scans during a scrub so it yields I/O to production; `0` runs at full speed. |
| `maintenance_mb_per_sec` | unset (unthrottled) | live (`StorageEngine::set_maintenance_rate`, bytes per second) | MiB per second the node's background maintenance reads and writes at most: every compaction of every partition and `STORAGE COLUMNAR` table, and the scrub, draw from this one budget, so together they cannot saturate the disk the foreground needs. A budget too low for the write rate lets compaction fall behind until write backpressure engages. Unset or `0` leaves maintenance unthrottled. |
| `maintenance_backoff_ms` | unset (off) | live (`StorageEngine::set_maintenance_backoff`) | Smoothed read latency, in ms, above which the maintenance budget backs off, down to 5% of its rate, until the device answers faster again; it climbs back once the latency is 20% under this. Applies only while `maintenance_mb_per_sec` sets a rate. Unset or `0` keeps the budget at its rate. |
| `compaction_strategy` | `leveled` | restart | How every partition's and `STORAGE COLUMNAR` table's compactions are chosen. `leveled` keeps each level a fixed size ratio over the one above. `planned` plans merges for query throughput over a round of compactions, from the share of point reads and scans each tree has served, and sizes them to the maintenance budget (`maintenance_mb_per_sec`), so set a budget with it. |
| `write_slowdown_mb_per_sec` | unset (off) | live (`StorageEngine::set_write_slowdown_rate`, bytes per second) | MiB per second client writes are held to while a partition is past its slowdown threshold (`backpressure`): each commit waits its turn at this rate, so writes slow down well before the stop threshold refuses them. Unset or `0` lets writes run at full speed until the stop. |
| `vector_locality_depth` | unset (off) | restart | How far the vector truth tier's values may interleave across blob files before a compaction rewrites them in key order, so a scan over the vectors (an index build, a quantizer calibration) reads runs of adjacent values. A relocation costs at most half again what the compaction writes anyway. Unset or `0` never relocates for locality. |
| `scan_read_ahead_bytes` | `262144` (256 KiB) | restart (embedded: live, `StorageEngine::set_scan_read_ahead`) | Bytes a scan reads ahead of itself in one request at most. A scan that finds its blocks in the block cache reads nothing. One that misses reads block by block until it has read two in a row, then in windows that double from 8 KiB up to this size, so a scan of data far larger than the cache costs a few requests a megabyte instead of one a block; a seek that reads a block or two reads as it would without. `0` reads nothing ahead. A live change applies to scans opened after it. |
| `blob_block_bytes` | `8192` | restart | Size below which the separated values of a blob file (blobs, vectors) share a block, compressed together. A larger block packs more and makes each point read of a value in it decode more. `0` compresses every value on its own. Only blob files written after a change take it; a file records the frames it was written with. |
| `blob_chunk_bytes` | `262144` | restart | Size above which a separated value is stored in chunks of this many bytes, each compressed on its own. Held between 4 KiB and 256 MiB. Only blob files written after a change take it. |
| `blob_file_dictionary_bytes` | `65536` | restart | Bytes of the dictionary each zstd blob file builds from its own first small values. Every value up to the chunk size then has a frame of its own compressed with that dictionary, so a point read decodes that value alone; the files take about 30% more space than shared blocks. `0` builds none, and small values share blocks of `blob_block_bytes`. Applies to blob files compressed with zstd. |
| `columnar_encoded_from_level` | `3` | restart | The first LSM level whose `STORAGE COLUMNAR` column pages are encoded with a light codec chosen per page; the levels above keep plain pages, which a read serves without decoding. `7` or more keeps every level plain. |
| `checkpoint_enabled` | `false` | restart | Whether periodic local checkpoints are taken (the base for WAL-replay repair when no healthy replica is available). On the data's file system a checkpoint hard-links the store's tables and writes out only the rows still in memory and the unfinished part of the log; with `checkpoint_dir` on another file system, or on one without hard links, each checkpoint copies every table whole. A linked one keeps every table compaction replaces after it: on data that is rewritten, each retained checkpoint grows toward a second copy of the store. Off by default; enable it where that space buys repair without a replica (a standalone node), and size `checkpoint_keep` to the disk. |
| `checkpoint_interval_secs` | `3600` (1 hour) | restart | Seconds between periodic checkpoints. A rebuild from the latest checkpoint replays the Raft log from the oldest entry the checkpoint lacks, so the log is kept from there: a longer interval keeps more log on disk. |
| `checkpoint_dir` | `<data_dir>/checkpoints` | restart | Directory this node's checkpoints are written under, and the only one a repair looks for them in; each node needs its own. The node keeps the Raft log its newest usable checkpoint there needs, from its start on. On the data's file system a checkpoint links the tables, elsewhere it copies them whole. When changing it, move the checkpoints along: those left behind serve no repair and hold no log. |
| `checkpoint_keep` | `3` | restart | Number of recent checkpoints to retain; older ones are pruned. |
| `blob_gc_grace_secs` | `86400` (24 hours) | live (`Database::set_blob_gc_policy`) | Least time a blob chunk nothing holds any more is kept before it is collected. The MVCC retention window (`retention_window_secs`) raises it when longer, and a reader, retained history, a lagging change-stream consumer or an upload in progress holds a chunk longer still: the grace is a minimum, never a promise of when the space returns. See [Orphan blob collection](#orphan-blob-collection). |
| `blob_gc_upload_expiry_secs` | `3600` (1 hour) | live (`Database::set_blob_gc_policy`) | How long an upload may stay admitted without being published before it is fenced and its chunks collected. An upload is published milliseconds after its bytes are written unless the process failed in between, so this only ever reaches uploads nobody will finish; a late attempt to publish one is refused. |
| `blob_gc_batch` | `1024` | live (`Database::set_blob_gc_policy`) | Most items one collection pass takes from each of its queues (released chunks whose grace has passed, expired uploads, retired copies to delete). A longer backlog is worked through in further passes straight after. Zero is refused. |
| `blob_gc_reconcile_interval_secs` | `86400` | live (`Database::set_blob_gc_policy`) | Interval between reconciliations of blob accounting against the blobs that hold chunks. A reconciliation corrects a count that drifted, gives a released chunk a lost collection record back, and collects stored bytes nothing names; one also runs before anything is collected for the first time. Zero is refused. |
| `blob_gc_reconcile_max_contents` | `1000000` | live (`Database::set_blob_gc_policy`) | About how many distinct chunks one reconciliation holds in memory at a time, some 100 bytes each; a store with more is reconciled in slices, each rereading the blob records. Zero is refused. |
| `blob_gc_compact_after_mb` | `64` | live (`Database::set_blob_gc_policy`) | MiB of blob payload deleted since the last compaction at which the next one runs to return their space. A compaction rewrites the blob partition's index and the value files it relocates, so it waits for a value file's worth (64 MiB) to be gone: such a file is then dropped whole instead of rewritten. `0` compacts after every cleanup, which returns space soonest at the cost of foreground latency under steady deletion. |
| `blob_gc_compact_after_secs` | `600` | live (`Database::set_blob_gc_policy`) | Longest deleted payload waits for its compaction when less than `blob_gc_compact_after_mb` was deleted. |
| `blob_gc_retry_interval_secs` | `60` | live (`Database::set_blob_gc_policy`) | How soon collection tries again while work is held: by an upload in progress, by a reader or retained history keeping deleted bytes from the compaction that frees them, or after a failure. Collection otherwise sleeps until a deletion wakes it or the earliest grace ends. Zero is refused. |
| `trigger_max_cascade_depth` | `10` | live (setParameter) | Async AFTER COMMIT cascade-depth cap. A self- or mutually-triggering chain deeper than this is dead-lettered as a cascade overflow rather than looping. Per-trigger `CASCADE_LIMIT n` overrides it. |
| `trigger_default_retry_attempts` | `3` | live (setParameter) | Default total execution attempts for an AFTER COMMIT trigger that declares no `ON ERROR` clause, before its event is dead-lettered into `trigger_failures`. Per-trigger `ON ERROR RETRY n` overrides it. |
| `trigger_default_backoff_ms` | `1000` | live (setParameter) | Default base retry backoff in ms for AFTER COMMIT triggers with no `ON ERROR` clause; per-attempt wait is `backoff * 2^attempt`. Per-trigger `WITH BACKOFF ms` overrides it. |
| `trigger_dispatch_interval_ms` | `1000` | restart | Shortest gap between two passes of the leader's AFTER COMMIT dispatch worker, in ms. The worker wakes on each replicated write and at the earliest scheduled retry; with nothing queued it does not wake at all. |
| `namespace_idle_close_secs` | `300` | live (`Served::set_session_limits`) | Seconds a namespace's session stays open with no command reaching it. A session opens on the first command naming its namespace and holds the namespace's trees and indexes open; once closed it reopens on the next command. A session holding an open transaction stays open. |
| `max_open_namespaces` | `1024` | live (`Served::set_session_limits`) | Namespace sessions a member keeps open at once. Past it the session idle longest closes; a command naming another namespace while every open session is in use is refused as busy (`MEMBER_BUSY`). Zero is refused. |
| `extensions` | empty | restart | Settings belonging to a distribution built on top of this server; see below. |

The three `live` knobs are runtime-tunable on a running database by an owner via
the privileged setParameter surface, without a restart; the config file sets
their startup value.

### Orphan blob collection

Deleting or replacing a blob (a `BlobService` blob, an S3 object) releases its
chunks; a background collector on each node returns their space, with nothing
for a client to scan, compact or restart. A chunk another blob still holds is
never touched. A chunk nothing holds is kept through its grace
(`blob_gc_grace_secs`, at least the retention window) and for as long as a
reader, retained history, a lagging change-stream consumer or an upload in
progress needs it; then it is retired, its bytes deleted, and the blob
partition compacted, which frees the files it empties. Collection is the
store's own work: on a disk below its free-space reserve, or an endpoint at its
hard limit, where client writes are refused, it still runs, from the part of the
reserve kept for the store's recovery records, since it is how that room comes
back. Uploads never published are
collected after `blob_gc_upload_expiry_secs`. Collection is checked against
the blob records periodically (`blob_gc_reconcile_interval_secs`) and before
it first deletes anything; a record that does not decode makes ownership
unknown, and nothing is collected until it is gone.

The collector sleeps until a deletion wakes it or the earliest grace ends; it
does not poll an idle node, and runs at most one pass a second however many
deletions wake it. Its work is bounded per pass (`blob_gc_batch`), it
compacts once a value file's worth of payload is gone or the oldest deletion
has waited `blob_gc_compact_after_secs`, its compactions draw on the
maintenance budget (`maintenance_mb_per_sec`), and
near a full disk it uses the room kept for maintenance, since collection is
what brings room back. A member of a group that holds other members collects
nothing, as it accepts no blob writes. A hard-linked checkpoint keeps the
files it shares until it is pruned, and the collector does not erase media
securely.

On the [ops port](#ports), `GET /blob-gc` returns the collector's status as
JSON: released chunks waiting and how many are due, the oldest of them and
when the next falls due, unpublished uploads, retired copies awaiting
deletion and their bytes, whether a compaction still owes space back, what
has been reclaimed (payload chunks and bytes deleted, and bytes the blob
partition shrank by), the blob partition's size and its unreturned garbage,
why collection is stopped if it is, and the last pass. `POST /blob-gc/run`
runs a pass now and returns what it did; `POST /blob-gc/run?reconcile=true`
reconciles as well. A pass run this way is the one the collector runs by
itself: it cannot shorten the grace or pass a reader, history or an upload.
`/metrics` carries the same figures as `coordinode_blob_gc_*` and
`coordinode_blobstore_*` series. An embedded database exposes them as
`Database::blob_gc_status` and `Database::run_blob_gc`.

### Settings for a downstream distribution

`coordinode-server` can be linked as a library and extended, which is how the
Enterprise build is assembled. Anything an extension needs to be told goes
under `extensions`, keyed by the extension's own name:

```yaml
extensions:
  pitr:
    enabled: true
    target: /var/lib/coordinode/pitr
    interval_secs: 3600
```

The base server never reads this table: it passes each key through to whatever
registered under that name, which parses its own shape. That is also why keys
inside `extensions` escape the strict unknown-key check applied to the rest of
the file, so a typo there surfaces from the extension rather than at startup.
Running the stock build, leave the table out.

### TLS trust and self-signed certificates

Local TLS private keys must be ECDSA P-256/P-384 or Ed25519. RSA private
identities, including RSA inside PKCS#8, are rejected before activation.
RSA certificate issuers and peer signatures remain supported for verification;
an ECDSA server certificate signed by an RSA CA is supported. Rejected identity
rotation retains the last valid identity and reports the failure.

The REST proxy only transcodes requests and forwards credentials to the database.
It does not install a JWT verifier or independently authorize requests. Its TLS
connections use the same provider selected by the embedding host.

`tls_cert`, `tls_key`, `tls_ca` and `tls_require_client_auth` make up the
client TLS profile. It serves applications on the gRPC port and on the REST
port (`rest_addr`), on a standalone server and on every member of a cluster
alike, and it is independent of the node identity members prove to each other
(see [Node identity](#node-identity)): neither takes its certificate, key or
trust anchors from the other's settings, so renewing a node identity never
changes the certificate clients verify, and replacing the client certificate
never changes inter-node trust. Give `tls_cert` the DNS names or IP addresses
your applications connect to. An operator may issue client and node
certificates from one CA; the profiles still stay apart.

With `tls_cert` and `tls_key` set, both ports serve TLS only, TLS 1.3 only,
whether or not a client presents a certificate of its own; HTTP/2 over TLS is
spoken only once ALPN selected `h2`. With `tls_ca`, client certificates are
verified against it, and with `tls_require_client_auth` a client without a
valid one is refused. Without `tls_cert`, clients connect in plain text, on a
standalone server and on a member alike. A certificate naming a node identity
is never accepted as a client certificate. The REST port serves transcoded
HTTP only, and native gRPC is served on the gRPC port: native gRPC sent to the
REST port is refused with `UNIMPLEMENTED`. Its calls run under the gRPC
port's `request_timeout_secs`, and under `max_connections` as one limit shared
by all REST calls together (the gRPC port applies it per connection); it stops
within the same `shutdown_grace_secs` window.

A verified client certificate identifies its client on the gRPC port. The
client is named by the certificate's full subject distinguished name, scoped
to the CA that signed the certificate: the nearest intermediate of the
verified chain, or the `tls_ca` certificate when it signed the client
certificate directly. The subject alternative names and the client's address
play no part. Two certificates with different subjects are two clients. The
same subject from two CAs is two clients too. A certificate reissued with the
same subject, encoded the same way, under the same CA key is the same client
under a new credential; the same name spelled in another string type or
attribute order is another subject. The identity is read once, when the
connection is accepted. A certificate chain that does not verify then refuses
the connection, with or without `tls_require_client_auth`. With
`tls_require_client_auth`, a connection whose certificate has an empty subject,
or a subject longer than 1024 bytes in the form below, is refused. Without it,
such a connection carries a certificate that proves no principal: under
`client_access: principals` its requests are refused, with or without an API
key, and under `client_access: trusted` they are served as every request is.
The REST port does not yet read a principal from a client certificate: under
`principals` a REST request that presents one is refused the same way (see
[Client access](#client-access)). The subject is
written as an RFC 4514 string: RDNs from last to
first, attributes of one RDN joined by `+` in encoded order, and each
attribute as its dotted OID, `=#` and the hex of its whole DER value
(RFC 4514 §2.4). For example `CN=alice` in UTF8String is
`2.5.4.3=#0c05616c696365`. The issuing CA is
`x509-issuer-spki-sha256:` followed by the SHA-256 of that CA's
SubjectPublicKeyInfo, in lowercase hex.

The server refuses to start, before it binds a port, opens its store or joins
a cluster, when `tls_cert` is set without `tls_key` or the reverse, when the
key is not of a supported local identity algorithm, when the key is not the
certificate's, when `tls_ca` cannot be read or holds no usable CA, or when
`tls_ca` or `tls_require_client_auth` is set without `tls_cert` and
`tls_key`. The node identity never stands in for the client certificate.
`tls_cert`, `tls_key` and `tls_ca` are read once at startup; replacing those
files takes effect on the next start.

There is no "skip verification" switch: a client certificate is always verified
against `--tls-ca`, which is the trust root. For a single self-signed server
certificate, clients point their trust at the certificate itself: a self-signed
cert is its own trust anchor. If you want no certificate management on a
standalone server, leave client TLS off (the default) and serve plaintext on a
trusted network, rather than running TLS without verification.

### Client access

`client_access` says who a client request acts as, and must be set: a
configuration that sets neither value refuses to start, and nothing (an absent
setting, a missing credential, a failed authentication) ever selects full trust
in its place.

| Value | What a request acts as |
|-------|------------------------|
| `principals` | The principal its credential proves: the client certificate its connection presented (see above), or an API key from `api_keys`. Its rights are the grants that principal holds (`GRANT ... TO PRINCIPAL ...`). A request that proves none is refused `UNAUTHENTICATED`. |
| `trusted` | Every caller with full trust, as one trust domain. No caller is told apart from another. |

**Why.** A deployment that serves more than one application, or any network
it does not control, needs every request tied to who sent it, so the grants of
each namespace decide what it may read and change. A deployment whose every
client is one trusted application on a closed network may choose `trusted`,
and that choice is written down rather than assumed.

**How.** Under `principals` every client entry acts as the request's
principal: statements and sessions, Graph and Vector, schema publication and
the other schema calls, blobs, text search and change streams, each checked
against the principal's rights in the namespace it names. Operation control
(enrolling an issuer, resolving its operations) is the deployment's: an issuer
belongs to the principal that enrolled it, by its subject and trust scope, and
an outcome stays resolvable by its owner after the namespace it wrote in is
dropped. A request presents one credential: a certificate and a key together
are refused. An API key is accepted only over TLS. The PostgreSQL port
(`pg_addr`) verifies no credential, so under `principals` it refuses every
query; it serves only under `trusted`. A member running `principals` runs no
command another member routes to it acting with full trust, so every member of
one deployment sets the same value.

**Effects.** Under `principals` each statement, typed call and change-stream
batch reads the principal's rights from the access catalog in the store:
its deployment rights, its grant on the namespace and, where it holds roles,
those roles. How many reads that takes grows with the roles it holds.
`trusted` reads nothing and isolates nothing.

**REST under `principals`.** The REST port does not yet read a principal from
a client certificate. Under `principals` it serves only clients that
authenticate with an API key and present no client certificate, which needs
`api_keys` and leaves `tls_require_client_auth` off: with it on, a REST client
without a certificate fails the TLS handshake, and one with a certificate is
refused. The gRPC port serves both kinds of credential.

**Cluster administration under `principals`.** Changing the cluster's
membership (join, remove, replace, decommission) needs a credential like
every other client call, and no principal's right covers it: under
`principals` a client's membership change is refused `PERMISSION_DENIED`.
A member's own graceful decommission, which it forwards over its node
connection, is not a client call and still works.

**When to change.** Set `principals` with `tls_cert`/`tls_key` and at least one
source of principals: `tls_ca` for client certificates, or `api_keys`. The
start is refused otherwise. Set `trusted` only where every client shares one
trust boundary, and never on an address other networks reach. Restart to
change.

`api_keys` lists the API keys of the deployment, under `client_access:
principals` only (the start is refused under `trusted`). Each entry is:

| Field | Meaning |
|-------|---------|
| `sha256` | The SHA-256 of the key, 64 hex digits. The key itself is never stored in the configuration. |
| `subject` | The principal's subject the key proves. |
| `trust_scope` | The scope the subject belongs to, the second half of the principal's name. |

A client sends the key in the `x-coordinode-api-key` metadata (on REST, the
same HTTP header), over TLS. Replacing a key with a new one naming the same
`subject` and `trust_scope` keeps the principal and its grants: list both
during the change, then remove the old entry. The same key listed twice
refuses the start. Restart to change.

```yaml
client_access: principals
api_keys:
  - sha256: 3f5e...c1d2
    subject: ledger-service
    trust_scope: deployment-keys
```

### Node identity

Members of a cluster authenticate each other on every connection, in both
directions, with node identities: X.509-SVIDs, certificates carrying exactly one
SPIFFE ID (`spiffe://trust-domain/path`) as a URI name. A member is bound to its
SPIFFE ID when it joins, and its peers admit it under that identity alone, only
as the member it is bound to and only in the roles it holds. An address says
where to find a member, never who it is. There is no plain-text peer channel and
no setting that turns verification off.

A node with `--peers` needs a `node_identity` section (config file only):

```yaml
node_identity:
  # The node's certificate chain, leaf first, and its key (PEM).
  cert: /etc/coordinode/identity/node.crt
  key: /etc/coordinode/identity/node.key
  # Per SPIFFE trust domain, the CA certificates (PEM) that issue its
  # identities. A peer is trusted only under its own domain's bundle.
  trust_bundles:
    prod.example: /etc/coordinode/identity/bundle.pem
  # Joining nodes only: the deployment they join, as the first member's
  # cluster status (or its startup log line "deployment") reports it, and
  # the members they learn the membership from, each with its identity.
  # deployment: 9f0c2e7a5b1d4c3e8a6f0b2d4e6a8c0e
  # enroll_from:
  #   - addr: node1:7080
  #     identity: spiffe://prod.example/db/node1
```

The SPIFFE path is the operator's choice; nothing about its layout is assumed.
Give each member its own identity: two members proving one identity cannot be
told apart, and the second is refused. The first member of a cluster leaves
`deployment` unset; it records a fresh deployment identity when its group forms
(a standalone server records one on its first start). A node configured with a
deployment its store does not belong to refuses to start and names both.

The gRPC port serves clients and members alike, each under its own profile. A
member dialing a peer names the reserved server name `peer.coordinode.invalid`
in its TLS handshake, and only that name selects the node profile: the node
certificate, a mandatory node identity of the caller, and the inter-node
services. Any other server name, or none (as when a client connects by IP
address), selects the client profile above. The name selects and grants
nothing: a caller naming it without a valid node identity is refused, never
served as a client, and anyone may see a member's node certificate that way
without gaining access. The node identity is used only between members; the
REST port never presents it. Every inter-node service (consensus, version
handshake, segment transfer, routed commands) refuses a connection that proves
no node identity before reading what it sent, and a node connection reaches
no client service, except a member forwarding its own graceful decommission to
the new leader. A member executes commands other members route to it only
while the membership it applied names it under its own identity: a node that
has not joined, or whose removal it applied, refuses them. It also executes
them only for a sender of its own deployment whose node identity that applied
membership binds to a member, checked as the routing session opens and again
before every command on it: a member refuses a node certified by the same CA
that the group never added, or whose removal that member applied, and the
refused node reports `NOT_SERVING` to its clients, which go to a member that
serves. A
member running with `client_access: principals` runs no routed command acting
with full trust, whatever the sending member chose; mixing `principals` and
`trusted` members in one deployment leaves the `trusted` ones unable to route
to the others. A client
certificate never counts as a node identity, even one from the same CA. An
application may present an X.509-SVID of its own; it is a client as long as
its trust domain is not one of `trust_bundles`. A certificate naming a SPIFFE
ID in one of those trust domains is refused as a client certificate.

Renewed certificates and changed trust bundles take effect without a restart:
write the new files in place and send the process `SIGHUP` (Unix) or `POST
/reload` to its ops port (every platform). The files are read and validated as
a whole first; a set that does not validate (a key that does not match, a
certificate no bundle trusts, another identity than the node has) is refused,
logged, and the last valid set stays in force. Connections made under trust that
was withdrawn, or with a certificate that expired, stop carrying traffic. A new
identity is a new member, not a renewal: a node that left the cluster joins
again under a new identity, its old one stays refused.

Single-node start, for development on this machine (every caller trusted, every
port on loopback):

```bash
coordinode serve --data /var/lib/coordinode --addr 127.0.0.1:7080 \
  --rest-addr 127.0.0.1:7081 --ops-addr 127.0.0.1:7084 --client-access trusted
```

Three-node cluster (run on each host, adjusting `--node-id`, `--addr`, the peer
list and the identity files in the config file, which also sets
`client_access`):

```bash
coordinode serve --config /etc/coordinode/coordinode.conf --node-id 1 \
  --addr 0.0.0.0:7080 --advertise-addr node1:7080 \
  --peers node2:7080,node3:7080 --data /var/lib/coordinode
```

## Environment variables

Logging is controlled through the environment (the standard Rust ecosystem
knobs), independent of the config file. The binary reads these directly,
regardless of how it was launched:

| Variable | Default | Description |
|----------|---------|-------------|
| `RUST_LOG` | `info` | Log level filter. Standard env-filter syntax, for example `RUST_LOG=warn,coordinode_query=debug`. |
| `COORDINODE_LOG_FORMAT` | `text` | Log output format. `text` for human-readable, `json` for structured logs to ship to a collector. |

On a package install set these via a systemd drop-in (`systemctl edit
coordinode`):

```ini
[Service]
Environment=RUST_LOG=warn,coordinode_query=debug
Environment=COORDINODE_LOG_FORMAT=json
```

## Ports

| Port | Protocol | Purpose |
|------|----------|---------|
| 7080 | gRPC | Native API and inter-node Raft |
| 7081 | HTTP/REST | JSON transcoding (with the `rest-proxy` feature) |
| 7084 | HTTP | `/metrics`, `/health`, `/ready`, `/version`, `POST /reload`, `GET /blob-gc`, `POST /blob-gc/run` |
| 7085 | PostgreSQL wire | SQL over the Postgres protocol (opt-in via `--pg-addr`; trust auth) |

Bind the ops address to loopback in production and scrape it through a reverse
proxy, or keep it internal to the host's monitoring network.

## Packaged config file (RPM / DEB)

The `.rpm` and `.deb` packages install `/etc/coordinode/coordinode.conf` (the
YAML config file the unit passes to `--config`) and mark it as a configuration
file, so your edits survive package upgrades (`%config(noreplace)` on RPM, a
dpkg conffile on DEB). It ships with every key documented; uncommented keys set
the default value, commented keys show it. Excerpt:

```yaml
# Operational mode (CE supports only "full").
mode: full

# Numeric node id. Single-node = 1; a value above 1 needs a non-empty peers list.
node_id: 1

# gRPC listen address (native API + inter-node Raft).
grpc_addr: "0.0.0.0:7080"

# REST/JSON listen address (transcoded from gRPC by the embedded proxy).
rest_addr: "0.0.0.0:7081"

# Operational HTTP listen address: Prometheus /metrics, /health, /ready.
ops_addr: "127.0.0.1:7084"

# PostgreSQL wire-protocol listen address. Unset = off. Trust auth only, so
# bind it to a trusted interface (loopback / internal network).
# pg_addr: "127.0.0.1:7085"

# Data directory. Owned by the coordinode system user.
data_dir: /var/lib/coordinode/data

# Storage topology. Empty = a single endpoint at data_dir. Declare endpoints to
# spread storage across disks (see "Storage topology" above for every key):
# storage:
#   endpoints:
#     - { id: nvme-hot, path: /mnt/nvme0, media: nvme, durability: durable, tier: hot }
#     - { id: hdd-cold, path: /mnt/hdd0,  media: hdd,  durability: degraded, tier: cold }
#   oplog:                  # see "Oplog" above
#     sync_method: full
storage:
  endpoints: []

# Cluster peers (empty = standalone). For HA list the other members:
# peers:
#   - "node2.internal:7080"
#   - "node3.internal:7080"
peers: []
# How long a membership change waits for the previous one to commit.
# membership_change_timeout_secs: 30
# Entries a joining member may lack when it is promoted, and how long a join may take.
# join_readiness_lag_entries: 1000
# join_timeout_secs: 1800
# How long the start waits for a node alone in its group to lead and apply its log.
# sole_voter_ready_timeout_secs: 10
# When a Raft snapshot is taken: entries or log growth (bytes), no sooner
# than the minimum interval (s) after the last.
# raft_snapshot_entries: 10000
# raft_snapshot_log_bytes: 268435456
# raft_snapshot_min_interval_secs: 60
# Commands that run here at once (all, one session), clients' and routed
# ones together, how many more may wait for a place (0: none), and how a
# routed statement's rows go back (batch bytes, batches ahead).
# commands_max: 512
# session_commands_max: 256
# waiting_commands_max: 512
# routed_frames_ahead: 4
# routed_row_batch_bytes: 1048576
# How long the planner reuses its storage statistics.
# planner_stats_ttl_secs: 60
# Log statements running at least this long (ms); 0 logs every statement.
# slow_query_ms: 100
# Record every statement for the query advisor; false leaves only EXPLAIN SUGGEST.
# auto_advisory: true
# Committed writes a text/vector index worker holds before it rebuilds.
# index_feed_capacity: 16384
# Writes the text index worker folds per step, and how often it retries a
# lagging text index (ms).
# text_index_batch: 256
# text_index_retry_ms: 1000
# Copies of temporal node states for repeated reads of the same state.
# temporal_node_copies: true
# How long a query waits for a vector index still being built (ms).
# vector_build_wait_ms: 30000
# Memory limit of each statement (MiB), at most 4096.
# query_memory_limit_mb: 256
# Replaced-list memory a vector index holds for running searches before
# writers hold off (bytes).
# vector_retired_bytes_budget: 268435456
# Index builds filled at once, and how long one waits for older
# transactions to end (s).
# index_build_max_running: 2
# index_build_older_transactions_wait_secs: 60
# Stored rows one commit reads to prove a value free in a unique index
# still being built.
# index_build_unique_read_limit: 100000
# How long a statement creating an index waits for its build (s).
# index_build_statement_wait_secs: 60
# How often every B-tree index is checked against its records (s; 0 = only
# on reports and requests), repairs per commit, memory a check pass holds
# before it spills to scratch files (MiB), and repairs a check makes before
# it rebuilds instead.
# index_check_interval_secs: 86400
# index_check_repair_batch: 512
# index_check_memory_mb: 64
# index_check_max_repairs: 10000
# Rows one commit places while a change of what a type implies is proved,
# and entries one commit folds back once it concluded.
# index_implication_page: 512
# index_fold_page: 512
# index_maintenance_page_mb: 64

# Resource / network / storage tuning (commented keys show the default):
# nofile: 262144
# max_connections: 1024
max_request_size_mb: 16
# cache_size_mb: 64
# write_buffer_mb: 64

# Interactive-transaction limits.
interactive_txn_idle_timeout_secs: 30
interactive_txn_max_bytes: 268435456
# What an idle transaction becomes at its timeout: rollback or commit.
interactive_txn_timeout_outcome: rollback

# Re-execution of an auto-commit statement refused at commit.
autocommit_retry_attempts: 6
autocommit_retry_backoff_ms: 2

# Client operations an issuer incarnation may hold above its retired prefix.
operation_admission_window: 65536

# Inter-node gRPC transport zstd level for wire traffic.
wire_compression_level: 3

# Client TLS of the gRPC and REST ports, standalone or clustered (PEM
# paths), independent of node_identity. Unset = plaintext.
# tls_cert: /etc/coordinode/tls/server.crt
# tls_key: /etc/coordinode/tls/server.key
# tls_ca: /etc/coordinode/tls/client-ca.crt
# tls_require_client_auth: false

# A cluster member's node identity (required with peers).
# node_identity:
#   cert: /etc/coordinode/identity/node.crt
#   key: /etc/coordinode/identity/node.key
#   trust_bundles:
#     prod.example: /etc/coordinode/identity/bundle.pem
# Bounds of the inter-node channel (ms): dial, call, accepted handshake.
# peer_connect_timeout_ms: 5000
# peer_call_timeout_ms: 30000
# peer_handshake_timeout_ms: 10000
# TCP keepalive on client and peer connections (s): idle before probing, between probes.
# tcp_keepalive_idle_secs: 300
# tcp_keepalive_interval_secs: 1

# Background integrity scrub (per-node, verifies on-disk block checksums).
scrub_enabled: false
# scrub_interval_secs: 604800
# scrub_throttle_ms: 50

# One budget for compaction and the scrub (MiB/s, unset = unthrottled), and
# the read latency (ms) above which it backs off.
# maintenance_mb_per_sec: 200
# maintenance_backoff_ms: 20
# How compactions are chosen: leveled (default) or planned.
# compaction_strategy: leveled
# Client writes held to this rate (MiB/s) past the slowdown threshold.
# write_slowdown_mb_per_sec: 64
# Rewrite interleaved vector blob files in key order past this depth.
# vector_locality_depth: 4
# Bytes a scan reads ahead in one request at most (0 = nothing ahead).
# scan_read_ahead_bytes: 262144
# Blob file frames: shared-block size, chunk size, per-file zstd dictionary.
# blob_block_bytes: 8192
# blob_chunk_bytes: 262144
# blob_file_dictionary_bytes: 65536
# First level whose columnar pages are encoded per page.
# columnar_encoded_from_level: 3

# Periodic local checkpoints (base for WAL-replay repair); off by default.
# checkpoint_enabled: false
# checkpoint_interval_secs: 3600
# checkpoint_dir: /var/lib/coordinode/checkpoints
# checkpoint_keep: 3

# Orphan blob collection: how long released chunks are kept (at least the
# retention window), when unpublished uploads are fenced, and its pacing.
# blob_gc_grace_secs: 86400
# blob_gc_upload_expiry_secs: 3600
# blob_gc_batch: 1024
# blob_gc_reconcile_interval_secs: 86400
# blob_gc_reconcile_max_contents: 1000000
# blob_gc_retry_interval_secs: 60
# blob_gc_compact_after_mb: 64
# blob_gc_compact_after_secs: 600
```

Set any tunable directly in this file. To override one value without editing the
file, add the matching CLI flag through a drop-in (`systemctl edit coordinode`)
since the command line beats the file. Apply changes:

```bash
sudo systemctl restart coordinode
```

## Operating-system limits

### Open file descriptors

The storage engine keeps many files open at once (one or more per on-disk table,
plus write-ahead logs and network sockets). A production node should run with a
high file-descriptor limit. The packaged systemd unit sets it:

```ini
[Service]
LimitNOFILE=65536
```

To raise it further, do not edit the shipped unit (an upgrade overwrites it).
Use a drop-in:

```bash
sudo systemctl edit coordinode
```

```ini
[Service]
LimitNOFILE=262144
```

```bash
sudo systemctl daemon-reload
sudo systemctl restart coordinode
```

The server also raises its own soft limit at startup. With no `--nofile` flag it
lifts the soft limit to the hard limit; pass `--nofile N` to request a specific
value (clamped to the hard limit). This works regardless of how the process is
launched, so a Docker or manually-started node gets the same treatment as the
systemd service. The hard limit is still a ceiling the process cannot exceed on
its own:

- **Docker / Podman:** raise the hard limit with `--ulimit nofile=65536:65536`
  on `docker run`, or the `ulimits:` block in `docker-compose.yml`. The server
  then raises its soft limit to that hard limit automatically.
- **Shell / supervisor:** the hard limit comes from `/etc/security/limits.conf`
  (or the supervisor config); the server raises the soft limit toward it.

If the limit is too low you will see "too many open files" errors under load or
during compaction.

### Memory

The engine sizes its caches from available memory and does not require a fixed
heap setting. For predictable behaviour under memory pressure, run one node per
host or pin the process with `MemoryMax=` in a systemd drop-in.

## Network limits

These guard the gRPC server against resource exhaustion and detect dead peers.
They are config-file keys (no CLI flag); all are off (unbounded / disabled)
unless set.

- `max_connections` caps in-flight requests, not TCP connections. On the gRPC
  port it applies to each client connection separately; on the REST port all
  transcoded requests, from every client, share one limit of that size.
- `max_request_size_mb` rejects any request whose decoded body exceeds the cap
  (default 16 MiB), so a malformed or hostile request cannot force an unbounded
  allocation.
- `request_timeout_secs` aborts a request that runs longer than the limit.
- `http2_keepalive_secs` sends keepalive pings so the server reclaims
  connections that died silently (common behind a load balancer or NAT).

Separately from these, `commands_max` and `session_commands_max` (on by
default) bound the commands that run on the member at once, whichever way they
arrive: a unary call, a statement on a long-lived session stream (which a
per-request timeout does not reach), or a command another member routes here.

## Storage tuning

The storage engine picks safe defaults; override these config-file keys only
with a measured reason.

- `cache_size_mb` sets the block cache. A larger cache keeps more hot blocks in
  memory and cuts read latency, at the cost of resident memory. Size it to the
  working set, not the whole dataset.
- `write_buffer_mb` sets the in-memory write buffer (memtable). Larger buffers
  flush to disk less often, trading memory for fewer, larger flushes.

### Write backpressure

Sustained write bursts can outrun background compaction and flushes. The
engine tracks that on three axes: per tree (every partition and every
`STORAGE COLUMNAR` table), the L0 run count (a tall L0 inflates read
amplification) and the pending-compaction byte debt; and for the whole
engine, the memtable bytes not yet flushed to tables. It turns them into a
verdict against six thresholds under `storage.backpressure`:

```yaml
storage:
  backpressure:
    l0_slowdown: 40               # default
    l0_stop: 200                  # default
    bytes_slowdown: 68719476736   # 64 GiB, default
    bytes_stop: 274877906944      # 256 GiB, default
    memtable_slowdown: 536870912  # 512 MiB, default
    memtable_stop: 2147483648     # 2 GiB, default
```

The L0 stop level is a deliberately high wall: a DDL burst legitimately
creates dozens of tiny L0 tables between two compaction passes, and the
byte-debt axis carries the real ceiling. The memtable levels bound the memory
writes can take while the flushes fall behind them (a slow disk, a flush that
fails and is retried); the unflushed bytes are exported as
`coordinode_storage_unflushed_memtable_bytes`.

Crossing a *slowdown* level raises that tree's compaction priority to urgent
and is visible in metrics (`coordinode_storage_backpressure_tier`,
`coordinode_storage_compaction_debt_bytes`); writes proceed at full rate
unless `write_slowdown_mb_per_sec` holds them to a rate. Crossing a *stop*
level makes writes fail with a retryable `WRITE_BACKPRESSURE` error (gRPC
`RESOURCE_EXHAUSTED` with `RetryInfo`) until compaction or the flushes drain
below the threshold; official drivers back off and retry on it automatically.
Each tree is judged on its own: the worst partition's verdict gates commits
carrying writes to the graph, and a columnar table's verdict gates the
statements writing that table, refused before any of their rows lands, so a
table that fell behind does not stop the graph and the graph does not stop
the table. The memtable axis is shared and gates both. The tables appear in
the metrics as one series, `partition="tables"` (the worst table's tier and
the tables' total debt), and each table also as its own
`coordinode_storage_table_backpressure_tier{namespace="…",table="…"}` and
`coordinode_storage_table_compaction_debt_bytes{namespace="…",table="…"}`,
where `namespace` is the id of the namespace the table is named in and
`table` is `name@id`, the table's name and its label id: two
namespaces may each hold a table of one name, and each is judged, flushed
and compacted on its own. A table's series exists exactly while its files
do: `DROP TABLE` removes it once its transaction commits, on a member of a
group when the member next removes the beginning of its replicated log. A
table of the same name in another namespace is untouched, and a table created
again under the name starts a series of its own, with an id of its own. To
follow a table by its name alone, match `table=~"name@.*"`.
`DROP NAMESPACE` removes the series of all its
tables at once, before their files are gone; a namespace closed for being
idle keeps them. The warning logged on a stop names the table and
its namespace. Read-only traffic is unaffected, and replicated (Raft) entry
application is never gated. Changing the thresholds requires a restart.

### Oplog

The oplog is the Raft log on a cluster member and the retained journal on a
standalone node. A write is acknowledged once its oplog append is durable.
On a cluster member the append is flushed by a thread of its own: consensus
goes on replicating while the disk flushes, and one flush makes durable every
append made while the previous one ran, so under load a flush is shared by a
group of writes instead of paid by each. The settings sit under
`storage.oplog`; every key is optional and changing one requires a restart:

```yaml
storage:
  oplog:
    sync_method: full            # default
    segment_max_bytes: 67108864  # 64 MiB, default
    segment_max_entries: 50000   # default
    retention_secs: 604800       # 7 days, default
    local_journal_compact_entries: 4096  # default, see below
```

`sync_method` chooses how an append is made durable:

| Value | Call | Survives a power loss |
|-------|------|-----------------------|
| `full` (default) | `F_FULLFSYNC` on macOS, `fdatasync` on Linux, `FlushFileBuffers` on Windows: the drive flushes its own write cache. The same calls MongoDB's WiredTiger journal makes. | yes |
| `fsync` | `fsync(2)`. On macOS the data reaches the drive but may stay in its volatile cache, which makes an append much cheaper there; on Linux and Windows it is the same as `full`. | on Linux and Windows; not guaranteed on macOS |
| `open_datasync` | The segment is opened with `O_DSYNC` (write-through on Windows) and no separate flush follows. | where the OS honours the flag down to the medium; not on macOS |
| `barrier` | `F_BARRIERFSYNC` on macOS: the appends reach the medium in order, at a fraction of `full`'s cost, but the drive may still hold the last of them in its cache. For a developer machine. Elsewhere the same as `full`. | on Linux and Windows; on macOS a power loss can take the last acknowledged writes, never one without the writes before it |

The same setting governs the storage tables: an oplog entry is dropped only
once the table it went into is durable, so tables are kept at least as
durable as the oplog. Under `full`, `open_datasync` and `barrier` a table's
own syncs only keep its writes in order (a barrier on macOS), and every
point where the store promises its tables durable (before the oplog behind
them is dropped, a Raft vote, a checkpoint) flushes the device caches under
each endpoint once; `fsync` syncs tables the plain way and never flushes the
device.

A memtable flush that runs in the background, because a memtable filled or
aged, does not sync the table it writes: the journal already holds every
write in it, so the table only needs to be durable by the time the journal
lets those entries go. Each of those points (an oplog or Raft log purge, a
Raft vote, a checkpoint or backup, an explicit flush) first makes every
earlier flush durable at once. After a power cut a tree opens at the last of
those points, and its entries after it are replayed from the journal. A store
kept in memory has no journal, and its flushes stay synced.

Segments rotate at whichever size limit is reached first. In the journal of
an embedded database, `retention_secs` is a floor, not a promise to delete: a
segment is kept while a checkpoint still needs it, any table still lacks one
of its entries, or a registered consumer has not acknowledged it (see
[Change-stream consumers](./embedded#change-stream-consumers)); reclamation
under a hard limit keeps those too, and refuses new writes instead. The Raft log of a server (standalone or cluster member) drops
entries once they are in a snapshot and every table holds them;
`retention_secs` does not extend it, and a change stream does not hold it. A
change stream resuming at an entry the log has dropped is refused with
`RETENTION_LOST` rather than resumed past the gap. Zero sizes and unknown keys
are refused when the file is read.

A server node (standalone or cluster member) also keeps a small journal of
its own in `local-journal/`, in the storage endpoint that holds the Raft
log (the data directory unless endpoints are configured): the records that
belong to this member and are not replicated, such as its vote, its log
bounds and the guards of the indexes it serves. It uses the same
`sync_method` and segment limits, syncs only where a record is about to be
relied on, and is replayed at the next start. Once
`local_journal_compact_entries` records have gathered (under `storage.oplog`,
default `4096`, zero refused, restart to change) it is due a compaction: the
tables holding its records are flushed and the segments they cover are
dropped, so a lower value keeps the journal shorter at the cost of more table
flushes. The compaction is normally done by the next record that is synced
before use (a log purge after a Raft snapshot, a vote); the commit point the
Raft log's writer records with every synced group leaves it to that one. Once
the journal is sixteen times past due, the next record of either kind compacts
it, a commit point included: the Raft log's writer, and the writes behind it,
then wait for the flushes. A compaction that finds no room for the tables under the
endpoint's hard limit is put off by another `local_journal_compact_entries`
records: the record before it stands, the journal keeps every segment, and the
node logs `the member-local journal is compacted later`. Free space on the
endpoint or raise its limit if that repeats, since the journal grows until a
compaction gets through. The journal is part of the node's
state: back it up and restore it together with the rest of the data
directory, never on its own. When the directory is later opened as an
embedded database, its records move into the database's journal and the
directory is removed.

### Volatile writes

A write under the `MEMORY` or `CACHE` journal ([durability](./transactions#durability))
is logged, applied and visible like any other; only its answer does not wait
for the oplog append to be synced. Two keys set how the journal of a
standalone node or an embedded database syncs such entries, under
`storage.oplog` with the other oplog settings (restart to change):

```yaml
storage:
  oplog:
    volatile_flush_interval_ms: 100      # default
    volatile_flush_bytes: 1048576        # default, 1 MiB
```

| Key | Default | Description |
|-----|---------|-------------|
| `volatile_flush_interval_ms` | `100` | The interval at which the journal syncs entries written under `MEMORY` or `CACHE`: normally the window of writes a crash can lose. A schedule, not a promise: a slow or failing disk can stretch it. A journaled write syncs every entry before it at once, and so does every flush of a storage table, which never holds a write the journal could still lose. `0` syncs as soon as the journal's flusher wakes. The same default as MongoDB's `journalCommitIntervalMs`. |
| `volatile_flush_bytes` | `1048576` | Unsynced bytes past which the journal syncs without waiting out the interval. Past sixteen times this, a volatile write syncs the journal itself before it is answered, so the unsynced tail stays bounded however fast writes come. `0` syncs every volatile write. The same default as PostgreSQL's `wal_writer_flush_after`. |

A read under the `local` read concern sees a volatile write as soon as it
is answered. A read under `majority`, `snapshot` or `linearizable` sees
only writes a crash cannot take back, on a standalone node too: it reads
the latest state below the oldest entry not yet synced. It does not wait
for a sync and does not cause one. A read at a named timestamp that covers
an unsynced or not yet applied write waits for it within the statement's
time; an immediate one (`READINESS_IMMEDIATE`) is refused with `UNAVAILABLE`
and reason `READ_NOT_READY`, and the metadata carries the latest timestamp
readable now.

A crash loses the unsynced tail of the journal as a whole, in log order:
never part of a write, and never a write whose successor survived. A
`MEMORY` entry stays in the process until its sync, so a killed process
loses it; a `CACHE` entry is handed to the operating system first, so only
a power loss does. A failed sync leaves the journal refusing every later
write until the store is reopened: after a failed `fsync` the operating
system may have dropped the unwritten pages, and a later sync could report
success without them. A tree is held to the same rule: once a sync of one of
its files failed, a persist that would name that file is refused until the
store is reopened, which recovers from what is durable.

On a cluster member the Raft log syncs every batch as it arrives (see the
oplog above); there `MEMORY` and `CACHE` only answer the writer at the
leader's append, before that sync, and the write commits once a majority
holds it synced, as every write does.

Embedded, the setting is the `StorageConfig` field of the same name.

### Compression

The storage tables compress their data blocks per LSM level: the levels above
`cold_level_threshold` with the `hot` codec, that level and the ones below it
with the `cold` codec. The settings sit under `storage.compression`; every key
is optional and changing one requires a restart:

```yaml
storage:
  compression:
    hot: { codec: lz4 }               # default
    cold: { codec: zstd, level: 3 }   # default
    cold_level_threshold: 4           # default
    partitions:                       # none by default
      idx: { codec: lz4 }
```

| Key | Values | Meaning |
|-----|--------|---------|
| `hot`, `cold` | `{ codec: none \| lz4 \| zstd, level: N }` | `level` only for `zstd`: `1`-`22`, `0` for the library default, negative for the fast levels; omitted means `3`. |
| `cold_level_threshold` | `0`-`7` | First level that takes the `cold` codec: `0` puts every level on `cold`, `7` every level on `hot`. |
| `partitions` | partition name to codec | One codec at every level of that partition instead of the hot/cold split. Names: `node`, `adj`, `edgeprop`, `blob`, `blobref`, `schema`, `idx`, `raft`, `counter`, `vec`, `registry`. |

For the smallest data on disk set both `hot` and `cold` to
`{ codec: zstd, level: 22 }`; writes and compactions then spend far more CPU
per byte, and reads decode zstd on every level.

Each table records the codecs it was written with, so a database opens under
any setting: a change applies to tables written from then on, and reaches
existing data as compaction rewrites it. The settings cover the tables' data
blocks; a table's own index blocks keep the storage engine's default, and the
oplog is not compressed (for the inter-node wire, see `wire_compression_level`).
An unknown codec, a level zstd cannot store, a threshold past `7`, an unknown
partition and an unknown key are refused when the file is read.

A namespace may set its own codecs, kept in the deployment's catalog rather
than this file (`CREATE NAMESPACE n WITH (compression: 'lz4', cold_compression:
'zstd:9')`, `ALTER NAMESPACE n SET STORAGE (...)`, see the Cypher reference).
For each band of levels the namespace's codec wins; a band it does not set
takes the partition's entry under `partitions`, else `hot` or `cold`.
`cold_level_threshold` stays the deployment's and splits the bands for every
namespace. A namespace's change applies live, from each of its trees' next
flush or compaction, with no restart.

## Storage topology

By default a node uses a single storage endpoint: a durable HDD warm-tier
endpoint rooted at `data_dir`. That covers the common single-disk deployment
without any extra configuration; `--data` (or the `data_dir` config key) is all
you set.

To spread storage across several disks — an NVMe cache in front of an SSD tier
in front of an HDD JBOD, for example — declare each mount point as an *endpoint*
under `storage.endpoints` in the config file. A topology is a list of structured
records, so it lives in the YAML config file only; there is no command-line flag
for the list. The per-LSM-level placement (hot levels on fast media, cold levels
on slow), cascade eviction between endpoints, and WAL / oplog routing are all
driven from this list.

Each endpoint has these keys:

| Key | Required | Values | Meaning |
|-----|----------|--------|---------|
| `id` | yes | unique string | Endpoint name, used in metrics, logs, and placement rules. |
| `path` | yes | directory | Exclusive mount-point directory. Two endpoints must not share a path. |
| `media` | yes | `hdd` `ssd` `nvme` `ram` | Physical media kind (does not set durability). The media of the endpoint a partition's level 0 lands on decides how its flushes write a table: on `ssd`, `nvme` and `ram` the kernel is asked to start writing it out every megabyte, ahead of the table's sync; on `hdd`, where a disk waits on each such request, the table is written out by its sync alone. |
| `durability` | yes | `durable` `degraded` `volatile` | `durable` = hardware-redundant (RAID); `degraded` = single drive; `volatile` = lost on restart. Drives the per-block ECC `auto` rule and cluster redundancy invariants. |
| `tier` | yes | `memory` `hot_cache` `hot` `warm` `cold` | Placement preference (fastest first). Hot LSM levels prefer hotter tiers. |
| `capacity_bytes` | no | integer | Physical capacity. `0` or omitted = untracked. |
| `hard_limit_bytes` | no | integer | Ceiling on the space every file of the database under `path` takes on disk, as the file system allocates it (see [Hard limit](#hard-limit-total-database-footprint)). `0` or omitted = no limit; otherwise at least 8 MiB (8388608). Must be `<= capacity_bytes` when both are set. |
| `recovery_reserve_bytes` | no | integer | The part of `hard_limit_bytes` client writes leave for flushes, space-reclaiming compactions and the store's own records; inside the limit, not added to it. Omitted = a sixteenth of the limit (512 KiB at the smallest limit). Client writes always leave at least 1 MiB, whatever the reserve. Needs `hard_limit_bytes`, and must not exceed it. |
| `page_ecc` | no | `auto` `force_on` `force_off` | Per-block Reed-Solomon ECC policy. `auto` (default) turns ECC **on** for `degraded` endpoints and **off** for `durable` / `volatile`. See the note below. |
| `hard_limit_strategy` | no | `reject` `cascade_evict` | What to do when client writes reach `hard_limit_bytes`. `reject` (default) refuses them; `cascade_evict` also has the capacity refresh demote data to a cooler endpoint, after which refused writes are admitted again, and a persist refused for room demotes at once (see [Flushes go in portions](#hard-limit-total-database-footprint)). |

Example: NVMe hot tier plus an HDD cold tier on a single drive (so ECC is forced
on to catch media read errors):

```yaml
data_dir: /var/lib/coordinode/data
storage:
  endpoints:
    - id: nvme-hot
      path: /mnt/nvme0/coordinode
      media: nvme
      durability: durable
      tier: hot
    - id: hdd-cold
      path: /mnt/hdd0/coordinode
      media: hdd
      durability: degraded
      tier: cold
      page_ecc: force_on
      capacity_bytes: 16000000000000
```

The first endpoint of the list that is not `volatile` is the primary one: it
keeps the format marker, the catalog, the manifests of the trees and the
records of unfinished repairs. A `volatile` endpoint may stand anywhere in the
list, and losing it loses no data.

Where each partition's levels land is decided at the first start and stored.
Do not change an endpoint that already holds data to `volatile`: the tables on
it have no other copy, so the start is refused with an error naming the
endpoint and the level, and the data stays as it is. Set its `durability` back
to start the node again.

Keep the primary endpoint the primary one. Turning it `volatile`, or putting
another endpoint that is not volatile before it, makes another directory the
primary, and the start is refused with nothing changed: as an unsupported
format when that directory holds files of the store but no format marker, and
with an error naming the directory that keeps the store when it is empty. List
the endpoint that kept the store first again, with the durability it had, and
the node starts with its data. Do not empty a directory to get past the
refusal: it is the store.

Precedence: when `storage.endpoints` is set it overrides `data_dir` for storage
placement (`data_dir` still anchors the consensus log and CDC). Passing `--data`
on the command line wins over the file — it names a single directory, so it
collapses any file topology back to one endpoint at that path. A typo in an
endpoint key is a startup error, like any other unknown config key.

### Hard limit: total database footprint

`hard_limit_bytes` bounds what the database owns under an endpoint, whoever
wrote it: the journal, tables and indexes, full-text index segments, the store's
metadata, memtables waiting to be flushed, temporary files of flushes,
compactions and repairs, local checkpoints, and a cache layer placed under the
path. The space counted is what the file system allocates (whole blocks, and
what it allocates past a file's length while the file grows), not file
lengths: what `du` reports for the directory, never more than the limit.
A file growing is charged its allocation ahead of the writer (as much as it
holds, at least 64 KiB and at most 4 MiB) until it is synced or closed, then
what the file system actually allocated.

The smallest limit accepted is 8 MiB; a smaller one fails the start
(`HardLimitBelowMinimum`) and `Database::set_hard_limit` refuses it. An empty
store takes about 160 KiB, but the engine's own bounded structures need the
rest at their worst: the journal segment being written (at least 1 MiB,
charged twice that while it grows), the sealed segment kept until its tables
are flushed, and the flush of the memtable it covers. Client writes leave at
least 1 MiB as common working room for flushes, compactions and manifests; no
one of them is promised its worst case. Size a production limit from the data
you keep plus that baseline and room for its transactions and
compactions, not from the minimum.

Room is reserved before anything grows, under one account per endpoint:

- **Client writes are admitted before they land.** Each write reserves its
  journal record against the limit less `recovery_reserve_bytes` (and less at
  least 1 MiB, the working room of the database's own flushes, compactions and
  manifests),
  together with what is charged and every write already admitted. A write that
  does not fit is
  refused before it reaches the journal, with
  `CapacityExhausted` naming the endpoint, the bytes in use and the limit
  (gRPC `RESOURCE_EXHAUSTED`, embedded `DatabaseError::CapacityExhausted`).
  Concurrent writers cannot overcommit: admission is one atomic reservation.
- **Reads are never refused.** A full database answers every query.
- **A refusal first reclaims.** Before refusing, the engine flushes the memtables
  and removes the journal segments every table already covers, then admits the
  write if that made room. Covered segments go even inside the journal's
  retention window; segments a rebuild from the newest local checkpoint needs are
  kept. Any refusal also asks the background flusher to flush every memtable
  holding data, so the journal they hold comes back without waiting for their
  size or age. A store whose writes neither a journal of its own nor a
  consensus log holds has nothing such a flush gives back, so its refusals do
  not flush: the room stays for compaction. A replicated member flushes, since
  that is what lets its consensus log be truncated, and a refusal on it (a
  leader's or a follower's) also compacts that log at once, whatever
  `raft_snapshot_min_interval_secs` and the log's growth say: a snapshot is
  taken when that frees a whole segment, and the segments every table holds
  and the newest local checkpoint does not need are removed. A refusal that
  could free none starts nothing. When even the snapshot finds no room, the
  log stays whole and the next refusal tries again. On an endpoint with a limit, journal segments (the
  consensus log's too) are at most a sixteenth of the limit (at least 1 MiB), so
  space comes back a segment at a time.
- **The store's own work uses the reserve.** Flushes and the store's recovery
  records (schema, consensus vote, commit and log bounds) may use the whole
  limit; client writes stop at the limit less the reserve. The reserve is a
  margin, not a promise: a flush that still meets the limit fails, keeps the
  journal it covers and runs again by itself once room comes back on the
  endpoint or its limit changes, and an acknowledged write is never lost or
  undone by it. A partition whose flushes land on an endpoint with a limit
  flushes its memtable once it holds half that endpoint's reserve (at least
  64 KiB) rather than `write_buffer_mb`, so its table usually fits in the
  reserve. The write that crosses that size seals the memtable itself, so a
  flusher that falls behind cannot let one memtable grow without bound.
  On such a store, with neither log, the background flusher stops short of compaction's
  room: below the client ceiling a flush writes no more than is left under
  it (the oldest memtable alone when it is larger), and once the endpoint
  holds that much and the partition has tables to compact, flushes wait for
  compaction to give room back.
  Compactions take only the room admitted
  writes leave: a compaction that would need more stops, keeps its inputs and
  runs again later.
- **Flushes go in portions.** Memtables waiting to be flushed may hold more
  than the room left on the endpoint their tables land on. A flush writes the
  oldest of them that fit that room (at least one), and the next portion
  follows, so a backlog larger than the endpoint still reaches tables. When a
  persist (an explicit one, a checkpoint, a stop) is refused for room, an
  endpoint with `cascade_evict` moves its tables to the cooler endpoint at
  once, whatever its fill, and the persist goes on one memtable at a time. An
  endpoint with `reject`, or one where a single memtable still does not fit,
  ends the persist with `CapacityExhausted` naming it; the memtables stay in
  memory and their journal on disk, and nothing is lost. A single memtable is
  never split, and its table may need more than the room left: the reserve
  is a margin for it, not a promise.
- **Flushes leave the next open its room.** Opening writes each tree's manifest
  anew beside the old one, so it needs room for the largest of them and what the
  file system may allocate ahead of it (usually under 100 KiB). While a journal
  or the consensus log holds the same records, no flush takes that room, the one
  at a clean stop included: what does not fit stays in the log and is replayed at
  the next start. A background flush refused this way runs again once a file is
  removed or the limit is raised; a persist refused this way ends with
  `CapacityExhausted`, though the bytes in use are still below the limit. A store
  neither log holds the writes of flushes them within the whole limit, since its
  tables are their only copy.
- **Replicated groups.** The consensus log is counted like the journal. A leader
  admits a write before it proposes it; a follower reserves the room of the
  entries it receives until it has answered them, and refuses entries that do
  not fit as unavailable, so the leader sends them again later and the write
  waits. Entries the group has already committed may use a follower's reserve:
  they are acknowledged history, and refusing them would only leave the member
  behind. A consensus that cannot write a record of its own (a vote, a commit
  point, a log bound, an entry a new leader begins with) stops until the node
  restarts, so an endpoint holding those records keeps about 200 KiB of its
  limit for them. Flushes, compactions and received snapshots leave that room,
  and the room promised to log entries already let in; while the endpoint holds
  more than a lowered limit, it comes on top of what the store's own work may
  take. When the endpoint is too full to go on in a large log segment, the log
  begins a new one.
- **Sharing.** A file with several names (a hard link) is counted once. A copy,
  and a clone (a checkpoint on a file system with copy-on-write clones), is
  counted whole: it shares its blocks only until either side changes.
- **Cache layers.** A tiered-cache layer whose file lies under a limited
  endpoint reserves twice its `max_bytes` at open (it compacts into a fresh file
  beside the old one). If that does not fit, the node starts without the cache.

A limit lowered below what the database already holds deletes nothing. The
database opens (or keeps running), serves reads and refuses client writes until
reclamation, compaction or the operator brings it under the limit; meanwhile its
own work may grow at most the reserve (or 1 MiB, when the reserve of a small
limit is less) past what it holds and has admitted, and a group member's
consensus records by the room kept for them, so its flushes can land and hand
back their journal. A limit lowered to just above what a group member holds
gives its consensus records that room as well, and nothing else. A database that fits its limit never passes it,
opening included. A flush of replayed writes that finds no room while the
database opens leaves the writes in memory and their journal on disk, and runs
again once room comes back. Opening also writes each tree's manifest anew before
it removes the old one; an open without room even for that fails and leaves the
stored data as it was, and a higher limit lets it open.

The limit is read at startup. An embedded host changes it on a live database
with `Database::set_hard_limit(endpoint_id, limit_bytes, reserve_bytes)`: a
raised limit admits writes at once, a lowered one takes effect as above. A
compaction the full store held back may take part of the new room first, for
as long as it runs. In a replicated group each member's limit is set on that
member. An
endpoint opened without a limit gets one only through its configuration and a
restart, since its files were not counted.

`hard_limit_bytes` is not the free-space reserve. `min_free_bytes` /
`resume_free_bytes` look at the free space of the whole file system (other
programs' files included) and stop writes before the disk itself fills; the hard
limit counts only the database's own files and holds them under a size you
choose, whatever else is on the disk. Use both when the database shares a disk.

What the limit does not cover: files outside the endpoint's path (a backup
written to another directory, logs), and the store a member of a replicated
group receives from its leader, which is written beside its own store and
counted as it is installed.

A member of a replicated group that fell too far behind receives the leader's
whole store. Installing it replaces the member's trees one at a time, each new
tree written before the old one goes, so the endpoint needs free room of about
its largest tree while it runs. A member without that room keeps the received
copy, goes on serving the data it has, and installs it as soon as room comes
back, without a restart; the log names the endpoint, the bytes needed and the
bytes free. While an install runs, the member refuses reads as not ready
(retryable). If other work takes the room in the middle of it, the install waits
and the reads stay refused until there is room to finish. Free space on
the endpoint or raise its limit to let it catch up. Where members hold a limit,
leave room for one more copy of the largest tree beside the data, or a member
that falls behind cannot catch up under it.

`coordinode_footprint_charged_bytes`, `coordinode_footprint_admitted_bytes`,
`coordinode_footprint_reserve_bytes` and `coordinode_footprint_limit_bytes`
report the account per endpoint;
`coordinode_footprint_refusals_total` counts refused writes.

**Page ECC is a build-time feature.** The Reed-Solomon page-ECC codec is compiled
in only when the binary is built with `--features page_ecc` (off by default). On a
binary built without it, `page_ecc: force_on` (or a `degraded` endpoint under the
`auto` rule) is accepted but has no on-disk effect, and the server logs a warning
at startup. Build with the feature to make the policy take effect.

**The io_uring storage backend is a build-time feature (Linux only), on by
default.** The storage engine opens on a single shared io_uring ring instead of
the `StdFs` (synchronous `pread`/`pwrite`) backend, for higher-throughput I/O on
Linux 5.6+; the feature is a no-op on non-Linux targets. If the running kernel
lacks io_uring, the engine logs a warning and falls back to `StdFs` at startup,
so the binary is always safe to run. A build with `--no-default-features` and
without `io-uring` uses `StdFs` alone. There is no runtime config knob; the
backend is selected at build time.

### Maintenance commands on a multi-endpoint node

The offline maintenance commands (`backup`, `restore`, `verify`, `checkpoint`,
`compact`) must open the database with the same topology the server uses, or
they would look for data at the wrong path. Pass them the same config file:

```bash
coordinode compact --config /etc/coordinode/coordinode.conf
coordinode verify  --config /etc/coordinode/coordinode.conf --deep
coordinode backup  --config /etc/coordinode/coordinode.conf --output dump.bin
```

Without `--config` they operate on a single endpoint at `--data` (default
`./data`) — correct only for single-disk nodes. With `--config`, `--data` is
ignored and the topology comes from the file.

A server node's store keeps its group's history. `backup`, `verify`,
`checkpoint` and `compact` open it as the node itself does and read or
maintain it in place. `restore` writes, and an offline write into one member
would never reach the rest of the group, so `restore` into a group member's
store is refused, naming the group, and the store is left as it was. Restore
into an empty directory instead and start the node on it: it forms its group
from that data, and the other members join it empty.

## Retention and time-travel

MVCC keeps superseded versions so `AS OF TIMESTAMP` queries can read the past
and CDC / backup consumers can resume from a checkpoint. The garbage collector
reclaims versions older than the retention window; the window is therefore the
horizon for both time-travel reads and lagging-consumer recovery.

- `retention_window_secs` sets that horizon, in seconds (default five minutes).
  The storage engine enforces it directly, so it applies identically to a
  server node and to an embedded database (`StorageConfig::retention_window_secs`,
  runtime-tunable with `Database::set_retention_window`). Shorter windows
  reclaim space sooner but shrink the time-travel range and the grace period a
  slow consumer has before its checkpoint is collected. A registered consumer
  lagging beyond the window holds the floor back for itself rather than losing
  data silently. Reads older than the horizon are refused (`OUT_OF_RANGE`,
  reason `OUTSIDE_RETENTION`, metadata `oldest_readable_ts`) instead of being
  answered from partially collected history. A window of `0` turns time travel
  off; statements and open transactions reading the current state are
  unaffected, because each holds its own snapshot for as long as it runs.
- The window covers data only. The deployment's own state (the consumer
  registry and the node's consensus state) is read as it stands now and is
  rewritten on every heartbeat, so compaction keeps only its live version
  plus whatever a running snapshot still reads.
- A cluster member also keeps every partition's state at its group's closed
  bound (the newest point below which the log is known complete), so a
  stopped member's store can be captured offline at that bound. The bound
  normally trails the newest commit by a fraction of a second; while it
  stalls, collection waits for it, data and the consumer registry alike.
- The window is paid for in storage, per key: compaction keeps every version
  of a key written inside the window plus the newest one below it, and folds
  the rest. Budget disk for the data size plus one stored version per update
  that lands inside the window. Inserts pay nothing extra whatever their key
  order, since a key written once has a single version; a working set
  rewritten N times inside the window holds N versions of it until the
  horizon passes them. Versions the horizon has passed leave the disk when a
  compaction next rewrites the tables holding them, not at the moment the
  horizon moves, so a partition under steady updates sits above that figure
  by whatever its deeper levels have not merged yet. The price is part of
  `coordinode_storage_live_bytes`
  (per partition, the current tree's footprint, in-window versions included).
  `coordinode_storage_retained_history_bytes` reports what is on disk beside
  it: tables a compaction has replaced and that are still waiting to be
  unlinked. It rises by up to a compaction's input size right after an
  install and drains to zero by itself; a figure that stays high is worth
  investigating. Both refresh every five seconds (the capacity-scan
  cadence) on every deployment, whether or not an endpoint sets a capacity
  limit. On the same cadence `coordinode_graph_nodes_total{label}` reports
  the stored nodes per label, read from counters that change in the same
  transaction as the nodes (a temporal node counts once per stored
  version). A label with no node left has no series from the next sample
  on.
- `registry_heartbeat_ms` tunes the consumer-retention registry's background
  service: the window over which buffered consumer heartbeats are coalesced
  into one proposal (opened by the first heartbeat buffered). The service also
  republishes the retention floors when a registration changes, on this member
  or replicated from another. With no heartbeat buffered and no registration
  changed the service does not wake. The default (1000 ms) suits most
  deployments; raise the window on shards with many consumers to cut proposal
  volume.

These are config-file keys (no CLI flag).

## Other subcommands

The same binary runs maintenance and cluster operations. Each opens the database
at a directory given by `--data` (default `./data`); every command that opens
the storage engine (`backup`, `restore`, `verify`, `checkpoint`, `compact`) also
accepts `--config FILE` to open a multi-endpoint node at its configured paths
(see [Storage topology](#storage-topology)). With `--config`, `--data` is
ignored. `healthcheck` opens nothing: it asks a running server.

| Command | Required flags | Notable options |
|---------|----------------|-----------------|
| `coordinode backup` | `--output FILE` | `--config FILE` (multi-endpoint); `--format json\|cypher\|binary\|snapshot`, `--namespace NS`. A logical format exports one namespace: the one `--namespace` names, or the store's only one (a store of several needs `--namespace`). `snapshot` holds the whole deployment, every namespace and the catalog, and refuses `--namespace` |
| `coordinode restore` | `--input FILE` | `--config FILE` (multi-endpoint); `--format ...` (plus import-only `apoc-json`, `apoc-cypher`, `hetio-json`), `--namespace NS` (a logical restore writes that namespace, created when the store holds none of the name; `snapshot` refuses it), `--only-labels L1,L2`, `--force` |
| `coordinode checkpoint` | `--output DIR` | `--config FILE` (multi-endpoint); hard-linked physical checkpoint gathered into one directory, whatever the endpoint layout; restore by pointing `serve --data` at it |
| `coordinode compact` | (none) | `--config FILE` (multi-endpoint); offline major-compaction folding merge operands |
| `coordinode verify` | (none) | `--config FILE` (multi-endpoint); `--deep` for full-page checksum verification |
| `coordinode version` | (none) | Print version and exit |
| `coordinode healthcheck` | (none) | Exit 0 when a running server answers `/ready` with 200, 1 otherwise. Probes the server's `ops_addr`: the built-in default (`[::]:7084`), else the one in `--config FILE`, else `--ops-addr HOST:PORT`, which overrides both. A wildcard address (`[::]`, `0.0.0.0`) is probed on this host's loopback, IPv6 and IPv4. `--timeout-ms N` (default 2000) bounds the connect and the answer. Opens no storage; meant for container health checks |
| `coordinode admin node join` | `--node ADDR --id ID --addr ADDR --identity SPIFFE_ID` | `--pre-seeded`, `--follow` |
| `coordinode admin node decommission` | `--node ADDR --id ID` | `--pruning`, `--force`, `--skip-confirmation` |
| `coordinode admin node replace` | `--node ADDR --old ID --id NEW_ID --addr ADDR --identity SPIFFE_ID` | Puts a new member in place of one that can no longer take part; see [Replacing a member](#replacing-a-member) |

Run `coordinode` with no recognized subcommand to print the full usage summary.

### Restoring a logical dump

A `json`, `cypher` or `binary` restore keeps every node's identifier exactly as
it was in the source, and every instance of a discriminated or temporal edge
type and every version of a temporal node under its own discriminator or
`valid_from`. Imports that bring their own numbering (`apoc-json`,
`apoc-cypher`, `hetio-json`) keep it too.

- **Restore into a database that has not issued those identifiers.** The
  restore reads the whole input first and refuses it, writing nothing, when any
  of its identifiers is already taken in the target: held by a node, or handed
  out earlier, including to a node that was deleted since. The error names the
  first identifiers found. A database that never created a node never refuses.
  `--force` relaxes
  only the compatibility checks of a binary dump (a newer format version, the
  schema), never this one.
- **A binary dump restores only into the release format that wrote it.** A
  binary dump of an older format is refused before any of it is read, even
  with `--force`: its records are laid out for a format this release does not
  read, and no conversion exists. Restore it with the release that wrote it
  and export a `json` or `cypher` dump, which name labels and properties and
  restore into any release.
- **A binary dump is whole or it is not restored.** One that names a
  definition it does not hold, or holds one that cannot be read, is refused
  before anything is written, even with `--force`, and the target takes a
  corrected dump. The check holds the keys
  of the dump's definitions in memory, within `query_memory_limit_mb`: a dump
  with more of them is refused the same way, so raise the limit for that
  restore.
- **Nodes created afterwards get fresh identifiers.** The target's identifier
  allocator is moved past every restored identifier before the first write.
- **An interrupted restore finishes when rerun with the same input.** A restore
  records the digest of its input before it writes. After a crash or a failed
  write, running it again with the same file completes it. Once the interrupted
  restore may have written records, a different input is refused until then. A
  `binary` restore whose edges do not fit an edge type defined in between is
  refused, still unfinished: change that definition and run it again.
- **A conflict over `IMPLIES` can stop a restore part way.** Records are
  written in batches, each committed whole. Two refusals come before the
  first of them, with nothing written: a `json` dump that declares a node
  type, a label or an edge type differently from the target, and, without
  `--force`, a `binary` dump whose schema is not the target's, unless the
  target has none. Whether the dump's node types agree through `IMPLIES` with
  the target's other definitions is checked by the batch that brings them: a
  type that contradicts a definition at the other end, or would close a cycle
  of `IMPLIES`, is refused with its whole batch, while the batches before it
  stay. A `json` dump can meet this over a definition it does not bring, a
  `binary` one over a definition made after its schema was checked, and with
  `--force`, which skips that check, over any definition of the target. The
  two are never in force together. Drop or change the target's definition the
  error names, then run the restore again with the same input.
- **A `json` or `binary` dump brings its schema.** Node types, edge types and
  indexes are those of the moment the data was read at, and are declared in the
  target with it. A target that already stores edges an edge type of the dump
  does not fit is refused before anything is written. A
  `cypher` dump is portable OpenCypher and holds nodes and edges only: declare
  its types and indexes in the target (`CREATE NODE TYPE ...`,
  `CREATE EDGE TYPE ...`, `CREATE INDEX ...`) before restoring it.
- **Property values and names come back exactly.** A `json` or `cypher` dump
  writes a value JSON has no type for as an object with one field naming the
  type: `{"_binary": "00ff"}` and `{"_blob_ref": "..."}` (hex),
  `{"_timestamp": 1700000000000000}`, `{"_vector": [0.1, 0.2]}`,
  `{"_multi_vector": [[...], ...]}`, `{"_geo": ...}`, `{"_document": ...}`, and
  `{"_float": "NaN"}`, `"Infinity"` or `"-Infinity"`. An object of one field
  whose name begins with `_` is always read as such a value, so in a `json`
  file made by hand write a map of that shape as `{"_map": {"_name": ...}}`; a
  type the restore does not know, or a value that is none of its type, is
  refused before anything is written. A `_blob_ref` is the reference alone:
  the content it names is not part of a logical dump. The import formats
  (`apoc-json`, `apoc-cypher`, `hetio-json`) read every map as a map. In a
  `cypher` dump a label, type or property that is no plain identifier stands
  in backticks; a name with a line break fails that export, and `json` or
  `binary` holds it. The properties a `VALIDATED` label does not declare are
  dumped like the others, and stay undeclared where the target declares the
  label the same way.
- **Indexes cover the restored data when the restore returns.** Every B-tree,
  vector and full-text index is built from the loaded nodes as the last step of
  the restore. Restored data that breaks a unique index the target declared is
  reported as an error, and that index is marked failed, so lookups stop using
  it, until the data is fixed and the index is created again.

### Restoring a snapshot backup

A `snapshot` backup is the whole database at one moment: every record, the
field dictionary and the deployment its history belongs to are read from the
same cut, so writes landing while the backup runs are either all in it or not
at all. `coordinode restore --format snapshot` installs it as a new store.

A member of a replicated group applies its group's commits in log order,
which is not always timestamp order, so a backup of a member's store holds
the commits its log has closed: those every later commit is known to follow.
A write the leader had not yet closed when the member stopped (the leader
closes an idle write within moments) is left out. The backup is refused when
the store cannot show that every partition holds every log entry its closed
bound accounts for, as after a power cut that kept one tree's records and
lost another's: start the member once so it replays its log, stop it, and
back up again. A member's store with `STORAGE COLUMNAR` tables is refused, as
is one whose state at the closed cut was already collected. The rows of a
dropped table count as one while they are on disk, which a member that crashed
as the drop committed leaves them. Back up another member then: its copy does
not hold them unless it crashed there too.

- **The target must be empty.** Every configured directory must be absent or
  empty. A directory that holds a store, a group member's included, is refused
  before anything is opened, and is left byte for byte as it was. To replace a
  store, move it aside first.
- **The whole input is checked before the target is touched.** A truncated or
  corrupted file, an unknown format, or a backup whose frame names another
  deployment or another field dictionary than its image is refused, and the
  target directory is not created.
- **The restore owns the target while it runs.** Every directory is held from
  the check that finds it empty to the end of the restore, as an open store
  holds its own; a second restore or a server started on it meanwhile is
  refused with "in use by another open store or a restore". Two endpoints
  naming the same directory are refused, and so is a configuration whose
  endpoints are all volatile, since it keeps the catalog and the restore's
  claim nowhere durable. Beside a durable or degraded endpoint a volatile one
  is allowed in any place of the list; the restore installs nothing into it.
- **A restore cut short is finished by running it again.** The restore marks
  every target directory with the image it installs and the full set of
  directories before writing anything, and removes the marks only once
  everything installed is durable. Until then the store does not open (the
  error names the unfinished restore), and a restore of a different backup, or
  into another set of directories, is refused. Rerun the same restore to finish
  it, or empty the directories to start over. A rerun starts the install over
  rather than adding to what the cut-short one wrote.
- **The restore stays within the memory limit.** It reads the backup twice
  from one open file, first to check it, then to install it in batches, and
  holds at once no more than `query_memory_limit_mb` (256 MiB by default):
  an image of any size restores, and a single record larger than the limit is
  refused before it is read and before the target is touched. If the file
  changes between the two passes, the restore fails without serving anything;
  run it again with the intended file.
- **Only the data and its stable records travel.** Operation outcomes, the
  history and its deployment are restored; a group member's own consensus
  state (its log position, membership, election state) is not.

## Growing and shrinking a cluster

A single machine that already holds data becomes a replicated cluster in
place, without export or import.

1. Stop the standalone server and start it again as the first member, with its
   [node identity](#node-identity) and naming the members to come:
   `coordinode serve --config ... --node-id 1 --advertise-addr node1:7080
   --peers node2:7080,node3:7080 --data /var/lib/coordinode`. What it holds
   becomes the group's starting state, and it logs its deployment.
2. Start each new machine as a member with an **empty** data directory and a
   node identity naming that deployment and the first member to enroll from:
   `coordinode serve --config ... --node-id 2 --peers node1:7080,node3:7080
   --data ...`.
3. Add the members from the first one, one at a time, each with the identity
   it proves: `coordinode admin node join --node node1:7080 --id 2 --addr
   node2:7080 --identity spiffe://prod.example/db/node2`, then the same for
   node 3. A member joins as a learner, receives the group's state, and is
   promoted to a voter once it has caught up. A member that has not answered
   yet is never promoted, and the cluster status shows it as `DOWN` until it
   does.

A joining member starts with no namespace of its own: its namespaces, with
their data, arrive with the group's state once the first member has added it.
Until then it serves only its peers on the gRPC port, `/health` answers `200`
and `/ready` answers `503`, and it serves clients from the moment its
namespace has arrived.

Member addresses are given as `host:port`. Members dial them over mutually
authenticated TLS, expecting the identity the member is bound to.

Only the member a group is formed around brings data into it. A machine that
still holds data of its own, or a namespace created in it (even an empty one,
such as the one a standalone start creates), is refused when it starts as a
joiner, and the refusal says so and names the fix: start it with an empty data
directory.
Its data is not merged; anything it holds that the cluster needs is written
into the cluster through its members, like any other write.

To take a member out, run `coordinode admin node decommission --node
node1:7080 --id 3`. Decommissioning the current leader hands leadership to
another voter first. A CE cluster keeps at least two voters: a decommission
that would leave one is refused with `FAILED_PRECONDITION` and changes
nothing.

The cluster takes one membership change at a time, and status shows a new
member as soon as its change is proposed, before it commits. A join or
decommission issued while the previous change is still committing waits for
it, up to `membership_change_timeout_secs` (default 30), and is refused
naming the change in progress when that runs out. When no leader is known,
because the cluster has lost the quorum to elect one, the command is refused
saying so; nothing is changed.

### A member's vote and its second copy

A member promises its vote before it answers a vote request, and that promise
must survive anything short of losing the whole data directory: a member that
forgot a vote could vote twice in one term and let two leaders commit
different histories. Each member keeps its vote twice, in its consensus log
store and in a second copy beside it (`consensus-vote.N` files at the root of
the data directory, about a hundred bytes in two files between writes). Both
copies are written and synced before the vote is answered.

| What was lost | What the member does at start |
|---------------|-------------------------------|
| One copy (a lost log store, a lost or damaged `consensus-vote.N`) | Opens normally from the other copy and writes the lost one again before it takes part |
| The consensus log store together with the start of the member's own journal (`local-journal`) | Opens from the second copy. The journal also held which index copies this member had found damaged, so each index copy is checked against the records before it is used again; until then lookups through it read the records, which is slower and answers the same |
| Every copy | Does not start. The process exits naming the cause: `this member's vote cannot be proved (...); it takes no part in its group until it is replaced under a new identity through the group's membership`. Its data stays in its directory: nothing is erased, and nothing after the refusal writes there |
| Every copy, on the only voter of its group | Does not start either: a group whose only voter forgot its vote is not started again under the same identity |

A store opened under another node id or group than the one its vote was given
as is refused before the consensus engine starts, and left as it was. A node
started to join a group with such a store gets the join refusal: a joining node
needs an empty data directory. The copy is counted
against the endpoint's hard limit like any other file; when the limit is
reached it is written from the reserve kept for the store's own recovery, so a
full disk does not stop a member from keeping its promise.

### Replacing a member

A member whose vote no copy proves comes back only as a new member: a new node
id, its own node identity and an **empty** data directory. Its old directory is
never erased by CoordiNode; keep it for inspection and delete it yourself once
the replacement is done.

1. Start the new node as a joiner, exactly as for a join:
   `coordinode serve --config ... --node-id 4 --peers node1:7080,node2:7080
   --data /var/lib/coordinode-new`.
2. Replace the old member from any member that can reach the leader:
   `coordinode admin node replace --node node1:7080 --old 3 --id 4 --addr
   node4:7080 --identity spiffe://prod.example/db/node4`.

The new node joins as a learner and receives the group's state; once it has
caught up, one membership change makes it a voter and removes the old member,
whose node identity is retired and never admitted again. The command returns
when that is done. If it fails or is cut short (a lost connection, a leader
change), run the same command again: each step looks at the membership first,
so it continues where it stopped and never adds a second member. A command
naming the old node id as the new one is refused.

While the new node catches up, another leader may change the group. The
command then refuses rather than act on members it was not asked about: when
the new node id is a member under another identity, or the old node id now
belongs to another member than the one it found, it fails with an identity
error before its next membership change; when the voters changed under it, it
fails and the same command run again continues. Steps it already committed
(the new node added as a learner, the voters changed) stay as they are; a
refusal does not undo them. It reports the replacement done only once
the membership that shows it is committed.

A replacement is a membership change and needs the quorum. When too many
members lost their votes at once to leave a quorum, the group stays
unavailable: it is not continued on forgotten votes, and no replacement can be
committed. Recover it from a backup.

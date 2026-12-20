# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(read)* judge a read by its own namespace's commits

## v0.16.0 - 2026-12-20

### Added

- *(raft)* survey a stopped member's log and records offline
- *(consistency)* wait for a closed bound before an aligned view
- *(raft)* mark the core's commit in a slow write's trace
- *(raft)* trace a slow write's way in diagnostic builds
- *(replication)* forward a read its member is behind for, once
- *(embed)* principal sessions and grant changes, decided at apply
- *(core)* carry the acting principal in a log unit
- *(server)* bind every client session to a named namespace
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(cluster)* a joining member brings no namespace and serves once caught up
- *(storage)* namespace catalog with create and drop
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets
- *(core)* carry the logical effect context in the unit frame
- *(server)* time a statement's stages in diagnostic builds
- *(storage)* fixed cut of a group member
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replication)* typed causal bounds and receipts
- *(raft)* measure log syncs and entry applies
- *(wire)* probe idle client and peer connections with keepalive
- *(raft)* carry the history domain with every database image
- *(storage)* bind history to the store's deployment before it lands
- *(storage)* keep node history and write records keyed by their commit
- *(index)* key unique entries by their owner
- *(schema)* give labels a catalog identity records store
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(raft)* send snapshots from pinned trees, compact on flush
- *(cluster)* serve clients through any member
- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature
- *(cluster)* authenticate every inter-node call by node identity
- *(raft)* record each member's node identity
- *(index)* carry the peer's proof with a generation's history
- *(index)* carry index copy proofs through transfers
- *(storage)* store index generations under local installations
- *(raft)* share one connection per peer across groups
- *(raft)* name the consensus group in every raft message
- *(storage)* pause writes when the disk runs low, keep serving reads
- *(cluster)* serve a read-only member's reads as of its last commit
- *(cluster)* report each member's version and the group's write pause
- *(cluster)* match group members by version and move a group by majority
- *(query)* read temporal nodes at the statement's current time
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(server)* [**breaking**] drop seqno-bounded incremental backups
- *(cluster)* [**breaking**] refuse a join from a node that holds data
- *(server)* name the field in a refused write concern
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal
- *(session)* tell a client what its connection can do, and let it configure one
- *(server)* carry a write to the leader instead of refusing it
- *(wire)* let the TLS crypto provider be chosen at startup
- *(storage)* retained oplog journal + single-node repair for embedded
- *(server)* fall back to WAL-replay repair when no replica serves
- *(raft)* expose committed oplog entries since an index
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(raft)* compress RaftService wire traffic with the zstd codec
- *(raft)* add zstd transport codec for inter-node gRPC
- *(raft)* runtime voter and learner role transitions
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 — multi-endpoint storage placement
- *(temporal)* bitemporal edge types with valid-time semantics
- *(raft)* wire MaxAssignedWatermark into apply_proposal path
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- *(server)* R150 — monolithic binary --mode=full, shared :7080, NodeInfoLayer
- *(cluster)* node decommission protocol + unified Raft write path
- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability
- *(raft)* R141 follower reads — ReadFence, SyncPerBatch persist fix
- *(raft)* chunked gRPC snapshot transfer to prevent OOM (G046)
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add retry with exponential backoff to batch drain loop (G047b)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(raft)* drop the closure docs' link to a crate-private type
- *(readme)* point the commercial licence contact at coordinode.com
- *(raft)* name the feature-gated holder listing without a link
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- state design reasons instead of citing other codebases
- *(raft)* drop internal ids and document paths
- fix broken links and stray tags in the API docs
- *(license)* apache-2.0 for driver and proto
- restructure the README around install, fit and feature status
- state the release that shipped, not the one before it
- *(readme)* bring the front page up to the shipped engine
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests
- *(readme)* note hybrid_score helper in What Works Today
- *(readme)* fix four factual errors
- *(readme)* add MongoDB to comparison table, fix diagram formatting

### Fixed

- *(raft)* let the apply gate go while the next entry is not ready
- *(raft)* refuse a write stamped while not leading
- *(raft)* stamp only under the leadership that was ready
- *(storage)* bind the consensus log's tree by name after an install
- *(storage)* bind only the replaced trees when installing a snapshot
- *(raft)* keep a causal wait awake across a withdrawal it just missed
- *(raft)* read the live heartbeat timer for the shutdown target
- *(raft)* hand over on shutdown only to a voter heard from lately
- *(raft)* keep the catch-up of a member with peers
- *(raft)* sync a reset's removals and backup on Windows too
- *(raft)* refuse a member alone that lost entries, reset it offline
- *(raft)* keep a member alone open past losses its data holds
- *(storage)* close the consensus log without a sync of its own
- *(storage)* wake no one for a commit already landed
- *(raft)* give a waiting write's proposal permit back at its commit
- *(raft)* let an applied commit stop holding later ones back
- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* accept catalog changes only in timestamp order
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(server)* count unrouted gRPC paths under one label
- *(raft)* learn the membership when a voter is taken for a learner
- *(raft)* mark a repeated proposal for readers of the log
- *(raft)* sync every log purge point again
- *(storage)* keep each record's revision through rewrites
- *(raft)* read the log and wait on the disk off the runtime workers
- *(embed)* refuse a readiness wait the clock cannot end
- *(raft)* form a group around existing data however slow its snapshot
- *(raft)* carry every namespace through applies and snapshots
- *(storage)* repair every namespace's trees by tree, not by partition
- *(raft)* end an append stream at a request it cannot read
- *(storage)* cover a visible raft write in the receipt
- *(storage)* take a checkpoint from pinned trees, without a flush
- *(storage)* read the stored closure for an offline group cut
- *(storage)* bound a cut's reads by the caller's budget
- *(storage)* qualify a group member's cut by its scope's tree
- *(storage)* bound a state cut by scope, settled entries and bytes
- *(raft)* pace retries to a peer that refuses the stream
- *(raft)* settle joins and transfers on openraft 0.10
- *(raft)* hand leadership to the voter heard from last among equals
- *(raft)* a follower below its disk reserve takes no committed entries
- *(storage)* hold collection at the group's closed bound
- *(storage)* answer no commit ceiling while the Schema tree is owed
- *(raft)* read a stored commit ceiling off the async runtime
- *(storage)* material accounting in a tree of its own
- no blocking file, sleep or wait calls on async paths
- one-cut admin backup, exclusive bounded restore
- *(storage)* closure ledger in the reserved keyspace
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(raft)* end a leadership transfer once another member leads
- *(raft)* wait longer for a leadership transfer on a loaded host
- *(storage)* keep each log prefix's commit ceiling exactly
- *(raft)* hand over again a sealed commit its own entry closed
- *(raft)* meet a causal position at its applied prefix
- *(raft)* let an entry close the commits it carries
- *(query)* read only views every commit below is applied at
- *(raft)* close the commits a lost leader left uncovered
- *(raft)* end a member's append stream when it stops
- *(storage)* keep member records from making closing entries due
- *(storage)* stop the log at its first failed write
- *(storage)* never found a new domain over retained history
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(cluster)* take a replacement's membership only once committed
- *(cluster)* check both members of a replacement in one view
- *(cluster)* fence a replacement on the membership it checked
- *(cluster)* apply each change to a joint config left behind
- *(cluster)* start every membership change from a single config
- *(cluster)* resume a change left in its joint configuration
- *(cluster)* refuse a joiner on another member's store as a join
- *(raft)* bind promises to a member, write copy durably
- *(raft)* keep the purge point and a loss with the vote; replace a member
- *(raft)* refuse a member without its vote with a typed error
- *(raft)* keep a second copy of the member's vote
- *(replication)* wait for the leader's address, not pauses
- *(raft)* separate entropy from tls selection
- *(tls)* [**breaking**] require explicit host selection
- *(raft)* count the snapshot trigger as engine work until its task ends
- *(raft)* send a snapshot chunk as one binary blob
- *(storage)* answer a blob write only once it is durable
- *(storage)* tell a group member's store by its bound consensus log
- *(raft)* keep snapshot captures on the engine's filesystem
- *(raft)* answer writes a leader can no longer commit
- *(raft)* reopen an enrolled member as a member
- *(raft)* count blocking work holding the engine at shutdown
- *(raft)* a member that lost committed entries rejoins without a vote
- *(storage)* recover oplog segments that lost writes mid-log
- *(cluster)* admit foreign-domain SVIDs as clients
- *(storage)* bound a Raft generation history by its applied entries
- *(storage)* mark a partition capture with the engine format
- *(reads)* reuse the statement schema view
- *(raft)* fence follower cuts with a closed bound
- drop the upgrade path from 0.6 stores
- refuse to open over unreadable index and consensus state
- *(raft)* take a snapshot when the log grew, never on a clock
- *(cluster)* a member at an older version than its group is behind
- *(cluster)* restart a member that holds its group's data
- *(cluster)* count only reachable voters toward a version majority
- *(raft)* keep acknowledged writes across a restart over a snapshot
- *(storage)* record a directory's migration only when its open succeeds
- *(server)* stop reporting ready once consensus has stopped
- *(raft)* let a purge below what is already purged do nothing
- *(raft)* settle membership and shutdown under load
- *(raft)* keep snapshots in a file, not in memory or the store
- *(raft)* wait for leadership transfers and checkpoints to finish
- *(raft)* bound the linearizable lease read by the fence timeout
- *(raft)* honour the limiter bypass for every write concern
- *(raft)* publish the applied index when a snapshot is installed
- *(cdc)* stream applied Raft log entries from the log's own files
- *(raft)* stop without waiting on a group that is gone
- *(raft)* wait out snapshot work on shutdown
- *(storage)* [**breaking**] name the upgrade path from 0.6 stores
- *(replicate)* repair partitions at an exact raft position
- *(raft)* build snapshots from a capture at their log id
- *(raft)* resume and purge the raft log by per-tree apply coverage
- *(storage)* cover columnar tables in recovery and in snapshots
- *(storage)* replay the embedded journal by per-partition coverage
- *(raft)* wait for the previous membership change to commit
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(cluster)* publish existing data as the group's base state
- *(raft)* publish own address before adding a peer
- *(storage)* commit w:0 writes through the log
- *(raft)* bind gRPC listener eagerly and free the port on shutdown
- *(ci)* teach the changelog splitter the current heading layout
- *(raft)* stop the volatile-write drain panicking off-runtime
- *(raft)* set default wire zstd level to 1 and measure the wire
- *(raft)* gate snapshot trigger on log progress
- *(raft)* advance follower oracle during entry apply
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(build)* strip \\?\ UNC prefix from canonicalize() on Windows
- *(raft)* recover last_log_id from oplog on unclean shutdown restart
- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote
- *(server)* resolve proto submodule and clippy::panic in tests
- *(raft)* reduce chunk size to 2MB, add multi-chunk integration test
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table
- *(ci)* update raft build.rs proto path and deny.toml format

### Performance

- *(raft)* close past commits the leadership appended
- *(raft)* time the causal wait by the branch that waited
- *(raft)* mark the applies seen only where a causal wait sleeps
- *(raft)* wait for commits in flight by withdrawal, not by timeout
- *(storage)* keep side-by-side barriers to a member's stop
- *(storage)* drop two device syncs that guard nothing
- *(cdc)* decode each log entry once for every change-feed reader
- *(raft)* log slow log groups from the write tail
- *(raft)* time the log sync phases under stage timing
- *(storage)* read free space off the write path
- *(storage)* search a batch entry's seals, not scan them
- *(raft)* record the committed index off the raft core
- *(raft)* write the log from its sync thread, not the raft core
- *(storage)* leave a journaled tree's flush syncs to a barrier
- *(routing)* carry routed commands on one session per member
- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write
- *(storage)* admit bounds by the way writes move the count
- *(storage)* publish where the oplog starts instead of listing it
- *(raft)* O(delta) incremental snapshot via changed-keys scan

### Refactored

- *(storage)* name the log close by what its owner does before it
- *(storage)* split the deployment from a namespace's engine
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(crypto)* [**breaking**] share RustCrypto provider
- *(index)* name indexes by stable identity and generation
- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)

### Testing

- *(raft)* wait for the leader's pair record before holding an apply
- *(raft)* release the held apply when the read waits for it
- *(raft)* wait for the read point in the leader's linearizable read
- *(raft)* wait for followers to apply instead of sleeping
- *(raft)* wait for the change stream to reach the majority write
- *(raft)* wait for a member's catalog before reading it
- *(raft)* ask for the handover target once the logs are equal
- *(raft)* judge the purge by the log's purge point
- release the held read before the purge, no raw key in a cut test
- *(raft)* a stream closed inside a purged log read keeps the leader
- *(replication)* a read's one wait, held apply and cancel
- *(raft)* a follower behind a purge takes every write from its leader
- *(raft)* close the writes before an offline cut of the store
- let a follower's flush refill the grants, find a file binary
- *(raft)* pick the stored ceiling position from what the ledger holds
- find the server binary and hold a reader on Windows runners
- quote Windows paths in YAML and name what a test looked for
- *(raft)* pin the stored ceiling read bound, cancellation and shutdown
- *(raft)* bench the closure ledger's window, lookups and load
- *(raft)* start a clocked group's test once every member follows
- *(raft)* show each member's state when a stalled sync moves a term
- *(raft)* purge only entries the log has written
- *(raft)* sealed closure tests stand apart from local records
- *(raft)* measure stamping a batch entry's closed bound
- *(raft)* seal the cluster tests' writes as commits are
- *(raft)* retry a sealed write after an unknown outcome
- cover complete views without a bound, standalone and index reads
- *(raft)* wait for the member to apply before losing its tree
- *(raft)* a stalled log sync keeps the leader
- *(raft)* a failed log write stops consensus and the node restarts
- *(raft)* let the refused bound lie above the read one
- *(raft)* finish a conversion cut short at the marker
- *(raft)* count journal syncs for an unchanged vote
- *(raft)* catch an unchanged vote appended to the journal
- *(raft)* resume a replacement on another leader, refuse old votes
- *(raft)* run the lost-answer case around the actual leader
- *(storage)* cut the power at data syncs as well as full ones
- *(raft)* cut off only a member that follows the leader
- *(raft)* name what still holds the engine after a shutdown
- *(cluster)* move a member only once it holds the log
- two checks that failed on loaded CI runners
- *(raft)* wait for leadership before proposing in write-path tests
- *(cluster)* abandon a version move by re-adding the updated member
- time the watermark advance from the read it unblocks
- *(raft)* poll for snapshot builds instead of sleeping on them
- *(raft)* pin the snapshot install's ordering guarantees
- *(raft)* cut open replication streams in the partition nemesis
- make the suites pass on any target dir and as root
- *(raft)* cover log retention, failed rebuilds and interrupted installs
- *(storage,raft)* cut power at every sync and write, and upgrade a v0.6.0 store
- *(raft)* log shutdown steps in the partition test
- *(raft)* a node without a quorum still stops
- *(cluster)* stop handing two nodes the same port
- *(raft)* wait for the cluster instead of guessing how long it takes
- *(raft)* stop the consensus suite from testing election timing
- *(raft)* wait for the leader instead of sleeping past the election
- *(raft)* widen cluster-test election timeout under CI load
- *(raft)* add linearizability checker and clock-skew nemesis
- *(raft)* read_oplog_since returns post-checkpoint ops only
- *(raft)* inter-node mutual-TLS cluster replication
- *(raft)* snapshot trigger must skip idle intervals
- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite
- *(raft)* R141 complete test coverage — follower scenarios + StaleReplica
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

### Bench

- *(raft)* measure an idle group's heap and a write burst
- *(raft)* name ledger lookups by the cache, not by temperature
- *(raft)* observe the copy's footprint inside a write
- *(raft)* wait for a leader that confirms its lease
- *(raft)* give the recovery image a promised term above 1
- *(raft)* measure recovery, the copy's peak footprint and reads
- *(raft)* trace each commit against the device's I/O
- *(raft)* separate leadership seen from confirmed
- *(raft)* bound each promise cost to its own span
- *(raft)* measure what keeping consensus promises costs

## v0.15.0 - 2026-12-17

### Added

- *(raft)* survey a stopped member's log and records offline

### Fixed

- *(storage)* bind the consensus log's tree by name after an install
- *(storage)* bind only the replaced trees when installing a snapshot
- *(raft)* keep a causal wait awake across a withdrawal it just missed
- *(raft)* read the live heartbeat timer for the shutdown target
- *(raft)* hand over on shutdown only to a voter heard from lately
- *(raft)* keep the catch-up of a member with peers
- *(raft)* sync a reset's removals and backup on Windows too
- *(raft)* refuse a member alone that lost entries, reset it offline
- *(raft)* keep a member alone open past losses its data holds

### Performance

- *(raft)* time the causal wait by the branch that waited
- *(raft)* mark the applies seen only where a causal wait sleeps
- *(raft)* wait for commits in flight by withdrawal, not by timeout

### Testing

- *(raft)* wait for followers to apply instead of sleeping
- *(raft)* wait for the change stream to reach the majority write

## v0.14.0 - 2026-12-13

### Fixed

- *(storage)* close the consensus log without a sync of its own
- *(storage)* wake no one for a commit already landed
- *(raft)* give a waiting write's proposal permit back at its commit
- *(raft)* let an applied commit stop holding later ones back
- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* accept catalog changes only in timestamp order
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(server)* count unrouted gRPC paths under one label

### Performance

- *(storage)* keep side-by-side barriers to a member's stop

### Refactored

- *(storage)* name the log close by what its owner does before it

## v0.13.0 - 2026-12-09

### Fixed

- *(raft)* learn the membership when a voter is taken for a learner

## v0.12.0 - 2026-12-07

### Added

- *(consistency)* wait for a closed bound before an aligned view

## v0.11.0 - 2026-12-03

### Added

- *(raft)* mark the core's commit in a slow write's trace
- *(raft)* trace a slow write's way in diagnostic builds
- *(replication)* forward a read its member is behind for, once
- *(embed)* principal sessions and grant changes, decided at apply
- *(core)* carry the acting principal in a log unit
- *(server)* bind every client session to a named namespace
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(cluster)* a joining member brings no namespace and serves once caught up
- *(storage)* namespace catalog with create and drop
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

### Fixed

- *(raft)* mark a repeated proposal for readers of the log
- *(raft)* sync every log purge point again
- *(storage)* keep each record's revision through rewrites
- *(raft)* read the log and wait on the disk off the runtime workers
- *(embed)* refuse a readiness wait the clock cannot end
- *(raft)* form a group around existing data however slow its snapshot
- *(raft)* carry every namespace through applies and snapshots
- *(storage)* repair every namespace's trees by tree, not by partition
- *(raft)* end an append stream at a request it cannot read

### Performance

- *(storage)* drop two device syncs that guard nothing
- *(cdc)* decode each log entry once for every change-feed reader

### Refactored

- *(storage)* split the deployment from a namespace's engine

### Testing

- *(raft)* wait for a member's catalog before reading it
- *(raft)* ask for the handover target once the logs are equal
- *(raft)* judge the purge by the log's purge point
- release the held read before the purge, no raw key in a cut test
- *(raft)* a stream closed inside a purged log read keeps the leader
- *(replication)* a read's one wait, held apply and cancel
- *(raft)* a follower behind a purge takes every write from its leader

## v0.10.0 - 2026-11-19

### Added

- *(core)* carry the logical effect context in the unit frame
- *(server)* time a statement's stages in diagnostic builds
- *(storage)* fixed cut of a group member
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replication)* typed causal bounds and receipts
- *(raft)* measure log syncs and entry applies
- *(wire)* probe idle client and peer connections with keepalive
- *(raft)* carry the history domain with every database image
- *(storage)* bind history to the store's deployment before it lands
- *(storage)* keep node history and write records keyed by their commit
- *(index)* key unique entries by their owner
- *(schema)* give labels a catalog identity records store
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(raft)* name the feature-gated holder listing without a link
- *(readme)* drop the archived Python SDK

### Fixed

- *(storage)* cover a visible raft write in the receipt
- *(storage)* take a checkpoint from pinned trees, without a flush
- *(storage)* read the stored closure for an offline group cut
- *(storage)* bound a cut's reads by the caller's budget
- *(storage)* qualify a group member's cut by its scope's tree
- *(storage)* bound a state cut by scope, settled entries and bytes
- *(raft)* pace retries to a peer that refuses the stream
- *(raft)* settle joins and transfers on openraft 0.10
- *(raft)* hand leadership to the voter heard from last among equals
- *(raft)* a follower below its disk reserve takes no committed entries
- *(storage)* hold collection at the group's closed bound
- *(storage)* answer no commit ceiling while the Schema tree is owed
- *(raft)* read a stored commit ceiling off the async runtime
- *(storage)* material accounting in a tree of its own
- no blocking file, sleep or wait calls on async paths
- one-cut admin backup, exclusive bounded restore
- *(storage)* closure ledger in the reserved keyspace
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(raft)* end a leadership transfer once another member leads
- *(raft)* wait longer for a leadership transfer on a loaded host
- *(storage)* keep each log prefix's commit ceiling exactly
- *(raft)* hand over again a sealed commit its own entry closed
- *(raft)* meet a causal position at its applied prefix
- *(raft)* let an entry close the commits it carries
- *(query)* read only views every commit below is applied at
- *(raft)* close the commits a lost leader left uncovered
- *(raft)* end a member's append stream when it stops
- *(storage)* keep member records from making closing entries due
- *(storage)* stop the log at its first failed write
- *(storage)* never found a new domain over retained history
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(cluster)* take a replacement's membership only once committed
- *(cluster)* check both members of a replacement in one view
- *(cluster)* fence a replacement on the membership it checked
- *(cluster)* apply each change to a joint config left behind
- *(cluster)* start every membership change from a single config
- *(cluster)* resume a change left in its joint configuration
- *(cluster)* refuse a joiner on another member's store as a join
- *(raft)* bind promises to a member, write copy durably
- *(raft)* keep the purge point and a loss with the vote; replace a member
- *(raft)* refuse a member without its vote with a typed error
- *(raft)* keep a second copy of the member's vote
- *(replication)* wait for the leader's address, not pauses

### Performance

- *(raft)* log slow log groups from the write tail
- *(raft)* time the log sync phases under stage timing
- *(storage)* read free space off the write path
- *(storage)* search a batch entry's seals, not scan them
- *(raft)* record the committed index off the raft core
- *(raft)* write the log from its sync thread, not the raft core
- *(storage)* leave a journaled tree's flush syncs to a barrier

### Refactored

- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting

### Testing

- *(raft)* close the writes before an offline cut of the store
- let a follower's flush refill the grants, find a file binary
- *(raft)* pick the stored ceiling position from what the ledger holds
- find the server binary and hold a reader on Windows runners
- quote Windows paths in YAML and name what a test looked for
- *(raft)* pin the stored ceiling read bound, cancellation and shutdown
- *(raft)* bench the closure ledger's window, lookups and load
- *(raft)* start a clocked group's test once every member follows
- *(raft)* show each member's state when a stalled sync moves a term
- *(raft)* purge only entries the log has written
- *(raft)* sealed closure tests stand apart from local records
- *(raft)* measure stamping a batch entry's closed bound
- *(raft)* seal the cluster tests' writes as commits are
- *(raft)* retry a sealed write after an unknown outcome
- cover complete views without a bound, standalone and index reads
- *(raft)* wait for the member to apply before losing its tree
- *(raft)* a stalled log sync keeps the leader
- *(raft)* a failed log write stops consensus and the node restarts
- *(raft)* let the refused bound lie above the read one
- *(raft)* finish a conversion cut short at the marker
- *(raft)* count journal syncs for an unchanged vote
- *(raft)* catch an unchanged vote appended to the journal
- *(raft)* resume a replacement on another leader, refuse old votes
- *(raft)* run the lost-answer case around the actual leader

### Bench

- *(raft)* measure an idle group's heap and a write burst
- *(raft)* name ledger lookups by the cache, not by temperature
- *(raft)* observe the copy's footprint inside a write
- *(raft)* wait for a leader that confirms its lease
- *(raft)* give the recovery image a promised term above 1
- *(raft)* measure recovery, the copy's peak footprint and reads
- *(raft)* trace each commit against the device's I/O
- *(raft)* separate leadership seen from confirmed
- *(raft)* bound each promise cost to its own span
- *(raft)* measure what keeping consensus promises costs

## v0.9.0 - 2026-10-24

### Fixed

- *(raft)* separate entropy from tls selection
- *(tls)* [**breaking**] require explicit host selection

### Refactored

- *(crypto)* [**breaking**] share RustCrypto provider

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(raft)* send snapshots from pinned trees, compact on flush
- *(cluster)* serve clients through any member

### Fixed

- *(raft)* count the snapshot trigger as engine work until its task ends
- *(raft)* send a snapshot chunk as one binary blob
- *(storage)* answer a blob write only once it is durable
- *(storage)* tell a group member's store by its bound consensus log

### Performance

- *(routing)* carry routed commands on one session per member

### Testing

- *(storage)* cut the power at data syncs as well as full ones
- *(raft)* cut off only a member that follows the leader
- *(raft)* name what still holds the engine after a shutdown

## v0.7.3 - 2026-10-18

### Added

- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature

### Fixed

- *(raft)* keep snapshot captures on the engine's filesystem
- *(raft)* answer writes a leader can no longer commit
- *(raft)* reopen an enrolled member as a member
- *(raft)* count blocking work holding the engine at shutdown

### Performance

- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write

## v0.7.2 - 2026-10-15

### Added

- *(cluster)* authenticate every inter-node call by node identity
- *(raft)* record each member's node identity

### Fixed

- *(raft)* a member that lost committed entries rejoins without a vote
- *(storage)* recover oplog segments that lost writes mid-log
- *(cluster)* admit foreign-domain SVIDs as clients

### Testing

- *(cluster)* move a member only once it holds the log

## v0.7.1 - 2026-10-13

### Added

- *(index)* carry the peer's proof with a generation's history
- *(index)* carry index copy proofs through transfers
- *(storage)* store index generations under local installations

### Fixed

- *(storage)* bound a Raft generation history by its applied entries
- *(storage)* mark a partition capture with the engine format
- *(reads)* reuse the statement schema view
- *(raft)* fence follower cuts with a closed bound
- drop the upgrade path from 0.6 stores
- refuse to open over unreadable index and consensus state

### Performance

- *(storage)* admit bounds by the way writes move the count

### Testing

- two checks that failed on loaded CI runners
- *(raft)* wait for leadership before proposing in write-path tests

## v0.7.0 - 2026-10-06

### Added

- *(raft)* share one connection per peer across groups
- *(raft)* name the consensus group in every raft message
- *(storage)* pause writes when the disk runs low, keep serving reads
- *(cluster)* serve a read-only member's reads as of its last commit
- *(cluster)* report each member's version and the group's write pause
- *(cluster)* match group members by version and move a group by majority
- *(query)* read temporal nodes at the statement's current time
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(server)* [**breaking**] drop seqno-bounded incremental backups

### Documentation

- state design reasons instead of citing other codebases
- *(raft)* drop internal ids and document paths

### Fixed

- *(raft)* take a snapshot when the log grew, never on a clock
- *(cluster)* a member at an older version than its group is behind
- *(cluster)* restart a member that holds its group's data
- *(cluster)* count only reachable voters toward a version majority
- *(raft)* keep acknowledged writes across a restart over a snapshot
- *(storage)* record a directory's migration only when its open succeeds
- *(server)* stop reporting ready once consensus has stopped
- *(raft)* let a purge below what is already purged do nothing
- *(raft)* settle membership and shutdown under load
- *(raft)* keep snapshots in a file, not in memory or the store
- *(raft)* wait for leadership transfers and checkpoints to finish
- *(raft)* bound the linearizable lease read by the fence timeout
- *(raft)* honour the limiter bypass for every write concern
- *(raft)* publish the applied index when a snapshot is installed
- *(cdc)* stream applied Raft log entries from the log's own files
- *(raft)* stop without waiting on a group that is gone
- *(raft)* wait out snapshot work on shutdown
- *(storage)* [**breaking**] name the upgrade path from 0.6 stores
- *(replicate)* repair partitions at an exact raft position
- *(raft)* build snapshots from a capture at their log id
- *(raft)* resume and purge the raft log by per-tree apply coverage
- *(storage)* cover columnar tables in recovery and in snapshots
- *(storage)* replay the embedded journal by per-partition coverage

### Performance

- *(storage)* publish where the oplog starts instead of listing it

### Refactored

- *(index)* name indexes by stable identity and generation

### Testing

- *(cluster)* abandon a version move by re-adding the updated member
- time the watermark advance from the read it unblocks
- *(raft)* poll for snapshot builds instead of sleeping on them
- *(raft)* pin the snapshot install's ordering guarantees
- *(raft)* cut open replication streams in the partition nemesis
- make the suites pass on any target dir and as root
- *(raft)* cover log retention, failed rebuilds and interrupted installs
- *(storage,raft)* cut power at every sync and write, and upgrade a v0.6.0 store

## v0.6.0 - 2026-09-23

### Added

- *(cluster)* [**breaking**] refuse a join from a node that holds data
- *(server)* name the field in a refused write concern
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal

### Documentation

- fix broken links and stray tags in the API docs

### Fixed

- *(raft)* wait for the previous membership change to commit
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(cluster)* publish existing data as the group's base state
- *(raft)* publish own address before adding a peer
- *(storage)* commit w:0 writes through the log

### Testing

- *(raft)* log shutdown steps in the partition test
- *(raft)* a node without a quorum still stops

## 0.5.8 - 2026-09-05

#### Testing

- *(cluster)* stop handing two nodes the same port

---

## 0.5.7 - 2026-09-01

#### Added

- *(session)* tell a client what its connection can do, and let it configure one
- *(server)* carry a write to the leader instead of refusing it

#### Fixed

- *(raft)* bind gRPC listener eagerly and free the port on shutdown

#### Testing

- *(raft)* wait for the cluster instead of guessing how long it takes
- *(raft)* stop the consensus suite from testing election timing

---

## 0.5.2 - 2026-08-30

#### Added

- *(wire)* let the TLS crypto provider be chosen at startup

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout
- *(raft)* stop the volatile-write drain panicking off-runtime

#### Testing

- *(raft)* wait for the leader instead of sleeping past the election

---

## 0.5.1 - 2026-08-29

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(server)* fall back to WAL-replay repair when no replica serves
- *(raft)* expose committed oplog entries since an index
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(raft)* compress RaftService wire traffic with the zstd codec
- *(raft)* add zstd transport codec for inter-node gRPC
- *(raft)* runtime voter and learner role transitions
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(raft)* wire MaxAssignedWatermark into apply_proposal path
- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer
- *(cluster)* node decommission protocol + unified Raft write path
- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability
- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix
- *(raft)* chunked gRPC snapshot transfer to prevent OOM (G046)
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add retry with exponential backoff to batch drain loop (G047b)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(raft)* set default wire zstd level to 1 and measure the wire
- *(raft)* gate snapshot trigger on log progress
- *(raft)* advance follower oracle during entry apply
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart
- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote
- *(server)* resolve proto submodule and clippy::panic in tests
- *(raft)* reduce chunk size to 2MB, add multi-chunk integration test
- *(ci)* update raft build.rs proto path and deny.toml format

#### Performance

- *(raft)* O(delta) incremental snapshot via changed-keys scan

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)

#### Testing

- *(raft)* widen cluster-test election timeout under CI load
- *(raft)* add linearizability checker and clock-skew nemesis
- *(raft)* read_oplog_since returns post-checkpoint ops only
- *(raft)* inter-node mutual-TLS cluster replication
- *(raft)* snapshot trigger must skip idle intervals
- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite
- *(raft)* R141 complete test coverage - follower scenarios + StaleReplica
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

---

## 0.5.0 - 2026-06-27

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(server)* fall back to WAL-replay repair when no replica serves
- *(raft)* expose committed oplog entries since an index
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(raft)* compress RaftService wire traffic with the zstd codec
- *(raft)* add zstd transport codec for inter-node gRPC
- *(raft)* runtime voter and learner role transitions
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(raft)* wire MaxAssignedWatermark into apply_proposal path
- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer
- *(cluster)* node decommission protocol + unified Raft write path
- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability
- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix
- *(raft)* chunked gRPC snapshot transfer to prevent OOM (G046)
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add retry with exponential backoff to batch drain loop (G047b)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(raft)* set default wire zstd level to 1 and measure the wire
- *(raft)* gate snapshot trigger on log progress
- *(raft)* advance follower oracle during entry apply
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart
- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote
- *(server)* resolve proto submodule and clippy::panic in tests
- *(raft)* reduce chunk size to 2MB, add multi-chunk integration test
- *(ci)* update raft build.rs proto path and deny.toml format

#### Performance

- *(raft)* O(delta) incremental snapshot via changed-keys scan

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)

#### Testing

- *(raft)* widen cluster-test election timeout under CI load
- *(raft)* add linearizability checker and clock-skew nemesis
- *(raft)* read_oplog_since returns post-checkpoint ops only
- *(raft)* inter-node mutual-TLS cluster replication
- *(raft)* snapshot trigger must skip idle intervals
- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite
- *(raft)* R141 complete test coverage - follower scenarios + StaleReplica
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

---

## 0.4.2 - 2026-05-11

#### Fixed

- *(storage)* gate oplog purge on cross-partition flush watermark

---

## 0.4.1 - 2026-04-18

#### Added

- *(raft)* wire MaxAssignedWatermark into apply_proposal path

---

## 0.3.18 - 2026-04-16

#### Added

- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer

#### Fixed

- *(raft)* recover last_log_id from oplog on unclean shutdown restart

---

## 0.3.12 - 2026-04-14

#### Added

- *(cluster)* node decommission protocol + unified Raft write path

#### Testing

- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite

---

## 0.3.11 - 2026-04-14

#### Added

- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability

#### Fixed

- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote

---

## 0.3.10 - 2026-04-14

#### Added

- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix

#### Fixed

- *(server)* resolve proto submodule and clippy::panic in tests

#### Testing

- *(raft)* R141 complete test coverage - follower scenarios + StaleReplica

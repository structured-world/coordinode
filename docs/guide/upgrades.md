# Upgrading a Group

Members of one replica set never run mixed versions side by side. A group
moves to a new version by majority: you update members one at a time, the
side that holds a majority keeps writing, and a member that does not run the
version its group runs is read-only until it is updated.

## What a version is

Members are matched on a **version pair**:

| Part | Set by | Changes when |
|------|--------|--------------|
| Engine format version | The CoordiNode release | A release changes what members send each other or what the data directory holds |
| Host format epoch | The application embedding CoordiNode | The application changes the format of what it stores. A server always runs epoch `0` |

Releases that share an engine format version are identical on the wire and on
disk and mix freely in one group: nothing moves. Two members whose pairs
differ exchange only a version handshake, nothing else: no replication, no
votes, no routed writes.

## Updating a replica set

1. **Stage** the new release on every member before touching any of them.
2. **Check** that every member is reachable and caught up, and that no
   membership change is in progress.
3. **Update the members that are not the leader, one at a time, back to
   back.** Each one comes up read-only until a majority runs the new version.
   The update that completes the new majority starts the group's single write
   pause: writes resume once that member leads at the new version, which it
   records as its first entry.
4. **Update the old leader last.** It has been read-only since the majority
   moved; it catches up and matches.
5. **Verify** that every member reports the new version, matched.

Reads are served by every member throughout. Writes pause once per move, for
the time it takes the completing member to restart, win an election and bring
enough members up to date. A move can be abandoned only before the new
version is recorded: remove the updated members, wipe them, and add them back
at the old version. A data directory that a newer release has opened is never
opened by an older one again.

## Read-only members

A member that does not run its group's version refuses writes:

- gRPC: `FAILED_PRECONDITION` with reason `MEMBER_READ_ONLY`. The error
  metadata carries `member_engine_format`, `member_host_epoch`,
  `group_engine_format`, `group_host_epoch`, `behind` (`true` when the group
  moved past this member), `as_of_ts` (the commit timestamp its reads are as
  of), and `leader_id` / `leader_addr` when the leader is known. Retry the
  write at the leader.
- PostgreSQL wire protocol: SQLSTATE `25006` (`read_only_sql_transaction`).

It does not forward writes to the leader: forwarding is part of the protocol
it no longer shares with the group.

## Data directory format

A data directory records the engine format that wrote it in an
`ENGINE_FORMAT` file. A release opens only a directory of its own format; one
written by any other format is refused by name and left untouched. A member
whose directory is refused is removed from its group and added back empty.

## Bringing a directory from the previous release

A directory the previous release wrote is brought to this one offline, with
the server stopped, by `coordinode-migrate`, built from the same source tree:

```bash
cargo run --release -p coordinode-migrate -- --data /var/lib/coordinode        # report
cargo run --release -p coordinode-migrate -- --data /var/lib/coordinode --apply # rewrite
```

Only the step from the release just before this one ships: a directory of an
older release goes through each release in turn. From 0.10.1 the step:

- refuses, first and before anything is changed, a store that holds a nested
  write 0.10.1 has not folded into its record. A nested write
  (`SET n.doc.a.b = ...`, `doc_push` and the other document functions,
  `REMOVE n.doc.a.b`) is stored as a change the engine applies on read and
  compaction, and this release walks its path by other rules: a list by the
  position of an element, replacing nothing in its way, where 0.10.1 walked
  maps only. The report names the store or the journal segment and how many
  such writes it holds. Let 0.10.1 fold them into their records and let go
  of the journal holding them (compact the node tree past the retention
  window and take a snapshot that purges the log, with no nested write
  after), then run the migration again. A change that sets or removes a
  whole property means the same in both releases and is carried over, in the
  trees and in the journal; a record 0.10.1 already folded is carried as it
  stands;
- puts the namespace marker in front of every unit of the journal and of the
  group's Raft log;
- writes every tree anew with each record's version: the commit that wrote
  it where the journal still holds that write, and an unknown version
  otherwise. A record of unknown version reads as before; a write
  conditioned on its version is refused with `REVISION_UNAVAILABLE`, nothing
  written, until a write replaces the record. The old trees' files are kept
  in the backup;
- moves each tree from the top of a store into the system set (`system/`) or
  the store's namespace set (`ns/0000000000000001/`), checkpoints included;
- moves the deployment's own records (its identity, node identifier leases,
  level routing, version pairs, operation incarnations, the Raft state
  machine's position, membership and snapshot) from the Schema tree to the
  Deployment tree.

A report changes nothing: every file of the directory keeps its name and its
bytes, the trees' manifests included. A report that finds a refused store
says so and exits with a failure. Every journal segment and tree file `--apply`
rewrites is kept as a hard link under `<dir>/migrate-backup/<run>/`; a moved
tree is moved back by renaming its directory. A second run finds nothing to
do.

An index definition of unknown version gets a version of its own once, by
writing the definition again as it stands: a store the server alone writes
does it when it opens, a group's leader does it before it takes up index
builds, in one commit every member applies. The write is admitted only while
the definition is still unchanged, so a definition dropped, recreated or
altered meanwhile is never written over, and a repeated attempt writes
nothing. A member that cannot prove a definition's version while the leader
can takes the leader's copy of the catalog and keeps the leader's version.
Until then writers of that index are admitted against the definition as it
stands, and catalog changes (`DROP`, `ALTER`, new indexes) work as usual.

## Watching a move

`GET /version` on the operational port (`7084` by default) returns the
member's version report as JSON:

```json
{
  "node_id": 2,
  "pair": { "engine": 2, "host_epoch": 0 },
  "group_pair": { "pair": { "engine": 2, "host_epoch": 0 }, "seq": 2 },
  "read_only": null,
  "voters": [
    { "node_id": 1, "pair": { "engine": 1, "host_epoch": 0 }, "live": true },
    { "node_id": 2, "pair": { "engine": 2, "host_epoch": 0 }, "live": true },
    { "node_id": 3, "pair": { "engine": 2, "host_epoch": 0 }, "live": true }
  ],
  "majority_pair": { "engine": 2, "host_epoch": 0 },
  "pause_ms": null
}
```

`read_only`, when set, gives the reason, `behind`, `as_of` and the leader.
`pause_ms` counts the time no version has been able to write. Writes continue
while the reachable members that run one version form a majority, so only
voters with `live` set count toward `majority_pair`. On the leader a voter is
live when it answered within an election timeout; the leader's report is the
one to watch during a move. A follower hears only its leader and counts every
voter it has heard from, giving each its last known version.

Prometheus metrics on `/metrics`:

| Metric | Meaning |
|--------|---------|
| `coordinode_version_engine_format`, `coordinode_version_host_epoch` | The pair this member runs |
| `coordinode_version_group_engine_format`, `coordinode_version_group_host_epoch` | The pair its group last recorded |
| `coordinode_version_read_only` | `1` while this member does not run its group's version |
| `coordinode_version_pause_seconds` | Length of the current write pause, `0` while the group writes |
| `coordinode_version_refused_writes_total` | Writes refused as read-only |
| `coordinode_version_refused_calls_total` | Inter-node calls refused from another version or group |

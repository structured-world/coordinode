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
older release goes through each release in turn. Directories are carried
forward from release 0.11 on, the first written in the storage format of
lsm-tree 8.0; a directory an earlier release wrote is not, and is refused by
name before anything in it is changed.

This release ships the step from 0.13. It moves each stored version of a
temporal node out of the node partition into the node's timeline, under the
same key, and rewrites the history of what each commit stated of a version
from one full record per statement into the blocks of that commit. What the
history answers is unchanged: every version known at a commit, with its
valid end and deleted flag, a correction from its own commit on, a removal
from its commit on. A directory 0.13 wrote that holds no temporal nodes has
nothing to rewrite.

A report changes nothing: every file of the directory keeps its name and its
bytes, the trees' manifests included. It opens the stores in a working copy
in a directory of its own under `<dir>/migrate-backup/`, which it removes
when done; table and blob files are linked into it, the rest is copied. A
report that finds a refused store says so and exits with a failure. `--apply`
finds what to rewrite the same way, without opening the stores themselves;
before it opens a store, every file of it is kept under
`<dir>/migrate-backup/<run>/`, table and blob files as hard links and the
rest (manifests, edit logs, the journal) as copies, so the kept store stays
as the release left it.

Plan free space on the data directory's filesystem for these copies: the
manifests, edit logs and journal of the stores for a report, and the same
again for each `--apply` run, whose backup stays until you remove it. Where
the filesystem has no hard links, table and blob files are copied too, and
a report or a run then needs about the size of the stores again. A moved tree is moved
back by renaming its directory. Each run keeps its backup in a directory of
its own; a run never reuses one an earlier attempt left. The step moves
versions in batches of about 4 MiB and reads the history one node at a
time, so its memory follows the largest single node's history, not the
store's size. A run stopped part way, by an error, a full disk or the
process being killed, leaves the directory in a shape the next run
finishes: run `--apply` again. A second run finds nothing to do.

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

# Upgrading a Group

**Before you start, check which kind of move it is.** The member-by-member
update below is only for a move the release notes of the new release name as
supported in place. Before 1.0 a release may write its log or its catalog
differently under the same version pair, so equal pairs in `GET /version` do
not say that two releases can share a group.

**A group cannot be moved to this release from 0.21 or earlier member by
member.** This release and 0.21 (every 0.21.x) refuse each other's calls, as
do this release and the ones before 0.21. Stop the whole group first: see
[Moving a group that cannot be updated in place](#moving-a-group-that-cannot-be-updated-in-place).

**A single directory is a separate question.** This release opens many
directories of 0.20 and 0.21 as they are, and refuses these, unchanged:

- one with a `STORAGE COLUMNAR` table that took rows: see
  [Columnar tables of an earlier release](#columnar-tables-of-an-earlier-release);
- one whose own journal (`local-journal` of a group member, `oplog` of a
  server outside a group or an embedded database) lacks entries that some part
  of the store cannot show it holds: see
  [A journal that no longer holds every entry](#a-journal-that-no-longer-holds-every-entry);
- one of a group member in which some part records no position in the
  replicated log, though entries it may need were removed from the beginning
  of that log: see
  [The replicated log of a group member](#the-replicated-log-of-a-group-member);
- one written by 0.20 or earlier in which a type declares `IMPLIES`, and one
  whose first endpoint is `volatile` while another is not: see
  [Moving a directory from the previous release](#moving-a-directory-from-the-previous-release).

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

Two members whose pairs differ exchange only a version handshake, nothing
else: no replication, no votes, no routed writes. A matching pair does not
make two different releases interchangeable, so a group runs one release on
every member and moves to the next as described below.

Besides the pair, every call between members other than that handshake names
the layout of the log entries the caller writes. A member refuses a caller of
another layout before it reads anything of the call: with
`FAILED_PRECONDITION` and reason `OTHER_LAYOUT` where the refusing member runs
this release or 0.21, and as a caller of another deployment
(`OTHER_DEPLOYMENT`) where it runs one that does not know layouts. Seeing
either right after one member was updated means the two releases cannot share
a group: stop that member and follow the section below.

## Moving a group that cannot be updated in place

Do not update such a group one member at a time. The updated member is
refused by the others and refuses them, so the group runs with one voter
less, and updating a second one leaves neither side a majority: writes stop.

1. **Stop writes**, let every member catch up, and stop the whole group.
2. **Back up** the stopped store of the member that led, with the release the
   group ran: `coordinode backup --format json --output FILE`, once per
   namespace (`--namespace NS`). A logical backup holds the data as it stands:
   neither the history `AS OF` reads nor the contents of blobs are in it, and
   neither are the rows of `STORAGE COLUMNAR` tables, which the backup leaves
   out without an error: see
   [Columnar tables of an earlier release](#columnar-tables-of-an-earlier-release)
   before moving a group that has such tables.
3. **Restore** every backup into one empty directory with the new release
   (`coordinode restore --format json --input FILE`, with the same
   `--namespace NS`), and start the first member on it. It forms the new group
   from that data.
4. **Add** the other members to the new group, each from an empty directory.
5. **Point the clients** at the new group once the restored data is checked.
   Keep the old directories until then: the old release still opens them.

A group whose directories this release opens (see the list at the top of this
page) can keep them instead: stop every member, update all of them, and start
them again. Nothing is written between, so no member meets one of the other
layout. Try it on copies of the directories first: each member's directory is
judged by itself, and one that is refused is left unchanged. Once this release
has opened a directory, the old one is not to be started on it again.

## Updating a replica set

For a move the release notes name as supported in place.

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
version is recorded: remove the updated members and add them back at the old
version, each from a fresh directory while the members that stayed hold the
group's data. A data directory that a newer release has opened is never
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
written by any other format is refused by name and left untouched. A refused
directory is kept as it is: it still opens with the release that wrote it.
Never delete it to make room for a member added back empty unless the group's
other members hold its data.

The same file records, on a line `temporal-timeline`, that the store keeps
its temporal nodes only in their timeline: every version of a temporal node in
the node's history, every statement of that history as a directory entry. A
directory this release creates carries the line. A directory without it (one
an earlier release wrote, a store received from a peer, a restored image) is
read once on its first open, before anything in it is changed: the node and
history trees of every namespace and every entry its retained log still
holds. That first open takes as long as reading those trees and that log;
later opens read only the marker.

A store holding temporal nodes in the layout releases before 0.14 wrote
(versions beside node records, history statements as full records) is
refused on that first open with an error naming what it found and where,
and nothing in it is changed. This holds for the trees and for the retained
log alike: a log entry is refused even when the trees already cover it,
because a change stream reading from the start of the log, or a member
catching up, would still be handed it. A snapshot or image in that layout is
refused before the member or restore target it was meant for changes. This
release does not convert that layout; the store stays with the release that
reads it.

The file also records that every declared `IMPLIES` is stored under the label
it implies as well as in the type declaring it, on a line
`record-revisions reverse-implications`. This release decides by those
records whether a changed label still fits the types implying it. A directory
this release creates carries the line. In one that does not, the first open
reads the label definitions of every namespace and every entry of the
retained log for an implication without its record. When there is none, the
marker is updated and later opens read only the marker. From then on every
release that looks for a line reading `record-revisions` alone refuses the
directory: it would change definitions without keeping those records.

## Moving a directory from the previous release

Two things decide: the `ENGINE_FORMAT` file, and whether the directory can
prove its journals whole (see
[A journal that no longer holds every entry](#a-journal-that-no-longer-holds-every-entry)).
A directory whose file has the line `record-revisions` alone was written by a
release that keeps no records of implications. When no node type in it
declares `IMPLIES` and its journals are whole, it opens as it is, and its
first open records its layout as described above.

When some type declares `IMPLIES`, the directory is refused, with an error
naming the type, the label it implies and where the definition was found.
Nothing in it is changed. The retained log counts like the trees: a definition in it refuses the directory
even when the type was dropped since. A snapshot or image of such a store is
refused before the member or restore target it was meant for changes. To
move the data, take a logical backup with the release that wrote the
directory and restore it into a new one with this release: the restore writes
the records along with the definitions. A logical backup does not hold the
rows of `STORAGE COLUMNAR` tables: see
[Columnar tables of an earlier release](#columnar-tables-of-an-earlier-release).
No conversion runs on the directory itself.

`coordinode-migrate`, built from the same source tree, checks the stores of a
data directory offline, with the server stopped:

```bash
cargo run --release -p coordinode-migrate -- --data /var/lib/coordinode        # report
cargo run --release -p coordinode-migrate -- --data /var/lib/coordinode --apply # apply
```

It finds every store under the directory (the data directory, its
checkpoints, the capture a snapshot is served from) and runs the same layout
check the open runs, reading each store in place. A report changes nothing:
every file and directory keeps its name and its bytes, and it records nothing
in the marker. A store this release refuses is listed with what was found,
and the run exits with a failure. `--apply` checks the same way first: when a
store is refused, or nothing is left to rewrite, it ends there, makes no
backup and changes nothing. This release ships no rewrite step, so `--apply`
does nothing a report does not.

A directory a release before 0.11 wrote, which has no `ENGINE_FORMAT` file,
is refused by name before anything in it is changed. Releases older than the
previous one are not guaranteed to move to this one, directly or through the
releases between.

A store whose configuration lists a `volatile` endpoint before the first
`durable` or `degraded` one was laid out differently by releases up to 0.21:
they kept the catalog and the trees' manifests on that volatile endpoint, and
wrote no `ENGINE_FORMAT` file. This release keeps them on the first endpoint
that is not volatile. It refuses the store, changing nothing: as an
unsupported format when that directory holds files but no `ENGINE_FORMAT`, and
naming the volatile endpoint that holds the store when it is empty. Nothing
moves such a store automatically. While the volatile endpoint
still holds its files, take a logical backup with the release that wrote the
store and restore it into empty directories with this one. A store whose first
endpoint is `durable` or `degraded` is not concerned.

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

## Columnar tables of an earlier release

This release keeps each `STORAGE COLUMNAR` table in files named after the
table and its declaration, so that a table dropped and created again never
answers with the rows of the one before it. Releases up to 0.21 named the
files after the table alone. From such files nothing tells which declaration
of the table their rows belong to, so this release does not serve them.

| What the store of 0.20 or 0.21 holds | This release |
|---|---|
| No `STORAGE COLUMNAR` table | is not concerned by this section |
| A table that never took a row, and a journal that shows it by holding everything since the store was created | opens it, with the table empty |
| Any other table, whatever the journal holds: its entries name the table alone too | refuses the store, naming the table |
| A group member's store with files of a table | refuses the store, naming the table |
| A group member's store that has none for a table, which never took a row there | opens it; reading or writing that table is refused until it is dropped and created again |
| A snapshot backup with a table | does not install it: the restore ends with an error naming the table, and what it left in the target is not to be used |

A refused store is not changed. Keep its directory, and work on a copy.
A logical backup (`json`, `cypher`, `binary`) does not hold the table's rows.
Where the release that wrote the store opens the copy, their column values can
be read there with a query
(`MATCH (t:Trade) RETURN t.id, t.qty`) and inserted into a table created in the
new store. That copies the values only: every row gets a new node id, and the
relationships of the old rows are not carried over. Where the ids or the
relationships matter, keep the store on the release that wrote it.

## A journal that no longer holds every entry

A server keeps its own recovery records (its vote, the state of its indexes)
in a journal of its own, `local-journal`, beside the replicated log. Once
that journal has gathered enough entries, 4096 by default
(`local_journal_compact_entries`), the server writes what they hold to the
data files and removes them. This release records, with each removal, that
every part of the store holds what was removed. Releases 0.20 and 0.21 did
not.

An open that finds entries missing therefore asks every part of the store
whether it holds them. When one cannot show it, the open is refused with an
error naming the journal, the first missing entry and the one after the last,
and the part that cannot account for them. The same error reports real
damage: a lost journal file, a lost part of the store.

| Directory written by 0.20 or 0.21 | This release |
|---|---|
| Its journal holds every entry in a row, from the very first to the last one any part of the store shows | opens it |
| Entries are missing (at the beginning, in the middle or at the end), and every part of the store shows it holds them | opens it |
| Entries are missing, and some part of the store cannot show it holds them | refuses it, even when nothing was lost: the directory does not tell the two apart |

The check sees as far as the directory does. When the newest entries are lost
and no data file holds anything of them, nothing is left to tell that they
existed: the store opens without them, as it does after a crash that lost
entries not yet synced to disk.

A server outside a group keeps one journal, `oplog`, for data and recovery
records alike. It is checked the same way at every open, and the rows of
`STORAGE COLUMNAR` tables count: a table that shows an entry past the end of
the journal tells that the journal lost it.

A checkpoint of a group member holds no `local-journal`. This release records
in the checkpoint itself which entries its data files hold; one taken by 0.20
or 0.21 falls under the table above as if every entry had been removed.

Being refused changes nothing in the journals or the `ENGINE_FORMAT` file. To
move the data:

1. **Keep the refused directory** as it is, and work on a copy of it.
2. **Restore from a source known to hold every write**, if there is one, into
   an empty directory: a backup of the whole store, or, for a member of a
   group, the group's healthy members.
3. **Without one, take a logical backup from the copy** with the last release
   that ran on the directory, provided it still opens the copy:
   `coordinode backup --format json --output FILE`, once per namespace
   (`--namespace NS`). It holds what the copy still has, which may be less
   than was written, and no row of a `STORAGE COLUMNAR` table: their column
   values have to be read from the copy with a query. Restore every backup
   into an empty directory with this release.
4. **Compare the data** with what the application expects before the old
   directory goes.

Do not start an older release on a directory a newer one has already written
to. When no release opens the copy, do not remove the journal to get past the
error: that hides the loss and does not bring the entries back. A member of a
group whose other members are healthy can be added back from an empty
directory instead; keep the refused one until it has caught up.

### The replicated log of a group member

A member removes the beginning of its replicated log once its data files hold
those entries. Each part of the store records up to which entry it holds the
log, and this release also records, for each namespace, whether anything of it
was ever stored. Releases 0.20 and 0.21 record nothing of a namespace whose
files are empty.

At a start a member therefore looks for parts that record no position. When
the log still holds its first entry, everything is applied again and nothing
is missing. When entries were removed, and nothing shows that such a part
holds them, the member does not start. The error names the part
(`ns/<id>/<name>` for one of a namespace) and the range of entries it may
lack. The folder being there, or empty, proves nothing: a part whose files
were lost is made again, empty, by the open itself.

| What the member finds | This release |
|---|---|
| Every part records its position | starts it |
| A part records none, and the log holds every entry from the first | starts it, and applies the entries again |
| A part of a namespace this release saw created records none, and the log holds every entry since the namespace was first used | starts it |
| A part records none, and entries it may lack were removed | refuses to start it, even when nothing was lost |

The last row can meet a directory of 0.20 or 0.21 that lost nothing, when the
server was killed after a namespace was created or first used and before its
next regular write to the data files. The refusal changes neither the data,
nor the log, nor the member's vote and other records of its own.

- **The group has other healthy members:** remove this one and add it back from
  an empty directory. Keep the refused directory until it has caught up.
- **It has none:** restore a backup of the whole store, or work on a copy, as
  described above, with the last release that ran on the directory, if that
  release opens the copy. It does not check for this loss.

Do not start the release that wrote the directory on the directory itself to
get past the error: it records the empty part as whole, and the loss can no
longer be seen.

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

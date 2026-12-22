---
title: Change Streams
description: Follow committed changes as logical events, with an ordinary watch that registers nothing or a named registration the server keeps.
---

# Change Streams

A change stream delivers the committed transactions of a namespace as units
of logical events: a put, patch or removal of a node, a relationship's
presence or properties, a version or instance of one, a label dropped, a
type's scope changed. Only applied, committed entries are sent, in log
order, each batch with the cursor after it. Delivery is at least once.

There are two ways to read one.

| | Ordinary watch | Named registration |
|---|---|---|
| Opened with | an interest alone | a `consumer_id`, and a retention policy when registering |
| Server state | none: opening, following, waiting and closing write nothing | the consumer's acknowledged position, kept until it is cancelled |
| Starts at | the end of what the server applied when it opens, or a saved cursor | its acknowledged position, the oldest retained entry for a new one, or a saved cursor |
| Progress | the cursor the client stores with its own state | acknowledged with `AcknowledgeSubscription` |
| History kept for it | none beyond the server's own log retention | with `strict` retention, everything from its acknowledged position |
| Ends | when the client stops reading | with `CancelSubscription` |

Both read the same log through the same reader. Choose the ordinary watch
unless the server must keep history for a consumer that is away.

## Ordinary watch

Open it with the interest only: labels, relationship types, blobs. The
first thing it returns is the cursor it starts at, before any event and
even on a quiet server, so a client that stops before the first batch
resumes from that cursor without a gap. A fresh watch does not replay older
entries.

A client keeping derived state (a cache, a search index, a projection)
does this:

1. Open the watch and keep its start cursor.
2. Read the baseline with a linearizable read (read concern
   `LINEARIZABLE`, served by the leader): it sees every write answered
   before it began, so it covers everything before the watch's start
   cursor without decoding it. A write racing that read is in the
   baseline, arrives on the watch, or both; applying it twice must give
   the same state.
3. For each batch, apply its effects and then publish the new state
   together with the batch's cursor, in one step, only once applying
   succeeded.
4. After a restart, open the watch again from the published cursor: the
   batches after it arrive again. If the server answers
   `RETENTION_LOST`, read a new baseline and start over.

A simple way to apply a batch is to refresh every node it touched from
its state at or after the batch: bound the refresh reads by the largest
`commit_ts` of the batch's units as a causal token, so a member that has
not applied the batch yet waits or refuses rather than answering from
before it. A node that no longer exists, or no longer carries the label,
leaves the copy. A `ScopeChange` or `Drop` event moves nodes in or out of a
label without an event of their own; read the label again under the same
bound.

The [Rust client example](https://github.com/structured-world/coordinode/blob/v0.19.0/examples/rust-client/src/bin/watch.rs)
does all of this: it opens before its baseline, races a write with it,
follows a deletion, and stops after a batch arrived but before it published,
then receives that batch again from the published cursor.

### What credit and cursors mean

On a [session](/sdk/rust#change-streams), the client grants credit in log
entries, and the server sends change events only within it. Credit is flow
control, nothing else: `Subscribed` and the error that ends a subscription
need none, granting credit is not progress, and a batch received is not
applied. The only progress is the cursor the client stores with the state it
built from the batches before it.

A cursor binds the deployment's history, the event interpretation and the
interest it was read with. Opening with a cursor from another history,
another namespace or another interest is refused with `INVALID_ARGUMENT`
before anything is sent.

## Named registration

Register a consumer with a `consumer_id`, `incarnation` 0 and a retention
policy:

- `strict`: the server keeps every entry from the acknowledged position
  until the consumer is cancelled;
- `ordinary`: the server records the acknowledged position and keeps no
  history for it.

The response names the registration's incarnation. Resume it later with
the same id and that incarnation; without a cursor it continues from its
acknowledged position. Acknowledge a batch's cursor once its units are held
durably. `CancelSubscription` ends the registration: its stream ends with
`CONSUMER_TERMINATED`, and registering the id again starts a new
incarnation.

## Who is reading

`SHOW CHANGE STREAMS` lists the change streams the serving member delivers
now, of both transports, one row each: `transport` (`session` or `stream`),
`namespace`, `peer`, `principal`, `consumer` (null for an ordinary watch),
`interest`, `age_ms`, `start`, `delivered` (where the last batch the
transport took ends; null before the first), `inside_unit`, `applied`,
`lag` (applied entries past `delivered`, or past `start` before the first
batch; null when the member does not know what it applied), `credit` (null
for a server stream) and `waiting` (`credit`, `transport`, `applied` or
`none`). A batch counts once its transport takes it, not when it is queued;
a closed stream's row is gone. Delivery is not application: nothing here
says what the client has applied. The statement answers on the member it is
sent to, whatever its read preference, and lists that member's streams only.

Who sees what follows the caller's identity. A statement run for a
principal (an embedded host acting for one) sees its namespace's streams,
and the peer, principal and registration only of its own unless it
administers the namespace; the deployment's administrator sees every
namespace. The server's network connections do not carry an authenticated
principal yet: a statement sent over them runs as the trusted host and sees
every stream of the member, with `principal` null. Restrict access to the
server's ports accordingly.

## Errors

| Reason | Code | Meaning |
|---|---|---|
| `RETENTION_LOST` | `FAILED_PRECONDITION` | The log no longer holds the requested position (metadata `requested_index`, `first_retained_index`). The stream never jumps past the gap; rebuild from a baseline. A member that is merely behind a valid cursor waits instead. |
| `CONSUMER_TERMINATED` | `FAILED_PRECONDITION` | The registration has ended (metadata `incarnation`, `reason`, `checkpoint`). |
| `CHANGE_FEED_UNSUPPORTED` | `FAILED_PRECONDITION` | A recorded change carries no context the stream can project. |
| none | `INVALID_ARGUMENT` | A cursor of another history, namespace or interest, or a watch that names an incarnation or retention. |

The gRPC contract is `ChangeStreamService` in
`coordinode/v1/replication/cdc.proto`, and the `Subscribe`, `Credit` and
`CancelSubscription` frames of `coordinode/v1/session/session.proto`.

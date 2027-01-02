---
title: Rust client
description: "The official Rust client for CoordiNode over the network: interactive transactions, conditional commits, operation identity and recovery, schema publication and typed errors."
---

# Rust client

`coordinode-client` is the official Rust client. It talks to a CoordiNode
server over native gRPC, on one persistent session per client, and links no
database engine. It covers the application surface: queries with parameters,
causal reads, interactive transactions with conditional commits, operation
identity with recovery after a lost answer, schema publication, change streams
and typed refusals.

## Installation

The client is published on crates.io with each CoordiNode CE release, at the
release's version. The crate carries the Rust bindings generated from that
release's protocol revision, so the build needs no `protoc`, protocol checkout
or Git dependency:

```toml
[dependencies]
coordinode-client = "0.22"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

Your `Cargo.lock` records the resolved version and its registry checksum. The
GitHub release of that version names the CE source and protocol commits the
crate was built from, with a licence inventory and SBOM of the graph it
installs.

A runnable application using every part below is in
[`examples/rust-client`](https://github.com/structured-world/coordinode/tree/v0.22.0/examples/rust-client).

## Connecting

```rust
use coordinode_client::CoordinodeClient;

let mut client = CoordinodeClient::builder("http://localhost:7080")
    .namespace("default")
    .build()
    .await?;
let rows = client.execute_cypher("MATCH (n:Person) RETURN n.name LIMIT 5").await?;
```

A server serves tenant data only to a client that names its namespace.
`statement_timeout`, `immediate_reads` (refuse a causal read whose bound is not
met yet instead of waiting), `endpoints` (nearest reads across a group) and
`transport` (`Session`, the default, or `Unary` where a proxy cannot carry a
bidirectional stream) are set on the builder. They hold on every path a
statement takes: either transport, a read the client routes to the nearest
endpoint (one passed on from a leader that no longer serves it keeps what is
left of its time), and the statements of an interactive transaction, whose
causal bound is waited for unless `immediate_reads` is set.

### TLS and credentials

A server running `client_access: principals` serves each call as the
principal its credential proves, over the client TLS of its gRPC port (see
[Client access](../guide/configuration.md#client-access)). The client
verifies the server against the CA you give it and proves itself with a
client certificate or with an API key, one of the two:

```rust
use coordinode_client::{ClientTls, CoordinodeClient};

// A client certificate and its key, from the CA the server verifies
// clients with (`tls_ca`).
let tls = ClientTls::from_ca_pem(&std::fs::read("server-ca.pem")?)?
    .with_identity_pem(
        &std::fs::read("client.crt")?,
        &std::fs::read("client.key")?,
    )?;
let mut client = CoordinodeClient::builder("https://db.example:7080")
    .namespace("ledger")
    .tls(tls)
    .build()
    .await?;

// Or an API key the deployment issued (`api_keys`), with no certificate.
let tls = ClientTls::from_ca_pem(&std::fs::read("server-ca.pem")?)?;
let mut client = CoordinodeClient::builder("https://db.example:7080")
    .namespace("ledger")
    .tls(tls)
    .api_key(std::env::var("COORDINODE_API_KEY")?)
    .build()
    .await?;
```

- An `https` endpoint needs `tls`, and a client built with `tls` reaches only
  `https` endpoints: it never falls back to plain text. The server is
  verified by the name in the endpoint, against the CA given, over TLS 1.3.
- The key is sent in the `x-coordinode-api-key` metadata, and `build` refuses
  an `api_key` without `tls`. A certificate and a key together are refused by
  the server.
- The client key is ECDSA (P-256 or P-384) or Ed25519, in PEM.
- Every endpoint of `endpoints` is reached with the same TLS and credential.
- The principal is the certificate's subject under the CA that signed it, or
  the key's subject: a reconnection, or a renewed certificate with the same
  subject, acts as the same principal, with the same grants and the same
  issuers.
- A call the principal lacks the right for fails with `PERMISSION_DENIED` and
  the reason `ACCESS_REFUSED`; one that proves no principal fails with
  `UNAUTHENTICATED`.

This is the client's own TLS. The node identity members of a cluster prove to
each other (`node_identity`) is separate, and a client never presents it.

## Values

Parameters and result columns are `coordinode_client::Value`. Each database
type keeps its type across a read and a write back:

- `Value::Document(rmpv::Value)` is a DOCUMENT: one nested value as the
  database stores it, with nested binary, unsigned integers above `i64::MAX`
  and array order intact. A document read from a result and sent back as a
  parameter is written as the same document. The crate re-exports `rmpv`, so
  documents are built and read with the version the client uses.
- `Value::Bytes` is BINARY: opaque bytes, even when they happen to be valid
  MessagePack.

```rust
use std::collections::HashMap;
use coordinode_client::{Value, rmpv};

let body = rmpv::Value::Map(vec![
    (rmpv::Value::from("big"), rmpv::Value::from(u64::MAX)),
    (rmpv::Value::from("seq"), rmpv::Value::Array(vec![3.into(), 1.into()])),
]);
let mut tx = client.begin().await?;
tx.execute_with_params(
    "CREATE (:Doc {body: $body})",
    HashMap::from([("body".to_owned(), Value::Document(body))]),
)
.await?;
tx.commit(CommitOptions::default()).await?;
// `d.body` reads back as the same `Value::Document`; `d.body.seq` reaches a field.
let rows = client.execute_cypher("MATCH (d:Doc) RETURN d.body, d.body.seq").await?;
```

A field of a document that is itself a map, an array or an unsigned integer
above `i64::MAX` reads as a `Value::Document` too; a nested binary reads as
`Value::Bytes`.

## Interactive transactions

```rust
use coordinode_client::{BeginOptions, CommitOptions};

let mut tx = client.begin().await?;
let rows = tx
    .execute("CREATE (a:Account {email: 'a@example.com'}) RETURN id(a) AS id")
    .await?;              // rows arrive before the transaction is decided
let committed = tx.commit(CommitOptions::default()).await?;
```

- Statements run in the order they are sent and read the transaction's view,
  its own writes included; writes stay buffered until the commit.
- A statement that fails ends the transaction on the server. The client then
  accepts only `rollback`.
- `rollback` discards the transaction. A transaction dropped before its commit
  was sent asks the server to roll it back without waiting; nothing of it is
  applied either way.
- A client is one causal session: see [Causal session](#causal-session).
  `BeginOptions::after` adds a bound of the caller's own on top of it.

### Read for update

A transaction that writes one node from what it read of another protects
that read with `execute_for_update`:

```rust
let mut tx = client.begin().await?;
let rows = tx
    .execute_for_update(
        "MATCH (a:Account) WHERE id(a) = $a RETURN a.balance AS balance",
        HashMap::from([("a".to_owned(), Value::Int(account_a))]),
    )
    .await?;
// ... compute from `balance` and write account B ...
match tx.commit(CommitOptions::default()).await {
    Ok(committed) => {}
    Err(e) if e.reason() == Some(Reason::TransactionConflict) => { /* run it again */ }
    Err(e) => return Err(e.into()),
}
```

- Every node the statement matches stays protected until the commit, after
  its rows are returned, whichever way the server finds it: by id, through an
  index or by scanning the label. A node is protected once it matched;
  nodes that later begin to match are not.
- The commit is refused with `Reason::TransactionConflict`, nothing applied,
  when another transaction updated or deleted one of those nodes after the
  transaction's view: before the read or after it, whether the transaction
  wrote anything or only read. A change of other nodes does not refuse it.
- The protected version is the one the statement saw. No version, timestamp
  or lookup before `begin` is needed; for a condition on a version the caller
  already holds, use `Expect::version` on the commit instead.
- An ordinary `execute` protects nothing it reads: at the default snapshot
  isolation a commit conflicts only with concurrent writes of what it writes.

## Causal session

A client keeps the largest causal receipt it has received: from its commits,
its statements, its schema publications and the operations it resolved. Every
later transaction and statement of that client reads at `MAJORITY` at or
after it, without the caller passing anything, and this holds when the client
replaces its connection to the group. A write is therefore read by the same
client's next transaction, and a ready schema publication is in force for it.

A read's receipt, and the `Committed::commit_ts` of a transaction that wrote
nothing, is the latest commit its view saw that every member can reach: a
lower bound for what follows, not a write's timestamp and not the moment the
view was opened. Such a commit leaves the session where it was, so the next
statement is answered at once rather than held for a point no commit closes.

Two clients are independent sessions and do not wait for each other. To carry
a dependency from one to another, hand over the bookmark:

```rust
let bookmark = writer.causal_bookmark();     // a CausalToken
reader.advance_causal_bookmark(bookmark);    // reader now sees writer's writes
```

The bookmark of a session that only read carries the state it observed, never
a later point of the clock.

`execute_causal_write` / `execute_causal_read` return and accept the same
tokens explicitly.

### Conditional commits

A commit can hold to node versions read earlier, so a change built on a read
does not overwrite a write that landed in between. One query returns the
values and, with [`recordVersion`](../cypher/functions.md#record-version), the
version they were written at:

```rust
use coordinode_client::{CommitOptions, Expect, Reason, record_version};

let rows = client
    .execute_cypher_with_params(
        "MATCH (a:Account {email: $email}) \
         RETURN id(a) AS id, a.level AS level, recordVersion(a) AS version",
        by_email,
    )
    .await?;
let row = rows.first().expect("the account exists");
let version = record_version(row, "version")?.expect("a matched node is not null");
// ... take `node_id` and compute the new level from the same row ...
let mut tx = client.begin().await?;
tx.execute_with_params("MATCH (a) WHERE id(a) = $id SET a.level = $level", params).await?;
match tx
    .commit(CommitOptions {
        expect: vec![Expect::version(node_id, version)],
        ..CommitOptions::default()
    })
    .await
{
    Ok(committed) => { /* the node is now at committed.commit_ts */ }
    Err(e) if e.reason() == Some(Reason::RevisionMismatch) => {
        let refusal = e.server().unwrap();
        // refusal.expected_version(), refusal.current_version(); nothing applied
    }
    Err(e) => return Err(e.into()),
}
```

`record_version` answers `None` for a null node and refuses a missing column or
a value that is no version, so none of them becomes a condition by accident.
A query of several nodes returns a version for each, under its own column.
`node_version(node_id)` asks for the version alone, for a node whose values
came from elsewhere.

`Expect::absent(node_id)` commits only while the node does not exist.
`CommitOptions::overlap_wait` lets a commit wait for commits already being
written on its keys instead of being refused by them, within its statement
time. Dropping the commit future before its answer asks the server to cancel
it, when the session's outbound queue has room for the request: a commit still
waiting its turn then stops before submission and applies nothing. The request
is not guaranteed: with the queue full, or a commit already past its turn, the
commit runs to its end. Either way resolve its outcome by its operation.

## Operation identity and recovery

An `Issuer` is one logical client. It numbers its writes itself, so each takes
effect at most once however it is retried, and a lost answer is resolved
rather than guessed.

```rust
use coordinode_client::{ClientError, CommitOptions};

// Once per incarnation; `store` records the issuer's state before each
// allocation is used, so a restart never reuses a number.
let issuer = client.enroll_issuer(*b"my-service-id-01", Some(store)).await?;

let op = issuer.allocate()?;          // persist op.to_bytes() first if the
                                      // process must survive its own crash
match tx.commit(CommitOptions { operation: Some(op), ..Default::default() }).await {
    Ok(committed) => {}
    Err(ClientError::OutcomeUnknown { operation, .. }) => {
        // The answer was lost after the commit may have been submitted.
        let outcome = client.resolve_operation(&operation, true).await?;
    }
    Err(e) => {}
}
```

- `execute_operation` runs an autonomous write as an operation.
- `resolve_operation(op, exclude)` answers `Committed { commit_ts }`, `Aborted`,
  `Unknown` or `Retired`. With `exclude`, an operation nothing is recorded of is
  first excluded, so the answer is final: the proof needed before running the
  work again under a new reference.
- A retry of a settled operation runs nothing and fails with
  `ClientError::OperationSettled`, naming the outcome.
- After a restart, `resume_issuer` continues the incarnation from the state its
  store recorded.
- `acknowledge_operations` and `retire_operations` release outcomes the client
  no longer needs.
- A lost answer is never a refusal and never proof that nothing was applied.
  `ClientError::outcome_unknown()` tells the cases apart.

## Schema publication

```rust
use std::time::Duration;
use coordinode_client::schema::{self, ScalarType, SchemaMode, SchemaPackage};

let publication = client
    .publish_schema(SchemaPackage {
        labels: vec![schema::label(
            "Account",
            SchemaMode::Strict,
            vec![schema::property("email", ScalarType::String, true)],
        )],
        constraints: vec![schema::unique("account_email", "Account", ["email"])],
        ready_wait: Some(Duration::from_secs(30)),
        ..SchemaPackage::default()
    })
    .await?;
if publication.is_ready() {
    let mut tx = client.begin().await?;   // the schema is in force here
    tx.execute("CREATE (:Account {email: 'a@example.com'})").await?;
}
```

- The package is published in one catalog change or none; an equal package
  changes nothing and answers at once.
- The call answers once the publication committed, with each object's
  readiness: `Ready`, `Pending` (its background work still running) or
  `Failed`. Acceptance is not readiness: a uniqueness is enforced on every
  write from publication and proved over the stored data by its index build.
- After `Ready`, the client's next statement or transaction can use the
  object: the answer's receipt joined its session, and the server waits for an
  earlier write still landing before it reads. Another client carries the
  receipt with `advance_causal_bookmark`. A client built with
  `immediate_reads` is refused with `ReadNotReady` for that moment instead of
  waiting.
- `ready_wait` waits that long at most, within the call, for that work. When it
  runs out the call still succeeds: the publication stands, the work goes on,
  and `pending()` names it with its `operation`. Nothing is cancelled. Without
  `ready_wait` the call answers right after the publication.
- Work left running needs no client: `await_schema(&operations, wait)` from any
  connection, later or after a restart, reports where it stands.
- Work that ended without putting an object in force fails the call with
  `ClientError::SchemaFailed`, carrying the publication (the other objects as
  reported).
- The answer's receipt joins the client's causal session, so its next
  transaction sees every object reported ready.

An edge type goes into the same package. Its `discriminator` names the required
property that, with the two endpoints, identifies one edge, here an
application's own binary identifier:

```rust
use coordinode_client::schema::{EdgeTypeDeclaration, PublicationDisposition};

let publication = client
    .publish_schema(SchemaPackage {
        edge_types: vec![EdgeTypeDeclaration {
            name: "ASSERTS".into(),
            properties: vec![schema::property("fact_id", ScalarType::Binary, true)],
            temporal: true,
            discriminator: "fact_id".into(),
            expected_revision: None,
        }],
        ..SchemaPackage::default()
    })
    .await?;
let asserts = publication.object("ASSERTS").expect("declared above");
// Published before with this very definition: kept, at the same revision.
let kept = asserts.disposition == PublicationDisposition::Retained;
```

- A discriminator is an `Int64`, `Float64`, `Bool`, `Timestamp`, `String`,
  `Binary` or `Blob` property declared required. One that is optional or not
  declared refuses the whole package with `Reason::InvalidField`, whose `field`
  is `edge_types[<index>].discriminator`; nothing of the package is published.
- `Binary` values are compared by length and bytes, and the empty value is a
  value. A temporal type's `valid_from` and `valid_to` are times and cannot be
  `Binary`.
- The discriminator and `temporal` are fixed when the type is created.

The identifier is a parameter like any other, and a path names by it which of
the relationships between two nodes each hop crossed. Here `CITES` is declared
as above, but not temporal:

```rust
use std::collections::HashMap;
use coordinode_client::Value;

let fact_id: [u8; 16] = application_fact_id();
client
    .execute_cypher_with_params(
        "MATCH (a:Doc {id: 1}), (b:Doc {id: 2}) CREATE (a)-[:CITES {fact_id: $id}]->(b)",
        HashMap::from([("id".into(), Value::Bytes(fact_id.to_vec()))]),
    )
    .await?;

let rows = client
    .execute_cypher("MATCH p = (:Doc {id: 1})-[:CITES*1..3]->(:Doc) RETURN p")
    .await?;
for row in &rows {
    if let Some(Value::Path(path)) = row.get("p") {
        for hop in &path.rels {
            println!("{} {:?}", hop.edge_type, hop.discriminator);
        }
    }
}
```

`PathRel::discriminator` is `None` for a relationship whose type declares no
discriminator of its own; an empty identifier is `Some` of an empty value.

The declaration messages are the protocol's own, re-exported from
`coordinode_client::schema`.

## Typed errors

Every refusal, from a unary call or a session frame, is a
`ClientError::Server(ServerError)` with its `ErrorInfo` decoded:

| Accessor | Meaning |
|---|---|
| `reason()` | one variant per reason the server names (`Reason::DuplicateKey`, `RevisionMismatch`, `TransactionConflict`, `NamespaceExists`, `OperationSettled`, ...); a reason only a later server names arrives as `Reason::Other` with its string |
| `index()`, `constraint()` | the unique index a duplicate collided in, the constraint a write broke |
| `expected_version()`, `current_version()` | the versions of a revision mismatch |
| `settled_outcome()` | how a settled operation settled |
| `retry_delay()` | the `RetryInfo` delay, when sent |
| `metadata()`, `domain()`, `status()` | everything as it arrived |

A uniqueness inside a transaction is admitted by its commit: the commit is
refused with `Reason::DuplicateKey` and applies nothing, whether or not a
statement refused it earlier.

A client that cannot connect when it is built fails with
`ClientError::Connection(ConnectionError)`: `endpoint()` names the endpoint,
and `std::error::Error::source` is the attempt's own error (an
`std::io::Error` for a refused or unreachable endpoint, or the HTTP/2
handshake's error). Up to 0.14 the variant carried `tonic::transport::Error`;
it now carries `ConnectionError`, so code that inspected the tonic error reads
`endpoint()` and `source()` instead.

Once the client is built, an ordinary unary read whose endpoint cannot be
reached, and that has no other route to take, ends with `ClientError::Server`,
status `UNAVAILABLE`. A read sent straight to a named leader that could not be
connected to goes once to the endpoint it would otherwise have taken. A write
carrying an operation reference whose answer is lost ends with
`ClientError::OutcomeUnknown`, resolved as described above, and a session
that ends ends its calls with `ClientError::SessionClosed`, or
`OutcomeUnknown` for a write already submitted on it.

## Change streams

`subscribe` opens a change-stream subscription on the client's session.

- `SubscribeOptions::watch()` is an ordinary watch: it registers nothing,
  `Subscription::start()` is the cursor it starts at, known before any
  event, and dropping it ends it. Read the baseline after it opens with
  `execute_linearizable_read`, refresh after a batch with
  `advance_causal_bookmark(CausalToken::from(unit.commit_ts))` before the
  reads, store each batch's cursor with the state built from it, and reopen
  `.from(cursor)` after a restart.
- `SubscribeOptions::register(id, Retention::Strict | Retention::Ordinary)`
  registers a named consumer; `incarnation()` names it, `acknowledge` records
  its progress, `SubscribeOptions::resume(id, incarnation)` continues it and
  `cancel_registration` ends it.

The driver grants the server credit as batches are taken; credit is flow
control, not progress. See [Change Streams](/guide/change-streams) for both
workflows, retention loss and the errors, the crate documentation of
`coordinode_client::subscription`, and the
[watch example](https://github.com/structured-world/coordinode/blob/v0.22.0/examples/rust-client/src/bin/watch.rs).

# coordinode-client

The official Rust client for [CoordiNode](https://github.com/structured-world/coordinode)
over the network. It talks to a CoordiNode server over native gRPC on one
persistent session per client and links no database engine.

- Queries with parameters and causal reads; one client is one causal session.
- Interactive transactions with conditional commits (`Expect::version`, `Expect::absent`).
- Operation identity: each write takes effect at most once, and a lost answer is
  resolved rather than guessed.
- Schema publication with per-object readiness and a bounded readiness wait.
- Change-stream subscriptions with acknowledgement and resumption.
- Typed refusals decoded from the canonical gRPC error details.

```toml
[dependencies]
coordinode-client = "0.20"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

The crate ships the Rust bindings generated from the protocol revision of its
release, so building it needs neither `protoc` nor the protocol definitions.
The client version follows the CoordiNode release it was built with.

```rust
use coordinode_client::CoordinodeClient;

let mut client = CoordinodeClient::builder("http://localhost:7080")
    .namespace("default")
    .build()
    .await?;
let rows = client.execute_cypher("MATCH (n:Person) RETURN n.name LIMIT 5").await?;
```

A client that cannot connect when it is built fails with
`ClientError::Connection`, carrying a `ConnectionError`: the endpoint, and the
error of the attempt as its `std::error::Error::source` (an `std::io::Error`
for a refused or unreachable endpoint, or the HTTP/2 handshake's error).

```rust
use std::error::Error as _;
use coordinode_client::{ClientError, CoordinodeClient};

match CoordinodeClient::builder("http://localhost:7080").build().await {
    Ok(client) => { /* use the client */ }
    Err(ClientError::Connection(failed)) => {
        let refused = failed
            .source()
            .and_then(|cause| cause.downcast_ref::<std::io::Error>())
            .is_some_and(|io| io.kind() == std::io::ErrorKind::ConnectionRefused);
        eprintln!("no connection to {} (refused: {refused}): {failed}", failed.endpoint());
    }
    Err(other) => return Err(other.into()),
}
```

Once the client is built, an ordinary unary read whose endpoint cannot be
reached, and that has no other route to take, ends with `ClientError::Server`,
status `UNAVAILABLE`. A write carrying an operation reference whose answer is
lost ends with `ClientError::OutcomeUnknown` instead: resolve the operation,
as the guide describes, rather than sending the work again.

Guide: [docs/sdk/rust.md](https://github.com/structured-world/coordinode/blob/v0.20.0/docs/sdk/rust.md).
Example application: [examples/rust-client](https://github.com/structured-world/coordinode/tree/v0.20.0/examples/rust-client).

Licensed under the Apache License, version 2.0 (see `LICENSE`).

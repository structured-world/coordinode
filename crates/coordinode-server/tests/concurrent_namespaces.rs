//! Namespaces created at once over the network, each by its own client on
//! its own session, each get an incarnation of their own.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// Each test binary uses part of the shared members.
#[allow(dead_code)]
#[path = "support/members.rs"]
mod members;

use std::time::Duration;

use coordinode_test_fixtures::alloc_port;

/// Run `query` on its own session stream to the member at `port`, in the
/// default namespace: `Ok` on its cursor's end, the error event otherwise.
async fn run_in_session(port: u16, query: &str) -> Result<(), String> {
    use coordinode_server::proto::session::{
        ClientFrame, Execute, client_frame, server_frame::Event,
        session_service_client::SessionServiceClient,
    };
    let mut client = SessionServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .unwrap();
    let (send, outgoing) = tokio::sync::mpsc::channel(4);
    let mut frames = client
        .session(coordinode_test_fixtures::client::named(
            tokio_stream::wrappers::ReceiverStream::new(outgoing),
        ))
        .await
        .unwrap()
        .into_inner();
    send.send(ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Execute(Execute {
            query: query.to_owned(),
            ..Execute::default()
        })),
    })
    .await
    .unwrap();
    loop {
        let frame = frames.message().await.unwrap().expect("an answer");
        match frame.event {
            Some(Event::CursorEnd(_)) => return Ok(()),
            Some(Event::Error(e)) => return Err(format!("{e:?}")),
            _ => {}
        }
    }
}

/// Independent clients, each on its own session, create one namespace each
/// under different names at once. Every creation succeeds, and the catalog
/// holds each namespace under its own id, the record of that id naming it:
/// no two share an id. Before, creations the log ordered against their
/// timestamps handed one id out twice, and the second was answered that
/// the namespace already existed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn namespaces_created_at_once_each_get_their_own_id() {
    let port = alloc_port();
    let node = members::open_node(1, port, None).await;
    while !node.raft.is_leader().await {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let names: Vec<String> = (0..48).map(|i| format!("fresh{i}")).collect();
    let mut creating = Vec::new();
    for name in &names {
        let name = name.clone();
        creating.push(tokio::spawn(async move {
            let created = run_in_session(port, &format!("CREATE NAMESPACE {name}")).await;
            (name, created)
        }));
    }
    for task in creating {
        let (name, created) = task.await.unwrap();
        created.unwrap_or_else(|e| panic!("create {name}: {e}"));
    }
    let db = node.db.read();
    let deployment = db.engine().deployment();
    let mut ids = std::collections::HashSet::new();
    for name in &names {
        let id = coordinode_storage::engine::metadata::namespace_by_name(deployment, name)
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is not in the catalog"));
        let record = coordinode_storage::engine::metadata::namespace_record(deployment, id)
            .unwrap()
            .expect("its record");
        assert_eq!(&record.name, name, "{name}'s id holds another record");
        assert!(ids.insert(id), "{name} shares {id:?}");
    }
}

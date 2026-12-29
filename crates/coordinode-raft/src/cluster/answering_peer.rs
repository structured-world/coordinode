//! A peer that answers every consensus call with payloads it was given, for
//! tests of what a member makes of an answer.

use std::future::Future;

use coordinode_test_fixtures::TestPki;
use coordinode_wire::peer::PeerTimeouts;

use crate::proto::replication::raft_service_server::{RaftService, RaftServiceServer};
use crate::proto::replication::{RaftEmpty, RaftPayload};

/// Answers a call of one message with the first payload, and a stream with
/// all of them.
struct Answering(Vec<RaftPayload>);

type Answers = futures_util::stream::Iter<std::vec::IntoIter<Result<RaftPayload, tonic::Status>>>;

impl Answering {
    fn one(&self) -> Result<tonic::Response<RaftPayload>, tonic::Status> {
        let first = self.0.first().cloned();
        first
            .map(tonic::Response::new)
            .ok_or_else(|| tonic::Status::unimplemented("no answer was given"))
    }

    fn each(&self) -> Result<tonic::Response<Answers>, tonic::Status> {
        let answers: Vec<_> = self.0.iter().cloned().map(Ok).collect();
        Ok(tonic::Response::new(futures_util::stream::iter(answers)))
    }
}

#[tonic::async_trait]
impl RaftService for Answering {
    async fn vote(
        &self,
        _: tonic::Request<RaftPayload>,
    ) -> Result<tonic::Response<RaftPayload>, tonic::Status> {
        self.one()
    }

    async fn pre_vote(
        &self,
        _: tonic::Request<RaftPayload>,
    ) -> Result<tonic::Response<RaftPayload>, tonic::Status> {
        self.one()
    }

    async fn append_entries(
        &self,
        _: tonic::Request<RaftPayload>,
    ) -> Result<tonic::Response<RaftPayload>, tonic::Status> {
        self.one()
    }

    type StreamAppendStream = Answers;

    async fn stream_append(
        &self,
        _: tonic::Request<tonic::Streaming<RaftPayload>>,
    ) -> Result<tonic::Response<Answers>, tonic::Status> {
        self.each()
    }

    type SnapshotStream = Answers;

    async fn snapshot(
        &self,
        _: tonic::Request<tonic::Streaming<RaftPayload>>,
    ) -> Result<tonic::Response<Answers>, tonic::Status> {
        self.each()
    }

    async fn transfer_leader(
        &self,
        _: tonic::Request<RaftPayload>,
    ) -> Result<tonic::Response<RaftEmpty>, tonic::Status> {
        Ok(tonic::Response::new(RaftEmpty {}))
    }

    async fn members(
        &self,
        _: tonic::Request<RaftPayload>,
    ) -> Result<tonic::Response<RaftPayload>, tonic::Status> {
        self.one()
    }
}

/// What `asking` makes of a peer, member `node_id` of `pki`, that gives
/// `answers`. It is handed the peer's address.
pub(crate) async fn asking_one_that_answers<T, F: Future<Output = T>>(
    pki: &TestPki,
    node_id: u64,
    answers: Vec<RaftPayload>,
    asking: impl FnOnce(String) -> F,
) -> T {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    let bounds = PeerTimeouts::default();
    let incoming = coordinode_wire::peer::incoming(
        listener,
        Some(&pki.context(node_id)),
        coordinode_wire::peer::Accept {
            clients: None,
            handshake_timeout: bounds.handshake,
            keepalive: bounds.keepalive,
        },
    )
    .expect("listener TLS");
    let server = tonic::transport::Server::builder()
        .add_service(RaftServiceServer::new(Answering(answers)))
        .serve_with_incoming(incoming);
    tokio::select! {
        served = server => unreachable!("the peer stopped serving: {served:?}"),
        made = asking(addr) => made,
    }
}

//! Node identity as an operator meets it on real processes: a configuration
//! the server cannot honour refuses the start, renewed credentials take
//! effect without a restart while a broken set is refused, a member whose
//! certificate lapses is cut off, a port that requires client certificates
//! serves only the clients that present one, and clients see the client
//! profile's certificate, never the node identity.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::{Duration, Instant, SystemTime};

use coordinode_integration::harness::{
    CoordinodeProcess, free_port, member_addr, node_channel, serve_args_expecting_refusal,
};
use coordinode_integration::proto::admin::{
    GetClusterStatusRequest, JoinNodeRequest, NodeRole,
    cluster_service_client::ClusterServiceClient,
};
use coordinode_integration::proto::query::ExecuteCypherRequest;
use coordinode_integration::proto::query::cypher_service_client::CypherServiceClient;
use coordinode_integration::proto::replication::raft_service_client::RaftServiceClient;
use coordinode_integration::proto::replication::{RaftPayload, ReadConcern};
use coordinode_test_fixtures::web_pki::WebPki;
use coordinode_test_fixtures::{TestPki, tls_client_channel, verified_tls_channel};
use tonic::transport::Channel;

/// `path` as a quoted YAML scalar.
fn quoted(path: &std::path::Path) -> String {
    serde_json::to_string(&path.display().to_string()).expect("a string")
}

/// Write `yaml` as the config file `name` in `dir`; returns its path as an
/// argument.
fn config_file(dir: &std::path::Path, name: &str, yaml: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, yaml).expect("write the config");
    path.display().to_string()
}

/// Each configuration the server cannot honour refuses the start with a
/// message naming what to fix, instead of serving without the protection
/// the operator asked for.
#[tokio::test]
async fn a_node_identity_the_server_cannot_honour_refuses_the_start() {
    let pki = TestPki::new();
    let dir = tempfile::tempdir().expect("dir");
    let (cert, key) = pki.write_credentials(dir.path(), "node", "spiffe://cluster.test/n1");
    let bundle = pki.write_bundle(dir.path());
    let data = |name: &str| dir.path().join(name).display().to_string();
    let peer = member_addr(free_port());

    // Peers without an identity: there is no plain-text peer channel.
    let (status, printed) =
        serve_args_expecting_refusal(&["--node-id", "1", "--peers", &peer, "--data", &data("a")])
            .await;
    assert!(!status.success(), "{printed}");
    assert!(printed.contains("needs node_identity"), "{printed}");

    // Client certificates to verify, but no client certificate of the server's
    // own: the node identity never stands in for the client profile's.
    let identity = format!(
        "node_identity:\n  cert: {}\n  key: {}\n  trust_bundles:\n    cluster.test: {}\n",
        quoted(&cert),
        quoted(&key),
        quoted(&bundle)
    );
    let borrowed = config_file(
        dir.path(),
        "borrowed.conf",
        &format!(
            "{identity}tls_ca: {}\ntls_require_client_auth: true\n",
            quoted(&bundle)
        ),
    );
    let (status, printed) = serve_args_expecting_refusal(&[
        "--config",
        &borrowed,
        "--node-id",
        "1",
        "--peers",
        &peer,
        "--data",
        &data("b-data"),
    ])
    .await;
    assert!(!status.success(), "{printed}");
    assert!(printed.contains("need the server's tls_cert"), "{printed}");

    // Client certificates required with nothing to verify them against.
    let mtls = config_file(dir.path(), "mtls.conf", "tls_require_client_auth: true\n");
    let (status, printed) =
        serve_args_expecting_refusal(&["--config", &mtls, "--data", &data("c-data")]).await;
    assert!(!status.success(), "{printed}");
    assert!(printed.contains("requires tls_ca"), "{printed}");

    // A certificate the configured bundle does not trust: the same trust
    // domain, another CA.
    let impostor = TestPki::new();
    let elsewhere = dir.path().join("impostor");
    std::fs::create_dir_all(&elsewhere).expect("a directory");
    let foreign = impostor.write_bundle(&elsewhere);
    let untrusted = config_file(
        dir.path(),
        "untrusted.conf",
        &format!(
            "node_identity:\n  cert: {}\n  key: {}\n  trust_bundles:\n    cluster.test: {}\n",
            quoted(&cert),
            quoted(&key),
            quoted(&foreign)
        ),
    );
    let (status, printed) = serve_args_expecting_refusal(&[
        "--config",
        &untrusted,
        "--node-id",
        "1",
        "--peers",
        &peer,
        "--data",
        &data("d-data"),
    ])
    .await;
    assert!(!status.success(), "{printed}");
    assert!(printed.contains("node_identity"), "{printed}");
}

/// On a running cluster: a reload that finds credentials of another
/// identity is refused and the member goes on under its last valid set; a
/// member whose certificate lapses is cut off from its group; one whose
/// certificate was renewed in place and reloaded before it lapsed (by
/// `SIGHUP` where there are signals, by the ops endpoint elsewhere) stays in,
/// with no restart.
#[tokio::test(flavor = "multi_thread")]
async fn renewal_takes_effect_live_and_a_lapsed_member_is_cut_off() {
    let (p1, p2, p3) = (free_port(), free_port(), free_port());
    // Long enough to form the group on a slow machine; the members' first
    // connections are made under these certificates.
    let lapse = SystemTime::now() + Duration::from_secs(30);
    let n1 = CoordinodeProcess::start_cluster_member(1, p1, &[p2, p3]).await;
    let n2 = CoordinodeProcess::start_cluster_member_until(2, p2, &[p1, p3], lapse).await;
    let n3 = CoordinodeProcess::start_cluster_member_until(3, p3, &[p1, p2], lapse).await;
    let mut leader = n1.cluster_client().await;
    for (id, member) in [(2, &n2), (3, &n3)] {
        leader
            .join_node(JoinNodeRequest {
                node_id: id,
                address: member.member_addr(),
                pre_seeded: false,
                node_identity: member.member_identity(),
            })
            .await
            .expect("JoinNode must be accepted");
        wait_for_voters(&mut leader, usize::try_from(id).expect("small")).await;
    }

    // Credentials proving another member's identity are refused; the
    // leader keeps proving its own and the group keeps replicating.
    n1.install_identity_of(p2);
    assert_eq!(n1.reload(), 500, "another identity is not a renewal");
    write_on(&n1, "CREATE (:Lapse {v: 1})").await;
    for member in [&n2, &n3] {
        wait_for_rows(member, 1).await;
    }
    n1.renew_identity(None);
    assert_eq!(n1.reload(), 200, "its own identity renewed");

    // Node 2 renews in place; node 3 does not.
    n2.renew_identity(None);
    #[cfg(unix)]
    n2.send_sighup();
    #[cfg(not(unix))]
    assert_eq!(n2.reload(), 200);
    let left = lapse
        .duration_since(SystemTime::now())
        .expect("the group formed before the certificates lapsed");
    assert!(
        left > Duration::from_secs(3),
        "too little time left to tell renewal from lapse: {left:?}"
    );

    // Past the old certificates' end, a write commits with nodes 1 and 2.
    tokio::time::sleep(left + Duration::from_secs(3)).await;
    write_on(&n1, "CREATE (:Lapse {v: 2})").await;
    wait_for_rows(&n2, 2).await;
    // Node 3 proves an expired identity: no member takes its connections or
    // keeps one to it, so nothing reaches it.
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(rows_on(&n3).await, Some(1), "the lapsed member was cut off");
}

/// The client TLS of a member's client profile, written to `dir`: a server
/// certificate for `name` from its own authority (never the node CA), and the
/// client CA it requires certificates from. Returns the settings, the
/// authority clients verify the member with, and the client CA.
fn client_profile(
    dir: &std::path::Path,
    name: &str,
    require_client_auth: bool,
) -> (String, WebPki, TestPki) {
    let servers = WebPki::ecdsa();
    let (cert, key) = servers.write_server(dir, "client-facing", name);
    let clients = TestPki::with_trust_domain("clients.test");
    let bundle = clients.write_bundle(dir);
    let settings = format!(
        "tls_cert: {}\ntls_key: {}\ntls_ca: {}\ntls_require_client_auth: {require_client_auth}\n",
        quoted(&cert),
        quoted(&key),
        quoted(&bundle)
    );
    (settings, servers, clients)
}

/// A member's port that requires client certificates shows clients the
/// client profile's certificate, from another authority than the node CA, and
/// serves a client that verifies it and presents a certificate from the client
/// CA; it refuses one in plain text, one without a certificate, one from
/// another CA and one trusting only the node CA, and never treats a client
/// certificate as a node. A node connection reaches no client service.
#[tokio::test(flavor = "multi_thread")]
async fn a_port_that_requires_client_certificates_serves_only_those_clients() {
    let dir = tempfile::tempdir().expect("dir");
    let (settings, servers, clients) = client_profile(dir.path(), "app.test", true);
    let port = free_port();
    let other = free_port();
    let member =
        CoordinodeProcess::start_cluster_member_with_settings(1, port, &[other], &settings).await;
    let addr = member_addr(port);
    let app = || {
        verified_tls_channel(
            &addr,
            "app.test",
            &[servers.anchor().clone()],
            Some(clients.credentials("spiffe://clients.test/app", None)),
        )
    };

    // Served once the member leads.
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let answer = CypherServiceClient::with_interceptor(
            app(),
            coordinode_integration::harness::NameNamespace,
        )
        .execute_cypher(ExecuteCypherRequest {
            query: "RETURN 1".to_string(),
            ..Default::default()
        })
        .await;
        if answer.is_ok() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "a client with a certificate was never served: {answer:?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // Its certificate makes it a client, not a node.
    let vote = RaftServiceClient::new(app())
        .vote(RaftPayload::default())
        .await
        .expect_err("a client certificate is not a node");
    assert_eq!(vote.code(), tonic::Code::Unauthenticated, "{vote:?}");

    // Each names the namespace, so a refusal is the transport's alone.
    let refused = |channel: Channel, who: &'static str| async move {
        let answer = CypherServiceClient::with_interceptor(
            channel,
            coordinode_integration::harness::NameNamespace,
        )
        .execute_cypher(ExecuteCypherRequest {
            query: "RETURN 1".to_string(),
            ..Default::default()
        })
        .await;
        assert!(answer.is_err(), "{who} was served");
    };
    refused(
        Channel::from_shared(member.endpoint())
            .expect("endpoint")
            .connect_lazy(),
        "a plain-text client",
    )
    .await;
    refused(
        tls_client_channel(&addr, None),
        "a client without a certificate",
    )
    .await;
    let stranger = TestPki::with_trust_domain("clients.test");
    refused(
        tls_client_channel(
            &addr,
            Some(stranger.credentials("spiffe://clients.test/app", None)),
        ),
        "a client of another CA",
    )
    .await;
    // The node CA verifies nothing a client is shown: the client profile's
    // certificate comes from its own authority.
    refused(
        verified_tls_channel(
            &addr,
            "app.test",
            &[CoordinodeProcess::member_anchor()],
            Some(clients.credentials("spiffe://clients.test/app", None)),
        ),
        "a client trusting only the node CA",
    )
    .await;

    // A node connection, under a valid node identity of the same CA, reaches
    // the inter-node services only.
    let status = CypherServiceClient::with_interceptor(
        node_channel(port, other),
        coordinode_integration::harness::NameNamespace,
    )
    .execute_cypher(ExecuteCypherRequest {
        query: "RETURN 1".to_string(),
        ..Default::default()
    })
    .await
    .expect_err("a node connection called a client service");
    assert_eq!(status.code(), tonic::Code::PermissionDenied, "{status:?}");
    assert!(
        status.message().contains("inter-node services only"),
        "{status:?}"
    );
}

/// On a member's port that requires client certificates, each session holds
/// the principal its connection's certificate proved: two clients of one CA
/// with the same SAN, in one namespace and naming the same client
/// application, are two
/// principals in that CA's scope, each with its own certificate as the basis;
/// a certificate reissued to one of them keeps the principal and changes the
/// basis; a client without a certificate is refused in the handshake and
/// opens no session. The member reports what the opened session holds through
/// a test-build recorder, never to a client. Bug prevented: clients were
/// told apart by address or SAN, or every client of a CA was one principal.
#[cfg(feature = "test-faults")]
#[tokio::test(flavor = "multi_thread")]
async fn each_session_holds_the_principal_its_client_certificate_proves() {
    use coordinode_integration::proto::session::session_service_client::SessionServiceClient;
    use coordinode_test_fixtures::pki::{hex_lower, sha256_hex};

    let dir = tempfile::tempdir().expect("dir");
    let (settings, servers, clients) = client_profile(dir.path(), "app.test", true);
    let recorded = dir.path().join("session-principals");
    let recorded_env = recorded.display().to_string();
    let port = free_port();
    let other = free_port();
    // Held for the test: dropping it stops the member.
    let _member = CoordinodeProcess::start_cluster_member_with(
        1,
        port,
        &[other],
        &[("COORDINODE_TEST_SESSION_PRINCIPALS", &recorded_env)],
        &settings,
    )
    .await;
    let addr = member_addr(port);
    let channel = |credentials| {
        verified_tls_channel(&addr, "app.test", &[servers.anchor().clone()], credentials)
    };
    // Opens one session presenting `credentials`, in the namespace and under
    // one explicit client application, the same for every session; the
    // member records it as it opens, before answering.
    let open = |credentials| {
        let channel = channel(credentials);
        async move {
            let (_frames, frames_rx) = tokio::sync::mpsc::channel(1);
            let mut request =
                tonic::Request::new(tokio_stream::wrappers::ReceiverStream::new(frames_rx));
            request.metadata_mut().insert(
                coordinode_integration::harness::NAMESPACE_HEADER,
                tonic::metadata::MetadataValue::from_static(
                    coordinode_integration::harness::NAMESPACE,
                ),
            );
            request.metadata_mut().insert(
                "x-source-app",
                tonic::metadata::MetadataValue::from_static("ledger-app"),
            );
            SessionServiceClient::new(channel).session(request).await
        }
    };

    let alice = clients.client_credentials("alice", "spiffe://clients.test/app");
    let bob = clients.client_credentials("bob", "spiffe://clients.test/app");
    let alice_renewed = clients.client_credentials("alice", "spiffe://clients.test/app");
    let digest = |credentials: &coordinode_test_fixtures::pki::Credentials| {
        sha256_hex(credentials.0[0].as_ref())
    };
    let scope = format!("x509-issuer-spki-sha256:{}", clients.spki_sha256_hex());
    // CN as one UTF8String attribute: OID 2.5.4.3, tag 0x0c, length, bytes.
    let expected = |cn: &str, credentials| {
        format!(
            "2.5.4.3=#0c{:02x}{}\t{scope}\tcertificate:{}",
            cn.len(),
            hex_lower(cn.as_bytes()),
            digest(credentials)
        )
    };
    let lines = [
        expected("alice", &alice),
        expected("bob", &bob),
        expected("alice", &alice_renewed),
    ];

    // The member serves once it leads; the probe opens no session.
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let probe = clients.client_credentials("probe", "spiffe://clients.test/app");
        let answer = CypherServiceClient::with_interceptor(
            channel(Some(probe)),
            coordinode_integration::harness::NameNamespace,
        )
        .execute_cypher(ExecuteCypherRequest {
            query: "RETURN 1".to_string(),
            ..Default::default()
        })
        .await;
        if answer.is_ok() {
            break;
        }
        assert!(Instant::now() < deadline, "never served: {answer:?}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let _alice = open(Some(alice)).await.expect("alice's session");
    let _bob = open(Some(bob)).await.expect("bob's session");
    let _renewed = open(Some(alice_renewed))
        .await
        .expect("alice's session under the reissued certificate");
    let refused = open(None)
        .await
        .expect_err("a session without a client certificate");
    // Refused by the transport, before any service saw the request: no
    // service status such as an unauthenticated or refused namespace.
    assert!(
        matches!(
            refused.code(),
            tonic::Code::Unavailable | tonic::Code::Unknown
        ),
        "{refused:?}"
    );

    let held = std::fs::read_to_string(&recorded).expect("the recorded sessions");
    let held: Vec<&str> = held.lines().collect();
    assert_eq!(held, lines, "the sessions' principals, in opening order");
    // Alice's two sessions: one principal, two bases.
    let principal = |line: &str| line.rsplit_once('\t').map(|(p, _)| p.to_owned());
    assert_eq!(principal(held[0]), principal(held[2]));
    assert_ne!(held[0], held[2]);
    assert_ne!(principal(held[0]), principal(held[1]));
}

/// A REST call of a client with a certificate, on a member whose port
/// requires one: `RETURN 1` naming the namespace, over HTTP/1.1.
const REST_PROBE: &[u8] = b"POST /v1/query/cypher HTTP/1.1\r\nHost: member\r\n\
    Connection: close\r\nX-CoordiNode-Namespace: default\r\n\
    Content-Type: application/json\r\nContent-Length: 20\r\n\r\n{\"query\":\"RETURN 1\"}";

/// The `:Lapse` nodes the member at `port` holds itself, read over a client
/// TLS connection that verifies the member as `app.test` under `roots`;
/// `None` when it does not answer.
async fn rows_over_tls(
    port: u16,
    roots: &[coordinode_test_fixtures::web_pki::Anchor],
) -> Option<usize> {
    CypherServiceClient::with_interceptor(
        verified_tls_channel(&member_addr(port), "app.test", roots, None),
        coordinode_integration::harness::NameNamespace,
    )
    .execute_cypher(ExecuteCypherRequest {
        query: "MATCH (n:Lapse) RETURN n.v".to_string(),
        read_preference: 5, // NEAREST
        read_concern: Some(ReadConcern {
            level: 1, // LOCAL
            ..Default::default()
        }),
        ..Default::default()
    })
    .await
    .ok()
    .map(|r| r.into_inner().rows.len())
}

/// Wait until the member at `port` holds `expected` `:Lapse` nodes, read over
/// verified client TLS.
async fn wait_for_rows_over_tls(
    port: u16,
    roots: &[coordinode_test_fixtures::web_pki::Anchor],
    expected: usize,
) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let rows = rows_over_tls(port, roots).await;
        if rows == Some(expected) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "member on {port} never held {expected} over client TLS: {rows:?}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// A member with its own client TLS, client certificates verified but not
/// required, beside a member serving clients in plain text: the second joins
/// through the first, replicates its writes, and shows clients the client
/// certificate on gRPC and over HTTPS, before and after its node identity is
/// renewed under another name, while its peer keeps reaching it under the
/// node identity on the same port. No client verifies it with the node CA or
/// the node's name, a client CA certificate naming a node is refused, and the
/// REST port takes no plain HTTP. Bug prevented: the client ports presented
/// the node identity, so a node renewal changed what clients verify, or the
/// shared port served a peer under the client profile.
#[tokio::test(flavor = "multi_thread")]
async fn renewing_the_node_identity_leaves_the_client_certificate_as_it_was() {
    use coordinode_test_fixtures::web_pki::https;
    let dir = tempfile::tempdir().expect("dir");
    let (settings, servers, clients) = client_profile(dir.path(), "app.test", false);
    let (p1, p2) = (free_port(), free_port());
    let n1 = CoordinodeProcess::start_cluster_member(1, p1, &[p2]).await;
    let n2 = CoordinodeProcess::start_cluster_member_with_settings(2, p2, &[p1], &settings).await;
    let mut leader = n1.cluster_client().await;
    leader
        .join_node(JoinNodeRequest {
            node_id: 2,
            address: n2.member_addr(),
            pre_seeded: false,
            node_identity: n2.member_identity(),
        })
        .await
        .expect("JoinNode(2) must be accepted");
    wait_for_voters(&mut leader, 2).await;

    let rest = format!("[::1]:{}", n2.rest_port);
    let roots = [servers.anchor().clone()];
    let assert_rest_served = |why: &str| {
        let answer = https(&rest, "app.test", &roots, None, REST_PROBE)
            .unwrap_or_else(|e| panic!("{why}: TLS failed: {e}"));
        assert!(answer.starts_with("HTTP/1.1 200"), "{why}: {answer}");
    };

    // A write through the plain-text member reaches the TLS member, read there
    // over client TLS, with and without a client certificate on REST.
    write_on(&n1, "CREATE (:Lapse {v: 1})").await;
    wait_for_rows_over_tls(p2, &roots, 1).await;
    assert_rest_served("HTTPS without a client certificate");
    let with_certificate = https(
        &rest,
        "app.test",
        &roots,
        Some(clients.credentials("spiffe://clients.test/app", None)),
        REST_PROBE,
    )
    .expect("HTTPS with a client certificate");
    assert!(
        with_certificate.starts_with("HTTP/1.1 200"),
        "{with_certificate}"
    );
    let as_node = https(
        &rest,
        "app.test",
        &roots,
        Some(clients.credentials(&n2.member_identity(), None)),
        REST_PROBE,
    );
    coordinode_test_fixtures::web_pki::assert_refused(
        as_node,
        "a client CA certificate naming a node on the REST port",
    );
    coordinode_test_fixtures::web_pki::assert_plain_http_refused(&rest, REST_PROBE);

    n2.renew_identity_named(&["node.test"]);
    assert_eq!(n2.reload(), 200, "a node renewal under another name");
    // The peer still reaches the renewed member under the node identity, and
    // clients still see the client certificate on both ports.
    write_on(&n1, "CREATE (:Lapse {v: 2})").await;
    wait_for_rows_over_tls(p2, &roots, 2).await;
    assert_rest_served("HTTPS after the node renewal");
    let node_trust = [CoordinodeProcess::member_anchor()];
    let under_node = https(&rest, "node.test", &node_trust, None, REST_PROBE);
    coordinode_test_fixtures::web_pki::assert_refused(
        under_node,
        "a client verifying the node's name and CA on the REST port",
    );
    assert_eq!(
        rows_over_tls(p2, &node_trust).await,
        None,
        "a gRPC client verifying the member with the node CA was served"
    );
}

/// Write `query` through `node`, retrying while the group settles.
async fn write_on(node: &CoordinodeProcess, query: &str) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let answer = node
            .cypher_client()
            .await
            .execute_cypher(ExecuteCypherRequest {
                query: query.to_string(),
                ..Default::default()
            })
            .await;
        if answer.is_ok() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{query} never committed: {answer:?}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// The `:Lapse` nodes `node` holds itself; `None` when it does not answer.
async fn rows_on(node: &CoordinodeProcess) -> Option<usize> {
    node.cypher_client()
        .await
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:Lapse) RETURN n.v".to_string(),
            read_preference: 5, // NEAREST
            read_concern: Some(ReadConcern {
                level: 1, // LOCAL
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .ok()
        .map(|r| r.into_inner().rows.len())
}

/// Wait until `node` holds `expected` `:Lapse` nodes.
async fn wait_for_rows(node: &CoordinodeProcess, expected: usize) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let rows = rows_on(node).await;
        if rows == Some(expected) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "member on {} never held {expected}: {rows:?}",
            node.port
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Poll the leader until it reports `expected` members, all voters.
async fn wait_for_voters(client: &mut ClusterServiceClient<Channel>, expected: usize) {
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        if let Ok(resp) = client.get_cluster_status(GetClusterStatusRequest {}).await {
            let s = resp.into_inner();
            let voters = s
                .nodes
                .iter()
                .filter(|n| n.role != NodeRole::Learner as i32)
                .count();
            if s.nodes.len() == expected && voters == expected {
                return;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the group did not reach {expected} voters"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

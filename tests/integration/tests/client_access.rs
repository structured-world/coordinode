//! Client access as an application meets it through the official Rust client,
//! on a group of real server processes serving principals: the client proves
//! its principal with a client certificate or an API key over TLS, works in
//! the namespace it names, and is held to the grants that principal has
//! there, on every member, on the session it keeps open as on a new one, and
//! across a leader change and a reconnection.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::time::{Duration, Instant};

use coordinode_client::schema::{
    self, ScalarType, SchemaMode, SchemaPackage, SchemaReadinessState,
};
use coordinode_client::{
    ClientError, ClientTls, CommitOptions, CoordinodeClient, OperationOutcome, ReadPreference,
};
use coordinode_integration::harness::{CoordinodeProcess, StandAccess, free_port, member_addr};
use coordinode_integration::proto::admin::{
    GetClusterStatusRequest, JoinNodeRequest, NodeRole,
    cluster_service_client::ClusterServiceClient,
};
use coordinode_test_fixtures::pki::{hex_lower, sha256_hex};
use coordinode_test_fixtures::web_pki::WebPki;
use coordinode_test_fixtures::{TestPki, verified_tls_channel};

/// `path` as a quoted YAML scalar.
fn quoted(path: &std::path::Path) -> String {
    serde_json::to_string(&path.display().to_string()).expect("a string")
}

/// The subject a client certificate of the single common name `cn` proves:
/// its distinguished name as the server writes it (RFC 4514, `CN` as one
/// UTF8String attribute).
fn subject_of(cn: &str) -> String {
    format!("2.5.4.3=#0c{:02x}{}", cn.len(), hex_lower(cn.as_bytes()))
}

/// The API key the stand issues its key-holding application.
const API_KEY: &str = "sw-ledger-key-7c1f0e9a2b44";

/// The principal that key proves.
const KEY_SUBJECT: &str = "sw-ledger";
const KEY_SCOPE: &str = "deployment-keys";

/// The client application's URI, the same for every client certificate here:
/// the subject, not the SAN, tells them apart.
const APP: &str = "spiffe://clients.test/app";

/// The way a client of the stand proves who it is.
#[derive(Clone, Copy)]
enum Credential<'a> {
    /// Nothing: the trusted preparation of the stand.
    None,
    /// A client certificate and its key, PEM.
    Certificate(&'a (String, String)),
    /// The stand's API key.
    ApiKey,
}

/// The stand: its CA for clients to verify the members with, and the CA
/// that issues the clients theirs.
struct Stand {
    /// The servers' CA, PEM.
    anchor: Vec<u8>,
    servers: WebPki,
    clients: TestPki,
}

impl Stand {
    /// A client of the member on `port` in `namespace`, proving itself by
    /// `credential`, that routes among `endpoints` when it names any.
    async fn client(
        &self,
        port: u16,
        endpoints: &[u16],
        namespace: &str,
        credential: Credential<'_>,
    ) -> CoordinodeClient {
        let mut tls = ClientTls::from_ca_pem(&self.anchor).expect("the server CA");
        if let Credential::Certificate((cert, key)) = credential {
            tls = tls
                .with_identity_pem(cert.as_bytes(), key.as_bytes())
                .expect("the client identity");
        }
        let url = |port: u16| format!("https://localhost:{port}");
        let mut builder = CoordinodeClient::builder(url(port))
            .namespace(namespace)
            .tls(tls);
        if !endpoints.is_empty() {
            builder = builder.endpoints(endpoints.iter().map(|&p| url(p)));
        }
        if matches!(credential, Credential::ApiKey) {
            builder = builder.api_key(API_KEY);
        }
        builder.build().await.expect("a client")
    }

    /// The cluster administration of the member on `port`, as the client
    /// whose certificate is `credential` (none on the trusted preparation).
    fn admin(
        &self,
        port: u16,
        credential: Option<&str>,
    ) -> ClusterServiceClient<tonic::transport::Channel> {
        let credentials = credential.map(|cn| self.clients.client_credentials(cn, APP));
        ClusterServiceClient::new(verified_tls_channel(
            &member_addr(port),
            "localhost",
            &[self.servers.anchor()],
            credentials,
        ))
    }

    /// The node id of the leader the member on `port` names, once it names
    /// one.
    async fn leader(&self, port: u16, credential: Option<&str>) -> u64 {
        let deadline = Instant::now() + Duration::from_secs(40);
        loop {
            if let Ok(status) = self
                .admin(port, credential)
                .get_cluster_status(GetClusterStatusRequest {})
                .await
                && let Ok(leader) = status.into_inner().leader_id.parse::<u64>()
            {
                return leader;
            }
            assert!(Instant::now() < deadline, "no leader named on {port}");
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }

    /// The deployment the member on `port` reports, once it reports one, read
    /// over client TLS: the group's members serve no plain text.
    async fn deployment(&self, port: u16) -> String {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(status) = self
                .admin(port, None)
                .get_cluster_status(GetClusterStatusRequest {})
                .await
                && !status.get_ref().deployment.is_empty()
            {
                return status.into_inner().deployment;
            }
            assert!(
                Instant::now() < deadline,
                "the first member reports no deployment"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// Join `member` as node `id` through the member on `port`, and wait
    /// until the group counts `id` voters.
    async fn join(&self, port: u16, id: u64, member: &CoordinodeProcess) {
        self.admin(port, None)
            .join_node(JoinNodeRequest {
                node_id: id,
                address: member.member_addr(),
                pre_seeded: false,
                node_identity: member.member_identity(),
            })
            .await
            .expect("JoinNode");
        let deadline = Instant::now() + Duration::from_secs(40);
        loop {
            let status = self
                .admin(port, None)
                .get_cluster_status(GetClusterStatusRequest {})
                .await
                .expect("status")
                .into_inner();
            let voters = status
                .nodes
                .iter()
                .filter(|n| n.role != NodeRole::Learner as i32)
                .count();
            if voters == usize::try_from(id).expect("small") {
                return;
            }
            assert!(Instant::now() < deadline, "member {id} never voted");
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }

    /// A group of three members on `ports`, each serving `tls`, formed with
    /// explicitly trusted access: the first starts the deployment, the others
    /// join it and vote.
    async fn form_group(&self, ports: &[u16; 3], tls: &str) -> Vec<Option<CoordinodeProcess>> {
        let mut members = Vec::with_capacity(ports.len());
        let mut deployment: Option<String> = None;
        for id in 1..=3u64 {
            let port = ports[usize::try_from(id - 1).expect("small")];
            let peers = peers_of(ports, id);
            let member = match &deployment {
                None => {
                    let member =
                        CoordinodeProcess::start_cluster_member_with(id, port, &peers, &[], tls)
                            .await;
                    deployment = Some(self.deployment(ports[0]).await);
                    member
                }
                Some(deployment) => {
                    let member = CoordinodeProcess::start_cluster_member_joining(
                        id, port, &peers, deployment, tls,
                    )
                    .await;
                    self.join(ports[0], id, &member).await;
                    member
                }
            };
            members.push(Some(member));
        }
        members
    }
}

/// The ports of the members of `ports` other than node `id`.
fn peers_of(ports: &[u16; 3], id: u64) -> Vec<u16> {
    ports
        .iter()
        .enumerate()
        .filter(|&(at, _)| at as u64 + 1 != id)
        .map(|(_, &p)| p)
        .collect()
}

/// Assert `result` was refused as an access refusal: `PERMISSION_DENIED`
/// with the reason `ACCESS_REFUSED`, the way every service answers one.
fn assert_access_refused<T: std::fmt::Debug>(what: &str, result: Result<T, ClientError>) {
    let error = result.expect_err(what);
    let server = error
        .server()
        .unwrap_or_else(|| panic!("{what}: not a server refusal: {error:?}"));
    assert_eq!(
        server.code(),
        tonic::Code::PermissionDenied,
        "{what}: {error:?}"
    );
    assert_eq!(
        server.reason_str(),
        Some("ACCESS_REFUSED"),
        "{what}: {error:?}"
    );
}

/// The SW start on a group of three serving principals, through the official
/// client. The group is formed and prepared the way an operator prepares one:
/// with explicitly trusted access on the members' loopback, ordinary
/// statements create the namespaces and grants; then each member is served to
/// principals on the port its group records.
///
/// - The application of a client certificate enters through a follower: its
///   first publication of a new label and its enrollment are carried to the
///   leader and decided there; it commits a transaction under an operation it
///   keeps. It is refused in a namespace it holds no grant in.
/// - A reader of `ledger` reads Nearest through the client's own routing: its
///   main endpoint is the leader's REST port, which answers native gRPC
///   `UNIMPLEMENTED`, so the follower is the one endpoint left after the
///   probe, and the answer, the leader's write `e-1`, comes from it. The
///   reader's write is refused on the leader.
/// - The leader stops and another takes over; the application connects again
///   with the same TLS, subject and namespace and resolves its operation to
///   the commit timestamp its commit reported. The reader, with rights in
///   `ledger` but not the issuer's owner, is refused enrolling that issuer and
///   reading its outcome.
/// - The API key holder writes and is refused the schema change it lacks the
///   right for. Its right taken away, its next statement on the session it
///   keeps open is refused, the key still valid. The key withdrawn from the
///   configuration, as a static key is, a client presenting it is refused as
///   unauthenticated.
/// - The reader's Nearest client, never rebuilt across those restarts, reads
///   both writes once its member has applied them: its route connected
///   again with the reader's certificate.
///
/// Every access refusal is `PERMISSION_DENIED` with `ACCESS_REFUSED`. Bug
/// prevented: a principal's call ran with full trust on some member or path,
/// a revoked principal went on through its open session, or the outcome of an
/// operation was another principal's to read.
#[tokio::test(flavor = "multi_thread")]
async fn sw_starts_under_principals_through_the_official_client() {
    let dir = tempfile::tempdir().expect("dir");
    let servers = WebPki::ecdsa();
    let (server_cert, server_key) = servers.write_server(dir.path(), "client-facing", "localhost");
    let anchor = std::fs::read(servers.write_anchor(dir.path(), "server-ca")).expect("the CA");
    let clients = TestPki::with_trust_domain("clients.test");
    let bundle = clients.write_bundle(dir.path());
    let scope = format!("x509-issuer-spki-sha256:{}", clients.spki_sha256_hex());
    let stand = Stand {
        anchor,
        servers,
        clients,
    };
    let alice = stand.clients.client_credentials_pem("alice", APP);
    let rex = stand.clients.client_credentials_pem("rex", APP);
    // Client TLS on every member; client certificates verified, not
    // required, so the key holder connects without one.
    let tls = format!(
        "tls_cert: {}\ntls_key: {}\ntls_ca: {}\ntls_require_client_auth: false\n",
        quoted(&server_cert),
        quoted(&server_key),
        quoted(&bundle),
    );
    let keys = format!(
        "api_keys:\n  - sha256: {}\n    subject: {KEY_SUBJECT}\n    trust_scope: {KEY_SCOPE}\n",
        sha256_hex(API_KEY.as_bytes())
    );

    // The group, formed with explicitly trusted access.
    let ports = [free_port(), free_port(), free_port()];
    let peers = |id: u64| peers_of(&ports, id);
    let mut members = stand.form_group(&ports, &tls).await;

    // Preparation, with ordinary statements.
    {
        let mut operator = stand
            .client(ports[0], &[], "default", Credential::None)
            .await;
        for statement in [
            "CREATE NAMESPACE ledger".to_owned(),
            "CREATE NAMESPACE archive".to_owned(),
            format!(
                "GRANT admin ON NAMESPACE ledger TO PRINCIPAL '{}' IN '{scope}'",
                subject_of("alice")
            ),
            format!(
                "GRANT reader ON NAMESPACE ledger TO PRINCIPAL '{}' IN '{scope}'",
                subject_of("rex")
            ),
            format!(
                "GRANT writer ON NAMESPACE ledger TO PRINCIPAL '{KEY_SUBJECT}' IN '{KEY_SCOPE}'"
            ),
        ] {
            operator
                .execute_cypher(statement.clone())
                .await
                .unwrap_or_else(|e| panic!("{statement}: {e}"));
        }
    }

    // Each member served to principals, the key issued, on its own port.
    let principals = format!("{tls}{keys}");
    for id in 1..=3u64 {
        let at = usize::try_from(id - 1).expect("small");
        let member = members[at].take().expect("the member");
        members[at] = Some(
            member
                .restart_member_as(id, &peers(id), StandAccess::Principals, &principals)
                .await,
        );
    }

    // Who leads now, and a member that does not.
    let port_of = |id: u64| ports[usize::try_from(id - 1).expect("small")];
    let leader = stand.leader(ports[0], Some("alice")).await;
    let follower = port_of(if leader == 1 { 2 } else { 1 });

    // The application of the certificate enters through the follower: its
    // first publication of a new label and its enrollment are decided by the
    // leader, as if it had reached the leader. The publication waits until
    // the label is in force, as an application does before writing under it:
    // a committed candidate is activated at its next revision, which a write
    // that read the earlier one is refused for.
    let mut ledger = stand
        .client(follower, &[], "ledger", Credential::Certificate(&alice))
        .await;
    let published = ledger
        .publish_schema(SchemaPackage {
            labels: vec![schema::label(
                "SwEvent",
                SchemaMode::Strict,
                vec![schema::property("event_id", ScalarType::String, true)],
            )],
            ready_wait: Some(Duration::from_secs(30)),
            ..SchemaPackage::default()
        })
        .await
        .expect("the admin publishes its schema");
    assert!(published.committed, "{published:?}");
    assert!(published.is_ready(), "{published:?}");
    let event = published
        .object("SwEvent")
        .unwrap_or_else(|| panic!("SwEvent in the answer: {published:?}"));
    assert_eq!(event.kind, schema::SchemaObjectKind::Label);
    assert_eq!(event.readiness, SchemaReadinessState::Ready);
    // The session now carries a causal bound of its own, which a later
    // linearizable read on it must not take.
    let bookmark = ledger.causal_bookmark();
    assert_ne!(bookmark.as_u64(), 0, "the publication left no bookmark");
    let issuer_id = *b"sw-ledger-app-01";
    let issuer = ledger
        .enroll_issuer(issuer_id, None)
        .await
        .expect("the admin enrolls its issuer");
    // Kept before the commit, as an application keeps it to resolve later.
    let operation = issuer.allocate().expect("an operation");
    let mut tx = ledger.begin().await.expect("a transaction");
    tx.execute("CREATE (:SwEvent {event_id: 'e-1'})")
        .await
        .expect("a write in the transaction");
    let committed = tx
        .commit(CommitOptions {
            operation: Some(operation),
            ..CommitOptions::default()
        })
        .await
        .expect("the transaction commits under its operation");
    // On the same session: a linearizable read sees the commit without the
    // session's bound, the session's bookmark then covers the commit, and
    // the session's ordinary read finds the same. Bug prevented: the
    // linearizable read was refused for the causal bound the session had
    // taken from the publication.
    let (linearizable, _) = ledger
        .execute_linearizable_read("MATCH (e:SwEvent) RETURN e.event_id AS id", HashMap::new())
        .await
        .expect("a linearizable read on the session that wrote");
    let ids = |rows: &[coordinode_client::Row]| {
        rows.iter()
            .map(|r| r.get("id").cloned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(&linearizable),
        vec![Some(coordinode_client::Value::String("e-1".to_owned()))],
        "the linearizable read sees the commit"
    );
    assert!(
        ledger.causal_bookmark().as_u64() >= committed.commit_ts,
        "the bookmark {:?} covers the commit at {}",
        ledger.causal_bookmark(),
        committed.commit_ts
    );
    let ordinary = ledger
        .execute_cypher("MATCH (e:SwEvent) RETURN e.event_id AS id")
        .await
        .expect("an ordinary read on the same session");
    assert_eq!(ids(&ordinary), ids(&linearizable), "the ordinary read");

    // The same subject in a namespace it holds no grant in.
    let mut elsewhere = stand
        .client(ports[0], &[], "archive", Credential::Certificate(&alice))
        .await;
    assert_access_refused(
        "the admin of ledger in archive",
        elsewhere.execute_cypher("RETURN 1").await,
    );

    // A Nearest read through the client's routing, on no latency: the
    // client's own endpoint is the leader's REST port, which completes the
    // same TLS but answers native gRPC UNIMPLEMENTED, so its probe fails and
    // the follower is the one endpoint the client keeps. The read is served
    // there, and holds what the leader committed.
    let leader_at = usize::try_from(leader - 1).expect("small");
    let rest = members[leader_at].as_ref().expect("the leader").rest_port();
    let mut nearest = stand
        .client(rest, &[follower], "ledger", Credential::Certificate(&rex))
        .await;
    assert_eq!(
        nearest.endpoints_by_latency(),
        vec![format!("https://localhost:{follower}")],
        "the follower alone answered the probe"
    );
    // One read, served once the follower has applied the commit.
    let (rows, _) = nearest
        .execute_causal_read_with_preference(
            "MATCH (e:SwEvent) RETURN e.event_id AS id",
            HashMap::new(),
            coordinode_client::CausalToken::from(committed.commit_ts),
            ReadPreference::Nearest,
        )
        .await
        .expect("the follower serves the reader");
    let [row] = rows.as_slice() else {
        panic!("the reader found {rows:?}");
    };
    assert_eq!(
        row.get("id"),
        Some(&coordinode_client::Value::String("e-1".to_owned()))
    );

    // The reader writes nothing, on the leader that decides writes.
    let mut reader_on_leader = stand
        .client(
            port_of(leader),
            &[],
            "ledger",
            Credential::Certificate(&rex),
        )
        .await;
    assert_access_refused(
        "the reader writes",
        reader_on_leader
            .execute_cypher("CREATE (:SwEvent {event_id: 'r-1'})")
            .await,
    );

    // The leader holds the transactions its own sessions begin, and they act
    // for the session's principal too: a reader's commits no write, and one
    // in a namespace its principal holds no grant in serves nothing. Bug
    // prevented: a transaction the leader held for its own client ran with
    // full trust, while the same one entering through a follower was checked.
    let mut tx = reader_on_leader.begin().await.expect("a transaction");
    tx.execute("CREATE (:SwEvent {event_id: 'r-2'})")
        .await
        .expect("a write buffered in the transaction");
    assert_access_refused(
        "the reader commits a transaction",
        tx.commit(CommitOptions::default()).await,
    );
    let mut stranger_on_leader = stand
        .client(
            port_of(leader),
            &[],
            "archive",
            Credential::Certificate(&alice),
        )
        .await;
    for statement in ["MATCH (n) RETURN n", "CREATE (:SwEvent {event_id: 'a-1'})"] {
        let mut tx = stranger_on_leader.begin().await.expect("a transaction");
        assert_access_refused(statement, tx.execute(statement).await);
    }

    // The leader stops and another takes over.
    let stopped = members[leader_at].take().expect("the leader");
    let survivor = ports[if leader_at == 0 { 1 } else { 0 }];
    let restarted = stopped
        .restart_member(leader, &peers(leader), &[], false)
        .await;
    let deadline = Instant::now() + Duration::from_secs(40);
    let new_leader = loop {
        let named = stand.leader(survivor, Some("alice")).await;
        if named != leader {
            break named;
        }
        assert!(
            Instant::now() < deadline,
            "leadership never moved off {leader}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    };
    members[leader_at] = Some(restarted);

    // The owner connects again, the same TLS, subject and namespace, and
    // resolves its operation to its commit.
    drop(ledger);
    let mut ledger = stand
        .client(survivor, &[], "ledger", Credential::Certificate(&alice))
        .await;
    match ledger
        .resolve_operation(&operation, false)
        .await
        .expect("the owner resolves its operation")
    {
        OperationOutcome::Committed { commit_ts } => assert_eq!(commit_ts, committed.commit_ts),
        other => panic!("the committed operation resolved as {other:?}"),
    }
    let rows = ledger
        .execute_cypher("MATCH (e:SwEvent) RETURN e.event_id")
        .await
        .expect("the owner reads after reconnecting");
    assert_eq!(rows.len(), 1);

    // Another subject with rights in ledger owns neither the issuer nor its
    // outcomes.
    let mut reader = stand
        .client(survivor, &[], "ledger", Credential::Certificate(&rex))
        .await;
    assert_access_refused(
        "the reader enrolls the owner's issuer",
        reader.enroll_issuer(issuer_id, None).await,
    );
    assert_access_refused(
        "the reader resolves the owner's operation",
        reader.resolve_operation(&operation, false).await,
    );

    // The key holder, on the leader: it writes, and the schema is not its to
    // change, as the member deciding the change finds it.
    let mut writer = stand
        .client(port_of(new_leader), &[], "ledger", Credential::ApiKey)
        .await;
    // Its causal token: what a member must have applied to hold both writes.
    let (_, second) = writer
        .execute_causal_write("CREATE (:SwEvent {event_id: 'e-2'})")
        .await
        .expect("the key holder writes");
    assert_access_refused(
        "the key holder changes the schema",
        writer
            .publish_schema(SchemaPackage {
                labels: vec![schema::label("KeyLabel", SchemaMode::Flexible, Vec::new())],
                ..SchemaPackage::default()
            })
            .await,
    );

    // Its right taken away, the key still valid: its open session, on the
    // leader that applied the revocation before it answered, stops at its
    // next statement.
    ledger
        .execute_cypher(format!(
            "REVOKE writer ON NAMESPACE ledger FROM PRINCIPAL '{KEY_SUBJECT}' IN '{KEY_SCOPE}'"
        ))
        .await
        .expect("the admin revokes the right");
    assert_access_refused(
        "the key holder without its right, on its open session",
        writer.execute_cypher("MATCH (e:SwEvent) RETURN e").await,
    );

    // The key itself withdrawn, as a static key is: the configuration
    // without it, every member restarted. A client presenting it proves no
    // principal.
    drop(writer);
    for id in 1..=3u64 {
        let at = usize::try_from(id - 1).expect("small");
        let member = members[at].take().expect("the member");
        members[at] = Some(
            member
                .restart_member_as(id, &peers(id), StandAccess::Principals, &tls)
                .await,
        );
    }
    let mut withdrawn = stand
        .client(ports[0], &[], "ledger", Credential::ApiKey)
        .await;
    let error = withdrawn
        .execute_cypher("RETURN 1")
        .await
        .expect_err("a withdrawn key");
    assert_eq!(
        error.server().map(|s| s.code()),
        Some(tonic::Code::Unauthenticated),
        "{error:?}"
    );

    // The reader's Nearest client, kept across every restart and never
    // rebuilt: its route to the follower connects again by itself and still
    // presents the reader's certificate. One read, served once the member
    // has applied both writes, finds both.
    let both = second.max(coordinode_client::CausalToken::from(committed.commit_ts));
    let (rows, _) = nearest
        .execute_causal_read_with_preference(
            "MATCH (e:SwEvent) RETURN e.event_id AS id",
            HashMap::new(),
            both,
            ReadPreference::Nearest,
        )
        .await
        .expect("the reader reads through its reconnected route");
    let mut ids: Vec<_> = rows.iter().filter_map(|row| row.get("id")).collect();
    ids.sort_by_key(|id| format!("{id:?}"));
    assert_eq!(
        ids,
        vec![
            &coordinode_client::Value::String("e-1".to_owned()),
            &coordinode_client::Value::String("e-2".to_owned()),
        ]
    );
}

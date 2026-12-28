#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::time::SystemTime;

use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::*;
use crate::peer::client::{CLIENT_ISSUER_PREFIX, ClientHandshake, ClientTrust};
use crate::peer::test_pki::{
    Ca, Credentials, ca, client_leaf, leaf, leaf_until, node, provider, sid, spiffe,
};
use crate::peer::{PeerProfile, TrustAnchors};

/// A listener on a free loopback port and its address.
async fn bind() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    (listener, addr)
}

/// A session socket sends small messages at once and is probed by TCP
/// keepalive within the bounds given: lowered from the system's two hours to
/// them, and a bound above the system's own leaves the system's in place.
#[tokio::test]
async fn a_session_socket_sends_at_once_and_probes_an_idle_peer() {
    let (listener, addr) = bind().await;
    let dialed = TcpStream::connect(&addr).await.expect("connect");
    let (accepted, _) = listener.accept().await.expect("accept");
    let tight = Keepalive {
        idle: Duration::from_secs(30),
        interval: Duration::from_secs(2),
    };
    session_options(&dialed, tight).expect("options");
    assert!(dialed.nodelay().expect("nodelay"), "no Nagle delay");
    let sock = socket2::SockRef::from(&dialed);
    assert!(sock.keepalive().expect("keepalive"), "keepalive on");
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    {
        assert_eq!(sock.tcp_keepalive_time().expect("idle"), tight.idle);
        assert_eq!(
            sock.tcp_keepalive_interval().expect("interval"),
            tight.interval
        );
        // A bound above what the socket already has changes nothing.
        let loose = Keepalive {
            idle: Duration::from_secs(3600),
            interval: Duration::from_secs(3600),
        };
        let accepted_sock = socket2::SockRef::from(&accepted);
        accepted_sock
            .set_tcp_keepalive(&socket2::TcpKeepalive::new().with_time(Duration::from_secs(45)))
            .expect("system-like setting");
        let before = accepted_sock.tcp_keepalive_interval().expect("interval");
        session_options(&accepted, loose).expect("options");
        assert_eq!(
            accepted_sock.tcp_keepalive_time().expect("idle"),
            Duration::from_secs(45),
            "a sooner setting is kept"
        );
        assert_eq!(
            accepted_sock.tcp_keepalive_interval().expect("interval"),
            before
        );
    }
    // The bounds cannot be read back here; the accepting side is set the same
    // way and must come out with keepalive on and no Nagle delay.
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        session_options(&accepted, tight).expect("options");
        assert!(accepted.nodelay().expect("nodelay"), "no Nagle delay");
        assert!(
            socket2::SockRef::from(&accepted)
                .keepalive()
                .expect("keepalive"),
            "keepalive on"
        );
    }
}

/// A dialed connection with data under way to a vanished peer is given up
/// when an idle one would be, unless the system does so sooner. Bug
/// prevented: keepalive is silent then, and the connection stood for the
/// system's quarter of an hour.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[tokio::test]
async fn unacknowledged_data_is_bounded_as_an_idle_connection_is() {
    let (_listener, addr) = bind().await;
    let dialed = TcpStream::connect(&addr).await.expect("connect");
    let sock = socket2::SockRef::from(&dialed);
    let keepalive = Keepalive {
        idle: Duration::from_secs(30),
        interval: Duration::from_secs(2),
    };
    session_options(&dialed, keepalive).expect("options");
    assert_eq!(sock.tcp_user_timeout().expect("bound"), None);
    bound_unacknowledged(&dialed).expect("bound");
    let probes = sock.tcp_keepalive_retries().expect("probes");
    assert_eq!(
        sock.tcp_user_timeout().expect("bound"),
        Some(keepalive.idle + keepalive.interval * probes)
    );

    let sooner = Some(Duration::from_secs(7));
    sock.set_tcp_user_timeout(sooner).expect("a sooner bound");
    bound_unacknowledged(&dialed).expect("bound");
    assert_eq!(sock.tcp_user_timeout().expect("bound"), sooner);
}

/// Dial `addr` as `from`, expecting `expected`, and exchange one byte with
/// whatever `server` accepted. Returns the dialer's error, if any.
async fn exchange(
    from: &Arc<SecurityContext>,
    expected: PeerIdentity,
    addr: &str,
    server: &mut Incoming,
) -> Result<InboundStream, String> {
    let config = Arc::new(from.client_config(expected).expect("client"));
    // The listener's side of the handshake runs in its own task; the
    // stream hands over only what completed it.
    let mut stream = connect_tls(Arc::clone(from), config, addr, Keepalive::default())
        .await
        .map_err(|e| e.to_string())?;
    stream.write_all(&[7]).await.map_err(|e| e.to_string())?;
    stream.flush().await.map_err(|e| e.to_string())?;
    let mut accepted = tokio::time::timeout(Duration::from_secs(5), server.next())
        .await
        .ok()
        .flatten()
        .ok_or("nothing accepted")?
        .expect("accepted");
    let mut byte = [0u8; 1];
    accepted
        .read_exact(&mut byte)
        .await
        .map_err(|e| e.to_string())?;
    Ok(accepted)
}

fn node_only() -> Accept {
    accepting(None)
}

fn accepting(clients: Option<ClientProfile>) -> Accept {
    Accept {
        clients,
        handshake_timeout: PeerTimeouts::default().handshake,
        keepalive: PeerTimeouts::default().keepalive,
    }
}

/// The client profile of node `context`'s port: a server certificate for
/// `client.example` issued by `server_ca`, client certificates verified
/// against `client_ca` and mandatory, a node identity refused as one.
fn client_profile(
    context: &Arc<SecurityContext>,
    server_ca: &Ca,
    client_ca: &Ca,
) -> (ClientProfile, CertificateDer<'static>) {
    client_profile_requiring(context, server_ca, client_ca, true)
}

/// [`client_profile`], client certificates required only when `mandatory`.
fn client_profile_requiring(
    context: &Arc<SecurityContext>,
    server_ca: &Ca,
    client_ca: &Ca,
    mandatory: bool,
) -> (ClientProfile, CertificateDer<'static>) {
    crate::tls::install_crypto_provider(provider()).expect("test host provider");
    let roots = vec![client_ca.der.clone()];
    let policy = if mandatory {
        crate::peer::ClientCertificatePolicy::Required(roots)
    } else {
        crate::peer::ClientCertificatePolicy::Optional(roots)
    };
    let (chain, key) = leaf(server_ca, &["client.example"]);
    let leaf_der = chain[0].clone();
    let credentials = crate::tls::ClientCredentials::new(chain, key).expect("credentials");
    let profile =
        crate::peer::ClientTls::new(&credentials, policy, Some(context)).expect("client profile");
    (ClientProfile::Tls(profile), leaf_der)
}

/// What a TLS client got from a port: the server certificate it was shown,
/// if the handshake got that far, and the connection the port accepted,
/// `None` when the port closed it or answered with an alert.
struct Reached {
    server_leaf: Option<CertificateDer<'static>>,
    accepted: Option<InboundStream>,
}

/// Dial `addr` naming `server_name`, presenting `identity` and offering
/// `offer`, and return what the port made of the connection. A refusal is
/// observed, never inferred from silence: either the client's handshake
/// fails, or its connection is closed or alerted while the server hands out
/// nothing. A port that does neither within the bound fails the test.
async fn dial(
    addr: &str,
    server: &mut Incoming,
    server_name: &str,
    identity: Option<Credentials>,
    offer: crate::peer::test_pki::Offer,
) -> Reached {
    let config = crate::peer::test_pki::client_offering(identity, offer);
    let name = ServerName::try_from(server_name.to_owned()).expect("name");
    let outcome = async {
        let tcp = TcpStream::connect(addr).await.expect("connect");
        let Ok(mut tls) = tokio_rustls::TlsConnector::from(Arc::new(config))
            .connect(name, tcp)
            .await
        else {
            return Reached {
                server_leaf: None,
                accepted: None,
            };
        };
        let server_leaf = tls
            .get_ref()
            .1
            .peer_certificates()
            .and_then(|chain| chain.first().cloned());
        // A TLS 1.3 server judges the client's certificate after the client
        // has finished; its verdict arrives with the first exchange. An
        // accepting server never writes here, so the client's read ends
        // only on a close or an alert.
        let sent = tls.write_all(&[7]).await.is_ok() && tls.flush().await.is_ok();
        let mut byte = [0u8; 1];
        let accepted = if sent {
            tokio::select! {
                next = server.next() => Some(next.expect("the stream never ends").expect("accepted")),
                read = tls.read(&mut byte) => {
                    assert!(matches!(read, Ok(0) | Err(_)), "an accepting server sent data: {read:?}");
                    None
                }
            }
        } else {
            None
        };
        Reached {
            server_leaf,
            accepted,
        }
    };
    tokio::time::timeout(Duration::from_secs(10), outcome)
        .await
        .expect("the port neither accepted nor refused the connection")
}

/// A node dialing another expecting its identity is accepted as that node,
/// and the server learns the dialer's identity from the connection, not
/// from anything it says.
#[tokio::test]
async fn a_dialed_node_learns_who_called() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let b = node(&ca, "spiffe://td.test/b");
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    let accepted = exchange(&b, sid("spiffe://td.test/a"), &addr, &mut server)
        .await
        .expect("b reaches a");
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    let caller = info.node.expect("a node connection");
    assert_eq!(
        caller.identity().expect("current"),
        sid("spiffe://td.test/b")
    );
}

/// The dialer refuses a listener that proves another identity than the
/// one expected, though both are trusted.
#[tokio::test]
async fn the_dialer_refuses_an_unexpected_listener() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let b = node(&ca, "spiffe://td.test/b");
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    let error = exchange(&b, sid("spiffe://td.test/c"), &addr, &mut server)
        .await
        .err()
        .expect("the listener is not c");
    assert!(error.contains("expected spiffe://td.test/c"), "{error}");
}

/// A plain-text client gets a connection only on a port that takes them,
/// and never as a node; a node-only port refuses it, and so does a plain-text
/// port to a client offering TLS, for which it has no server certificate.
#[tokio::test]
async fn plain_text_is_a_client_where_allowed_and_refused_elsewhere() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");

    let (listener, addr) = bind().await;
    let shared = accepting(Some(ClientProfile::Plaintext));
    let mut server = incoming(listener, Some(&a), shared).expect("incoming");
    let tls_client = dial(
        &addr,
        &mut server,
        "client.example",
        None,
        crate::peer::test_pki::Offer::grpc(),
    )
    .await;
    assert!(
        tls_client.accepted.is_none(),
        "no client profile, so no TLS client"
    );
    let mut client = TcpStream::connect(&addr).await.expect("connect");
    client.write_all(b"PRI * HTTP/2.0").await.expect("write");
    let accepted = tokio::time::timeout(Duration::from_secs(5), server.next())
        .await
        .expect("accepted in time")
        .expect("a connection")
        .expect("accepted");
    assert!(matches!(accepted, InboundStream::ClientPlain(..)));
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    assert!(info.node.is_none(), "plain text is never a node");

    let (nodes_only, addr) = bind().await;
    let mut server = incoming(nodes_only, Some(&a), node_only()).expect("incoming");
    let mut client = TcpStream::connect(&addr).await.expect("connect");
    client
        .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n")
        .await
        .expect("write");
    let accepted = tokio::time::timeout(Duration::from_millis(500), server.next()).await;
    assert!(accepted.is_err(), "a node-only port accepts no plain text");
}

/// On a port shared with clients, a client presenting an ordinary
/// certificate the client verifier accepts, issued by the very CA that
/// issues node identities, is a client: its connection carries no node
/// identity, so no inter-node service admits it, and it keeps the verified
/// certificate for the services that read it.
#[tokio::test]
async fn an_ordinary_client_certificate_is_never_a_node() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, &ca, &ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    let identity = leaf(&ca, &["client.example"]);
    let client_leaf = identity.0[0].clone();
    let reached = dial(
        &addr,
        &mut server,
        "client.example",
        Some(identity),
        crate::peer::test_pki::Offer::grpc(),
    )
    .await;
    let accepted = reached
        .accepted
        .expect("the client's certificate is accepted");
    assert!(matches!(accepted, InboundStream::ClientTls(..)));
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    assert!(
        info.node.is_none(),
        "a client certificate is no node identity"
    );
    let certs = info
        .client_tls
        .and_then(|tls| tls.peer_certs())
        .expect("the verified client certificates");
    assert_eq!(certs.first(), Some(&client_leaf));
}

/// The principal a client's certificate proves is read once, as its
/// connection is accepted, and is the one the client trust gives that chain:
/// the connection carries it to every request. Bug prevented: the identity
/// was left to each service to rebuild, or taken from what the TLS verifier
/// reports, which names no issuer.
#[tokio::test]
async fn an_accepted_client_carries_the_principal_its_certificate_proves() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, &ca, &ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    let identity = client_leaf(&ca, &[(rcgen::DnType::CommonName, "app")]);
    let expected = ClientTrust::new(std::slice::from_ref(&ca.der), &provider())
        .expect("trust")
        .identify(
            &identity.0,
            rustls::pki_types::UnixTime::now(),
            ClientHandshake::Resumed,
        )
        .expect("a principal");
    let accepted = shared_port_takes(&addr, &mut server, identity)
        .await
        .expect("a client with a certificate");
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    assert_eq!(info.client.as_deref(), Some(&expected));
}

/// The profile's verifier and the trust a principal is read under come from
/// the same CA certificates: on a profile built for one client CA, a leaf
/// sent alone by a client of another CA, on a full handshake, is refused,
/// never given a principal scoped to the profile's CA. Bug prevented: a
/// profile whose TLS configuration and identity trust came from different
/// CAs, so the shortcut for a sole anchor named the wrong issuer.
#[tokio::test]
async fn a_client_of_another_ca_is_refused_not_scoped_to_the_profiles_ca() {
    let (node_ca, clients_ca, other_ca) = (ca(), ca(), ca());
    let a = node(&node_ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, &clients_ca, &clients_ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    let foreign = client_leaf(&other_ca, &[(rcgen::DnType::CommonName, "app")]);
    assert!(
        shared_port_takes(&addr, &mut server, foreign)
            .await
            .is_none(),
        "a client of another CA was accepted"
    );
    let own = client_leaf(&clients_ca, &[(rcgen::DnType::CommonName, "app")]);
    let accepted = shared_port_takes(&addr, &mut server, own)
        .await
        .expect("a client of the profile's CA");
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    let scope = &info.client.expect("a principal").principal.trust_scope;
    assert_eq!(
        &**scope,
        format!(
            "{CLIENT_ISSUER_PREFIX}{}",
            crate::peer::test_pki::hex_sha256(&clients_ca.spki())
        )
    );
}

/// The decision at the connection: a chain that does not verify refuses the
/// connection under either profile, never read as a missing certificate; a
/// missing certificate is refused only where one is required; a verified
/// certificate naming no subject refuses only where it is required. Bug
/// prevented: an optional profile turned a failed chain (one expired between
/// the handshake and this read, or a resumed session's) into a client
/// without credentials.
#[test]
fn the_connection_decision_follows_the_profile_and_never_hides_a_failed_chain() {
    let (ca, stranger) = (ca(), ca());
    let trust =
        Arc::new(ClientTrust::new(std::slice::from_ref(&ca.der), &provider()).expect("trust"));
    let optional = ClientCertificates::Optional(Arc::clone(&trust));
    let required = ClientCertificates::Required(trust);
    let full = Some(rustls::HandshakeKind::Full);
    let resumed = Some(rustls::HandshakeKind::Resumed);
    let foreign = client_leaf(&stranger, &[(rcgen::DnType::CommonName, "app")]).0;
    let nameless = client_leaf(&ca, &[]).0;
    let named = client_leaf(&ca, &[(rcgen::DnType::CommonName, "app")]).0;

    for certificates in [&optional, &required] {
        let refused = client_identity(certificates, Some(&foreign), resumed)
            .expect_err("a chain that does not verify");
        assert_eq!(refused.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            client_identity(certificates, Some(&named), resumed)
                .expect("a resumed chain verified again")
                .is_some()
        );
    }
    assert!(
        client_identity(&optional, None, full)
            .expect("optional")
            .is_none()
    );
    assert!(client_identity(&required, None, full).is_err());
    assert!(
        client_identity(&optional, Some(&nameless), full)
            .expect("optional, no subject")
            .is_none()
    );
    assert!(client_identity(&required, Some(&nameless), full).is_err());
    assert!(
        client_identity(&ClientCertificates::NotVerified, Some(&named), full)
            .expect("not verified")
            .is_none()
    );
}

/// Where client certificates are required, one that verifies but names no
/// subject refuses the connection in the handshake's place: the client is
/// never served without a principal, nor under its address or a SAN. Bug
/// prevented: a client whose certificate gives no principal was served as
/// one without credentials.
#[tokio::test]
async fn a_required_certificate_naming_no_subject_refuses_the_connection() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, &ca, &ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    let nameless = client_leaf(&ca, &[]);
    assert!(
        shared_port_takes(&addr, &mut server, nameless)
            .await
            .is_none(),
        "a required certificate naming no subject was accepted"
    );
    // The port still serves a client whose certificate names one.
    let named = client_leaf(&ca, &[(rcgen::DnType::CommonName, "app")]);
    assert!(shared_port_takes(&addr, &mut server, named).await.is_some());
}

/// Where client certificates are optional, a client without one and a
/// client whose certificate names no subject are both served, without a
/// principal; one with a usable certificate is served with its principal.
/// Bug prevented: an optional profile refused clients without certificates,
/// or substituted something else for the missing principal.
#[tokio::test]
async fn an_optional_profile_serves_clients_without_a_principal() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (profile, _) = client_profile_requiring(&a, &ca, &ca, false);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    let without = dial(
        &addr,
        &mut server,
        "client.example",
        None,
        crate::peer::test_pki::Offer::grpc(),
    )
    .await
    .accepted
    .expect("a client without a certificate");
    let info = tonic::transport::server::Connected::connect_info(&without);
    assert!(info.client.is_none(), "no certificate, no principal");

    let nameless = shared_port_takes(&addr, &mut server, client_leaf(&ca, &[]))
        .await
        .expect("a client whose optional certificate names no subject");
    let info = tonic::transport::server::Connected::connect_info(&nameless);
    assert!(info.client.is_none(), "no subject, no principal");

    let named = shared_port_takes(
        &addr,
        &mut server,
        client_leaf(&ca, &[(rcgen::DnType::CommonName, "app")]),
    )
    .await
    .expect("a client with a usable certificate");
    let info = tonic::transport::server::Connected::connect_info(&named);
    assert!(
        info.client.is_some(),
        "a usable certificate proves a principal"
    );
}

/// A port shared with clients that trusts `client_ca` for client
/// certificates, held by node `spiffe://td.test/a`, presenting a client
/// certificate from `client_ca` too.
async fn shared_port_trusting(node_ca: &Ca, client_ca: &Ca) -> (Incoming, String) {
    let a = node(node_ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, client_ca, client_ca);
    let (listener, addr) = bind().await;
    (
        incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming"),
        addr,
    )
}

/// Dial `addr` as a gRPC client presenting `identity` and return what the
/// shared port made of the connection, or `None` when it took none.
async fn shared_port_takes(
    addr: &str,
    server: &mut Incoming,
    identity: Credentials,
) -> Option<InboundStream> {
    dial(
        addr,
        server,
        "client.example",
        Some(identity),
        crate::peer::test_pki::Offer::grpc(),
    )
    .await
    .accepted
}

/// On one port the two profiles share nothing: a client, naming its server or
/// no name at all as an IP client does, is shown the client certificate; a
/// member dialing with the reserved peer name is shown its node identity and
/// accepted as that node. Client and node certificates come from different
/// CAs.
#[tokio::test]
async fn the_peer_name_selects_the_inter_node_profile_and_nothing_else_does() {
    let node_ca = ca();
    let clients_ca = ca();
    let a = node(&node_ca, "spiffe://td.test/a");
    let b = node(&node_ca, "spiffe://td.test/b");
    let (profile, client_leaf) = client_profile(&a, &clients_ca, &clients_ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    for name in ["client.example", "127.0.0.1"] {
        let reached = dial(
            &addr,
            &mut server,
            name,
            Some(leaf(&clients_ca, &["app.example"])),
            crate::peer::test_pki::Offer::grpc(),
        )
        .await;
        assert_eq!(
            reached.server_leaf.as_ref(),
            Some(&client_leaf),
            "{name}: the client certificate"
        );
        let accepted = reached.accepted.expect("a client");
        assert!(matches!(accepted, InboundStream::ClientTls(..)), "{name}");
    }

    let accepted = exchange(&b, sid("spiffe://td.test/a"), &addr, &mut server)
        .await
        .expect("b reaches a under the inter-node profile");
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    assert_eq!(
        info.node.expect("a node").identity().expect("current"),
        sid("spiffe://td.test/b")
    );
}

/// The reserved peer name only selects the inter-node profile: a client
/// naming it with a certificate the client profile would accept is refused
/// for having no node identity, not served as a client. The test client
/// accepts any server, so the refusal is the node admission's, not the
/// client's own check of the server.
#[tokio::test]
async fn the_peer_name_without_a_node_identity_is_refused_not_served_as_a_client() {
    let node_ca = ca();
    let clients_ca = ca();
    let a = node(&node_ca, "spiffe://td.test/a");
    let (profile, client_leaf) = client_profile(&a, &clients_ca, &clients_ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");

    let identity = leaf(&clients_ca, &["app.example"]);
    let control = dial(
        &addr,
        &mut server,
        "client.example",
        Some((identity.0.clone(), identity.1.clone_key())),
        crate::peer::test_pki::Offer::grpc(),
    )
    .await;
    assert!(
        control.accepted.is_some(),
        "the same client is accepted under the client profile"
    );
    let reached = dial(
        &addr,
        &mut server,
        PEER_SERVER_NAME,
        Some(identity),
        crate::peer::test_pki::Offer::grpc(),
    )
    .await;
    assert_ne!(
        reached.server_leaf.as_ref(),
        Some(&client_leaf),
        "the inter-node profile answered, not the client one"
    );
    assert!(reached.accepted.is_none(), "no node identity, no admission");
}

/// A client offering TLS 1.2 alone.
const TLS12_ONLY: &[&rustls::SupportedProtocolVersion] = &[&rustls::version::TLS12];

/// The client profile speaks TLS 1.3 only, which client connections require:
/// a client offering TLS 1.2 alone is refused, while the inter-node profile
/// keeps its own versions.
#[tokio::test]
async fn a_client_offering_only_tls_1_2_is_refused() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, &ca, &ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");
    let reached = dial(
        &addr,
        &mut server,
        "client.example",
        Some(leaf(&ca, &["app.example"])),
        crate::peer::test_pki::Offer {
            versions: TLS12_ONLY,
            alpn: vec![b"h2".to_vec()],
        },
    )
    .await;
    assert!(
        reached.accepted.is_none(),
        "TLS 1.2 is not a client version"
    );
}

/// gRPC rides HTTP/2, which TLS carries only once ALPN selected `h2`: a client
/// with a valid certificate that offers no ALPN is refused at the connection.
#[tokio::test]
async fn a_grpc_client_that_negotiates_no_h2_is_refused() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (profile, _) = client_profile(&a, &ca, &ca);
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), accepting(Some(profile))).expect("incoming");
    let reached = dial(
        &addr,
        &mut server,
        "client.example",
        Some(leaf(&ca, &["app.example"])),
        crate::peer::test_pki::Offer {
            versions: rustls::DEFAULT_VERSIONS,
            alpn: Vec::new(),
        },
    )
    .await;
    assert!(reached.accepted.is_none(), "no h2, no gRPC connection");
}

/// An application whose client certificate is an X.509-SVID of a trust
/// domain the node holds no bundle for is a client like any other: the
/// client verifier decides, and its connection carries no node identity.
#[tokio::test]
async fn a_workload_identity_of_another_trust_domain_is_a_client() {
    let node_ca = ca();
    let apps_ca = ca();
    let (mut server, addr) = shared_port_trusting(&node_ca, &apps_ca).await;
    let accepted = shared_port_takes(
        &addr,
        &mut server,
        leaf(&apps_ca, &["spiffe://apps.test/web"]),
    )
    .await
    .expect("the client verifier accepts the workload's certificate");
    let info = tonic::transport::server::Connected::connect_info(&accepted);
    assert!(info.node.is_none(), "a client, not a node");
}

/// A certificate naming an identity in the node's own trust domain is
/// judged as a node identity only, under that domain's bundle: one the
/// bundle does not verify is refused, though the client verifier would
/// accept its issuer.
#[tokio::test]
async fn an_identity_in_a_node_trust_domain_is_never_left_to_the_clients() {
    let node_ca = ca();
    let apps_ca = ca();
    let (mut server, addr) = shared_port_trusting(&node_ca, &apps_ca).await;
    let taken =
        shared_port_takes(&addr, &mut server, leaf(&apps_ca, &["spiffe://td.test/b"])).await;
    assert!(taken.is_none(), "a node identity the bundle refuses");
    let malformed =
        shared_port_takes(&addr, &mut server, leaf(&apps_ca, &["spiffe://TD.test/b"])).await;
    assert!(
        malformed.is_none(),
        "a SPIFFE ID that does not parse claims a node"
    );
}

/// A connection authenticated under trust that is then withdrawn stops
/// carrying traffic: its next read fails, and its identity no longer
/// resolves. A trust update the peer still verifies under leaves it be.
#[tokio::test]
async fn withdrawn_trust_ends_an_established_connection() {
    let a_ca = ca();
    let b_ca = ca();
    let both = || bundles(&[("a.test", &a_ca), ("b.test", &b_ca)]);
    let (a_chain, a_key) = leaf(&a_ca, &["spiffe://a.test/a"]);
    let (b_chain, b_key) = leaf(&b_ca, &["spiffe://b.test/b"]);
    let a = Arc::new(SecurityContext::new(provider(), a_chain, a_key, both()).expect("a"));
    let b = Arc::new(SecurityContext::new(provider(), b_chain, b_key, both()).expect("b"));
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    let mut accepted = exchange(&b, sid("spiffe://a.test/a"), &addr, &mut server)
        .await
        .expect("connected");
    let caller = tonic::transport::server::Connected::connect_info(&accepted)
        .node
        .expect("node");

    // Renewing trust b still verifies under changes nothing.
    a.update_trust(both()).expect("same trust");
    assert_eq!(
        caller.identity().expect("still b"),
        sid("spiffe://b.test/b")
    );

    a.update_trust(bundles(&[("a.test", &a_ca)]))
        .expect("a drops b.test");
    assert!(caller.identity().is_err(), "b.test is no longer trusted");
    let mut byte = [0u8; 1];
    let read = accepted.read(&mut byte).await;
    assert_eq!(
        read.expect_err("the connection is cut").kind(),
        io::ErrorKind::PermissionDenied
    );
}

/// A connection's peer stops being admitted the moment its certificate
/// expires, without any trust update.
#[tokio::test]
async fn an_expired_certificate_ends_an_established_connection() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let soon = SystemTime::now() + Duration::from_secs(2);
    let (chain, key) = leaf_until(&ca, &["spiffe://td.test/b"], Some(soon));
    let b =
        Arc::new(SecurityContext::new(provider(), chain, key, spiffe("td.test", &ca)).expect("b"));
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    let accepted = exchange(&b, sid("spiffe://td.test/a"), &addr, &mut server)
        .await
        .expect("connected");
    let caller = tonic::transport::server::Connected::connect_info(&accepted)
        .node
        .expect("node");
    assert!(caller.identity().is_ok());
    tokio::time::sleep(Duration::from_secs(3)).await;
    let error = caller.identity().expect_err("expired");
    assert!(error.to_string().contains("xpired"), "{error}");
}

/// A peer's standing lapses when its certificate does: right after the last
/// valid second of notAfter, not up to a second later because the moment it
/// was verified fell late in a second.
#[test]
fn a_standing_lapses_with_the_certificate_not_a_second_later() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let now = SystemTime::now();
    let whole = now.duration_since(UNIX_EPOCH).expect("clock").as_secs() + 3;
    let not_after = UNIX_EPOCH + Duration::from_secs(whole);
    let (chain, _) = leaf_until(&ca, &["spiffe://td.test/b"], Some(not_after));
    // Verify late in a second, where rounding to whole seconds errs most.
    let into_second = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .subsec_millis();
    if into_second < 900 {
        std::thread::sleep(Duration::from_millis(u64::from(900 - into_second)));
    }
    let peer = AuthenticatedPeer::establish(a, chain, PeerRole::Client).expect("valid");
    let until = peer.standing.load().until.expect("a deadline");
    // The certificate is invalid from the second after notAfter on
    // (RFC 5280 4.1.2.5).
    let invalid_from = UNIX_EPOCH + Duration::from_secs(whole + 1);
    let left = invalid_from
        .duration_since(SystemTime::now())
        .expect("still valid");
    let boundary = Instant::now() + left;
    assert!(
        until <= boundary + Duration::from_millis(50),
        "the standing outlives the certificate by {:?}",
        until - boundary
    );
}

/// One connection per peer identity: asking again reuses it, a peer found
/// at a new address gets a new one, and an address without a port is
/// refused before anything is dialed.
#[tokio::test]
async fn connections_are_kept_per_peer_identity() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let connections = PeerConnections::new(a);
    let b = PeerTarget {
        addr: "http://127.0.0.1:1".to_owned(),
        identity: sid("spiffe://td.test/b"),
    };
    connections.channel(&b).expect("b");
    connections.channel(&b).expect("b again");
    assert_eq!(connections.len(), 1);
    let moved = PeerTarget {
        addr: "127.0.0.1:2".to_owned(),
        ..b.clone()
    };
    connections.channel(&moved).expect("b moved");
    assert_eq!(connections.len(), 1, "still one peer");
    let c = PeerTarget {
        addr: "127.0.0.1:3".to_owned(),
        identity: sid("spiffe://td.test/c"),
    };
    connections.channel(&c).expect("c");
    assert_eq!(connections.len(), 2);
    let bare = PeerTarget {
        addr: "no-port".to_owned(),
        identity: sid("spiffe://td.test/d"),
    };
    assert!(matches!(
        connections.channel(&bare),
        Err(DialError::Address { .. })
    ));
}

/// A dial to a peer that takes the TCP connection and never answers the TLS
/// handshake fails at the configured connect bound, not the default one.
#[tokio::test]
async fn a_silent_peer_fails_the_dial_at_its_bound() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    // Bound but never accepted: the kernel completes TCP, nobody speaks TLS.
    let (_silent, addr) = bind().await;
    let connect = Duration::from_millis(300);
    let connections = PeerConnections::new(a).with_timeouts(PeerTimeouts {
        connect,
        ..PeerTimeouts::default()
    });
    let mut channel = connections
        .channel(&PeerTarget {
            addr: addr.clone(),
            identity: sid("spiffe://td.test/b"),
        })
        .expect("a channel");
    let started = Instant::now();
    // The channel is lazy: only a call makes it dial.
    let call = async {
        std::future::poll_fn(|cx| tonic::codegen::Service::poll_ready(&mut channel, cx)).await?;
        let request = http::Request::builder()
            .uri(format!("http://{addr}/test.Peer/Call"))
            .body(tonic::body::Body::empty())
            .expect("request");
        tonic::codegen::Service::call(&mut channel, request).await
    };
    let answered = tokio::time::timeout(Duration::from_secs(4), call)
        .await
        .expect("the dial ends before the default bound");
    assert!(answered.is_err(), "nobody answered the handshake");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "took {:?}",
        started.elapsed()
    );
}

/// A connection that opens a TLS handshake and stalls is dropped at the
/// listener's handshake bound, freeing what it held.
#[tokio::test]
async fn a_stalled_handshake_is_dropped_at_its_bound() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let (listener, addr) = bind().await;
    let accept = Accept {
        handshake_timeout: Duration::from_millis(300),
        ..node_only()
    };
    let _server = incoming(listener, Some(&a), accept).expect("incoming");
    let mut stalled = TcpStream::connect(&addr).await.expect("connect");
    // The first byte of a TLS handshake record, then nothing.
    stalled.write_all(&[22]).await.expect("write");
    let mut byte = [0u8; 1];
    let closed = tokio::time::timeout(Duration::from_secs(4), stalled.read(&mut byte))
        .await
        .expect("the listener gives up before the default bound");
    assert!(
        matches!(closed, Ok(0) | Err(_)),
        "the stalled connection is closed: {closed:?}"
    );
}

/// Node `from` dialed into `server` at `addr`, expecting the listener to be
/// `spiffe://td.test/a`, with one byte sent: the dialer's end and the
/// listener's, which has read the byte.
async fn node_pair(
    from: &Arc<SecurityContext>,
    addr: &str,
    server: &mut Incoming,
) -> (
    Guarded<tokio_rustls::client::TlsStream<TcpStream>>,
    InboundStream,
) {
    let config = Arc::new(
        from.client_config(sid("spiffe://td.test/a"))
            .expect("client"),
    );
    let mut dialer = connect_tls(Arc::clone(from), config, addr, Keepalive::default())
        .await
        .expect("dialed");
    dialer.write_all(&[7]).await.expect("write");
    dialer.flush().await.expect("flush");
    let mut accepted = tokio::time::timeout(Duration::from_secs(5), server.next())
        .await
        .expect("accepted in time")
        .expect("a connection")
        .expect("accepted");
    assert!(matches!(accepted, InboundStream::Node(..)));
    let mut byte = [0u8; 1];
    accepted.read_exact(&mut byte).await.expect("the byte");
    (dialer, accepted)
}

/// Whether `stream` is ended within 2 s: a read returns end of stream or an
/// error rather than waiting for data.
async fn ends<S: AsyncRead + Unpin>(stream: &mut S) -> bool {
    let mut byte = [0u8; 1];
    matches!(
        tokio::time::timeout(Duration::from_secs(2), stream.read(&mut byte)).await,
        Ok(Ok(0) | Err(_))
    )
}

/// Closing a listener's node connections ends an idle one: a read already
/// waiting on it returns, and the peer sees its connection end. Before, a
/// stopped member's peers held these open through the whole drain window.
#[tokio::test]
async fn closing_the_node_connections_ends_an_idle_one() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let b = node(&ca, "spiffe://td.test/b");
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    let (mut dialer, mut accepted) = node_pair(&b, &addr, &mut server).await;
    let waiting = tokio::spawn(async move { ends(&mut accepted).await });
    // The read is waiting before the close.
    tokio::time::sleep(Duration::from_millis(100)).await;
    server.node_connections().close();
    assert!(
        waiting.await.expect("the reader"),
        "the waiting read returns"
    );
    assert!(ends(&mut dialer).await, "the peer's end is closed");
}

/// Closing the node connections leaves a client's connection on the same
/// port to drain as the server drains it: it keeps carrying traffic both
/// ways.
#[tokio::test]
async fn closing_the_node_connections_leaves_clients_be() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let b = node(&ca, "spiffe://td.test/b");
    let (listener, addr) = bind().await;
    let shared = accepting(Some(ClientProfile::Plaintext));
    let mut server = incoming(listener, Some(&a), shared).expect("incoming");
    let mut client = TcpStream::connect(&addr).await.expect("connect");
    client.write_all(b"P").await.expect("write");
    let mut accepted_client = tokio::time::timeout(Duration::from_secs(5), server.next())
        .await
        .expect("accepted in time")
        .expect("a connection")
        .expect("accepted");
    assert!(matches!(accepted_client, InboundStream::ClientPlain(..)));
    let (_dialer, mut accepted_node) = node_pair(&b, &addr, &mut server).await;

    server.node_connections().close();
    assert!(ends(&mut accepted_node).await, "the node connection ends");
    let mut byte = [0u8; 1];
    accepted_client.read_exact(&mut byte).await.expect("read");
    assert_eq!(&byte, b"P");
    client
        .write_all(b"Q")
        .await
        .expect("the client still writes");
    accepted_client.read_exact(&mut byte).await.expect("read");
    assert_eq!(&byte, b"Q");
    accepted_client
        .write_all(b"R")
        .await
        .expect("the server still answers");
    accepted_client.flush().await.expect("flush");
    client.read_exact(&mut byte).await.expect("the answer");
    assert_eq!(&byte, b"R");
}

/// A node connection whose handshake completes after the node connections
/// were closed is closed too, and never handed to the server.
#[tokio::test]
async fn a_node_connection_after_the_close_is_not_served() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let b = node(&ca, "spiffe://td.test/b");
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    server.node_connections().close();

    let config = Arc::new(b.client_config(sid("spiffe://td.test/a")).expect("client"));
    // The dialer's side may finish its handshake before the listener's
    // closes the connection; either way it ends without being served.
    if let Ok(mut dialer) = connect_tls(Arc::clone(&b), config, &addr, Keepalive::default()).await {
        // A write may still land in the socket's buffer before the close.
        if dialer.write_all(&[7]).await.is_ok() {
            assert!(ends(&mut dialer).await, "the late connection is closed");
        }
    }
    let served = tokio::time::timeout(Duration::from_millis(500), server.next()).await;
    assert!(served.is_err(), "nothing reaches the server");
}

/// A dropped node connection gives up only its own place: a connection
/// still open beside it keeps carrying traffic, and the close still finds
/// and ends it.
#[tokio::test]
async fn a_dropped_node_connection_leaves_the_others_registered() {
    let ca = ca();
    let a = node(&ca, "spiffe://td.test/a");
    let b = node(&ca, "spiffe://td.test/b");
    let (listener, addr) = bind().await;
    let mut server = incoming(listener, Some(&a), node_only()).expect("incoming");
    let (_old_dialer, old) = node_pair(&b, &addr, &mut server).await;
    let (mut dialer, mut kept) = node_pair(&b, &addr, &mut server).await;
    drop(old);

    dialer.write_all(&[8]).await.expect("write");
    dialer.flush().await.expect("flush");
    let mut byte = [0u8; 1];
    kept.read_exact(&mut byte)
        .await
        .expect("the kept connection carries traffic");
    assert_eq!(byte, [8]);

    server.node_connections().close();
    assert!(ends(&mut kept).await, "the close ends the kept connection");
}

fn bundles(domains: &[(&str, &Ca)]) -> PeerProfile {
    PeerProfile::Spiffe {
        bundles: domains
            .iter()
            .map(|(d, ca)| {
                let anchors = TrustAnchors::from_der(std::slice::from_ref(&ca.der)).expect("a");
                ((*d).to_owned(), anchors)
            })
            .collect(),
    }
}

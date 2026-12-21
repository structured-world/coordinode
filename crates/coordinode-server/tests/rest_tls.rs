//! The REST port of a standalone server under the TLS configuration of its
//! gRPC port: the same server identity and the same client-certificate
//! policy, only transcoded HTTP on it, and every incomplete or unsupported
//! identity refused before the server binds or opens its store.

#![cfg(feature = "rest-proxy")]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use coordinode_test_fixtures::verified_tls_channel;
use coordinode_test_fixtures::web_pki::{WebPki, https, rsa_key};

/// The DNS name the server certificates are issued for.
const SERVER_NAME: &str = "localhost";
/// The namespace a fresh server opens with.
const NAMESPACE: &str = "default";

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(error) = self.0.kill() {
            eprintln!("stop test server: {error}");
        }
        if let Err(error) = self.0.wait() {
            eprintln!("reap test server: {error}");
        }
    }
}

struct Ports {
    grpc: u16,
    rest: u16,
    ops: u16,
}

impl Ports {
    /// The REST listener's address.
    fn rest_addr(&self) -> String {
        format!("127.0.0.1:{}", self.rest)
    }
}

fn command(data: &Path, ports: &Ports, extra: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_coordinode"));
    command
        .args(["serve", "--data"])
        .arg(data)
        .args(["--addr", &format!("127.0.0.1:{}", ports.grpc)])
        .args(["--rest-addr", &format!("127.0.0.1:{}", ports.rest)])
        .args(["--ops-addr", &format!("127.0.0.1:{}", ports.ops)])
        // A server names its client access before it starts; what these
        // tests check is the TLS of the ports, whichever access is chosen.
        .args(["--client-access", "trusted"])
        .args(extra);
    command
}

/// Start a server and wait until its ops port reports it ready.
fn start(data: &Path, ports: &Ports, extra: &[&str]) -> Server {
    let mut server = Server(
        command(data, ports, extra)
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("start the server"),
    );
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        assert!(
            server.0.try_wait().expect("poll the server").is_none(),
            "server exited before readiness"
        );
        if let Ok(response) = plain(ports.ops, "GET /ready HTTP/1.0\r\nHost: localhost\r\n\r\n")
            && response.starts_with("HTTP/1.")
            && response[9..].starts_with("200")
        {
            return server;
        }
        assert!(Instant::now() < deadline, "server did not become ready");
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Start a server that must refuse its configuration: returns what it wrote
/// to stderr once it has exited unsuccessfully. A server that becomes ready
/// instead accepted the configuration, and one that does neither within the
/// bound is a failure of its own; either way the child is stopped.
fn refused(data: &Path, ports: &Ports, extra: &[&str]) -> String {
    let mut server = Server(
        command(data, ports, extra)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start the server"),
    );
    // Drained aside so a server writing more than a pipe holds never blocks.
    let mut pipe = server.0.stderr.take().expect("the piped stderr");
    let stderr = std::thread::spawn(move || {
        let mut text = String::new();
        pipe.read_to_string(&mut text).map(|_| text)
    });
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = server.0.try_wait().expect("poll the server") {
            break status;
        }
        let ready = plain(ports.ops, "GET /ready HTTP/1.0\r\nHost: localhost\r\n\r\n").is_ok_and(
            |response| response.starts_with("HTTP/1.") && response[9..].starts_with("200"),
        );
        assert!(
            !ready,
            "the server became ready on a configuration it must refuse"
        );
        assert!(
            Instant::now() < deadline,
            "the server neither refused its configuration nor became ready"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert!(
        !status.success(),
        "the server exited successfully: {status}"
    );
    stderr
        .join()
        .expect("the stderr reader")
        .expect("read the server's stderr")
}

/// A plaintext HTTP exchange on `port`, read to its end.
fn plain(port: u16, request: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(request.as_bytes())?;
    let mut response = Vec::new();
    stream.take(64 * 1024).read_to_end(&mut response)?;
    Ok(String::from_utf8_lossy(&response).into_owned())
}

/// An HTTP/1.1 REST write of one `:RestTls` node with `value`, naming the
/// namespace.
fn write_request(value: u32) -> Vec<u8> {
    let body = format!(r#"{{"query":"CREATE (:RestTls {{value: {value}}})"}}"#);
    format!(
        "POST /v1/query/cypher HTTP/1.1\r\nHost: {SERVER_NAME}\r\nConnection: close\r\n\
         X-CoordiNode-Namespace: {NAMESPACE}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// Assert `answer` is a REST write that committed exactly one node.
fn assert_one_node_created(answer: &str) {
    assert!(
        answer.starts_with("HTTP/1.1 200"),
        "REST write failed: {answer}"
    );
    let (_, body) = answer.split_once("\r\n\r\n").expect("an HTTP body");
    let body: serde_json::Value = serde_json::from_str(body).expect("a JSON body");
    assert_eq!(body["stats"]["nodesCreated"], "1", "{body}");
}

/// The `value` of every `:RestTls` node, read over gRPC by a client that
/// verifies the server against `roots` and presents `identity`, if any.
fn stored_values(
    ports: &Ports,
    roots: &[coordinode_wire::tls::CertificateDer<'static>],
    identity: Option<coordinode_test_fixtures::pki::Credentials>,
) -> Vec<i64> {
    tokio::runtime::Runtime::new()
        .expect("a runtime")
        .block_on(async {
            use coordinode_server::proto::query::{
                ExecuteCypherRequest, cypher_service_client::CypherServiceClient,
            };
            let channel = verified_tls_channel(
                &format!("127.0.0.1:{}", ports.grpc),
                SERVER_NAME,
                roots,
                identity,
            );
            let mut call = tonic::Request::new(ExecuteCypherRequest {
                query: "MATCH (n:RestTls) RETURN n.value AS value ORDER BY value".into(),
                ..Default::default()
            });
            call.metadata_mut().insert(
                "x-coordinode-namespace",
                NAMESPACE.parse().expect("a value"),
            );
            let rows = CypherServiceClient::new(channel)
                .execute_cypher(call)
                .await
                .expect("a verified gRPC read")
                .into_inner()
                .rows;
            rows.iter()
                .map(|row| {
                    let value = row.values.first().and_then(|v| v.value.as_ref());
                    match value {
                        Some(
                            coordinode_server::proto::common::property_value::Value::IntValue(v),
                        ) => *v,
                        other => panic!("an integer value, got {other:?}"),
                    }
                })
                .collect()
        })
}

fn ports() -> Ports {
    let [grpc, rest, ops] = coordinode_test_fixtures::alloc_ports::<3>();
    Ports { grpc, rest, ops }
}

fn as_str(path: &Path) -> &str {
    path.to_str().expect("a UTF-8 path")
}

/// The REST port presents the server certificate the gRPC port presents, an
/// ECDSA leaf issued by an RSA authority, and serves an HTTP/1.1 client that
/// verifies it; it takes no plaintext and no client trusting another
/// authority or expecting another name. The write is then read over gRPC with
/// the same verification. Bug prevented: the REST port served plaintext (or
/// could not reach its own TLS-only gRPC port) while the server was
/// configured for TLS.
#[test]
fn rest_is_served_under_the_grpc_ports_tls_identity() {
    let dir = tempfile::tempdir().expect("a directory");
    let data = dir.path().join("data");
    let authority = WebPki::rsa();
    let (cert, key) = authority.write_server(dir.path(), "server", SERVER_NAME);
    let ports = ports();
    let _server = start(
        &data,
        &ports,
        &["--tls-cert", as_str(&cert), "--tls-key", as_str(&key)],
    );
    let roots = [authority.anchor()];
    let rest = ports.rest_addr();

    let answer =
        https(&rest, SERVER_NAME, &roots, None, &write_request(41)).expect("an HTTPS REST write");
    assert_one_node_created(&answer);

    let foreign = [WebPki::ecdsa().anchor()];
    coordinode_test_fixtures::web_pki::assert_refused(
        https(&rest, SERVER_NAME, &foreign, None, &write_request(1)),
        "a client trusting another authority",
    );
    let other_name = https(&rest, "other.invalid", &roots, None, &write_request(1))
        .expect_err("a client expecting another name reached the REST port");
    assert!(
        coordinode_test_fixtures::web_pki::is_name_mismatch(&other_name),
        "another name failed otherwise: {other_name}"
    );
    coordinode_test_fixtures::web_pki::assert_plain_http_refused(
        &rest,
        b"GET /v1/query/cypher HTTP/1.0\r\nHost: localhost\r\n\r\n",
    );

    assert_eq!(
        stored_values(&ports, &roots, None),
        vec![41],
        "gRPC sees the one REST write and nothing of the refused clients"
    );
}

/// With client certificates required, the REST port refuses a client without
/// one, with an expired one or with one from another authority, and serves a
/// client presenting a valid one, as the gRPC port does. Bug prevented: the
/// REST port served callers the gRPC port would refuse.
#[test]
fn rest_requires_the_client_certificate_the_grpc_port_requires() {
    let dir = tempfile::tempdir().expect("a directory");
    let data = dir.path().join("data");
    let servers = WebPki::rsa();
    let clients = WebPki::ecdsa();
    let (cert, key) = servers.write_server(dir.path(), "server", SERVER_NAME);
    let client_ca = clients.write_anchor(dir.path(), "clients");
    let ports = ports();
    let _server = start(
        &data,
        &ports,
        &[
            "--tls-cert",
            as_str(&cert),
            "--tls-key",
            as_str(&key),
            "--tls-ca",
            as_str(&client_ca),
            "--tls-require-client-auth",
        ],
    );
    let roots = [servers.anchor()];

    // Each refusal is the TLS layer's: no HTTP answer of any status.
    for (value, what, client) in [
        (1, "no certificate", None),
        (
            2,
            "an expired certificate",
            Some(clients.expired_client("client.invalid")),
        ),
        (
            3,
            "a certificate of another authority",
            Some(WebPki::ecdsa().client("client.invalid")),
        ),
    ] {
        let answer = https(
            &ports.rest_addr(),
            SERVER_NAME,
            &roots,
            client,
            &write_request(value),
        );
        coordinode_test_fixtures::web_pki::assert_refused(answer, what);
    }
    let valid = https(
        &ports.rest_addr(),
        SERVER_NAME,
        &roots,
        Some(clients.client("client.invalid")),
        &write_request(4),
    )
    .expect("a REST write with a client certificate");
    assert_one_node_created(&valid);
    assert_eq!(
        stored_values(&ports, &roots, Some(clients.client("client.invalid"))),
        vec![4],
        "only the write of the client with a valid certificate committed"
    );
}

/// Native gRPC on the REST port is refused: that port serves transcoded HTTP
/// only, and the gRPC port serves gRPC. Bug prevented: a proxy that hands
/// native gRPC to the services in process would open a second gRPC port.
#[test]
fn native_grpc_on_the_rest_port_is_refused() {
    let dir = tempfile::tempdir().expect("a directory");
    let ports = ports();
    let _server = start(&dir.path().join("data"), &ports, &[]);
    let status = tokio::runtime::Runtime::new()
        .expect("a runtime")
        .block_on(async {
            use coordinode_server::proto::query::{
                ExecuteCypherRequest, cypher_service_client::CypherServiceClient,
            };
            let mut client =
                CypherServiceClient::connect(format!("http://127.0.0.1:{}", ports.rest))
                    .await
                    .expect("a connection to the REST port");
            let mut call = tonic::Request::new(ExecuteCypherRequest {
                query: "RETURN 1".into(),
                ..Default::default()
            });
            call.metadata_mut().insert(
                "x-coordinode-namespace",
                NAMESPACE.parse().expect("a value"),
            );
            client
                .execute_cypher(call)
                .await
                .expect_err("native gRPC on the REST port was served")
        });
    assert_eq!(status.code(), tonic::Code::Unimplemented, "{status:?}");
    assert!(
        status.message().contains("gRPC port"),
        "the refusal names where gRPC is served: {status:?}"
    );
}

/// A certificate without its key, a key without its certificate, and client
/// certificates required with no server identity are refused before the
/// server opens its store. Bug prevented: the server ignored the half pair and
/// served plaintext while the operator configured TLS.
#[test]
fn an_incomplete_tls_identity_refuses_to_start() {
    let dir = tempfile::tempdir().expect("a directory");
    let authority = WebPki::rsa();
    let (cert, key) = authority.write_server(dir.path(), "server", SERVER_NAME);
    let client_ca = authority.write_anchor(dir.path(), "clients");
    for (name, extra) in [
        ("cert-only", vec!["--tls-cert", as_str(&cert)]),
        ("key-only", vec!["--tls-key", as_str(&key)]),
        (
            "mtls-without-identity",
            vec!["--tls-ca", as_str(&client_ca), "--tls-require-client-auth"],
        ),
    ] {
        let data = dir.path().join(name);
        let stderr = refused(&data, &ports(), &extra);
        assert!(
            stderr.contains("tls"),
            "{name}: the refusal names the TLS setting: {stderr}"
        );
        assert!(
            !data.exists()
                || std::fs::read_dir(&data)
                    .expect("read the data directory")
                    .next()
                    .is_none(),
            "{name}: the store was opened before the refusal"
        );
    }

    // A supported key that is not the certificate's: the provider's keys
    // cannot report their public half, so only a possession check tells; a
    // server that started with it would refuse every client handshake.
    let (_, foreign_key) = authority.write_server(dir.path(), "other", SERVER_NAME);
    let data = dir.path().join("mismatched");
    let stderr = refused(
        &data,
        &ports(),
        &[
            "--tls-cert",
            as_str(&cert),
            "--tls-key",
            as_str(&foreign_key),
        ],
    );
    assert!(
        stderr.contains("does not match its certificate"),
        "the refusal names the mismatched pair: {stderr}"
    );
    assert!(
        !data.exists()
            || std::fs::read_dir(&data)
                .expect("read the data directory")
                .next()
                .is_none(),
        "mismatched: the store was opened before the refusal"
    );
}

/// A local RSA identity, PKCS#1 or PKCS#8, is refused before the server opens
/// its store, with the identity-policy error; an ECDSA identity in the same
/// place starts. Bug prevented: an RSA private key reached the TLS stack,
/// where the provider would sign handshakes with it.
#[test]
fn an_rsa_tls_identity_refuses_to_start() {
    let dir = tempfile::tempdir().expect("a directory");
    let authority = WebPki::rsa();
    let (cert, _ecdsa_key) = authority.write_server(dir.path(), "server", SERVER_NAME);
    for (name, pem) in [
        ("pkcs1", rsa_key().pkcs1_pem()),
        ("pkcs8", rsa_key().pkcs8_pem()),
    ] {
        let key = dir.path().join(format!("{name}.key"));
        std::fs::write(&key, pem).expect("write the RSA key");
        let data = dir.path().join(name);
        let stderr = refused(
            &data,
            &ports(),
            &["--tls-cert", as_str(&cert), "--tls-key", as_str(&key)],
        );
        assert!(
            stderr.contains("unsupported local TLS identity"),
            "{name}: the refusal names the identity policy: {stderr}"
        );
        assert!(
            !data.exists()
                || std::fs::read_dir(&data)
                    .expect("read the data directory")
                    .next()
                    .is_none(),
            "{name}: the store was opened before the refusal"
        );
    }
}

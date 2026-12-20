//! An application client of a member's gRPC port over TLS, presenting a
//! certificate of its own when given one.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use rustls_pki_types::{CertificateDer, ServerName, UnixTime};

use crate::pki::Credentials;

/// The namespace a fresh server's store opens with.
pub const NAMESPACE: &str = "default";

/// The metadata key a client names its namespace under.
pub const NAMESPACE_HEADER: &str = "x-coordinode-namespace";

/// `message` as a call naming [`NAMESPACE`], as a client of tenant data names
/// the namespace it works in.
pub fn named<T>(message: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    request.metadata_mut().insert(
        NAMESPACE_HEADER,
        tonic::metadata::MetadataValue::from_static(NAMESPACE),
    );
    request
}

/// A channel to `authority` (`host:port`) over TLS, presenting `identity`
/// when given. The server is not verified: these clients test what the
/// server decides about them.
///
/// # Panics
///
/// The TLS configuration cannot be built or `authority` is not an address.
#[must_use]
pub fn tls_client_channel(
    authority: &str,
    identity: Option<Credentials>,
) -> tonic::transport::Channel {
    let provider = coordinode_wire::tls::rustcrypto_provider();
    let builder = rustls::ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .expect("protocol versions")
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyServer(provider)));
    let config = match identity {
        Some((chain, key)) => builder
            .with_client_auth_cert(chain, key)
            .expect("the client certificate"),
        None => builder.with_no_client_auth(),
    };
    lazy_channel(authority, config, "member.invalid")
}

/// A channel to `authority` over TLS that verifies the server: it must prove
/// `server_name` with a chain to one of `roots`. `identity` is the client
/// certificate presented, if any. On the pure-Rust provider the server ships
/// with.
///
/// # Panics
///
/// The TLS configuration cannot be built, a root is no trust anchor, or
/// `authority` is not an address.
#[must_use]
pub fn verified_tls_channel(
    authority: &str,
    server_name: &str,
    roots: &[CertificateDer<'static>],
    identity: Option<Credentials>,
) -> tonic::transport::Channel {
    let provider = coordinode_wire::tls::rustcrypto_provider();
    let mut store = rustls::RootCertStore::empty();
    for root in roots {
        store.add(root.clone()).expect("a trust anchor");
    }
    let verifier = rustls::client::WebPkiServerVerifier::builder_with_provider(
        Arc::new(store),
        Arc::clone(&provider),
    )
    .build()
    .expect("the server verifier");
    let builder = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("protocol versions")
        .with_webpki_verifier(verifier);
    let config = match identity {
        Some((chain, key)) => builder
            .with_client_auth_cert(chain, key)
            .expect("the client certificate"),
        None => builder.with_no_client_auth(),
    };
    lazy_channel(authority, config, server_name)
}

fn lazy_channel(
    authority: &str,
    mut config: rustls::ClientConfig,
    server_name: &str,
) -> tonic::transport::Channel {
    config.alpn_protocols = vec![b"h2".to_vec()];
    tonic::transport::Endpoint::from_shared(format!("http://{authority}"))
        .expect("an address")
        .connect_with_connector_lazy(Connector {
            config: Arc::new(config),
            authority: authority.to_owned(),
            server_name: ServerName::try_from(server_name.to_owned()).expect("a server name"),
        })
}

/// Dials the server: TCP, then TLS.
#[derive(Clone)]
struct Connector {
    config: Arc<rustls::ClientConfig>,
    authority: String,
    server_name: ServerName<'static>,
}

type Connection = hyper_util::rt::TokioIo<tokio_rustls::client::TlsStream<tokio::net::TcpStream>>;

impl tower_service::Service<tonic::transport::Uri> for Connector {
    type Response = Connection;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = io::Result<Connection>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _uri: tonic::transport::Uri) -> Self::Future {
        let this = self.clone();
        Box::pin(async move {
            let tcp = tokio::net::TcpStream::connect(&this.authority).await?;
            let tls = tokio_rustls::TlsConnector::from(this.config)
                .connect(this.server_name, tcp)
                .await?;
            Ok(hyper_util::rt::TokioIo::new(tls))
        })
    }
}

/// Accepts whatever certificate the server presents, checking only that it
/// signed the handshake with it.
#[derive(Debug)]
struct AnyServer(Arc<rustls::crypto::CryptoProvider>);

impl rustls::client::danger::ServerCertVerifier for AnyServer {
    fn verify_server_cert(
        &self,
        _: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

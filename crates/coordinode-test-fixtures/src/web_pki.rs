//! Client-facing TLS for tests of a server's public ports: a certificate
//! authority issuing server and client certificates for DNS names, a real RSA
//! private key a local identity must refuse, and an HTTPS client that verifies
//! the server it reaches.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use rcgen::{
    BasicConstraints, CertificateParams, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    KeyUsagePurpose,
};
use rsa::pkcs1::EncodeRsaPrivateKey;
use rsa::pkcs8::{EncodePrivateKey, LineEnding};
use rustls_pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName};

use crate::pki::Credentials;

/// A trust anchor a verifying client trusts: an authority's certificate.
pub type Anchor = CertificateDer<'static>;

/// An RSA-2048 private key in both encodings a PEM file carries it in.
pub struct RsaKey {
    pkcs8: Vec<u8>,
    pkcs8_pem: String,
    pkcs1_pem: String,
}

impl RsaKey {
    /// The key as a PKCS#8 `PRIVATE KEY` PEM.
    #[must_use]
    pub fn pkcs8_pem(&self) -> &str {
        &self.pkcs8_pem
    }

    /// The key as a PKCS#1 `RSA PRIVATE KEY` PEM.
    #[must_use]
    pub fn pkcs1_pem(&self) -> &str {
        &self.pkcs1_pem
    }
}

/// One RSA key per test process: generating one takes long enough that every
/// test needing it shares it.
///
/// # Panics
///
/// The system has no randomness or the key cannot be encoded.
#[must_use]
pub fn rsa_key() -> &'static RsaKey {
    static KEY: OnceLock<RsaKey> = OnceLock::new();
    KEY.get_or_init(|| {
        let key = rsa::RsaPrivateKey::new(&mut getrandom::SysRng, 2048).expect("an RSA key");
        RsaKey {
            pkcs8: key.to_pkcs8_der().expect("PKCS#8").as_bytes().to_vec(),
            pkcs8_pem: key
                .to_pkcs8_pem(LineEnding::LF)
                .expect("PKCS#8 PEM")
                .to_string(),
            pkcs1_pem: key
                .to_pkcs1_pem(LineEnding::LF)
                .expect("PKCS#1 PEM")
                .to_string(),
        }
    })
}

/// A certificate authority issuing ECDSA certificates for DNS names, its own
/// key RSA or ECDSA.
pub struct WebPki {
    issuer: Issuer<'static, KeyPair>,
    anchor: CertificateDer<'static>,
    anchor_pem: String,
}

impl WebPki {
    /// An authority whose own key is [`rsa_key`]: it signs with RSA, the
    /// certificates it issues carry ECDSA keys.
    ///
    /// # Panics
    ///
    /// The authority cannot be generated.
    #[must_use]
    pub fn rsa() -> Self {
        let der = PrivatePkcs8KeyDer::from(rsa_key().pkcs8.clone());
        let key = KeyPair::from_pkcs8_der_and_sign_algo(&der, &rcgen::PKCS_RSA_SHA256)
            .expect("the RSA authority key");
        Self::with_key(key)
    }

    /// An authority with an ECDSA key of its own.
    ///
    /// # Panics
    ///
    /// The authority cannot be generated.
    #[must_use]
    pub fn ecdsa() -> Self {
        Self::with_key(KeyPair::generate().expect("the authority key"))
    }

    fn with_key(key: KeyPair) -> Self {
        let mut params = CertificateParams::new(Vec::<String>::new()).expect("authority params");
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let ca = params.self_signed(&key).expect("the authority certificate");
        Self {
            anchor: ca.der().clone(),
            anchor_pem: ca.pem(),
            issuer: Issuer::new(params, key),
        }
    }

    /// The authority's certificate, the trust anchor a client verifies with.
    #[must_use]
    pub fn anchor(&self) -> CertificateDer<'static> {
        self.anchor.clone()
    }

    /// Write the authority's certificate as a PEM bundle `dir/<name>.crt`.
    ///
    /// # Panics
    ///
    /// The file cannot be written.
    #[must_use]
    pub fn write_anchor(&self, dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(format!("{name}.crt"));
        std::fs::write(&path, &self.anchor_pem).expect("write the trust anchor");
        path
    }

    /// Issue a server certificate for `dns` and write it with its key as
    /// `dir/<name>.crt` and `dir/<name>.key`; returns both paths.
    ///
    /// # Panics
    ///
    /// The certificate cannot be issued or the files cannot be written.
    #[must_use]
    pub fn write_server(&self, dir: &Path, name: &str, dns: &str) -> (PathBuf, PathBuf) {
        let (cert, key) = self.issue(dns, ExtendedKeyUsagePurpose::ServerAuth, None);
        let cert_path = dir.join(format!("{name}.crt"));
        let key_path = dir.join(format!("{name}.key"));
        std::fs::write(&cert_path, cert.pem()).expect("write the certificate");
        std::fs::write(&key_path, key.serialize_pem()).expect("write the key");
        (cert_path, key_path)
    }

    /// A client certificate for `dns` and its key.
    ///
    /// # Panics
    ///
    /// The certificate cannot be issued.
    #[must_use]
    pub fn client(&self, dns: &str) -> Credentials {
        let (cert, key) = self.issue(dns, ExtendedKeyUsagePurpose::ClientAuth, None);
        (
            vec![cert.der().clone()],
            PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
        )
    }

    /// A client certificate for `dns` whose validity ended a day ago.
    ///
    /// # Panics
    ///
    /// The certificate cannot be issued.
    #[must_use]
    pub fn expired_client(&self, dns: &str) -> Credentials {
        let ended = SystemTime::now() - Duration::from_secs(24 * 3600);
        let (cert, key) = self.issue(dns, ExtendedKeyUsagePurpose::ClientAuth, Some(ended));
        (
            vec![cert.der().clone()],
            PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
        )
    }

    fn issue(
        &self,
        dns: &str,
        usage: ExtendedKeyUsagePurpose,
        not_after: Option<SystemTime>,
    ) -> (rcgen::Certificate, KeyPair) {
        let key = KeyPair::generate().expect("the leaf key");
        let mut params = CertificateParams::new(vec![dns.to_owned()]).expect("leaf params");
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![usage];
        if let Some(not_after) = not_after {
            params.not_before = (not_after - Duration::from_secs(24 * 3600)).into();
            params.not_after = not_after.into();
        }
        let cert = params
            .signed_by(&key, &self.issuer)
            .expect("the leaf certificate");
        (cert, key)
    }
}

/// Send `request` over TLS to `addr` (`host:port`) as HTTP/1.1 and read the
/// answer to its end. The server must prove `server_name` with a chain to one
/// of `roots`; `client` is the certificate presented, if any. The client runs
/// on the pure-Rust provider the server ships with.
///
/// # Errors
///
/// The connection, the handshake or the exchange failed; a server that
/// refuses the client certificate fails it at the first read.
pub fn https(
    addr: &str,
    server_name: &str,
    roots: &[Anchor],
    client: Option<Credentials>,
    request: &[u8],
) -> io::Result<String> {
    let other = |e: &dyn std::fmt::Display| io::Error::other(e.to_string());
    let provider = coordinode_wire::tls::rustcrypto_provider();
    let mut store = rustls::RootCertStore::empty();
    for root in roots {
        store.add(root.clone()).map_err(|e| other(&e))?;
    }
    let verifier = rustls::client::WebPkiServerVerifier::builder_with_provider(
        Arc::new(store),
        Arc::clone(&provider),
    )
    .build()
    .map_err(|e| other(&e))?;
    let builder = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| other(&e))?
        .with_webpki_verifier(verifier);
    let mut config = match client {
        Some((chain, key)) => builder
            .with_client_auth_cert(chain, key)
            .map_err(|e| other(&e))?,
        None => builder.with_no_client_auth(),
    };
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    let name = ServerName::try_from(server_name.to_owned()).map_err(|e| other(&e))?;
    let connection =
        rustls::ClientConnection::new(Arc::new(config), name).map_err(|e| other(&e))?;
    let tcp = TcpStream::connect(addr)?;
    tcp.set_read_timeout(Some(Duration::from_secs(10)))?;
    tcp.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut tls = rustls::StreamOwned::new(connection, tcp);
    tls.write_all(request)?;
    let mut answer = Vec::new();
    match tls.read_to_end(&mut answer) {
        Ok(_) => {}
        // A server may close without close_notify after its answer; only an
        // answer complete by its own framing counts then.
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof && complete(&answer) => {}
        Err(e) => return Err(e),
    }
    String::from_utf8(answer).map_err(|e| other(&e))
}

/// Whether `error`, from [`https`], is the client's refusal of a server
/// certificate that does not carry the name it expected, rather than a
/// timeout, a reset or another refusal.
#[must_use]
pub fn is_name_mismatch(error: &io::Error) -> bool {
    matches!(
        error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<rustls::Error>()),
        Some(rustls::Error::InvalidCertificate(
            rustls::CertificateError::NotValidForName
                | rustls::CertificateError::NotValidForNameContext { .. }
        ))
    )
}

/// Whether `error` is a timeout: a peer that neither answered nor refused.
fn timed_out(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    )
}

/// Assert that `result`, from [`https`], is a refusal the server or the client
/// observed (an alert, a reset, a close, a verification failure), never an
/// answer and never a timeout, which would hide a server that hung.
///
/// # Panics
///
/// `result` is an answer or a timeout.
pub fn assert_refused(result: io::Result<String>, what: &str) {
    match result {
        Ok(answer) => panic!("{what}: got an answer: {answer}"),
        Err(error) if timed_out(&error) => panic!("{what}: timed out instead of a refusal"),
        Err(_) => {}
    }
}

/// Assert that the port at `addr` (`host:port`) refuses `request` sent in
/// plain text: it answers with no HTTP at all, closing, resetting or sending a
/// TLS alert, within the read bound. A timeout fails, as does an HTTP answer.
///
/// # Panics
///
/// The port answered HTTP, timed out, or could not be reached.
pub fn assert_plain_http_refused(addr: &str, request: &[u8]) {
    let mut tcp = TcpStream::connect(addr).expect("connect");
    tcp.set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    tcp.write_all(request).expect("send");
    let mut answer = Vec::new();
    match tcp.read_to_end(&mut answer) {
        Ok(_) => {}
        Err(error) if timed_out(&error) => panic!("plain HTTP timed out instead of a refusal"),
        // A reset after the server gave up on the bytes.
        Err(_) => {}
    }
    assert!(
        !answer.starts_with(b"HTTP/"),
        "the port answered plain HTTP: {}",
        String::from_utf8_lossy(&answer)
    );
}

/// Whether `answer` is a whole HTTP/1.1 response: its headers ended and its
/// body as long as `Content-Length` says, or a chunked body ended by its last
/// chunk (RFC 9112 sections 6.3 and 7.1).
fn complete(answer: &[u8]) -> bool {
    let Some(end) = answer.windows(4).position(|w| w == b"\r\n\r\n") else {
        return false;
    };
    let head = String::from_utf8_lossy(&answer[..end]).to_ascii_lowercase();
    let body = &answer[end + 4..];
    for line in head.lines() {
        if let Some(length) = line.strip_prefix("content-length:") {
            return length.trim().parse::<usize>() == Ok(body.len());
        }
        if line.starts_with("transfer-encoding:") && line.contains("chunked") {
            return body.ends_with(b"0\r\n\r\n");
        }
    }
    false
}

#[cfg(test)]
mod tests;

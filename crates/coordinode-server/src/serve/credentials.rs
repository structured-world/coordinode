//! What the server proves itself with: the client certificate its ports show
//! clients, and the node identity it shows its peers.

use std::sync::Arc;

use coordinode_wire::peer::{ClientCertificatePolicy, ClientTls};
use coordinode_wire::tls::{ClientCredentials, load_certs, load_private_key};
use tracing::info;

use crate::config::ServerConfig;
use crate::config::server::NodeIdentitySettings;
use crate::node_identity::NodeIdentity;
use crate::ops::ReloadHook;

/// The node identity of a node with peers (`clustered`).
///
/// Such a node authenticates every inter-node call under its node identity;
/// there is no plaintext peer channel to fall back to. The node identity
/// serves its peers only: clients see the client certificate, never the
/// node's.
///
/// # Errors
///
/// A node with peers names no identity, or the files it names make none.
pub(super) fn node_identity(
    clustered: bool,
    settings: Option<NodeIdentitySettings>,
) -> Result<Option<Arc<NodeIdentity>>, String> {
    match (clustered, settings) {
        (true, None) => Err(
            "a node with peers needs node_identity: the certificate, key and \
             trust bundles it proves itself to its peers with"
                .to_owned(),
        ),
        (true, Some(settings)) => NodeIdentity::load(settings)
            .map(|identity| Some(Arc::new(identity)))
            .map_err(|e| format!("node_identity: {e}")),
        (false, Some(_)) => {
            // Logging has not started yet; this line must not be lost.
            eprintln!("warning: node_identity is configured without peers and is not used");
            Ok(None)
        }
        (false, None) => Ok(None),
    }
}

/// The client profile (`tls_cert`/`tls_key`, `tls_ca`,
/// `tls_require_client_auth`), on a standalone server and on a node with
/// peers alike, built whole before anything binds, opens or joins: a half
/// pair, an unsupported key, a key that is not the certificate's or an
/// unusable CA never leaves a server serving plaintext or announcing itself
/// ready. Client certificates are verified within a client TLS connection,
/// which needs the client profile's own certificate; the node identity never
/// stands in for it.
///
/// # Errors
///
/// The settings are incomplete, or the files they name make no profile.
pub(super) fn client_tls(
    cfg: &ServerConfig,
    node: Option<&NodeIdentity>,
) -> Result<Option<ClientTls>, String> {
    let ca = cfg.tls_ca.as_deref();
    match (cfg.tls_cert.as_deref(), cfg.tls_key.as_deref()) {
        (None, None) if cfg.tls_require_client_auth || ca.is_some() => Err(
            "tls_ca and tls_require_client_auth need the server's tls_cert and tls_key: \
             clients connect over TLS only under that certificate"
                .to_owned(),
        ),
        (None, None) => Ok(None),
        (Some(cert), Some(key)) => {
            load_client_tls((cert, key), ca, cfg.tls_require_client_auth, node).map(Some)
        }
        (Some(_), None) => Err("tls_cert is set without tls_key: set both, or neither".to_owned()),
        (None, Some(_)) => Err("tls_key is set without tls_cert: set both, or neither".to_owned()),
    }
}

/// Read and admit the certificate and key `(cert, key)` and, when given, the
/// client CA at `ca` (mandatory client certificates with
/// `require_client_auth`). On a node with peers, a certificate claiming a node
/// identity under `node`'s trust is refused as a client certificate.
fn load_client_tls(
    (cert, key): (&str, &str),
    ca: Option<&str>,
    require_client_auth: bool,
    node: Option<&NodeIdentity>,
) -> Result<ClientTls, String> {
    let cert_pem = std::fs::read(cert).map_err(|e| format!("read tls_cert {cert}: {e}"))?;
    let key_pem = std::fs::read(key).map_err(|e| format!("read tls_key {key}: {e}"))?;
    let chain = load_certs(&cert_pem).map_err(|e| format!("tls_cert {cert}: {e}"))?;
    let parsed = load_private_key(&key_pem).map_err(|e| format!("tls_key {key}: {e}"))?;
    let credentials = ClientCredentials::new(chain, parsed)
        .map_err(|e| format!("tls_cert {cert} / tls_key {key}: {e}"))?;
    let policy = match ca {
        Some(path) => {
            let pem = std::fs::read(path).map_err(|e| format!("read tls_ca {path}: {e}"))?;
            let roots = load_certs(&pem).map_err(|e| format!("tls_ca {path}: {e}"))?;
            if require_client_auth {
                ClientCertificatePolicy::Required(roots)
            } else {
                ClientCertificatePolicy::Optional(roots)
            }
        }
        None => ClientCertificatePolicy::NotVerified,
    };
    ClientTls::new(&credentials, policy, node.map(|node| node.context())).map_err(|e| match ca {
        Some(path) => format!("tls_ca {path}: {e}"),
        None => format!("client TLS: {e}"),
    })
}

/// Reading the node's files again, on `POST /reload` and on SIGHUP: a renewed
/// certificate or changed trust bundles take effect without a restart, and a
/// set that does not validate leaves the last in force.
pub(super) fn reload_hook(identity: Arc<NodeIdentity>) -> ReloadHook {
    Arc::new(move || {
        let outcome = identity.reload();
        match &outcome {
            Ok(()) => info!("node credentials and trust reloaded"),
            Err(e) => tracing::error!(
                %e,
                "node credentials and trust not reloaded; the last valid ones stay"
            ),
        }
        outcome
    })
}

/// Run `reload` on every SIGHUP.
///
/// # Errors
///
/// The handler cannot be installed.
#[cfg(unix)]
pub(super) fn reload_on_hangup(reload: ReloadHook) -> Result<(), String> {
    let mut hangup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
        .map_err(|e| format!("failed to install SIGHUP handler: {e}"))?;
    tokio::spawn(async move {
        while hangup.recv().await.is_some() {
            let reload = Arc::clone(&reload);
            // Whether the files were taken is logged by the hook.
            if let Err(e) = tokio::task::spawn_blocking(move || reload()).await {
                tracing::error!(%e, "the credential reload task failed");
            }
        }
    });
    Ok(())
}

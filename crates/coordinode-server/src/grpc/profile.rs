//! Services follow the TLS profile a connection was admitted under.
//!
//! A connection admitted as a node reaches only the inter-node methods this
//! member serves and a member's forwarded self-decommission, which the
//! cluster service admits through the peer admission; every other path,
//! a client service's or one this member does not know, is refused to it. A
//! client's TLS connection hands its verified certificates to the services,
//! where `Request::peer_certs` reads them.

use std::sync::Arc;
use std::task::{Context, Poll};

use coordinode_wire::peer::PeerConnectInfo;
use futures_util::future::{Either, Ready, ready};
use tower::{Layer, Service};

/// The one client method a node connection may call: a member forwarding the
/// decommission of itself to the new leader.
pub const FORWARDED_DECOMMISSION: &str = "/coordinode.v1.admin.ClusterService/DecommissionNode";

/// Admits node connections to `node_methods` only and hands a client's
/// verified certificates to the services.
#[derive(Clone)]
pub struct ConnectionProfileLayer {
    node_methods: Arc<rustc_hash::FxHashSet<Box<str>>>,
}

impl ConnectionProfileLayer {
    /// A layer admitting node connections to the inter-node methods
    /// `node_methods` (`/package.Service/Method` paths) this member serves,
    /// and to [`FORWARDED_DECOMMISSION`].
    pub fn new<I>(node_methods: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Box<str>>,
    {
        let mut methods: rustc_hash::FxHashSet<Box<str>> =
            node_methods.into_iter().map(Into::into).collect();
        methods.insert(FORWARDED_DECOMMISSION.into());
        Self {
            node_methods: Arc::new(methods),
        }
    }
}

impl<S> Layer<S> for ConnectionProfileLayer {
    type Service = ConnectionProfileService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        ConnectionProfileService {
            inner,
            node_methods: Arc::clone(&self.node_methods),
        }
    }
}

/// Service wrapper produced by [`ConnectionProfileLayer`].
#[derive(Clone)]
pub struct ConnectionProfileService<S> {
    inner: S,
    node_methods: Arc<rustc_hash::FxHashSet<Box<str>>>,
}

impl<S, ReqBody, ResBody> Service<http::Request<ReqBody>> for ConnectionProfileService<S>
where
    S: Service<http::Request<ReqBody>, Response = http::Response<ResBody>>,
    ResBody: Default,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Either<Ready<Result<S::Response, S::Error>>, S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<ReqBody>) -> Self::Future {
        // Only a connection the listener admitted carries this; a plain
        // client on a standalone server has none and is a client.
        if let Some(info) = request.extensions_mut().get_mut::<PeerConnectInfo>() {
            if info.node.is_some() {
                // The path is looked up for node connections only.
                if !self.node_methods.contains(request.uri().path()) {
                    return Either::Left(ready(Ok(tonic::Status::permission_denied(
                        "a node connection reaches the inter-node services only",
                    )
                    .into_http())));
                }
            } else if let Some(tls) = info.client_tls.take() {
                // The request's own copy of the connection's information:
                // moved, not cloned, to where `Request::peer_certs` reads it.
                request.extensions_mut().insert(tls);
            }
        }
        Either::Right(self.inner.call(request))
    }
}

#[cfg(test)]
mod tests;

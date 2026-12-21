//! The REST port's view of the gRPC services: transcoded calls only, run in
//! process under the limits the gRPC port applies to them.

use std::task::{Context, Poll};

use futures_util::future::{Either, Ready, ready};
use tower::Service;

/// Serves only calls the transcoder made from an HTTP request; native gRPC
/// or gRPC-Web sent to the REST port gets UNIMPLEMENTED. The REST port serves
/// transcoded HTTP and the gRPC port serves gRPC, so the in-process services
/// never become a second gRPC port. The marker tells a transcoded call from
/// a native one; it proves nothing about the caller.
#[derive(Clone)]
pub(super) struct TranscodedOnly<S> {
    inner: S,
}

impl<S> TranscodedOnly<S> {
    pub(super) fn new(inner: S) -> Self {
        Self { inner }
    }
}

impl<S, B> Service<http::Request<B>> for TranscodedOnly<S>
where
    S: Service<http::Request<B>, Response = http::Response<tonic::body::Body>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Either<S::Future, Ready<Result<S::Response, S::Error>>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        if request
            .extensions()
            .get::<structured_proxy::ReceivedRequest>()
            .is_some()
        {
            return Either::Left(self.inner.call(request));
        }
        Either::Right(ready(Ok(tonic::Status::unimplemented(
            "native gRPC is served on the gRPC port, not the REST port",
        )
        .into_http())))
    }
}

/// What the REST port serves with, gathered while the server starts.
pub(super) struct RestPort {
    /// The port, already bound.
    pub(super) listener: tokio::net::TcpListener,
    /// The transcoder, configured.
    pub(super) proxy: structured_proxy::ProxyServer,
    /// The services the gRPC port serves.
    pub(super) routes: tonic::service::Routes,
    /// The node's response headers and metrics, as on the gRPC port.
    pub(super) node_info: crate::grpc::NodeInfoLayer,
    /// The gRPC port's request timeout.
    pub(super) request_timeout_secs: Option<u64>,
    /// The gRPC port's cap on calls in flight.
    pub(super) max_connections: Option<usize>,
    /// The client profile's configuration for HTTP; plain HTTP without one.
    pub(super) tls: Option<coordinode_wire::tls::ServerConfig>,
    /// Set when the server stops; the drain window counts from it.
    pub(super) stopping: tokio::sync::watch::Receiver<bool>,
    /// The drain window.
    pub(super) grace: std::time::Duration,
}

impl RestPort {
    /// Build the port's service and start serving it on a task of its own.
    /// The layers are built in this frame, which ends when the start goes on,
    /// and the serving future is built in the task, on the stack of the
    /// thread that runs it: none of it widens the frame of the start, whose
    /// thread may have a small stack.
    ///
    /// # Errors
    ///
    /// The transcoder cannot serve these services; nothing was started.
    #[inline(never)]
    pub(super) fn spawn(self) -> Result<tokio::task::JoinHandle<Result<(), String>>, String> {
        // Outermost first: the gate, the timeout's status, the optional
        // timeout over services whose error is already boxed, the optional
        // cap on calls in flight (shared by every REST call, as one channel
        // to the gRPC port shared it), the node layer, the services.
        let upstream = tower::ServiceBuilder::new()
            .layer_fn(TranscodedOnly::new)
            .map_err(timeout_status as fn(tower::BoxError) -> tower::BoxError)
            .option_layer(self.request_timeout_secs.map(|secs| {
                tower::timeout::TimeoutLayer::new(std::time::Duration::from_secs(secs))
            }))
            .map_err(never as fn(std::convert::Infallible) -> tower::BoxError)
            .option_layer(
                self.max_connections
                    .map(tower::limit::ConcurrencyLimitLayer::new),
            )
            .layer(self.node_info)
            .service(self.routes.prepare());
        tracing::info!(tls = self.tls.is_some(), "REST port serving");
        // The drain is the window below, counted from the stop.
        let mut options = structured_proxy::ServeOptions::new().drain_timeout(None);
        if let Some(config) = self.tls {
            options = options.tls(config);
        }
        let service = self
            .proxy
            .service(upstream)
            .map_err(|e| format!("REST proxy: {e}"))?;
        let (listener, stopping, grace) = (self.listener, self.stopping, self.grace);
        Ok(tokio::spawn(async move {
            let mut stop = stopping.clone();
            let stopped = async move {
                if stop.wait_for(|stopping| *stopping).await.is_err() {
                    tracing::debug!("the stop's sender is gone; the REST port stops");
                }
            };
            super::drain_within(
                structured_proxy::serve_with_shutdown(listener, service, options, stopped),
                stopping,
                grace,
            )
            .await
            .map_err(|e| e.to_string())
        }))
    }
}

/// The services never fail as a service; their error type joins the boxed
/// one of the layers around them.
pub(super) fn never(never: std::convert::Infallible) -> tower::BoxError {
    match never {}
}

/// A call that outlived the request timeout ends as the gRPC port's own
/// server ends it: CANCELLED, "Timeout expired".
pub(super) fn timeout_status(error: tower::BoxError) -> tower::BoxError {
    if error.is::<tower::timeout::error::Elapsed>() {
        Box::new(tonic::Status::cancelled("Timeout expired"))
    } else {
        error
    }
}

#[cfg(test)]
mod tests;

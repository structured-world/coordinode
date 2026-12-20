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

//! gRPC server middleware and utilities (:7080).
//!
//! # NodeInfoLayer
//!
//! `NodeInfoLayer` is a tower `Layer` that injects CoordiNode node-identity
//! headers into every gRPC response. It sits between the tonic transport and
//! the gRPC service implementations.
//!
//! ## CE headers (injected on every response)
//!
//! | Header | CE value | Notes |
//! |--------|----------|-------|
//! | `x-coordinode-node` | node_id (decimal) | Always set |
//! | `x-coordinode-hops` | `0` or `1` | `1` when the node forwarded the request to the leader |
//! | `x-coordinode-load` | `0` | No load tracking |
//! | `x-coordinode-leader` | leader's node id, or `none` | Only from a member that does not lead |
//!
//! The leader is named by id only: the address members reach each other at is
//! internal and is not disclosed to clients.
//!
//! EE header `x-coordinode-shard-hint` is **not** added by CE code.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use tower::{Layer, Service};

// ── Constants ──────────────────────────────────────────────────────────────────

const HEADER_NODE: &str = "x-coordinode-node";
const HEADER_HOPS: &str = "x-coordinode-hops";
const HEADER_LOAD: &str = "x-coordinode-load";
const HEADER_LEADER: &str = "x-coordinode-leader";
/// The call's interval in this layer, in microseconds (diagnostic builds).
#[cfg(feature = "stage-timing")]
const HEADER_SERVER_US: &str = "x-coordinode-server-us";

/// Who leads the group, as a member sees it when it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leadership {
    /// This member leads.
    Here,
    /// Another member leads: its node id.
    Elsewhere(u64),
    /// No leader is known: an election is under way.
    Unknown,
}

/// Reads who leads at the moment a response is sent.
pub type LeadershipSource = Arc<dyn Fn() -> Leadership + Send + Sync>;

// ── NodeInfoLayer ──────────────────────────────────────────────────────────────

/// Tower layer that injects CoordiNode node-identity into every gRPC response.
///
/// Apply once at the `Server::builder()` level:
///
/// ```rust,ignore
/// Server::builder()
///     .layer(NodeInfoLayer::new(node_id))
///     .add_service(cypher_svc)
///     .serve_with_shutdown(addr, shutdown)
///     .await?;
/// ```
#[derive(Clone)]
pub struct NodeInfoLayer {
    node: http::HeaderValue,
    leadership: Option<LeadershipSource>,
    methods: Arc<MethodMetrics>,
}

impl NodeInfoLayer {
    /// Create a layer that tags every response with `node_id`.
    pub fn new(node_id: u64) -> Self {
        Self {
            node: http::HeaderValue::from(node_id),
            leadership: None,
            methods: Arc::default(),
        }
    }

    /// Name the leader on every response of a member that does not lead, as
    /// `leadership` reports it.
    pub fn with_leadership(mut self, leadership: LeadershipSource) -> Self {
        self.leadership = Some(leadership);
        self
    }
}

impl<S> Layer<S> for NodeInfoLayer {
    type Service = NodeInfoService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        NodeInfoService {
            inner,
            node: self.node.clone(),
            leadership: self.leadership.clone(),
            methods: Arc::clone(&self.methods),
        }
    }
}

// ── Per-method metric handles ──────────────────────────────────────────────────

/// The duration and request handles of one gRPC method, with its label.
struct MethodHandles {
    method: Box<str>,
    duration: metrics::Histogram,
    requests: metrics::Counter,
}

impl MethodHandles {
    fn new(method: &str) -> Self {
        Self {
            method: method.into(),
            duration: metrics::histogram!(
                "coordinode_grpc_duration_seconds",
                "method" => method.to_owned()
            ),
            requests: metrics::counter!(
                "coordinode_grpc_requests_total",
                "method" => method.to_owned()
            ),
        }
    }
}

/// Handles of the methods this server answered, resolved once per method so
/// a call records without building a metric key or allocating its label.
/// Only methods the server implements are kept: the request path is chosen
/// by the client, and an unknown one must not grow this map.
#[derive(Default)]
struct MethodMetrics(parking_lot::RwLock<rustc_hash::FxHashMap<Box<str>, Arc<MethodHandles>>>);

impl MethodMetrics {
    fn get(&self, method: &str) -> Option<Arc<MethodHandles>> {
        self.0.read().get(method).cloned()
    }

    fn keep(&self, handles: Arc<MethodHandles>) {
        self.0
            .write()
            .entry(handles.method.clone())
            .or_insert(handles);
    }
}

/// A call's method: its handles when already known, or its path to resolve
/// once the response shows whether the server implements it.
enum CallMethod {
    Known(Arc<MethodHandles>),
    New(String),
    Done,
}

// ── NodeInfoService ────────────────────────────────────────────────────────────

/// Service wrapper produced by [`NodeInfoLayer`].
#[derive(Clone)]
pub struct NodeInfoService<S> {
    inner: S,
    node: http::HeaderValue,
    leadership: Option<LeadershipSource>,
    methods: Arc<MethodMetrics>,
}

impl<S, ReqBody, ResBody> Service<http::Request<ReqBody>> for NodeInfoService<S>
where
    S: Service<http::Request<ReqBody>, Response = http::Response<ResBody>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = NodeInfoFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: http::Request<ReqBody>) -> Self::Future {
        // The gRPC method is the request path, `/package.Service/Method`.
        let path = req.uri().path();
        let method = match self.methods.get(path) {
            Some(handles) => CallMethod::Known(handles),
            None => CallMethod::New(path.to_owned()),
        };
        // Started before the inner service sees the request, so the work
        // it does inside `call` is counted too.
        let started = std::time::Instant::now();
        NodeInfoFuture {
            inner: self.inner.call(req),
            node: self.node.clone(),
            leadership: self.leadership.clone(),
            methods: Arc::clone(&self.methods),
            method,
            started,
        }
    }
}

// ── NodeInfoFuture ─────────────────────────────────────────────────────────────

pin_project_lite::pin_project! {
    /// Future returned by [`NodeInfoService`].
    pub struct NodeInfoFuture<F> {
        #[pin]
        inner: F,
        node: http::HeaderValue,
        leadership: Option<LeadershipSource>,
        methods: Arc<MethodMetrics>,
        method: CallMethod,
        started: std::time::Instant,
    }
}

impl<F, B, E> Future for NodeInfoFuture<F>
where
    F: Future<Output = Result<http::Response<B>, E>>,
{
    type Output = Result<http::Response<B>, E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        match this.inner.poll(cx) {
            Poll::Ready(Ok(mut response)) => {
                let elapsed = this.started.elapsed();
                let headers = response.headers_mut();

                // The diagnostic build reports this call's own interval, so
                // a client can set it against its time for the same call.
                #[cfg(feature = "stage-timing")]
                headers.insert(
                    http::header::HeaderName::from_static(HEADER_SERVER_US),
                    http::HeaderValue::from(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)),
                );

                // x-coordinode-node: this node's numeric ID
                headers.insert(
                    http::header::HeaderName::from_static(HEADER_NODE),
                    this.node.clone(),
                );

                // x-coordinode-hops: 0 unless the handler already counted
                // hops (a request forwarded to the leader sets it to 1).
                headers
                    .entry(http::header::HeaderName::from_static(HEADER_HOPS))
                    .or_insert(http::HeaderValue::from_static("0"));

                // x-coordinode-load: 0 (no load tracking)
                headers.insert(
                    http::header::HeaderName::from_static(HEADER_LOAD),
                    http::HeaderValue::from_static("0"),
                );

                // A member that does not lead still answers, and says where
                // the leader is: a client keeps working through any member
                // and moves to the leader when it chooses.
                match this.leadership.as_ref().map(|source| source()) {
                    None | Some(Leadership::Here) => {}
                    Some(Leadership::Elsewhere(id)) => {
                        headers.insert(
                            http::header::HeaderName::from_static(HEADER_LEADER),
                            http::HeaderValue::from(id),
                        );
                    }
                    Some(Leadership::Unknown) => {
                        headers.insert(
                            http::header::HeaderName::from_static(HEADER_LEADER),
                            http::HeaderValue::from_static("none"),
                        );
                    }
                }

                // A call is counted when its response starts: for a stream
                // the duration is the time to its first frame, not its life.
                // A refused call is answered with headers only and carries
                // its code there (gRPC over HTTP/2, "Trailers-Only").
                let code = response
                    .headers()
                    .get("grpc-status")
                    .and_then(|v| v.to_str().ok())
                    .filter(|code| *code != "0");
                let handles = match std::mem::replace(this.method, CallMethod::Done) {
                    CallMethod::Known(handles) => handles,
                    CallMethod::New(path) => {
                        let handles = Arc::new(MethodHandles::new(&path));
                        // UNIMPLEMENTED (12): no such method here; its path
                        // is the client's, so it is counted but not kept.
                        if code != Some("12") {
                            this.methods.keep(Arc::clone(&handles));
                        }
                        handles
                    }
                    CallMethod::Done => return Poll::Ready(Ok(response)),
                };
                handles.duration.record(elapsed.as_secs_f64());
                if let Some(code) = code {
                    metrics::counter!(
                        "coordinode_grpc_errors_total",
                        "method" => handles.method.to_string(),
                        "code" => code.to_owned()
                    )
                    .increment(1);
                }
                handles.requests.increment(1);

                Poll::Ready(Ok(response))
            }
            other => other,
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

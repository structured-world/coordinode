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

mod profile;

pub use profile::{ConnectionProfileLayer, FORWARDED_DECOMMISSION};

// ── Constants ──────────────────────────────────────────────────────────────────

const HEADER_NODE: &str = "x-coordinode-node";
const HEADER_HOPS: &str = "x-coordinode-hops";
const HEADER_LOAD: &str = "x-coordinode-load";
const HEADER_LEADER: &str = "x-coordinode-leader";
/// The call's interval in this layer, in microseconds (diagnostic builds).
#[cfg(feature = "stage-timing")]
const HEADER_SERVER_US: &str = "x-coordinode-server-us";
/// When this layer took the call, in microseconds since the epoch on the
/// server's wall clock (diagnostic builds): a client on the same host sets it
/// against its own instants to tell the way in from the way out.
#[cfg(feature = "stage-timing")]
const HEADER_SERVER_START_US: &str = "x-coordinode-server-start-us";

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
    methods: Arc<MethodTable>,
}

impl NodeInfoLayer {
    /// Create a layer that tags every response with `node_id`. Until
    /// [`serving`](Self::serving) names the routed methods, every call is
    /// counted as `unknown`.
    pub fn new(node_id: u64) -> Self {
        Self {
            node: http::HeaderValue::from(node_id),
            leadership: None,
            methods: Arc::new(MethodTable::new(std::iter::empty::<Box<str>>())),
        }
    }

    /// Count calls to `methods` (`/package.Service/Method` paths, as the
    /// server routes them) under their own names. Every other path is the
    /// client's choice and is counted as `unknown`, so it never becomes a
    /// label value.
    pub fn serving<I>(mut self, methods: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Box<str>>,
    {
        self.methods = Arc::new(MethodTable::new(methods));
        self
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

/// The label of every path the server does not route. A routed method is a
/// path and starts with `/`, so it can never collide with this.
const UNKNOWN_METHOD: &str = "unknown";

/// The duration and request handles of one method label.
struct MethodHandles {
    duration: metrics::Histogram,
    requests: metrics::Counter,
}

/// One label and its handles, resolved on its first answered call through
/// the recorder in effect then.
struct MethodSlot {
    label: Box<str>,
    handles: std::sync::OnceLock<MethodHandles>,
}

impl MethodSlot {
    fn new(label: Box<str>) -> Self {
        Self {
            label,
            handles: std::sync::OnceLock::new(),
        }
    }

    fn handles(&self) -> &MethodHandles {
        self.handles.get_or_init(|| MethodHandles {
            duration: metrics::histogram!(
                "coordinode_grpc_duration_seconds",
                "method" => self.label.to_string()
            ),
            requests: metrics::counter!(
                "coordinode_grpc_requests_total",
                "method" => self.label.to_string()
            ),
        })
    }
}

/// The routed methods, fixed when the layer is built: a call finds its slot
/// with one lookup and no lock, and a path outside the table takes the
/// shared `unknown` slot, so client-chosen paths never reach the recorder.
struct MethodTable {
    index: rustc_hash::FxHashMap<Box<str>, usize>,
    /// Slot 0 is `unknown`; the routed methods follow.
    slots: Vec<MethodSlot>,
}

impl MethodTable {
    fn new<I>(methods: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Box<str>>,
    {
        let mut index = rustc_hash::FxHashMap::default();
        let mut slots = vec![MethodSlot::new(UNKNOWN_METHOD.into())];
        for method in methods {
            let method = method.into();
            if let std::collections::hash_map::Entry::Vacant(entry) = index.entry(method.clone()) {
                entry.insert(slots.len());
                slots.push(MethodSlot::new(method));
            }
        }
        Self { index, slots }
    }

    fn slot_of(&self, path: &str) -> usize {
        self.index.get(path).copied().unwrap_or(0)
    }
}

/// The routed method paths, `/package.Service/Method`, of every service an
/// encoded `FileDescriptorSet` defines.
///
/// # Errors
///
/// Returns the decode error when `descriptor_set` is not a valid encoded set.
pub fn routed_methods(descriptor_set: &[u8]) -> Result<Vec<String>, prost::DecodeError> {
    use prost::Message as _;

    let set = prost_types::FileDescriptorSet::decode(descriptor_set)?;
    let mut methods = Vec::new();
    for file in &set.file {
        let package = file.package();
        for service in &file.service {
            for method in &service.method {
                methods.push(if package.is_empty() {
                    format!("/{}/{}", service.name(), method.name())
                } else {
                    format!("/{package}.{}/{}", service.name(), method.name())
                });
            }
        }
    }
    Ok(methods)
}

// ── NodeInfoService ────────────────────────────────────────────────────────────

/// Service wrapper produced by [`NodeInfoLayer`].
#[derive(Clone)]
pub struct NodeInfoService<S> {
    inner: S,
    node: http::HeaderValue,
    leadership: Option<LeadershipSource>,
    methods: Arc<MethodTable>,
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
        let slot = self.methods.slot_of(req.uri().path());
        // Started before the inner service sees the request, so the work
        // it does inside `call` is counted too.
        let started = std::time::Instant::now();
        NodeInfoFuture {
            inner: self.inner.call(req),
            node: self.node.clone(),
            leadership: self.leadership.clone(),
            methods: Arc::clone(&self.methods),
            slot,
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
        methods: Arc<MethodTable>,
        slot: usize,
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

                // The wall clock stands decades past the epoch, far beyond any
                // call's length.
                #[cfg(feature = "stage-timing")]
                let wall_start = coordinode_storage::stage_timing::slow::wall_us()
                    - u64::try_from(elapsed.as_micros()).unwrap_or(0);

                // A slow call is printed with the stages its handler marked.
                #[cfg(feature = "stage-timing")]
                {
                    use coordinode_storage::stage_timing::slow;
                    if slow::is_slow(elapsed) {
                        let marks = response
                            .extensions()
                            .get::<slow::Marks>()
                            .map(slow::Marks::render)
                            .unwrap_or_default();
                        slow::print(
                            &this.methods.slots[*this.slot].label,
                            wall_start,
                            elapsed,
                            &marks,
                        );
                    }
                }
                let headers = response.headers_mut();

                // The diagnostic build reports this call's own interval, so
                // a client can set it against its time for the same call.
                #[cfg(feature = "stage-timing")]
                headers.insert(
                    http::header::HeaderName::from_static(HEADER_SERVER_US),
                    http::HeaderValue::from(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)),
                );
                #[cfg(feature = "stage-timing")]
                headers.insert(
                    http::header::HeaderName::from_static(HEADER_SERVER_START_US),
                    http::HeaderValue::from(wall_start),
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
                // The slot index came from this table, so it is in range.
                let slot = &this.methods.slots[*this.slot];
                let handles = slot.handles();
                handles.duration.record(elapsed.as_secs_f64());
                if let Some(code) = code {
                    metrics::counter!(
                        "coordinode_grpc_errors_total",
                        "method" => slot.label.to_string(),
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

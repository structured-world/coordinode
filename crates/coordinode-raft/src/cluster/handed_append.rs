//! Appends handed to this member's consensus, and what each holds until the
//! consensus has answered for it.
//!
//! The consensus takes a request before it writes its entries, and writes
//! them whether or not anyone still waits for the answer. So what a request
//! holds, the log's room above all, stays with the request until its own
//! answer, and not with the call that brought it or with the answers to the
//! requests before it. A call or stream that ends first leaves the requests
//! still unanswered to one task, which ends with their answers; one whose
//! requests are all answered starts none.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_util::Stream;

/// The most requests of one stream handed over and unanswered.
const MOST_UNANSWERED: usize = 64;

/// A request handed over, and what it holds until its answer.
enum Handed<F: Future, K> {
    /// `None` held by one that holds nothing.
    Waiting(Pin<Box<F>>, Option<K>),
    Answered(F::Output),
}

impl<F: Future, K> Handed<F, K> {
    /// Ask for the answer. The first call hands the request over.
    fn poll(&mut self, cx: &mut Context<'_>) {
        if let Self::Waiting(append, _) = self
            && let Poll::Ready(answer) = append.as_mut().poll(cx)
        {
            // Lets go of what it held.
            *self = Self::Answered(answer);
        }
    }

    /// Whether it is unanswered and holds something.
    fn holds(&self) -> bool {
        matches!(self, Self::Waiting(_, Some(_)))
    }
}

/// Requests handed over whose answers have not been given out, oldest first.
struct Unanswered<F, K>
where
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    requests: VecDeque<Handed<F, K>>,
    runtime: tokio::runtime::Handle,
}

impl<F, K> Unanswered<F, K>
where
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    /// None yet. Called on a runtime.
    fn new() -> Self {
        Self {
            requests: VecDeque::new(),
            runtime: tokio::runtime::Handle::current(),
        }
    }

    /// The answer to the oldest request, once there is one.
    fn next_answer(&mut self) -> Option<F::Output> {
        match self.requests.pop_front()? {
            Handed::Answered(answer) => Some(answer),
            waiting @ Handed::Waiting(..) => {
                self.requests.push_front(waiting);
                None
            }
        }
    }

    /// Nobody asks for the answers any more: a task waits for those of the
    /// requests that hold something, if there are any.
    fn leave(&mut self) {
        let requests = std::mem::take(&mut self.requests);
        if !requests.iter().any(Handed::holds) {
            return;
        }
        self.runtime.spawn(async move {
            for request in requests {
                if let Handed::Waiting(append, held) = request {
                    append.await;
                    drop(held);
                }
            }
        });
    }
}

impl<F, K> Drop for Unanswered<F, K>
where
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    fn drop(&mut self) {
        self.leave();
    }
}

/// Hand `append` over and wait for its answer. It holds `held` until then,
/// whether or not this is still awaited. Called on a runtime.
pub(super) async fn answered<F, K>(append: F, held: K) -> F::Output
where
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    let mut unanswered = Unanswered::new();
    unanswered
        .requests
        .push_back(Handed::Waiting(Box::pin(append), Some(held)));
    std::future::poll_fn(move |cx| {
        if let Some(request) = unanswered.requests.front_mut() {
            request.poll(cx);
        }
        unanswered.next_answer().map_or(Poll::Pending, Poll::Ready)
    })
    .await
}

/// The answers to the requests of a stream, in their order. A request is
/// handed over as it comes, without waiting for the answers to those before
/// it, and holds what came with it until its own answer. The first answer
/// that `ends` the stream is its last: no request is taken after it.
pub(super) struct AnswersInOrder<I, F, K>
where
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    /// `None` once it ended or the answers did.
    input: Option<Pin<Box<I>>>,
    unanswered: Unanswered<F, K>,
    ends: fn(&F::Output) -> bool,
}

impl<I, F, K> AnswersInOrder<I, F, K>
where
    I: Stream<Item = (F, Option<K>)>,
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    /// The answers to the appends of `input`, each with what it holds.
    /// Called on a runtime.
    pub(super) fn new(input: I, ends: fn(&F::Output) -> bool) -> Self {
        Self {
            input: Some(Box::pin(input)),
            unanswered: Unanswered::new(),
            ends,
        }
    }

    fn give(&mut self, answer: F::Output) -> Poll<Option<F::Output>> {
        if (self.ends)(&answer) {
            self.input = None;
            self.unanswered.leave();
        }
        Poll::Ready(Some(answer))
    }
}

// The input and the appends stay in their boxes; nothing else is pinned.
impl<I, F, K> Unpin for AnswersInOrder<I, F, K>
where
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
}

impl<I, F, K> Stream for AnswersInOrder<I, F, K>
where
    I: Stream<Item = (F, Option<K>)>,
    F: Future<Output: Send> + Send + 'static,
    K: Send + 'static,
{
    type Item = F::Output;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<F::Output>> {
        let this = &mut *self;
        // Oldest first: requests go over in their order also when the
        // consensus' queue had no place for one, and each lets go of what it
        // held at its own answer, whatever those before it wait for.
        for request in &mut this.unanswered.requests {
            request.poll(cx);
        }
        loop {
            if let Some(answer) = this.unanswered.next_answer() {
                return this.give(answer);
            }
            if this.unanswered.requests.len() == MOST_UNANSWERED {
                return Poll::Pending;
            }
            let Some(input) = &mut this.input else {
                // Without requests left there is no answer to come.
                return if this.unanswered.requests.is_empty() {
                    Poll::Ready(None)
                } else {
                    Poll::Pending
                };
            };
            match input.as_mut().poll_next(cx) {
                Poll::Ready(Some((append, held))) => {
                    let mut request = Handed::Waiting(Box::pin(append), held);
                    request.poll(cx);
                    this.unanswered.requests.push_back(request);
                }
                Poll::Ready(None) => this.input = None,
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

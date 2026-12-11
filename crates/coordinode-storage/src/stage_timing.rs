//! Diagnostic builds only (`stage-timing`): how long each stage of a
//! statement's way through the server takes, recorded as
//! `coordinode_stage_duration_seconds{stage}` so a benchmark run can tell
//! where the time between a request and its answer goes. The crates on that
//! way call [`record`] under their own `stage-timing` feature, which turns
//! this one on; a shipped build compiles none of it.

// no-std: caller-provided clock trait.
use std::time::Instant;

/// Record that `stage` took the time since `since`.
pub fn record(stage: &'static str, since: Instant) {
    // Taken first: the receiver of `.record` is evaluated before its
    // argument, so the series lookup would otherwise count as the stage.
    let elapsed = since.elapsed().as_secs_f64();
    metrics::histogram!("coordinode_stage_duration_seconds", "stage" => stage).record(elapsed);
}

/// The way of one slow write through a member, by consensus log index: each
/// stage marks the index as it passes, and the writer's answer prints the
/// marks of a write that took longer than `COORDINODE_SLOW_WRITE_MS`
/// (25 by default) as one line on stderr, in milliseconds since the write
/// was handed to consensus.
pub mod trace {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// Marks kept at most; a member that only follows never answers a
    /// writer, so its marks are dropped oldest first.
    const KEPT: usize = 8192;

    type Marks = BTreeMap<u64, Vec<(&'static str, u64, Instant)>>;

    fn marks() -> &'static Mutex<Marks> {
        static MARKS: OnceLock<Mutex<Marks>> = OnceLock::new();
        MARKS.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    fn threshold() -> Duration {
        static THRESHOLD: OnceLock<Duration> = OnceLock::new();
        *THRESHOLD.get_or_init(|| {
            let ms = std::env::var("COORDINODE_SLOW_WRITE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(25);
            Duration::from_millis(ms)
        })
    }

    /// Entry `index` passed `stage` now; `peer` names the other member for
    /// a stage that has one, and is zero otherwise.
    pub fn mark(index: u64, stage: &'static str, peer: u64) {
        range(index, index, stage, peer);
    }

    /// Entries `first..=last` passed `stage` now.
    pub fn range(first: u64, last: u64, stage: &'static str, peer: u64) {
        let now = Instant::now();
        let Ok(mut marks) = marks().lock() else {
            return;
        };
        for index in first..=last {
            marks.entry(index).or_default().push((stage, peer, now));
        }
        while marks.len() > KEPT {
            marks.pop_first();
        }
    }

    /// `peer` answered for every entry up to `through`: marked on each
    /// entry sent to it that has no answer from it yet.
    pub fn answered_through(through: u64, peer: u64) {
        let now = Instant::now();
        let Ok(mut marks) = marks().lock() else {
            return;
        };
        for (_, entry) in marks.range_mut(..=through) {
            let sent = entry.iter().any(|&(s, p, _)| s == "sent" && p == peer);
            let acked = entry.iter().any(|&(s, p, _)| s == "acked" && p == peer);
            if sent && !acked {
                entry.push(("acked", peer, now));
            }
        }
    }

    /// The writer of entry `index`, handed to consensus at `since`, is
    /// answered now: its marks are printed if it was slow, and dropped.
    pub fn finish(index: u64, since: Instant) {
        let taken = marks().lock().ok().and_then(|mut m| m.remove(&index));
        let total = since.elapsed();
        if total < threshold() {
            return;
        }
        let ms = |at: Instant| at.saturating_duration_since(since).as_secs_f64() * 1e3;
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        let mut line = format!(
            "slow-write index={index} wall={wall:.6} total_ms={:.3}",
            total.as_secs_f64() * 1e3
        );
        for (stage, peer, at) in taken.unwrap_or_default() {
            if peer == 0 {
                line.push_str(&format!(" {stage}={:.3}", ms(at)));
            } else {
                line.push_str(&format!(" {stage}@{peer}={:.3}", ms(at)));
            }
        }
        eprintln!("{line}");
    }
}

/// The way of one slow call: where its time went, printed with its start on
/// the wall clock so it can be matched with the client's slow calls. A call
/// that took at least `COORDINODE_SLOW_CALL_US` (800 by default) is printed
/// as one `slow-call` line on stderr.
pub mod slow {
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    /// Whether a call that took `total` is printed.
    pub fn is_slow(total: Duration) -> bool {
        static THRESHOLD: OnceLock<Duration> = OnceLock::new();
        total
            >= *THRESHOLD.get_or_init(|| {
                let us = std::env::var("COORDINODE_SLOW_CALL_US")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(800);
                Duration::from_micros(us)
            })
    }

    /// Now on the wall clock, in microseconds since the epoch.
    pub fn wall_us() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX))
    }

    /// Stages of one call, each the microseconds from the call's start to
    /// the moment it passed the stage.
    #[derive(Debug, Clone)]
    pub struct Marks {
        start: Instant,
        marks: Vec<(&'static str, u64)>,
    }

    impl Marks {
        /// Marks counted from `start`.
        pub fn from(start: Instant) -> Self {
            Self {
                start,
                marks: Vec::with_capacity(8),
            }
        }

        /// The call passed `stage` now.
        pub fn mark(&mut self, stage: &'static str) {
            let us = u64::try_from(self.start.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.marks.push((stage, us));
        }

        /// The time since the call's start.
        pub fn elapsed(&self) -> Duration {
            self.start.elapsed()
        }

        /// The marks as `stage=us` pairs.
        pub fn render(&self) -> String {
            let mut line = String::new();
            for (stage, us) in &self.marks {
                line.push_str(&format!(" {stage}={us}"));
            }
            line
        }
    }

    /// Print one slow call: what it was, its start on the wall clock, its
    /// total and its marks.
    pub fn print(kind: &str, wall_start_us: u64, total: Duration, marks: &str) {
        eprintln!(
            "slow-call kind={kind} wall_us={wall_start_us} total_us={}{marks}",
            total.as_micros()
        );
    }
}

/// Record that `stage`, called from `caller`, took the time since `since`:
/// the same stage told apart by where it is called from.
pub fn record_from(stage: &'static str, caller: &std::panic::Location<'_>, since: Instant) {
    // Taken before the label is formatted and the series looked up.
    let elapsed = since.elapsed().as_secs_f64();
    let caller = format!("{}:{}", caller.file(), caller.line());
    metrics::histogram!(
        "coordinode_stage_duration_seconds",
        "stage" => stage,
        "caller" => caller
    )
    .record(elapsed);
}

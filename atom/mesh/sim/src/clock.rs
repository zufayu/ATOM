//! Logical clock + min-time event heap — the DES time-advance core.
//!
//! Ported in spirit from dynamo mocker `replay/offline/events.rs`: a BinaryHeap
//! made min-by-time (Rust's heap is max), with a monotonic seq_no for
//! same-timestamp FIFO tie-break. No wall clock, no sleep — time jumps to the
//! next event.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Worker identity. Typedef instead of pulling `dynamo_kv_router::WorkerId`
/// (which is itself just a u64) — keeps the DES core free of kv-router.
pub type WorkerId = usize;

/// Request identity within a simulation run.
pub type ReqId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Prefill,
    Decode,
}

/// Things that happen at a scheduled future time.
#[derive(Debug, Clone)]
pub enum EventKind {
    /// A worker finished one pass for a request at this stage.
    WorkerCompletion {
        worker: WorkerId,
        request: ReqId,
        stage: Stage,
    },
    /// Prefill→decode KV transfer finished; request is ready to enqueue for decode.
    DecodeHandoff { request: ReqId },
}

#[derive(Debug)]
struct Event {
    at_ms: f64,
    seq: u64,
    kind: EventKind,
}

// Min-heap by at_ms, then by seq (FIFO among equal timestamps). Rust BinaryHeap
// is a max-heap, so we reverse the comparison.
impl PartialEq for Event {
    fn eq(&self, o: &Self) -> bool {
        self.at_ms == o.at_ms && self.seq == o.seq
    }
}
impl Eq for Event {}
impl Ord for Event {
    fn cmp(&self, o: &Self) -> Ordering {
        // reversed: smaller time = "greater" so it comes off the max-heap first
        o.at_ms
            .partial_cmp(&self.at_ms)
            .unwrap_or(Ordering::Equal)
            .then_with(|| o.seq.cmp(&self.seq))
    }
}
impl PartialOrd for Event {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Logical simulation clock with a pending-event queue.
#[derive(Debug, Default)]
pub struct Clock {
    now_ms: f64,
    heap: BinaryHeap<Event>,
    seq: u64,
}

impl Clock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn now(&self) -> f64 {
        self.now_ms
    }

    /// Schedule an event; never earlier than `now` (clamped).
    pub fn schedule(&mut self, at_ms: f64, kind: EventKind) {
        let seq = self.seq;
        self.seq += 1;
        self.heap.push(Event {
            at_ms: at_ms.max(self.now_ms),
            seq,
            kind,
        });
    }

    /// Time of the next pending event, if any.
    pub fn peek_time(&self) -> Option<f64> {
        self.heap.peek().map(|e| e.at_ms)
    }

    /// Pop the earliest event, advancing `now` to its time.
    pub fn pop(&mut self) -> Option<(f64, EventKind)> {
        self.heap.pop().map(|e| {
            self.now_ms = e.at_ms;
            (e.at_ms, e.kind)
        })
    }

    /// Advance the clock to `t` without consuming events (for arrivals).
    pub fn advance_to(&mut self, t: f64) {
        if t > self.now_ms {
            self.now_ms = t;
        }
    }

    pub fn has_events(&self) -> bool {
        !self.heap.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pops_in_time_order_with_fifo_tiebreak() {
        let mut c = Clock::new();
        c.schedule(30.0, EventKind::DecodeHandoff { request: 3 });
        c.schedule(10.0, EventKind::DecodeHandoff { request: 1 });
        c.schedule(10.0, EventKind::DecodeHandoff { request: 2 }); // same time, later seq
        let order: Vec<_> = std::iter::from_fn(|| c.pop())
            .map(|(t, k)| match k {
                EventKind::DecodeHandoff { request } => (t, request),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(order, vec![(10.0, 1), (10.0, 2), (30.0, 3)]);
        assert_eq!(c.now(), 30.0);
    }

    #[test]
    fn schedule_clamps_to_now() {
        let mut c = Clock::new();
        c.schedule(50.0, EventKind::DecodeHandoff { request: 1 });
        c.pop(); // now = 50
        c.schedule(10.0, EventKind::DecodeHandoff { request: 2 }); // past → clamps to 50
        assert_eq!(c.peek_time(), Some(50.0));
    }
}

//! Per-request state machine + timing observations.
//!
//! Five-phase machine mirrors mocker's DisaggRequestState:
//! QueuedPrefill → RunningPrefill → QueuedDecode → RunningDecode → Done.
//! Timing fields feed the collector (TTFT = first_token - arrival; ITL from
//! consecutive token_times).

use crate::clock::{ReqId, WorkerId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    QueuedPrefill,
    RunningPrefill,
    QueuedDecode,
    RunningDecode,
    Done,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub id: ReqId,
    pub arrival_ms: f64,
    pub isl: usize,
    pub osl: usize,
    pub phase: Phase,
    pub prefill_worker: Option<WorkerId>,
    pub decode_worker: Option<WorkerId>,
    pub tokens_generated: usize,
    /// Absolute time the first output token was emitted.
    pub first_token_ms: Option<f64>,
    /// Absolute time of the most recent token (for computing next ITL).
    pub last_token_ms: Option<f64>,
    /// Inter-token latencies (ms), one per token after the first.
    pub itls_ms: Vec<f64>,
    pub done_ms: Option<f64>,
}

impl Request {
    pub fn new(id: ReqId, arrival_ms: f64, isl: usize, osl: usize) -> Self {
        Self {
            id,
            arrival_ms,
            isl,
            osl,
            phase: Phase::QueuedPrefill,
            prefill_worker: None,
            decode_worker: None,
            tokens_generated: 0,
            first_token_ms: None,
            last_token_ms: None,
            itls_ms: Vec::new(),
            done_ms: None,
        }
    }

    pub fn start_prefill(&mut self, w: WorkerId) {
        debug_assert_eq!(self.phase, Phase::QueuedPrefill);
        self.prefill_worker = Some(w);
        self.phase = Phase::RunningPrefill;
    }

    pub fn queue_decode(&mut self) {
        debug_assert_eq!(self.phase, Phase::RunningPrefill);
        self.phase = Phase::QueuedDecode;
    }

    pub fn start_decode(&mut self, w: WorkerId) {
        debug_assert_eq!(self.phase, Phase::QueuedDecode);
        self.decode_worker = Some(w);
        self.phase = Phase::RunningDecode;
    }

    /// Record one emitted output token at absolute time `t_ms`.
    /// First token sets TTFT anchor; later tokens accumulate ITL.
    pub fn record_token(&mut self, t_ms: f64) {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(t_ms);
        } else if let Some(last) = self.last_token_ms {
            self.itls_ms.push(t_ms - last);
        }
        self.last_token_ms = Some(t_ms);
        self.tokens_generated += 1;
    }

    pub fn mark_done(&mut self, t_ms: f64) {
        self.phase = Phase::Done;
        self.done_ms = Some(t_ms);
    }

    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Time-to-first-token (ms), available once the first token emitted.
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_ms.map(|t| t - self.arrival_ms)
    }

    /// End-to-end latency (ms), available once done.
    pub fn e2e_ms(&self) -> Option<f64> {
        self.done_ms.map(|t| t - self.arrival_ms)
    }

    /// Mean inter-token latency (ms) over generated tokens.
    pub fn mean_itl_ms(&self) -> Option<f64> {
        if self.itls_ms.is_empty() {
            None
        } else {
            Some(self.itls_ms.iter().sum::<f64>() / self.itls_ms.len() as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_progression_and_timing() {
        let mut r = Request::new(1, 100.0, 1024, 3);
        assert_eq!(r.phase, Phase::QueuedPrefill);
        r.start_prefill(0);
        r.queue_decode();
        r.start_decode(5);
        assert_eq!(r.decode_worker, Some(5));

        r.record_token(150.0); // first → ttft = 50
        r.record_token(160.0); // itl 10
        r.record_token(175.0); // itl 15
        r.mark_done(175.0);

        assert_eq!(r.ttft_ms(), Some(50.0));
        assert_eq!(r.tokens_generated, 3);
        assert_eq!(r.mean_itl_ms(), Some(12.5));
        assert_eq!(r.e2e_ms(), Some(75.0));
        assert!(r.is_done());
    }
}

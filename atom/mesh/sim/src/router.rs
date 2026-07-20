//! Routing wrapper around an atomesh production `LoadBalancingPolicy`.
//!
//! Decision 10: the simulator does NOT implement routing — it calls atomesh's
//! own policy, so sim routing == production routing (zero diverge). The policy's
//! `select_worker` is `async` but has no real `.await` inside (verified: pure
//! computation), so `block_on` returns Ready in a single poll — no tokio runtime
//! needed in the DES loop.

use mesh::core::Worker;
use mesh::policies::{LoadBalancingPolicy, SelectWorkerInfo};
use std::sync::Arc;

pub struct Router {
    policy: Arc<dyn LoadBalancingPolicy>,
    pub workers: Vec<Arc<dyn Worker>>,
}

impl Router {
    pub fn new(policy: Arc<dyn LoadBalancingPolicy>, workers: Vec<Arc<dyn Worker>>) -> Self {
        Self { policy, workers }
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Pick a worker index for the next request. Tier-1 passes no text/tokens
    /// (round_robin/random/power_of_two need none); cache_aware/prefix_hash in
    /// tier-2 will fill request_text/tokens + hash_ring.
    pub fn pick(&self) -> Option<usize> {
        let info = SelectWorkerInfo {
            request_text: None,
            tokens: None,
            headers: None,
            hash_ring: None,
        };
        futures::executor::block_on(self.policy.select_worker(&self.workers, &info))
    }

    /// Notify the policy a request finished (round_robin ignores; load-aware
    /// policies may update internal state).
    pub fn on_complete(&self, worker_idx: usize, success: bool) {
        if let Some(w) = self.workers.get(worker_idx) {
            self.policy.on_request_complete(w.url(), success);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{make_policy, worker::make_worker_pool};

    #[test]
    fn round_robin_cycles_workers() {
        let policy = make_policy("round_robin").unwrap();
        let workers = make_worker_pool(3, true, "dsv4", "prefill");
        let r = Router::new(policy, workers);
        let picks: Vec<_> = (0..6).filter_map(|_| r.pick()).collect();
        // 3 workers, round-robin over 6 picks → each index appears, cycling
        assert_eq!(picks.len(), 6);
        assert!(picks.iter().all(|&i| i < 3));
        // distinct workers get used (not all the same)
        assert!(picks.iter().collect::<std::collections::HashSet<_>>().len() > 1);
    }
}

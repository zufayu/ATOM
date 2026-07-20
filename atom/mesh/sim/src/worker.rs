//! Simulated worker pool — reuses atomesh `BasicWorker` directly.
//!
//! Decision (from 4-agent research): no custom `SimWorker` needed. BasicWorker's
//! `load()/increment_load()/decrement_load()` are synchronous atomics the DES
//! drives on dispatch/completion; its grpc/health methods have defaults we never
//! call (so no tonic/reqwest at runtime). This is the cheapest path to a Worker
//! the production `LoadBalancingPolicy` can read.

use mesh::core::{BasicWorkerBuilder, Worker, WorkerType};
use std::sync::Arc;

/// Build `n` simulated workers of one role. `prefill=true` → Prefill workers,
/// else Decode. URLs are stable synthetic ids (policies key on `url()`).
pub fn make_worker_pool(n: usize, prefill: bool, model: &str, tag: &str) -> Vec<Arc<dyn Worker>> {
    (0..n)
        .map(|i| {
            let wt = if prefill {
                WorkerType::Prefill {
                    bootstrap_port: None,
                }
            } else {
                WorkerType::Decode
            };
            let url = format!("sim://{tag}-{i}");
            let w = BasicWorkerBuilder::new_with_type(url, wt)
                .model_id(model)
                .build();
            Arc::new(w) as Arc<dyn Worker>
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_has_working_load_counters() {
        let pool = make_worker_pool(3, false, "dsv4", "decode");
        assert_eq!(pool.len(), 3);
        assert_eq!(pool[0].load(), 0);
        pool[0].increment_load();
        pool[0].increment_load();
        assert_eq!(pool[0].load(), 2);
        pool[0].decrement_load();
        assert_eq!(pool[0].load(), 1);
        assert!(pool[0].url().contains("decode-0"));
    }
}

//! KV admission — the swappable point between tier-1 and tier-2.
//!
//! Tier-1: FixedCapacityKv — active KV tokens accumulate, admit while under a
//! fixed pool size. Tier-2 (hardening) drops in an exact model (paged blocks,
//! prefix-cache reuse) implementing the same trait, without touching the DES
//! loop. This isolation is decision-11's "interface shaped for tier-2 from day
//! one" applied to the M1 hard core (batch↔KV↔NPZ closure).

/// Decides whether a request's KV footprint fits the decode pool.
pub trait KvAdmission: Send + Sync {
    /// Can a request needing `request_kv_tokens` be admitted when
    /// `active_kv_tokens` are already resident on the worker?
    fn can_admit(&self, active_kv_tokens: usize, request_kv_tokens: usize) -> bool;

    /// Total KV token capacity of one decode worker.
    fn max_kv_tokens(&self) -> usize;
}

/// Tier-1 model: pure additive occupancy against a fixed cap. No paging, no
/// prefix reuse (those are tier-2).
#[derive(Debug, Clone, Copy)]
pub struct FixedCapacityKv {
    pub max_kv_tokens: usize,
}

impl FixedCapacityKv {
    pub fn new(max_kv_tokens: usize) -> Self {
        Self { max_kv_tokens }
    }
}

impl KvAdmission for FixedCapacityKv {
    fn can_admit(&self, active: usize, req: usize) -> bool {
        active + req <= self.max_kv_tokens
    }
    fn max_kv_tokens(&self) -> usize {
        self.max_kv_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_capacity_admits_until_full() {
        let kv = FixedCapacityKv::new(1000);
        assert!(kv.can_admit(0, 800));
        assert!(kv.can_admit(800, 200)); // exactly full ok
        assert!(!kv.can_admit(800, 201)); // over cap
    }
}

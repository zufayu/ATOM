//! ATOMSim — discrete-event performance simulator for ATOM PD-disagg deployments.
//!
//! M1 skeleton, tier-1 (see agent-context memory `project-atomsim-m1-spec`):
//! interfaces are shaped for tier-2 hardening from day one — routing goes through
//! atomesh's own `LoadBalancingPolicy` (round-robin is just one impl), and KV
//! admission is a swappable trait so the tier-2 exact model drops in without
//! touching the DES skeleton.
//!
//! Module layout (filled incrementally):
//!   clock      logical clock + min-time event heap
//!   request    DisaggRequestState 5-state machine
//!   worker     SimWorker (or BasicWorker reuse) exposing load() to policies
//!   admission  trace / synthetic arrival gating
//!   kv         KvAdmission trait (tier-1 simplified impl; tier-2 exact impl)
//!   perf_model NPZ interpolation (consumes M0 NPZ)
//!   router     wraps mesh::policies::LoadBalancingPolicy
//!   runtime    DisaggRuntime main loop
//!   collector  TTFT/ITL P50/p99

// DES core (no mesh dependency — independently compilable):
pub mod clock;
pub mod kv;
pub mod perf_model;
pub mod request;

// DES runtime + mesh-backed routing:
pub mod collector;
pub mod router;
pub mod runtime;
pub mod worker;

// Linkage proof: sim can name atomesh's production routing types. If this
// `use` compiles, decision 10's "reuse atomesh policies" is validated at the
// crate level (not just source analysis).
pub use mesh::policies::LoadBalancingPolicy;

/// Construct a production routing policy by name (round_robin/random/power_of_two/
/// prefix_hash/cache_aware). Tier-1 uses round_robin; tier-2 swaps the name.
pub fn make_policy(name: &str) -> Option<std::sync::Arc<dyn LoadBalancingPolicy>> {
    mesh::policies::PolicyFactory::create_by_name(name)
}

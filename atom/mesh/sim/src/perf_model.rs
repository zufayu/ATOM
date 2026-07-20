//! Timing oracle — maps (batch shape, KV state) to pass durations.
//!
//! Tier-1: AnalyticalPerfModel, a linear speed-of-light-ish placeholder so the
//! DES closes end-to-end WITHOUT real profiling data (M0 NPZ needs real
//! hardware, not yet available). Tier-2 / real data: NpzPerfModel reading M0's
//! 5-key NPZ (prefill_isl/prefill_ttft_ms/decode_active_kv_tokens/
//! decode_context_length/decode_itl). Same trait → drop-in swap, DES untouched.

/// Predicts prefill and decode timing. This is the "T" in the batch↔KV↔NPZ
/// closure: the DES asks it for pass durations, KV state is one of the inputs.
pub trait PerfModel: Send + Sync {
    /// Prefill pass duration (ms) for a batch of `batch_tokens` new tokens.
    /// (mocker keys prefill on aggregate batch*new_tokens; we follow that.)
    fn prefill_ms(&self, batch_tokens: usize) -> f64;

    /// Per-token decode latency (ms) given active KV tokens and context length.
    /// This is the 2D decode_itl surface in the NPZ.
    fn decode_itl_ms(&self, active_kv_tokens: usize, context_length: usize) -> f64;
}

/// Tier-1 linear placeholder. Coefficients are illustrative, not calibrated —
/// their job is to make the pipeline runnable and the trends sane (prefill grows
/// with tokens, ITL grows with KV pressure), not to be accurate. Accuracy comes
/// when NpzPerfModel replaces this with M0-measured data.
#[derive(Debug, Clone, Copy)]
pub struct AnalyticalPerfModel {
    pub prefill_ms_per_ktok: f64,
    pub prefill_base_ms: f64,
    pub decode_ms_per_kkv: f64,
    pub decode_base_ms: f64,
}

impl Default for AnalyticalPerfModel {
    fn default() -> Self {
        // Rough DSV4-on-MI355X-ish shape, uncalibrated (tier-1 placeholder).
        Self {
            prefill_ms_per_ktok: 8.0, // ~8ms per 1k prefill tokens
            prefill_base_ms: 15.0,
            decode_ms_per_kkv: 0.02, // ITL creeps with KV pressure
            decode_base_ms: 5.0,
        }
    }
}

impl PerfModel for AnalyticalPerfModel {
    fn prefill_ms(&self, batch_tokens: usize) -> f64 {
        self.prefill_base_ms + self.prefill_ms_per_ktok * (batch_tokens as f64 / 1000.0)
    }
    fn decode_itl_ms(&self, active_kv_tokens: usize, _context_length: usize) -> f64 {
        self.decode_base_ms + self.decode_ms_per_kkv * (active_kv_tokens as f64 / 1000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_trends_sane() {
        let m = AnalyticalPerfModel::default();
        // prefill grows with tokens
        assert!(m.prefill_ms(8000) > m.prefill_ms(1000));
        // ITL grows with KV pressure
        assert!(m.decode_itl_ms(100_000, 4096) > m.decode_itl_ms(1000, 4096));
        // positive baselines
        assert!(m.prefill_ms(0) > 0.0 && m.decode_itl_ms(0, 0) > 0.0);
    }
}

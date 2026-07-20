//! Metrics collector — turns completed requests into P50/P95/P99 distributions.
//!
//! Covers the metrics ATOMSim exists to report: TTFT / ITL / E2E percentiles,
//! which drive the P:D-ratio question.

use crate::request::Request;

#[derive(Debug, Clone, Copy)]
pub struct Dist {
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
}

impl Dist {
    /// Nearest-rank percentiles over a sample (returns None if empty).
    pub fn from_samples(mut v: Vec<f64>) -> Option<Dist> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f64| -> f64 {
            let idx = ((p / 100.0) * (v.len() as f64 - 1.0)).round() as usize;
            v[idx.min(v.len() - 1)]
        };
        Some(Dist {
            mean: v.iter().sum::<f64>() / v.len() as f64,
            p50: pct(50.0),
            p90: pct(90.0),
            p99: pct(99.0),
        })
    }
}

#[derive(Debug)]
pub struct Report {
    pub completed: usize,
    pub ttft_ms: Option<Dist>,
    pub itl_ms: Option<Dist>,
    pub e2e_ms: Option<Dist>,
}

impl Report {
    pub fn from_completed(reqs: &[Request]) -> Report {
        Report {
            completed: reqs.len(),
            ttft_ms: Dist::from_samples(reqs.iter().filter_map(|r| r.ttft_ms()).collect()),
            itl_ms: Dist::from_samples(reqs.iter().filter_map(|r| r.mean_itl_ms()).collect()),
            e2e_ms: Dist::from_samples(reqs.iter().filter_map(|r| r.e2e_ms()).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_basic() {
        let d = Dist::from_samples((1..=100).map(|x| x as f64).collect()).unwrap();
        assert!((d.p50 - 50.0).abs() <= 1.0);
        assert!((d.p99 - 99.0).abs() <= 1.0);
        assert!((d.mean - 50.5).abs() < 0.01);
    }

    #[test]
    fn empty_is_none() {
        assert!(Dist::from_samples(vec![]).is_none());
    }
}

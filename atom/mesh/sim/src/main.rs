//! ATOMSim CLI — tier-1 end-to-end demo.
//!
//! Sweeps prefill:decode worker splits over a synthetic Poisson request stream
//! and reports TTFT/ITL/E2E P50/P99 per split — i.e. answers "which P:D ratio is
//! best for this load". Timing is the tier-1 AnalyticalPerfModel placeholder
//! (uncalibrated); swap in NpzPerfModel with M0-measured data for real numbers.
//!
//! Usage:
//!   atomsim [--total-workers N] [--requests N] [--rate REQ_PER_S]
//!           [--isl N] [--osl N] [--kv-capacity TOKENS] [--policy NAME] [--seed N]

use atomsim::collector::{Dist, Report};
use atomsim::kv::FixedCapacityKv;
use atomsim::perf_model::AnalyticalPerfModel;
use atomsim::request::Request;
use atomsim::runtime::{Config, Runtime};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn arg_str(key: &str) -> Option<String> {
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        if a == format!("--{key}") {
            return it.next();
        }
    }
    None
}
fn arg<T: std::str::FromStr>(key: &str, def: T) -> T {
    arg_str(key).and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// Synthetic Poisson arrivals (exponential inter-arrival), fixed ISL/OSL.
fn gen_arrivals(n: usize, rate_per_ms: f64, isl: usize, osl: usize, seed: u64) -> Vec<Request> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut t = 0.0f64;
    (0..n)
        .map(|i| {
            let u: f64 = rng.gen::<f64>().max(1e-12);
            t += -u.ln() / rate_per_ms;
            Request::new(i as u64, t, isl, osl)
        })
        .collect()
}

fn main() -> anyhow::Result<()> {
    let total: usize = arg("total-workers", 8);
    let n: usize = arg("requests", 500);
    let rate_s: f64 = arg("rate", 200.0);
    let isl: usize = arg("isl", 1024);
    let osl: usize = arg("osl", 128);
    let kv_cap: usize = arg("kv-capacity", 500_000);
    let policy: String = arg_str("policy").unwrap_or_else(|| "round_robin".into());
    let seed: u64 = arg("seed", 42);
    let rate_ms = rate_s / 1000.0;

    println!(
        "ATOMSim tier-1  |  model=dsv4  policy={policy}  total_workers={total}  \
         requests={n}  rate={rate_s}/s  ISL={isl}  OSL={osl}"
    );
    println!("timing: AnalyticalPerfModel (tier-1 placeholder, uncalibrated — swap NpzPerfModel for real)\n");

    println!(
        "{:>7} | {:>6} | {:>15} | {:>15} | {:>16}",
        "P:D", "done", "TTFT p50/p99", "ITL p50/p99", "E2E p50/p99"
    );
    println!("{}", "-".repeat(72));

    let fmt = |d: &Option<Dist>| {
        d.map(|x| format!("{:.0}/{:.0}", x.p50, x.p99))
            .unwrap_or_else(|| "-".into())
    };

    for np in 1..total {
        let nd = total - np;
        let arrivals = gen_arrivals(n, rate_ms, isl, osl, seed);
        let cfg = Config {
            num_prefill: np,
            num_decode: nd,
            policy: policy.clone(),
            model: "dsv4".into(),
            decode_kv_capacity: kv_cap,
            handoff_ms: 2.0,
        };
        let rt = Runtime::new(
            cfg,
            Box::new(AnalyticalPerfModel::default()),
            Box::new(FixedCapacityKv::new(kv_cap)),
        )?;
        let done = rt.run(arrivals);
        let rep = Report::from_completed(&done);
        println!(
            "{:>7} | {:>6} | {:>15} | {:>15} | {:>16}",
            format!("{np}:{nd}"),
            rep.completed,
            fmt(&rep.ttft_ms),
            fmt(&rep.itl_ms),
            fmt(&rep.e2e_ms),
        );
    }

    println!("\n(P:D = prefill:decode worker split; lower is better; tier-1 timing is illustrative)");
    Ok(())
}

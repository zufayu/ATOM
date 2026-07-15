//! ATOMSim CLI entrypoint (M1 skeleton).
//!
//! Tier-1 goal: DES loop over synthetic/trace load -> NPZ timing -> collector
//! P50/P99. Right now this only proves the atomesh-policy linkage; the DES
//! pipeline is filled in incrementally.

fn main() -> anyhow::Result<()> {
    let name = std::env::args().nth(1).unwrap_or_else(|| "round_robin".to_string());
    let policy = atomsim::make_policy(&name)
        .ok_or_else(|| anyhow::anyhow!("unknown policy: {name}"))?;
    println!("atomsim skeleton OK — linked atomesh production policy: {}", policy.name());
    Ok(())
}

//! Disaggregated DES runtime — the main event loop.
//!
//! Next-event time advance over merged (arrivals, scheduled events). Request
//! lifecycle: arrival → prefill (serial per worker, queued) → first token/TTFT
//! → KV-transfer handoff → decode (concurrent per worker, KV-capacity gated) →
//! per-token ITL until osl → done.
//!
//! TIER-1 SIMPLIFICATIONS (isolated, tier-2 replaces without touching the loop):
//! - prefill is one-pass-per-request serial (no chunked/continuous batching);
//!   this still exposes prefill-worker-count → TTFT queueing.
//! - decode is concurrent but per-request-independent; the batch↔KV↔NPZ closure
//!   is approximated by feeding a worker's aggregate active_kv into decode ITL,
//!   which exposes decode-worker-count → ITL pressure. Exact continuous batching
//!   is the tier-2 hard core.

use std::collections::{HashMap, VecDeque};

use crate::clock::{Clock, EventKind, ReqId, Stage};
use crate::kv::KvAdmission;
use crate::perf_model::PerfModel;
use crate::request::Request;
use crate::router::Router;
use crate::worker::make_worker_pool;

pub struct Config {
    pub num_prefill: usize,
    pub num_decode: usize,
    pub policy: String,
    pub model: String,
    /// KV token capacity per decode worker.
    pub decode_kv_capacity: usize,
    /// Fixed prefill→decode KV-transfer delay (ms). Tier-2: α-β bandwidth model.
    pub handoff_ms: f64,
}

pub struct Runtime {
    clock: Clock,
    requests: HashMap<ReqId, Request>,
    prefill_router: Router,
    decode_router: Router,
    perf: Box<dyn PerfModel>,
    kv: Box<dyn KvAdmission>,
    // prefill: serial per worker (busy flag + FIFO queue)
    prefill_busy: Vec<bool>,
    prefill_queue: Vec<VecDeque<ReqId>>,
    // decode: concurrent per worker, gated by KV capacity
    decode_active_kv: Vec<usize>,
    decode_queue: Vec<VecDeque<ReqId>>,
    handoff_ms: f64,
    completed: Vec<Request>,
}

impl Runtime {
    pub fn new(cfg: Config, perf: Box<dyn PerfModel>, kv: Box<dyn KvAdmission>) -> anyhow::Result<Self> {
        let pw = make_worker_pool(cfg.num_prefill, true, &cfg.model, "prefill");
        let dw = make_worker_pool(cfg.num_decode, false, &cfg.model, "decode");
        let pp = crate::make_policy(&cfg.policy)
            .ok_or_else(|| anyhow::anyhow!("unknown policy: {}", cfg.policy))?;
        let dp = crate::make_policy(&cfg.policy)
            .ok_or_else(|| anyhow::anyhow!("unknown policy: {}", cfg.policy))?;
        Ok(Self {
            clock: Clock::new(),
            requests: HashMap::new(),
            prefill_router: Router::new(pp, pw),
            decode_router: Router::new(dp, dw),
            perf,
            kv,
            prefill_busy: vec![false; cfg.num_prefill],
            prefill_queue: vec![VecDeque::new(); cfg.num_prefill],
            decode_active_kv: vec![0; cfg.num_decode],
            decode_queue: vec![VecDeque::new(); cfg.num_decode],
            handoff_ms: cfg.handoff_ms,
            completed: Vec::new(),
        })
    }

    /// Run the simulation over `arrivals` (any order; sorted internally by
    /// arrival time). Returns completed requests with timing populated.
    pub fn run(mut self, mut arrivals: Vec<Request>) -> Vec<Request> {
        arrivals.sort_by(|a, b| {
            a.arrival_ms
                .partial_cmp(&b.arrival_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut ai = 0usize;
        loop {
            let next_arr = arrivals.get(ai).map(|r| r.arrival_ms);
            let next_evt = self.clock.peek_time();
            match (next_arr, next_evt) {
                (None, None) => break,
                (Some(a), Some(e)) if a <= e => {
                    self.clock.advance_to(a);
                    let r = arrivals[ai].clone();
                    ai += 1;
                    self.on_arrival(r);
                }
                (Some(a), None) => {
                    self.clock.advance_to(a);
                    let r = arrivals[ai].clone();
                    ai += 1;
                    self.on_arrival(r);
                }
                (_, Some(_)) => {
                    if let Some((_t, ev)) = self.clock.pop() {
                        self.on_event(ev);
                    }
                }
            }
        }
        self.completed
    }

    fn on_arrival(&mut self, r: Request) {
        let w = match self.prefill_router.pick() {
            Some(w) => w,
            None => return,
        };
        self.prefill_router.workers[w].increment_load();
        let id = r.id;
        self.requests.insert(id, r);
        self.prefill_queue[w].push_back(id);
        self.try_start_prefill(w);
    }

    fn try_start_prefill(&mut self, w: usize) {
        if self.prefill_busy[w] {
            return;
        }
        let Some(id) = self.prefill_queue[w].pop_front() else {
            return;
        };
        self.prefill_busy[w] = true;
        let now = self.clock.now();
        let isl = self.requests[&id].isl;
        if let Some(r) = self.requests.get_mut(&id) {
            r.start_prefill(w);
        }
        let dur = self.perf.prefill_ms(isl);
        self.clock.schedule(
            now + dur,
            EventKind::WorkerCompletion {
                worker: w,
                request: id,
                stage: Stage::Prefill,
            },
        );
    }

    fn on_prefill_done(&mut self, w: usize, id: ReqId) {
        self.prefill_busy[w] = false;
        self.prefill_router.workers[w].decrement_load();
        let now = self.clock.now();
        if let Some(r) = self.requests.get_mut(&id) {
            r.record_token(now); // first token → TTFT anchor
            r.queue_decode();
        }
        self.clock
            .schedule(now + self.handoff_ms, EventKind::DecodeHandoff { request: id });
        self.try_start_prefill(w); // next queued prefill on this worker
    }

    fn on_handoff(&mut self, id: ReqId) {
        let osl = self.requests[&id].osl;
        if osl <= 1 {
            // first token already emitted at prefill; nothing left to decode
            let now = self.clock.now();
            if let Some(r) = self.requests.get_mut(&id) {
                r.mark_done(now);
            }
            if let Some(r) = self.requests.remove(&id) {
                self.completed.push(r);
            }
            return;
        }
        let w = match self.decode_router.pick() {
            Some(w) => w,
            None => return,
        };
        self.decode_router.workers[w].increment_load();
        self.decode_queue[w].push_back(id);
        self.try_admit_decode(w);
    }

    fn try_admit_decode(&mut self, w: usize) {
        while let Some(&id) = self.decode_queue[w].front() {
            let (isl, osl) = {
                let r = &self.requests[&id];
                (r.isl, r.osl)
            };
            let req_kv = isl + osl;
            if !self.kv.can_admit(self.decode_active_kv[w], req_kv) {
                break; // KV full — wait for a completion to free space
            }
            self.decode_queue[w].pop_front();
            self.decode_active_kv[w] += req_kv;
            let now = self.clock.now();
            if let Some(r) = self.requests.get_mut(&id) {
                r.start_decode(w);
            }
            let ctx = isl + 1;
            let itl = self.perf.decode_itl_ms(self.decode_active_kv[w], ctx);
            self.clock.schedule(
                now + itl,
                EventKind::WorkerCompletion {
                    worker: w,
                    request: id,
                    stage: Stage::Decode,
                },
            );
        }
    }

    fn on_decode_token(&mut self, w: usize, id: ReqId) {
        let now = self.clock.now();
        let (isl, osl, toks) = {
            let r = self.requests.get_mut(&id).expect("decode req exists");
            r.record_token(now);
            (r.isl, r.osl, r.tokens_generated)
        };
        if toks < osl {
            let ctx = isl + toks;
            let itl = self.perf.decode_itl_ms(self.decode_active_kv[w], ctx);
            self.clock.schedule(
                now + itl,
                EventKind::WorkerCompletion {
                    worker: w,
                    request: id,
                    stage: Stage::Decode,
                },
            );
        } else {
            // request finished
            let req_kv = isl + osl;
            self.decode_active_kv[w] = self.decode_active_kv[w].saturating_sub(req_kv);
            self.decode_router.workers[w].decrement_load();
            self.decode_router.on_complete(w, true);
            if let Some(r) = self.requests.get_mut(&id) {
                r.mark_done(now);
            }
            if let Some(r) = self.requests.remove(&id) {
                self.completed.push(r);
            }
            self.try_admit_decode(w); // freed KV → admit any waiting request
        }
    }

    fn on_event(&mut self, ev: EventKind) {
        match ev {
            EventKind::WorkerCompletion {
                worker,
                request,
                stage,
            } => match stage {
                Stage::Prefill => self.on_prefill_done(worker, request),
                Stage::Decode => self.on_decode_token(worker, request),
            },
            EventKind::DecodeHandoff { request } => self.on_handoff(request),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf_model::AnalyticalPerfModel;
    use crate::kv::FixedCapacityKv;

    fn run_n(num_prefill: usize, num_decode: usize, n_req: usize) -> Vec<Request> {
        let cfg = Config {
            num_prefill,
            num_decode,
            policy: "round_robin".into(),
            model: "dsv4".into(),
            decode_kv_capacity: 1_000_000,
            handoff_ms: 2.0,
        };
        let rt = Runtime::new(
            cfg,
            Box::new(AnalyticalPerfModel::default()),
            Box::new(FixedCapacityKv::new(1_000_000)),
        )
        .unwrap();
        let arrivals: Vec<Request> = (0..n_req)
            .map(|i| Request::new(i as u64, i as f64 * 5.0, 1024, 32))
            .collect();
        rt.run(arrivals)
    }

    #[test]
    fn all_requests_complete_with_timing() {
        let done = run_n(2, 2, 20);
        assert_eq!(done.len(), 20);
        for r in &done {
            assert!(r.is_done());
            assert!(r.ttft_ms().unwrap() > 0.0);
            assert!(r.e2e_ms().unwrap() >= r.ttft_ms().unwrap());
            // osl=32 → 32 total tokens (1 at prefill + 31 decode)
            assert_eq!(r.tokens_generated, 32);
        }
    }

    #[test]
    fn fewer_decode_workers_raises_itl() {
        // more decode workers → lower per-worker KV pressure → lower mean ITL
        let many = run_n(2, 8, 40);
        let few = run_n(2, 1, 40);
        let mean_itl = |v: &[Request]| {
            let its: Vec<f64> = v.iter().filter_map(|r| r.mean_itl_ms()).collect();
            its.iter().sum::<f64>() / its.len() as f64
        };
        assert!(
            mean_itl(&few) >= mean_itl(&many),
            "few-decode ITL {} should be >= many-decode ITL {}",
            mean_itl(&few),
            mean_itl(&many)
        );
    }
}

#!/usr/bin/env python3
"""Convert sglang benchmark_serving JSON -> mocker NPZ (PerfModel::Interpolated).

M0 deliverable. Input = the per-config JSON files that `run_benchmark.sh` drops
into RESULT_DIR (one `pd-mesh-{ISL}-{OSL}-{CONC}-{ratio}.json` per grid point,
sglang `benchmark_serving.py --save-result` format).

Output NPZ schema — MUST match dynamo `lib/mocker/src/common/perf_model.rs`
`PerfModel::from_npz` (the M1 fork target), verified against that source:

    prefill_isl              1D f64  input-seq-length axis
    prefill_ttft_ms          1D f64  TTFT ms, 1:1 with prefill_isl
    decode_active_kv_tokens  1D f64  active-KV-token axis (grid ROWS, x)
    decode_context_length    1D f64  context-length axis   (grid COLS, y)
    decode_itl               2D f64  ITL ms, shape (len(active_kv), len(ctx))

perf_model.rs asserts decode_itl.nrows()==len(active_kv) and
decode_itl.ncols()==len(context_length) and bails otherwise, so the grid must be
rectangular. We enforce the same here before writing.

NOTE on the two dynamo NPZ formats — the planner profiler's `raw_data.npz`
(`x_kv_usage`/`y_context_length`/`z_itl`, 1D scatter, kv as a 0..1 ratio) is a
DIFFERENT schema and is NOT what mocker reads. Do not target it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import tempfile

import numpy as np

# --- decode scatter -> 2D grid mapping assumptions (M0) ----------------------
# The benchmark gives scattered (ISL, OSL, CONC) -> mean_itl_ms points, but the
# perf model wants a rectangular grid over (active_kv_tokens, context_length).
# These two lines are the entire modeling choice for that mapping; when the
# assumption changes (e.g. real batch_size telemetry replaces the estimate),
# change ONLY here.
#
#   context_length   ~= ISL + OSL * CTX_OSL_FRACTION   (avg ctx during decode)
#   active_kv_tokens ~= CONC * context_length          (concurrent KV footprint)
CTX_OSL_FRACTION = 0.5

FNAME_RE = re.compile(r"pd-mesh-(\d+)-(\d+)-(\d+)-([\d.]+)\.json$")


def _get(d: dict, *keys, default=None):
    """First present key wins; tolerates sglang field-name drift."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def load_samples(result_dir: str) -> list[dict]:
    """Read every pd-mesh-*.json into a normalized record.

    JSON fields are authoritative; the filename is a fallback / cross-check.
    """
    files = sorted(glob.glob(os.path.join(result_dir, "pd-mesh-*.json")))
    if not files:
        raise SystemExit(f"no pd-mesh-*.json found in {result_dir}")
    out = []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        m = FNAME_RE.search(os.path.basename(f))
        isl = _get(d, "random_input_len", "input_len")
        osl = _get(d, "random_output_len", "output_len")
        conc = _get(d, "max_concurrency", "concurrency")
        if isl is None and m:
            isl = int(m.group(1))
        if osl is None and m:
            osl = int(m.group(2))
        if conc is None and m:
            conc = int(m.group(3))
        ttft = _get(d, "mean_ttft_ms")
        itl = _get(d, "mean_itl_ms")
        if None in (isl, osl, conc, ttft, itl):
            print(f"[warn] skip {os.path.basename(f)}: missing fields", file=sys.stderr)
            continue
        out.append(
            dict(isl=int(isl), osl=int(osl), conc=int(conc),
                 ttft_ms=float(ttft), itl_ms=float(itl), src=os.path.basename(f))
        )
    if not out:
        raise SystemExit(f"{len(files)} files found but none had usable fields")
    return out


def build_prefill(samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """TTFT curve over ISL. Use the lowest-concurrency sample per ISL — it is the
    closest to a single-request prefill (high conc TTFT is inflated by queueing).

    Caveat: perf_model.rs keys prefill on aggregate tokens (batch*new_tokens) and
    extrapolates past the sampled range, so at runtime batch>1 rides the linear
    tail. M0 accepts that; widen ISL_LIST to reduce extrapolation.
    """
    by_isl: dict[int, dict] = {}
    for s in samples:
        cur = by_isl.get(s["isl"])
        if cur is None or s["conc"] < cur["conc"]:
            by_isl[s["isl"]] = s
    isls = sorted(by_isl)
    x = np.array(isls, dtype=np.float64)
    y = np.array([by_isl[i]["ttft_ms"] for i in isls], dtype=np.float64)
    return x, y


def build_decode_grid(samples: list[dict]):
    """Scatter (active_kv, ctx, itl) -> rectangular grid via per-ctx 1D interp.

    ctx axis = unique context_length values (one per ISL).
    active_kv axis = union of all sampled active_kv values, sorted.
    Each ctx column is filled by interpolating that ctx's (active_kv, itl) curve
    onto the shared active_kv axis (np.interp: linear inside, flat-clamps ends).
    """
    pts = []
    for s in samples:
        ctx = s["isl"] + s["osl"] * CTX_OSL_FRACTION
        active_kv = s["conc"] * ctx
        pts.append((active_kv, ctx, s["itl_ms"]))

    ctx_axis = np.array(sorted({p[1] for p in pts}), dtype=np.float64)
    active_axis = np.array(sorted({p[0] for p in pts}), dtype=np.float64)

    itl = np.full((active_axis.size, ctx_axis.size), np.nan, dtype=np.float64)
    for j, ctx in enumerate(ctx_axis):
        col = sorted((p[0], p[2]) for p in pts if p[1] == ctx)
        xs = np.array([c[0] for c in col], dtype=np.float64)
        ys = np.array([c[1] for c in col], dtype=np.float64)
        if xs.size == 1:
            print(f"[warn] ctx={ctx:.0f} has 1 conc point; column is constant",
                  file=sys.stderr)
        itl[:, j] = np.interp(active_axis, xs, ys)  # flat-clamps outside [xs]
    return active_axis, ctx_axis, itl


def convert(result_dir: str, out_path: str) -> None:
    samples = load_samples(result_dir)
    p_isl, p_ttft = build_prefill(samples)
    d_active, d_ctx, d_itl = build_decode_grid(samples)

    # mirror perf_model.rs::from_npz dimension asserts before writing
    assert p_isl.shape == p_ttft.shape, "prefill axis/value length mismatch"
    assert d_itl.shape == (d_active.size, d_ctx.size), (
        f"decode grid {d_itl.shape} != ({d_active.size},{d_ctx.size})")
    assert not np.isnan(d_itl).any(), "decode grid has NaN holes"

    np.savez(
        out_path,
        prefill_isl=p_isl,
        prefill_ttft_ms=p_ttft,
        decode_active_kv_tokens=d_active,
        decode_context_length=d_ctx,
        decode_itl=d_itl,
    )
    print(f"[ok] wrote {out_path}")
    print(f"     prefill: {p_isl.size} points, ISL {p_isl.min():.0f}..{p_isl.max():.0f}")
    print(f"     decode : {d_itl.shape[0]}x{d_itl.shape[1]} grid, "
          f"active_kv {d_active.min():.0f}..{d_active.max():.0f}, "
          f"ctx {d_ctx.min():.0f}..{d_ctx.max():.0f}")


# --- self test: synthesize benchmark JSON, round-trip, verify mocker schema ---
def self_test() -> None:
    isl_list = [1024, 8192]
    conc_list = [16, 32, 64]
    osl = 1024
    with tempfile.TemporaryDirectory() as td:
        for isl in isl_list:
            for conc in conc_list:
                # plausible synthetic timings: TTFT grows with ISL, ITL with conc
                rec = dict(
                    random_input_len=isl, random_output_len=osl,
                    max_concurrency=conc,
                    mean_ttft_ms=20 + isl * 0.02,
                    mean_itl_ms=5 + conc * 0.3 + isl * 0.001,
                )
                fn = f"pd-mesh-{isl}-{osl}-{conc}-0.8.json"
                with open(os.path.join(td, fn), "w") as fh:
                    json.dump(rec, fh)
        out = os.path.join(td, "test.npz")
        convert(td, out)
        d = np.load(out)
        need = {"prefill_isl", "prefill_ttft_ms", "decode_active_kv_tokens",
                "decode_context_length", "decode_itl"}
        assert need <= set(d.files), f"missing keys: {need - set(d.files)}"
        assert d["decode_itl"].shape == (
            d["decode_active_kv_tokens"].size, d["decode_context_length"].size)
        assert d["prefill_isl"].size == len(isl_list)
        for k in d.files:
            assert d[k].dtype == np.float64, f"{k} not f64"
        print("[self-test] PASS — 5 keys present, grid rectangular, all f64")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-dir", help="dir with pd-mesh-*.json")
    ap.add_argument("--out", help="output .npz path")
    ap.add_argument("--self-test", action="store_true",
                    help="synthesize samples and verify the pipeline end-to-end")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.result_dir and args.out):
        ap.error("need --result-dir and --out (or --self-test)")
    convert(args.result_dir, args.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

# ATOMSim M0: profile an ATOM PD-disagg deployment and emit a mocker NPZ.
#
# Lives alongside start_prefill/decode/router.sh + run_benchmark.sh and reuses
# them. Orchestrates:
#   (optional launch P/D/router) -> barrier (wait ready)
#     -> run_benchmark.sh sweep -> converter.py -> NPZ
#
# Two modes:
#   default        : P/D/router already running elsewhere; just barrier+sweep+convert
#   LOCAL_LAUNCH=1 : launch prefill+decode+router on THIS node (single-node debug),
#                    then barrier+sweep+convert, then tear them down
#
# Required env:
#   MODEL_PATH          model path (passed through to benchmark + launch)
#   NPZ_HW              hw tag for NPZ filename, e.g. mi355x
#   NPZ_MODEL           model tag for NPZ filename, e.g. dsv4
#   PREFILL_TP DECODE_TP   TP degrees (encoded in NPZ filename, not axes)
#
# Optional env (defaults):
#   ROUTER_PORT=8000  PREFILL_PORT=8010  DECODE_PORT=8020
#   ISL_LIST=1024,8192  OSL=1024  CONC_LIST=1,16,32,64
#   RESULT_DIR=./benchmark_results  OUT_DIR=.
#   WAIT_TIMEOUT=900
#   LOCAL_LAUNCH=      (set=1 to launch servers here)
#   PREFILL_IP DECODE_IP   required when LOCAL_LAUNCH=1

: "${MODEL_PATH:?}"
: "${NPZ_HW:?}"
: "${NPZ_MODEL:?}"
: "${PREFILL_TP:?}"
: "${DECODE_TP:?}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The start_*.sh / run_benchmark.sh scripts live next to this one.
ATOM_SCRIPTS="${ATOM_SCRIPTS:-${HERE}}"
CONVERTER="${HERE}/converter.py"

ROUTER_PORT="${ROUTER_PORT:-8000}"
PREFILL_PORT="${PREFILL_PORT:-8010}"
DECODE_PORT="${DECODE_PORT:-8020}"
ISL_LIST="${ISL_LIST:-1024,8192}"
OSL="${OSL:-1024}"
# conc=1 point matters: it gives the near-single-request prefill TTFT curve.
CONC_LIST="${CONC_LIST:-1,16,32,64}"
RESULT_DIR="${RESULT_DIR:-./benchmark_results}"
OUT_DIR="${OUT_DIR:-.}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-900}"
LOCAL_LAUNCH="${LOCAL_LAUNCH:-}"

NPZ_OUT="${OUT_DIR}/${NPZ_HW}_${PREFILL_TP}P_${DECODE_TP}D_${NPZ_MODEL}.npz"

LAUNCHED_PIDS=()
cleanup() {
    if [[ -n "${LOCAL_LAUNCH}" && ${#LAUNCHED_PIDS[@]} -gt 0 ]]; then
        echo "[sim] tearing down launched servers: ${LAUNCHED_PIDS[*]}"
        kill "${LAUNCHED_PIDS[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Poll a health endpoint until it answers 200 or WAIT_TIMEOUT elapses.
wait_ready() {
    local name="$1" url="$2" waited=0
    echo "[sim] waiting for ${name} at ${url} (timeout ${WAIT_TIMEOUT}s)"
    while true; do
        if curl -fsS -o /dev/null "${url}" 2>/dev/null; then
            echo "[sim] ${name} ready (${waited}s)"
            return 0
        fi
        if (( waited >= WAIT_TIMEOUT )); then
            echo "[sim] ERROR: ${name} not ready after ${WAIT_TIMEOUT}s" >&2
            return 1
        fi
        sleep 5; waited=$((waited + 5))
    done
}

if [[ -n "${LOCAL_LAUNCH}" ]]; then
    : "${PREFILL_IP:?LOCAL_LAUNCH needs PREFILL_IP}"
    : "${DECODE_IP:?LOCAL_LAUNCH needs DECODE_IP}"
    echo "[sim] LOCAL_LAUNCH: starting prefill / decode / router on this node"

    PREFILL_IP="${PREFILL_IP}" MODEL_PATH="${MODEL_PATH}" PREFILL_TP="${PREFILL_TP}" \
        PREFILL_PORT="${PREFILL_PORT}" bash "${ATOM_SCRIPTS}/start_prefill.sh" &
    LAUNCHED_PIDS+=($!)
    DECODE_IP="${DECODE_IP}" MODEL_PATH="${MODEL_PATH}" DECODE_TP="${DECODE_TP}" \
        DECODE_PORT="${DECODE_PORT}" bash "${ATOM_SCRIPTS}/start_decode.sh" &
    LAUNCHED_PIDS+=($!)

    wait_ready "prefill" "http://127.0.0.1:${PREFILL_PORT}/health"
    wait_ready "decode"  "http://127.0.0.1:${DECODE_PORT}/health"

    PREFILL_IP="${PREFILL_IP}" DECODE_IP="${DECODE_IP}" \
        PREFILL_PORT="${PREFILL_PORT}" DECODE_PORT="${DECODE_PORT}" \
        ROUTER_PORT="${ROUTER_PORT}" bash "${ATOM_SCRIPTS}/start_router.sh" &
    LAUNCHED_PIDS+=($!)
fi

# Barrier: router serving /v1/models means the whole PD chain is up.
wait_ready "router" "http://127.0.0.1:${ROUTER_PORT}/v1/models"

echo "[sim] running sweep ISL=[${ISL_LIST}] OSL=${OSL} CONC=[${CONC_LIST}]"
MODEL_PATH="${MODEL_PATH}" ROUTER_PORT="${ROUTER_PORT}" \
    ISL_LIST="${ISL_LIST}" OSL="${OSL}" CONC_LIST="${CONC_LIST}" \
    RESULT_DIR="${RESULT_DIR}" bash "${ATOM_SCRIPTS}/run_benchmark.sh"

echo "[sim] converting ${RESULT_DIR} -> ${NPZ_OUT}"
python3 "${CONVERTER}" --result-dir "${RESULT_DIR}" --out "${NPZ_OUT}"

echo "[sim] done: ${NPZ_OUT}"

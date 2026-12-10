#!/usr/bin/env bash
# Same-session comparison: the Rust engine (f32 default and f16) interleaved with the fastest
# Python baseline (mlx-audio fp32), so the headline ratio is measured under the same conditions.
# Each run goes through bench/run_rust.sh or bench/run_baselines.sh (same protocol: fresh process,
# `heavy /usr/bin/time -l`, contention sampled), one run per call, into $RESULTS (default
# bench/results/session_d) so the earlier raw records are kept.
#
#   cache-warm: rust f32, rust f16, mlx-fp32 (untimed)
#   rep r = 1..REPS: rust f32 r, rust f16 r, then mlx-fp32 r while r <= BASE_REPS
#   then: model-resident passes and short-sentence latency for rust f32 and f16
#
# Before every run it waits (up to QUIET_WAIT s) until no other heavy job runs, no process matching
# QUIET_PGREP runs (default: the other project's TTS worker, which runs outside `heavy`) and the
# 1-min load is below QUIET_LOAD. Processes matching QUIET_PGREP that appear *during* a run are
# appended to that run's .contention file, so the summarizers mark the run as contended.
#
#   bench/run_session.sh                      # REPS=5 BASE_REPS=3
#   oracle/.venv/bin/python bench/summarize_session.py
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export RESULTS="${RESULTS:-$ROOT/bench/results/session_d}"
REPS="${REPS:-5}"
BASE_REPS="${BASE_REPS:-3}"
QUIET_WAIT="${QUIET_WAIT:-1800}"
QUIET_LOAD="${QUIET_LOAD:-6}"
QUIET_PGREP="${QUIET_PGREP:-kokoro_batch_tts}"
PHASES="${SESSION_PHASES:-cold warm latency}"
mkdir -p "$RESULTS/raw"
# Build once, up front: run_rust.sh is called once per run here, and a cargo build right before a
# run (even a no-op one) adds ~0.4 s to the next process (re-linked binary), so it must not build.
heavy cargo build --release -p kokoro-cli || exit 1
export SKIP_BUILD=1

quiet() {
  local w=0
  while [ $w -lt "$QUIET_WAIT" ]; do
    local load; load=$(sysctl -n vm.loadavg | awk '{print int($2)}')
    if ! heavy status 2>/dev/null | grep -qE '^ *(running|queued)' \
       && ! pgrep -f "$QUIET_PGREP" >/dev/null && [ "$load" -lt "$QUIET_LOAD" ]; then
      return 0
    fi
    sleep 5; w=$((w + 5))
  done
  echo "  (machine not quiet after ${QUIET_WAIT}s; running anyway)" >&2
}

# one_run <run name as the runner will write it> <command...>
one_run() {
  local name=$1; shift
  quiet
  local ext="$RESULTS/raw/$name.external"
  : > "$ext"
  ( while sleep 2; do
      pgrep -fl "$QUIET_PGREP" 2>/dev/null | grep -v pgrep | while read -r pid rest; do
        echo "$(date +%T) running 0 0s external:$pid ${rest:0:80}"
      done >> "$ext"
    done ) &
  local sampler=$!
  "$@"
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  if [ -s "$ext" ]; then cat "$ext" >> "$RESULTS/raw/$name.contention"; fi
}

rust() {  # <rep|cachewarm> <tag> <args>
  local rep=$1 tag=$2 args=$3
  if [ "$rep" = cachewarm ]; then
    one_run "cold-rust-cachewarm$tag" env PHASES=cold REPS=0 TAG="$tag" RUST_ARGS="$args" "$ROOT/bench/run_rust.sh"
  else
    one_run "cold-rust$tag-r$rep" env PHASES=cold SKIP_CACHEWARM=1 REPS=1 REP_START="$rep" TAG="$tag" RUST_ARGS="$args" "$ROOT/bench/run_rust.sh"
  fi
}

base() {  # <rep|cachewarm>
  local rep=$1
  if [ "$rep" = cachewarm ]; then
    # run_baselines.sh does its cache-warm run before the reps; REPS=0 runs only that
    one_run "cold-mlx-fp32-cachewarm" env PHASES=cold REPS=0 CONFIGS=mlx-fp32 "$ROOT/bench/run_baselines.sh"
  else
    one_run "cold-mlx-fp32-r$rep" env PHASES=cold SKIP_CACHEWARM=1 REPS=1 REP_START="$rep" CONFIGS=mlx-fp32 "$ROOT/bench/run_baselines.sh"
  fi
}

for phase in $PHASES; do
  case $phase in
    cold)
      rust cachewarm "-d" ""
      rust cachewarm "-d-f16" "--precision f16"
      base cachewarm
      for r in $(seq 1 "$REPS"); do
        rust "$r" "-d" ""
        rust "$r" "-d-f16" "--precision f16"
        [ "$r" -le "$BASE_REPS" ] && base "$r"
      done
      ;;
    warm)
      one_run "warm-rust-d" env PHASES=warm TAG=-d "$ROOT/bench/run_rust.sh"
      one_run "warm-rust-d-f16" env PHASES=warm TAG=-d-f16 RUST_ARGS="--precision f16" "$ROOT/bench/run_rust.sh"
      ;;
    latency)
      one_run "latency-rust-d" env PHASES=latency TAG=-d "$ROOT/bench/run_rust.sh"
      one_run "latency-rust-d-f16" env PHASES=latency TAG=-d-f16 RUST_ARGS="--precision f16" "$ROOT/bench/run_rust.sh"
      ;;
  esac
done
echo "session done: $RESULTS" >&2

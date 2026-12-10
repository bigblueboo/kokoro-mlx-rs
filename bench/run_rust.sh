#!/usr/bin/env bash
# Rust engine benchmark, same protocol as bench/run_baselines.sh (see bench/BASELINE.md):
#
#   cold     1 untimed run (disk cache warm-up), then REPS timed fresh processes of the whole
#            command `kokoro synth corpus -o out.wav --stats …` (frontend + model load + all lines
#            + one 24 kHz 16-bit WAV), each as `heavy /usr/bin/time -l …` (queue time not counted).
#   warm     one process: 1 untimed warm-up pass, then WARM_PASSES timed passes (model resident;
#            each pass includes G2P and writing the WAV), `kokoro bench --mode warm`.
#   latency  one process on bench/corpus_short.txt: 1 untimed pass, then LAT_REPS repetitions of
#            every sentence, text in -> audio on the host (`kokoro bench --mode latency`).
#
# Raw records: bench/results/raw/<run>.{json,err,meta,contention} (json = --stats / bench output).
# Summary + Markdown table: oracle/.venv/bin/python bench/summarize_rust.py
#
#   bench/run_rust.sh                       # cold (REPS=5) + warm + latency
#   PHASES=cold REPS=3 REP_START=6 SKIP_CACHEWARM=1 bench/run_rust.sh
#   QUIET_WAIT=1200 bench/run_rust.sh       # before each run, wait (up to N s) until no other heavy
#                                           # job is running and the 1-min load is < 8
#   RUST_ARGS="--precision f16" TAG=-f16 bench/run_rust.sh   # extra CLI options for every run
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="${RESULTS:-$ROOT/bench/results}"
WAV_DIR="${WAV_DIR:-${TMPDIR:-/tmp}/kokoro-bench-wav}"
PHASES="${PHASES:-cold warm latency}"
REPS="${REPS:-5}"
WARM_PASSES="${WARM_PASSES:-3}"
LAT_REPS="${LAT_REPS:-5}"
TAG="${TAG:-}"
RUST_ARGS="${RUST_ARGS:-}"
BIN="$ROOT/target/release/kokoro"
FULL="$ROOT/bench/corpus_alice_ch1-3.txt"
SHORT="$ROOT/bench/corpus_short.txt"
export HF_HUB_OFFLINE=1

mkdir -p "$RESULTS/raw" "$WAV_DIR"
# SKIP_BUILD=1 when the caller built already: a (no-op) cargo build right before a run re-links the
# binary and costs the next process ~0.4 s before main (measured), so build once, then run.
[ "${SKIP_BUILD:-0}" = 1 ] || { heavy cargo build --release -p kokoro-cli || exit 1; }

wait_quiet() {
  local limit=${QUIET_WAIT:-0} waited=0
  [ "$limit" -gt 0 ] || return 0
  while [ $waited -lt "$limit" ]; do
    local load; load=$(uptime | sed -E 's/.*load averages?: ([0-9]+).*/\1/')
    if ! heavy status 2>/dev/null | grep -qE '^ *(running|queued)' && [ "$load" -lt 8 ]; then return 0; fi
    sleep 10; waited=$((waited + 10))
  done
  echo "  (machine not quiet after ${limit}s; running anyway)" >&2
}

run() {  # name cmd...
  local name=$1; shift
  wait_quiet
  local cmd="$*"
  {
    echo "name=$name config=rust"
    echo "cmd=$cmd"
    echo "git_head=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)"
    echo "bin_sha256=$(shasum -a 256 "$BIN" | cut -d' ' -f1)"
    echo "date_start=$(date -u +%FT%TZ)"
    echo "uptime_start=$(uptime)"
    echo "heavy_status_start=$(heavy status 2>&1 | tr '\n' ' ')"
  } > "$RESULTS/raw/$name.meta"
  echo "[$(date +%T)] $name: $cmd" >&2
  local cont="$RESULTS/raw/$name.contention"
  : > "$cont"
  ( while sleep 2; do
      heavy status 2>/dev/null | grep -E '^ *running' | grep -v '/usr/bin/time -l' | sed "s/^/$(date +%T) /" >> "$cont"
    done ) &
  local sampler=$!
  # shellcheck disable=SC2086
  heavy /usr/bin/time -l $cmd > "$RESULTS/raw/$name.out" 2> "$RESULTS/raw/$name.err"
  local rc=$?
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  {
    echo "rc=$rc"
    echo "contention_samples=$(wc -l < "$cont" | tr -d ' ')"
    echo "contention_jobs=$(sed -E 's/^[0-9:]+ +running +[0-9]+ +[0-9hms]+ +//' "$cont" | sort -u | tr '\n' '|')"
    echo "date_end=$(date -u +%FT%TZ)"
    echo "uptime_end=$(uptime)"
    echo "heavy_status_end=$(heavy status 2>&1 | tr '\n' ' ')"
  } >> "$RESULTS/raw/$name.meta"
  grep -E '^ *[0-9.]+ real' "$RESULTS/raw/$name.err" | tail -1 | sed "s/^/  $name: /" >&2
  if [ $rc -eq 75 ]; then
    echo "  $name: stopped by the pressure breaker; waiting for pressure ok, then rerunning" >&2
    until heavy status | grep -q "pressure: ok"; do sleep 30; done
    run "$name" "$@"
  fi
  return 0
}

for phase in $PHASES; do
  case $phase in
    cold)
      cold_cmd() { echo "$BIN synth $FULL -o $WAV_DIR/$1.wav --stats $RESULTS/raw/$1.json $RUST_ARGS"; }
      [ "${SKIP_CACHEWARM:-0}" = 1 ] || run "cold-rust-cachewarm$TAG" $(cold_cmd "cold-rust-cachewarm$TAG")
      for rep in $( [ "$REPS" -gt 0 ] && seq "${REP_START:-1}" $(( ${REP_START:-1} + REPS - 1 )) ); do  # (BSD seq counts down if REPS=0)
        run "cold-rust$TAG-r$rep" $(cold_cmd "cold-rust$TAG-r$rep")
      done
      ;;
    warm)
      run "warm-rust$TAG" "$BIN" bench "$FULL" --mode warm --passes "$WARM_PASSES" -o "$WAV_DIR/warm-rust$TAG.wav" --stats "$RESULTS/raw/warm-rust$TAG.json" $RUST_ARGS
      ;;
    latency)
      run "latency-rust$TAG" "$BIN" bench "$SHORT" --mode latency --passes "$LAT_REPS" --stats "$RESULTS/raw/latency-rust$TAG.json" $RUST_ARGS
      ;;
    *) echo "unknown phase $phase" >&2 ;;
  esac
done
echo "done; summarize with: oracle/.venv/bin/python bench/summarize_rust.py" >&2

#!/usr/bin/env bash
# Baseline driver: upstream torch (cpu, mps) and mlx-audio Kokoro, whole-command timings.
#
# Every process is started through `heavy` (machine rule), and timed INSIDE heavy by
# /usr/bin/time -l, so time spent queued for a slot is not counted. Runs are strictly sequential.
#
# Phases (PHASES, space separated; default "cold warm latency"):
#   cold     per config: 1 untimed run (disk cache warm-up), then REPS timed fresh processes,
#            interleaved across configs (rep1: a b c, rep2: a b c, ...). Each run: import + model
#            load + one pass over its corpus + write one 24 kHz 16-bit WAV.
#   warm     per config: one process; 1 untimed warm-up pass, then WARM_PASSES timed passes.
#   latency  per config: one process on bench/corpus_short.txt; 1 untimed warm-up pass, then
#            LAT_REPS repetitions of every sentence; per-sentence latency median / p95.
#
# Raw records (stdout JSON, stderr incl. /usr/bin/time, `heavy status`, uptime) go to
# $RESULTS/raw/<run>.{json,err,meta}. Summarize with: python bench/summarize_baselines.py
#
# Usage:  bench/run_baselines.sh                      # everything (~1.5 h on an idle M4 Pro)
#         PHASES=cold REPS=5 bench/run_baselines.sh
#         CONFIGS="torch-cpu mlx-fp32" bench/run_baselines.sh
#         # extra cold reps r4..r5 without another cache-warm run (e.g. to replace contended runs):
#         PHASES=cold SKIP_CACHEWARM=1 REP_START=4 REPS=2 bench/run_baselines.sh
# Each run's <name>.contention lists other heavy jobs seen while it ran (sampled every 5 s); the
# summarizer marks those runs as contended and computes medians over uncontended runs.
# Note: heavy runs commands at low priority (nice), as it does for every heavy job.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$ROOT/oracle/.venv/bin/python}"
RESULTS="${RESULTS:-$ROOT/bench/results}"
WAV_DIR="${WAV_DIR:-${TMPDIR:-/tmp}/kokoro-bench-wav}"
PHASES="${PHASES:-cold warm latency}"
CONFIGS="${CONFIGS:-torch-cpu torch-mps mlx-fp32 mlx-bf16}"
REPS="${REPS:-3}"
WARM_PASSES="${WARM_PASSES:-3}"
LAT_REPS="${LAT_REPS:-5}"
FULL="$ROOT/bench/corpus_alice_ch1-3.txt"
CH1="$ROOT/bench/corpus_alice_ch1.txt"
SHORT="$ROOT/bench/corpus_short.txt"
# Per-config corpus override, e.g. CORPUS_torch_mps=$CH1 if a config takes > ~6 min per run.
export HF_HUB_OFFLINE=1   # resolve the HF cache locally; no network round-trips inside the timing
export TOKENIZERS_PARALLELISM=false

mkdir -p "$RESULTS/raw" "$WAV_DIR"

corpus_for() {
  local var="CORPUS_${1//-/_}"
  echo "${!var:-$FULL}"
}

cmd_for() {  # config mode corpus out-wav [extra...]
  local cfg=$1 mode=$2 corpus=$3 out=$4; shift 4
  case $cfg in
    torch-cpu) echo "$PY $ROOT/bench/baseline_torch.py --device cpu --mode $mode --corpus $corpus --out $out $*" ;;
    torch-mps) echo "$PY $ROOT/bench/baseline_torch.py --device mps --mode $mode --corpus $corpus --out $out $*" ;;
    mlx-fp32)  echo "$PY $ROOT/bench/baseline_mlx_audio.py --dtype checkpoint --mode $mode --corpus $corpus --out $out $*" ;;
    mlx-bf16)  echo "$PY $ROOT/bench/baseline_mlx_audio.py --dtype bfloat16 --mode $mode --corpus $corpus --out $out $*" ;;
    *) echo "unknown config $cfg" >&2; return 1 ;;
  esac
}

run() {  # name config mode corpus [extra...]
  local name=$1 cfg=$2 mode=$3 corpus=$4; shift 4
  local out="$WAV_DIR/$name.wav"
  rm -f "$out"
  local cmd; cmd=$(cmd_for "$cfg" "$mode" "$corpus" "$out" --label "$name" "$@") || return 1
  {
    echo "name=$name config=$cfg mode=$mode corpus=$corpus"
    echo "cmd=$cmd"
    echo "date_start=$(date -u +%FT%TZ)"
    echo "uptime_start=$(uptime)"
    echo "heavy_status_start=$(heavy status 2>&1 | tr '\n' ' ')"
  } > "$RESULTS/raw/$name.meta"
  echo "[$(date +%T)] $name: $cmd" >&2
  # Contention sampler: heavy admits up to N jobs at once (other projects / sessions), so record
  # every other job `heavy status` shows while this run is going (every 5 s).
  local cont="$RESULTS/raw/$name.contention"
  : > "$cont"
  ( while sleep 5; do
      heavy status 2>/dev/null | grep -E '^ *running' | grep -v '/usr/bin/time -l' | sed "s/^/$(date +%T) /" >> "$cont"
    done ) &
  local sampler=$!
  # shellcheck disable=SC2086
  heavy /usr/bin/time -l $cmd > "$RESULTS/raw/$name.json" 2> "$RESULTS/raw/$name.err"
  local rc=$?
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  {
    echo "rc=$rc"
    echo "contention_samples=$(wc -l < "$cont" | tr -d ' ')"
    echo "contention_jobs=$(sed -E 's/^[0-9:]+ +running +[0-9]+ +[0-9hms]+ +//' "$cont" | sort -u | tr '\n' '|')"
    echo "date_end=$(date -u +%FT%TZ)"
    echo "uptime_end=$(uptime)"
    echo "heavy_status_end=$(heavy status 2>&1 | tr '\n' ' ')"
    [ -f "$out" ] && echo "wav_sha256=$(shasum -a 256 "$out" | cut -d' ' -f1)"
  } >> "$RESULTS/raw/$name.meta"
  grep -E '^ *[0-9.]+ real' "$RESULTS/raw/$name.err" | tail -1 | sed "s/^/  $name: /" >&2
  if [ $rc -eq 75 ]; then
    echo "  $name: stopped by the pressure breaker; waiting for pressure ok, then rerunning" >&2
    until heavy status | grep -q "pressure: ok"; do sleep 30; done
    run "$name" "$cfg" "$mode" "$corpus" "$@"
  fi
  return 0
}

for phase in $PHASES; do
  case $phase in
    cold)
      if [ "${SKIP_CACHEWARM:-0}" = 1 ]; then :; else
      for cfg in $CONFIGS; do
        extra=()
        [ "$cfg" = torch-cpu ] && extra=(--dump-phonemes "$RESULTS/phonemes_torch_cpu_$(basename "$(corpus_for $cfg)" .txt).jsonl")
        run "cold-$cfg-cachewarm" "$cfg" cold "$(corpus_for "$cfg")" ${extra[@]+"${extra[@]}"}
      done
      fi
      for rep in $( [ "$REPS" -gt 0 ] && seq "${REP_START:-1}" $(( ${REP_START:-1} + REPS - 1 )) ); do  # (BSD seq counts down if REPS=0)
        for cfg in $CONFIGS; do
          run "cold-$cfg-r$rep" "$cfg" cold "$(corpus_for "$cfg")"
        done
      done
      ;;
    warm)
      for cfg in $CONFIGS; do
        run "warm-$cfg${TAG:-}" "$cfg" warm "$(corpus_for "$cfg")" --passes "$WARM_PASSES"
      done
      ;;
    latency)
      for cfg in $CONFIGS; do
        run "latency-$cfg${TAG:-}" "$cfg" latency "$SHORT" --passes "$LAT_REPS"
      done
      ;;
    *) echo "unknown phase $phase" >&2 ;;
  esac
done
echo "done; summarize with: $PY $ROOT/bench/summarize_baselines.py" >&2

#!/usr/bin/env bash
# Whole-pipeline equivalence: the Rust CLI (text -> WAV) vs upstream torch-cpu on a corpus.
#
#   bench/equivalence.sh                 # Alice ch1-3, af_heart; ~6 min the first time
#   ASR=20 bench/equivalence.sh          # + Whisper WER on 20 lines for both engines
#   CORPUS=bench/corpus_alice_ch1.txt EXPECT=… bench/equivalence.sh
#   RUST_ARGS="--precision f16" NAME=rust_corpus_f16 bench/equivalence.sh   # another CLI config
#
# Upstream reference WAVs (two seeds, for the noise floor) are generated once into $OUT with
# bench/baseline_torch.py --device cpu and reused (delete them to regenerate). Every heavy step
# runs through `heavy`. Results: bench/results/equivalence.json (+ bench/EQUIVALENCE.md by hand).
set -euo pipefail
cd "$(dirname "$0")/.."
CORPUS="${CORPUS:-bench/corpus_alice_ch1-3.txt}"
EXPECT="${EXPECT:-44808600}"
OUT="${OUT:-bench/out}"
ASR="${ASR:-0}"
RUST_ARGS="${RUST_ARGS:-}"
NAME="${NAME:-rust_corpus}"
RESULT="${RESULT:-bench/results/${NAME/rust_corpus/equivalence}.json}"
PY=oracle/.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT" bench/results

for s in 1 2; do
  if [ ! -f "$OUT/torch_cpu_seed$s.wav" ] || [ ! -f "$OUT/torch_cpu_seed$s.jsonl" ]; then
    echo "== upstream torch-cpu, seed $s"
    heavy $PY bench/baseline_torch.py --device cpu --corpus "$CORPUS" --seed $s --label "ref-seed$s" \
      --out "$OUT/torch_cpu_seed$s.wav" --dump-phonemes "$OUT/torch_cpu_seed$s.jsonl" > "$OUT/torch_cpu_seed$s.json"
  fi
done

echo "== build + Rust CLI"
heavy cargo build --release -p kokoro-cli
# shellcheck disable=SC2086
heavy target/release/kokoro synth "$CORPUS" -o "$OUT/$NAME.wav" \
  --dump-phonemes "$OUT/$NAME.jsonl" --stats "$OUT/${NAME}_stats.json" $RUST_ARGS

echo "== compare"
heavy $PY bench/equivalence.py --up1 "$OUT/torch_cpu_seed1.wav" --up2 "$OUT/torch_cpu_seed2.wav" \
  --rust "$OUT/$NAME.wav" --expect-samples "$EXPECT" --asr "$ASR" --out "$RESULT"

#!/usr/bin/env bash
# Multi-seed distributional check (bench/multiseed.py): 30 Alice lines, upstream torch-cpu with
# seeds 11-14, our CLI with seeds 11-14 on upstream's phonemes. Every heavy step runs through `heavy`.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-bench/out/multiseed}"
PY=oracle/.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
# 30 non-empty lines spread evenly over Alice ch1-3
$PY - "$OUT/lines.txt" <<'EOF'
import sys
ls = [l for l in open("bench/corpus_alice_ch1-3.txt", encoding="utf-8").read().split("\n") if l.strip()]
pick = [ls[round(k * (len(ls) - 1) / 29)] for k in range(30)]
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(pick) + "\n")
EOF
for s in 11 12 13 14; do
  [ -f "$OUT/up_$s.wav" ] || heavy $PY bench/baseline_torch.py --device cpu --corpus "$OUT/lines.txt" --seed $s \
      --label "multiseed-$s" --out "$OUT/up_$s.wav" --dump-phonemes "$OUT/up_$s.jsonl" > "$OUT/up_$s.json"
done
heavy cargo build --release -p kokoro-cli
for s in 11 12 13 14; do
  heavy target/release/kokoro synth --phonemes "$OUT/up_11.jsonl" --seed $s -o "$OUT/ours_$s.wav" \
      --dump-phonemes "$OUT/ours_$s.jsonl"
done
heavy $PY bench/multiseed.py --up "$OUT"/up_1{1,2,3,4}.wav --ours "$OUT"/ours_1{1,2,3,4}.wav \
  --out bench/results/multiseed.json

"""Case files for the duration checks (bench/dur_check.py compares the results).

Writes into bench/results/dur/:
  corpus_cases.jsonl   the 256 Alice ch. 1-3 chunks (upstream's phonemes), af_heart, speed 1
  fixture_cases.jsonl  the 16 fixtures/e2e chunks (their phonemes, voice, speed; plus speed 1)
  broad_cases.jsonl    200 further lines from oracle/frontend/corpora (modern.txt, edge_cases.txt,
                       link_features.txt), text in, round-robin over the 5 voices, speeds drawn
                       uniformly from [0.70, 1.40] (seeded), each also at speed 1
  sweep_cases.jsonl    (--sweep, needs fixture/corpus upstream results) speeds that put a token's
                       duration within a few float32 ulps of a .5 rounding boundary

Usage: oracle/.venv/bin/python bench/dur_cases.py [--sweep]
"""
import argparse
import json
import pathlib
import random

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "bench/results/dur"
VOICES = ["af_heart", "af_bella", "am_michael", "bf_emma", "bm_george"]


def write(name, rows):
    with open(OUT / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} cases")


def base_cases():
    rows = []
    for l in open(ROOT / "bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl", encoding="utf-8"):
        r = json.loads(l)
        for ci, c in enumerate(r["chunks"]):
            rows.append({"id": f"alice_l{r['line']:03d}_c{ci}", "voice": "af_heart", "speeds": [1.0], "phonemes": [c["phonemes"]]})
    write("corpus_cases.jsonl", rows)

    from safetensors import safe_open
    rows = []
    for p in sorted((ROOT / "fixtures/e2e").glob("*.safetensors")):
        with safe_open(str(p), "np") as f:
            m = f.metadata()
        sp = float(m["speed"])
        rows.append({"id": p.stem, "voice": m["voice"], "speeds": sorted({1.0, sp}), "phonemes": [m["phonemes"]]})
    write("fixture_cases.jsonl", rows)

    lines = []
    for name in ["modern.txt", "edge_cases.txt", "link_features.txt"]:
        for l in (ROOT / "oracle/frontend/corpora" / name).read_text(encoding="utf-8").split("\n"):
            if l.strip():
                lines.append((name, l))
    rng = random.Random(20261209)
    rng.shuffle(lines)
    rows = []
    for i, (src, text) in enumerate(lines[:200]):
        sp = round(rng.uniform(0.70, 1.40), 2)
        rows.append({"id": f"broad{i:03d}_{src.split('.')[0]}", "voice": VOICES[i % 5], "speeds": sorted({1.0, sp}),
                     "speed": sp, "text": text})
    write("broad_cases.jsonl", rows)


def sweep_cases():
    """For upstream's u of a set of utterances, speeds s = u_i / (k + 0.5) for several tokens i
    (k = the rounding of u_i at speed ~1), nudged by -3..+3 float32 ulps."""
    rows = []
    src = [json.loads(l) for l in open(OUT / "fixture_up.jsonl", encoding="utf-8")]
    src += [json.loads(l) for l in open(OUT / "corpus_up.jsonl", encoding="utf-8")][::32]
    for case in src:
        ch = case["chunks"][0]
        u = np.array([np.float32(x) for x in ch["u"]], dtype=np.float32)
        # tokens spread over the utterance (skip the two pads, whose u is tiny or saturated)
        idx = np.linspace(1, len(u) - 2, num=min(8, len(u) - 2)).round().astype(int)
        speeds = set()
        for i in sorted(set(idx.tolist())):
            for k in {int(np.floor(u[i] / np.float32(1.25))), int(np.floor(u[i] / np.float32(0.8)))}:
                if k < 1:
                    continue
                s0 = np.float32(u[i] / np.float32(k + 0.5))
                if not (0.5 <= s0 <= 2.0):
                    continue
                s = s0
                for _ in range(3):
                    s = np.nextafter(s, np.float32(0))
                for _ in range(7):
                    speeds.add(float(s))
                    s = np.nextafter(s, np.float32(10))
        rows.append({"id": "sweep_" + case["id"], "voice": case["voice"], "speeds": sorted(speeds), "phonemes": [ch["phonemes"]]})
    write("sweep_cases.jsonl", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sweep_cases() if a.sweep else base_cases()

"""Dump upstream end-to-end cases (text -> KPipeline -> KModel) with the exact random draws.

For each (text, voice, speed) case this runs the real upstream `KPipeline(lang_code='a')` with a
real `KModel` (CPU, f32, single-threaded) and records, for every chunk the pipeline yields, the
three random draws of the vocoder (SineGen `torch.rand` -> rand_ini, `torch.randn_like` ->
sine_noise, SourceModule `torch.randn_like` -> uv_noise), so the Rust engine can be run on the
same phonemes with the same noise (`Noise::Provided`). Voices are loaded by KPipeline from the HF
snapshot's `voices/<name>.pt` (the Rust side loads the same files natively).

Writes `fixtures/e2e/<case>_c<k>.safetensors` per chunk with:
  rand_ini [1,9] (as drawn), sine_noise [1,L,9], uv_noise [1,L,1], audio [L], pred_dur [T] i32,
  input_ids [T] i32 (incl. pads), ref_s [1,256], speed [1]
  metadata: text, graphemes, phonemes, voice, speed, chunk, n_chunks

Single-threaded on purpose (see oracle/dump_acoustic_side.py: PyTorch's vectorised CPU `sin`
groups lanes depending on how the loop is split across threads).

Usage: HF_HUB_OFFLINE=1 heavy oracle/.venv/bin/python oracle/dump_e2e.py [--out fixtures/e2e]
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from safetensors.torch import save_file
from kokoro import KModel, KPipeline

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "fixtures" / "e2e"))
args = ap.parse_args()
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
for p in out_dir.glob("*.safetensors"):
    p.unlink()

alice = (ROOT / "bench" / "corpus_alice_ch1-3.txt").read_text(encoding="utf-8").split("\n")
short = (ROOT / "bench" / "corpus_short.txt").read_text(encoding="utf-8").split("\n")

CASES = [
    # name, text, voice, speed
    ("e00_ch_heading", alice[3], "af_heart", 1.0),           # 8 chars
    ("e01_short_q", short[0], "af_bella", 1.0),
    ("e02_numbers", short[4], "am_michael", 1.0),            # "72 degrees ..."
    ("e03_alice34", alice[29], "bf_emma", 1.25),
    ("e04_alice60", alice[71], "bm_george", 0.8),
    ("e05_alice87", alice[50], "af_heart", 1.0),
    ("e06_alice127", alice[66], "af_bella", 1.1),
    ("e07_alice160", alice[160], "am_michael", 0.9),
    ("e08_alice237", alice[96], "af_heart", 1.0),
    ("e09_alice362", alice[57], "bf_emma", 1.0),
    ("e10_alice520_2chunks", alice[17], "bm_george", 1.0),   # two chunks
    ("e11_alice583_3chunks", alice[4], "af_heart", 1.2),      # three chunks
    ("e12_alice0", alice[0], "af_heart", 1.0),                # first corpus line, 19 s
]

torch.set_grad_enabled(False)
torch.set_num_threads(1)
model = KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=False).eval()
pipe = KPipeline(lang_code="a", model=model, repo_id="hexgrad/Kokoro-82M")

draws = []
real_rand, real_randn_like = torch.rand, torch.randn_like


def rand_rec(*a, **k):
    t = real_rand(*a, **k)
    draws.append(("rand", t.clone()))
    return t


def randn_like_rec(*a, **k):
    t = real_randn_like(*a, **k)
    draws.append(("randn_like", t.clone()))
    return t


# Capture what KPipeline passes to the model (ref_s, speed) and the ids KModel builds.
calls = []
orig_fwt = model.forward_with_tokens


def fwt(input_ids, ref_s, speed=1):
    calls.append((input_ids.clone(), ref_s.clone(), float(speed)))
    return orig_fwt(input_ids, ref_s, speed)


model.forward_with_tokens = fwt

summary = []
for ci, (name, text, voice, speed) in enumerate(CASES):
    torch.manual_seed(2000 + ci)
    draws.clear()
    calls.clear()
    torch.rand, torch.randn_like = rand_rec, randn_like_rec
    try:
        results = list(pipe(text, voice=voice, speed=speed))
    finally:
        torch.rand, torch.randn_like = real_rand, real_randn_like
    assert len(draws) == 3 * len(results) and len(calls) == len(results), (name, len(draws), len(results))
    for k, r in enumerate(results):
        kinds = [d[0] for d in draws[3 * k:3 * k + 3]]
        assert kinds == ["rand", "randn_like", "randn_like"], kinds
        ids, ref_s, sp = calls[k]
        t = {
            "rand_ini": draws[3 * k][1].float().contiguous(),
            "sine_noise": draws[3 * k + 1][1].float().contiguous(),
            "uv_noise": draws[3 * k + 2][1].float().contiguous(),
            "audio": r.audio.float().contiguous(),
            "pred_dur": r.pred_dur.to(torch.int32).reshape(-1).contiguous(),
            "input_ids": ids.to(torch.int32).reshape(-1).contiguous(),
            "ref_s": ref_s.float().contiguous(),
            "speed": torch.tensor([sp], dtype=torch.float32),
        }
        meta = {"text": text, "graphemes": r.graphemes, "phonemes": r.phonemes, "voice": voice,
                "speed": repr(speed), "chunk": str(k), "n_chunks": str(len(results))}
        save_file(t, str(out_dir / f"{name}_c{k}.safetensors"), metadata=meta)
        summary.append(f"{name}_c{k}: voice={voice} speed={speed} phonemes={len(r.phonemes)} "
                       f"tokens={ids.shape[-1]} frames={int(r.pred_dur.sum())} audio={r.audio.shape[0] / 24000:.2f}s")
        print(summary[-1], flush=True)

(out_dir / "README.txt").write_text("\n".join(summary) + "\n")

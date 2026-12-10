"""Upstream pre-rounding durations, for the duration-boundary and broad duration checks.

For each case this runs upstream's own text side (the exact op sequence of
`KModel.forward_with_tokens` up to `pred_dur`: ALBERT -> bert_encoder -> DurationEncoder ->
LSTM -> duration_proj -> sigmoid -> sum -> / speed -> round -> clamp(min=1)) on CPU, float32,
one thread, and records per chunk:

  u         sigmoid(logits).sum(-1)              (speed-independent, float32)
  dur       u / speed as upstream computes it    (float32, one entry per requested speed)
  pred_dur  round(dur).clamp(min=1)              (per speed)

Float32 values are written as shortest round-trip decimal strings (parse with np.float32).

Input (--cases, JSONL), one object per case:
  {"id": str, "voice": str, "speeds": [float, ...], "phonemes": [chunk, ...]}   # given chunks
  {"id": str, "voice": str, "speeds": [float, ...], "text": str}                # KPipeline G2P
For "text" cases the chunks are what `KPipeline(lang_code='a', model=False)` yields (the same
chunking the model-carrying pipeline uses). Output (--out, JSONL): the case with
"chunks": [{"phonemes", "u", "speeds": {speed: {"dur", "pred_dur"}}}].

--verify N additionally runs the real `KModel.forward_with_tokens` (whole model, vocoder
included) on the first N (chunk, speed) pairs and asserts its pred_dur equals ours, i.e. that this
script reproduces upstream's durations exactly.

Usage: HF_HUB_OFFLINE=1 heavy oracle/.venv/bin/python oracle/duration_probe.py --cases c.jsonl --out o.jsonl
"""
import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from kokoro import KModel, KPipeline  # noqa: E402


def f32s(t):
    return [str(np.float32(x)) for x in t.reshape(-1).tolist()]


def text_side_u(model, ids, ref_s):
    """forward_with_tokens up to `torch.sigmoid(duration).sum(axis=-1)` (verbatim op order)."""
    input_ids = torch.LongTensor([[0, *ids, 0]])
    input_lengths = torch.full((input_ids.shape[0],), input_ids.shape[-1], dtype=torch.long)
    text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
    text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))
    bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    x, _ = model.predictor.lstm(d)
    duration = model.predictor.duration_proj(x)
    return torch.sigmoid(duration).sum(axis=-1), input_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", type=int, default=0)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    model = KModel(repo_id="hexgrad/Kokoro-82M").eval()
    g2p = KPipeline(lang_code="a", model=False, repo_id="hexgrad/Kokoro-82M")
    packs = {}
    verified = 0
    cases = [json.loads(l) for l in open(args.cases, encoding="utf-8") if l.strip()]
    with open(args.out, "w", encoding="utf-8") as out:
        for n, case in enumerate(cases):
            v = case["voice"]
            if v not in packs:
                packs[v] = g2p.load_voice(v)
            pack = packs[v]
            if "phonemes" in case:
                chunks = case["phonemes"]
            else:
                chunks = [r.phonemes for r in g2p(case["text"], voice=v)]
            rows = []
            for ps in chunks:
                ids = [i for i in (model.vocab.get(p) for p in ps) if i is not None]
                ref_s = pack[len(ps) - 1]
                u, input_ids = text_side_u(model, ids, ref_s)
                per_speed = {}
                for sp in case["speeds"]:
                    duration = u / sp  # exactly upstream's `... .sum(axis=-1) / speed`
                    pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
                    pd = pred_dur.reshape(-1).tolist()
                    per_speed[repr(float(sp))] = {"dur": f32s(duration), "pred_dur": pd}
                    if verified < args.verify:
                        _, full = model.forward_with_tokens(input_ids, ref_s, sp)
                        assert full.reshape(-1).tolist() == pd, (case["id"], sp)
                        verified += 1
                rows.append({"phonemes": ps, "u": f32s(u), "speeds": per_speed})
            out.write(json.dumps({**case, "chunks": rows}, ensure_ascii=False) + "\n")
            if n % 20 == 0:
                print(f"{n + 1}/{len(cases)} {case['id']}", file=sys.stderr, flush=True)
    print(f"done: {len(cases)} cases, verified {verified} against forward_with_tokens", file=sys.stderr)


if __name__ == "__main__":
    main()

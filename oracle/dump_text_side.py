"""Dump upstream Kokoro text-side intermediates (ALBERT -> alignment) as test fixtures.

Runs the text half of `KModel.forward_with_tokens` (CPU, f32) piece by piece, mirroring the upstream
code line for line, and writes fixtures/text_side/<case>.safetensors with:

  input_ids [1,T] i32, ref_s [1,256], speed [1],
  bert_dur [1,T,768], d_en [1,512,T], d [1,T,640], x [1,T,512] (predictor.lstm output),
  duration_logits [1,T,50], duration [T] (sigmoid-sum / speed, pre-round), pred_dur [T] i32,
  en [1,640,F], t_en [1,512,T], asr [1,512,F]

Usage: HF_HUB_OFFLINE=1 oracle/.venv/bin/python oracle/dump_text_side.py [--out fixtures/text_side]
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from kokoro import KModel, KPipeline

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "fixtures" / "text_side"))
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

TEXT = (
    "Hello world. The quick brown fox jumps over the lazy dog, again and again! "
    "It was a bright cold day in April, and the clocks were striking thirteen. "
    "Winston Smith, his chin nuzzled into his breast in an effort to escape the vile wind, "
    "slipped quickly through the glass doors of Victory Mansions, though not quickly enough "
    "to prevent a swirl of gritty dust from entering along with him. "
    "Would you like some tea? Yes, please; with milk, and two sugars, if that's not too much trouble. "
    "The hallway smelt of boiled cabbage and old rag mats. At one end of it a coloured poster, "
    "too large for indoor display, had been tacked to the wall. It depicted simply an enormous face, "
    "more than a metre wide: the face of a man of about forty-five, with a heavy black moustache "
    "and ruggedly handsome features. Winston made for the stairs. It was no use trying the lift. "
    "Even at the best of times it was seldom working, and at present the electric current was cut off "
    "during daylight hours. It was part of the economy drive in preparation for Hate Week."
)

# (name, number of phoneme tokens, voice, speed, text offset in phonemes)
CASES = [
    ("len005_heart_s1.0", 5, "af_heart", 1.0, 0),
    ("len012_bella_s0.8", 12, "af_bella", 0.8, 0),
    ("len030_michael_s1.3", 30, "am_michael", 1.3, 40),
    ("len060_george_s1.0", 60, "bm_george", 1.0, 100),
    ("len100_emma_s0.8", 100, "bf_emma", 0.8, 7),
    ("len160_heart_s1.3", 160, "af_heart", 1.3, 200),
    ("len200_bella_s1.0", 200, "af_bella", 1.0, 0),
    ("len300_michael_s0.8", 300, "am_michael", 0.8, 50),
    ("len400_george_s1.3", 400, "bm_george", 1.3, 120),
    ("len510_emma_s1.0", 510, "bf_emma", 1.0, 0),
]

torch.set_grad_enabled(False)
model = KModel(repo_id="hexgrad/Kokoro-82M").eval().float()
pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
phonemes, _ = pipe.g2p(TEXT)
ids_all = [model.vocab[p] for p in phonemes if p in model.vocab]
assert len(ids_all) >= 700, len(ids_all)
print("phoneme ids available:", len(ids_all))


@torch.no_grad()
def text_side(m: KModel, input_ids, ref_s, speed):
    # Mirrors KModel.forward_with_tokens up to `asr` (decoder/F0N omitted).
    input_lengths = torch.full((input_ids.shape[0],), input_ids.shape[-1], dtype=torch.long)
    text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
    text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))
    bert_dur = m.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = m.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    x, _ = m.predictor.lstm(d)
    logits = m.predictor.duration_proj(x)
    duration = torch.sigmoid(logits).sum(axis=-1) / speed
    pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
    indices = torch.repeat_interleave(torch.arange(input_ids.shape[1]), pred_dur)
    pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]))
    pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1
    pred_aln_trg = pred_aln_trg.unsqueeze(0)
    en = d.transpose(-1, -2) @ pred_aln_trg
    t_en = m.text_encoder(input_ids, input_lengths, text_mask)
    asr = t_en @ pred_aln_trg
    return dict(
        bert_dur=bert_dur, d_en=d_en, d=d, x=x, duration_logits=logits,
        duration=duration.squeeze(0), pred_dur=pred_dur.reshape(-1).int(), en=en, t_en=t_en, asr=asr,
    )


for name, n, voice, speed, off in CASES:
    ids = ids_all[off:off + n]
    assert len(ids) == n
    input_ids = torch.LongTensor([[0, *ids, 0]])
    pack = load_file(str(ROOT / "fixtures" / "voices" / f"{voice}.safetensors"))["voice"]
    ref_s = pack[n - 1].clone()  # [1, 256], as KPipeline: pack[len(phonemes) - 1]
    r = text_side(model, input_ids, ref_s, speed)
    tensors = {
        "input_ids": input_ids.int(),
        "ref_s": ref_s.float(),
        "speed": torch.tensor([speed], dtype=torch.float32),
        **{k: v.contiguous() for k, v in r.items()},
    }
    # Margin of the pre-round duration to the nearest .5 boundary (flags fragile cases).
    frac = (r["duration"] - r["duration"].floor() - 0.5).abs().min().item()
    save_file(tensors, str(out / f"{name}.safetensors"))
    print(f"{name}: T={input_ids.shape[1]} F={r['asr'].shape[-1]} min|dur-.5 boundary|={frac:.2e}")

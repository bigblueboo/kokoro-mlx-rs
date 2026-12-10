"""Export Kokoro-82M weights and voices to safetensors for the Rust engine (dev/test convenience).

Keys: "<top>.<state_dict key>" with any "module." prefix stripped, e.g.
"bert.embeddings.word_embeddings.weight", "predictor.lstm.weight_ih_l0",
"decoder.generator.conv_post.weight_g". Tensors keep PyTorch shapes/layouts, float32
(integer buffers such as position_ids are dropped).

Usage: oracle/.venv/bin/python oracle/export_weights.py [--out fixtures] [--voices af_heart,bm_george,...]
"""
import argparse, json, shutil
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

REPO = "hexgrad/Kokoro-82M"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="fixtures")
ap.add_argument("--voices", default="af_heart,af_bella,am_michael,bm_george,bf_emma")
a = ap.parse_args()
out = Path(a.out); (out / "voices").mkdir(parents=True, exist_ok=True)

sd = torch.load(hf_hub_download(REPO, "kokoro-v1_0.pth"), map_location="cpu", weights_only=True)
flat = {}
for top, d in sd.items():
    for k, v in d.items():
        if k.startswith("module."): k = k[7:]
        if not v.is_floating_point(): continue
        flat[f"{top}.{k}"] = v.float().contiguous()
save_file(flat, str(out / "weights.safetensors"))
shutil.copy(hf_hub_download(REPO, "config.json"), out / "config.json")
for name in a.voices.split(","):
    v = torch.load(hf_hub_download(REPO, f"voices/{name}.pt"), map_location="cpu", weights_only=True)
    save_file({"voice": v.float().contiguous()}, str(out / "voices" / f"{name}.safetensors"))  # [510,1,256]
print(len(flat), "tensors;", sum(v.numel() for v in flat.values()), "params")
(out / "weights_keys.txt").write_text("\n".join(f"{k}\t{tuple(v.shape)}" for k, v in sorted(flat.items())) + "\n")

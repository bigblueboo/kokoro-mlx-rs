"""Dump upstream (PyTorch, CPU, f32) acoustic-side tensors for the Rust equivalence tests.

For each case this runs the real upstream `KModel` (disable_complex=False, i.e. TorchSTFT) and
writes `fixtures/acoustic_side/<case>.safetensors` with:

  inputs   : en [1,640,F], asr [1,512,F], s_pred [1,128] (= ref_s[:,128:]), s_dec [1,128] (= ref_s[:,:128])
  F0N      : shared_out [1,F,512] (LSTM output, batch-first), F0_block{0,1,2}, N_block{0,1,2} (NCL),
             F0_pred / N_pred [1,2F]
  noise    : rand_ini [1,9] (as drawn, before rand_ini[:,0]=0), sine_noise [1,L,9], uv_noise [1,L,1]
  decoder  : F0_conv / N_conv [1,1,F], asr_res [1,64,F], encode [1,1024,F],
             decode{i}_in / decode{i} (NCL)
  generator: har_source [1,L] (squeezed, the input to stft.transform), har_spec / har_phase [1,11,L/5+1],
             gen{i}_x_source (noise_convs+noise_res), gen{i}_ups (after ups (+reflection pad)),
             gen{i} (after resblock averaging), conv_post [1,22,T], spec [1,11,T], phase [1,11,T]
  audio    : audio [1,samples] (upstream decoder output, squeezed to [1,N])

The generator forward is wrapped with a line-for-line copy of upstream `Generator.forward` that
also records intermediates; the script checks that the recorded audio is bit-identical to an
unwrapped upstream run with the same random draws.

Usage: heavy oracle/.venv/bin/python oracle/dump_acoustic_side.py [--out fixtures/acoustic_side]
"""
import argparse, os, types
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from kokoro import KModel, KPipeline

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "fixtures" / "acoustic_side"))
args = ap.parse_args()
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

ALICE = (ROOT / "bench" / "corpus_alice_ch1.txt").read_text()
alice_sents = [s.strip() for s in ALICE.replace("\n", " ").split(". ") if s.strip()]

CASES = [
    # name, text, voice, speed
    ("c0_hi", "Hi!", "af_heart", 1.0),
    ("c1_fox", "Hello there. The quick brown fox jumps over the lazy dog.", "am_michael", 1.0),
    ("c2_alice_short", "Alice was beginning to get very tired of sitting by her sister on the bank.", "bf_emma", 1.0),
    ("c3_question", "Would you like a cup of tea, or perhaps something stronger? I really can't decide!", "bm_george", 1.0),
    ("c4_10s", ALICE[:200], "af_bella", 1.0),
    ("c5_15s", ALICE[200:480], "af_heart", 1.0),
    ("c6_20s", ALICE[480:860], "am_michael", 1.1),
    ("c7_25s", ALICE[860:1330], "bm_george", 0.9),
]

torch.set_grad_enabled(False)
# Single-threaded on purpose: PyTorch's vectorised CPU `sin` (SLEEF sinf_u35) picks its argument
# reduction per group of 4 lanes, and the grouping depends on how the elementwise loop is split
# across threads. With one thread the result is a pure function of the data, which the Rust
# engine reproduces bit-for-bit (see istftnet.rs). Semantics are unchanged; only rounding is.
torch.set_num_threads(1)
model = KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=False).eval()
pipe = KPipeline(lang_code="a", model=False, repo_id="hexgrad/Kokoro-82M")
gen = model.decoder.generator
assert type(gen.stft).__name__ == "TorchSTFT"


def phonemize(text):
    _, tokens = pipe.g2p(text)
    ps = "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in tokens).strip()
    return ps


rec = {}


def put(k, v):
    rec[k] = v.detach().to(torch.float32).contiguous().clone()


def traced_generator_forward(self, x, s, f0):
    # Line-for-line copy of kokoro.istftnet.Generator.forward with recording.
    with torch.no_grad():
        f0 = self.f0_upsamp(f0[:, None]).transpose(1, 2)  # bs,n,t
        har_source, noi_source, uv = self.m_source(f0)
        har_source = har_source.transpose(1, 2).squeeze(1)
        put("har_source", har_source)
        har_spec, har_phase = self.stft.transform(har_source)
        put("har_spec", har_spec); put("har_phase", har_phase)
        har = torch.cat([har_spec, har_phase], dim=1)
    for i in range(self.num_upsamples):
        x = F.leaky_relu(x, negative_slope=0.1)
        x_source = self.noise_convs[i](har)
        put(f"gen{i}_noise_conv", x_source)
        x_source = self.noise_res[i](x_source, s)
        put(f"gen{i}_x_source", x_source)
        x = self.ups[i](x)
        if i == self.num_upsamples - 1:
            x = self.reflection_pad(x)
        put(f"gen{i}_ups", x)
        x = x + x_source
        xs = None
        for j in range(self.num_kernels):
            if xs is None:
                xs = self.resblocks[i*self.num_kernels+j](x, s)
            else:
                xs += self.resblocks[i*self.num_kernels+j](x, s)
        x = xs / self.num_kernels
        put(f"gen{i}", x)
    x = F.leaky_relu(x)
    x = self.conv_post(x)
    put("conv_post", x)
    spec = torch.exp(x[:,:self.post_n_fft // 2 + 1, :])
    phase = torch.sin(x[:, self.post_n_fft // 2 + 1:, :])
    put("spec", spec); put("phase", phase)
    return self.stft.inverse(spec, phase)


hooks = []
def hook(mod, name, with_input=False):
    def fn(m, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        put(name, out)
        if with_input:
            put(name + "_in", inp[0])
    hooks.append(mod.register_forward_hook(fn))

p = model.predictor
hook(p.shared, "shared_out")
for i in range(3):
    hook(p.F0[i], f"F0_block{i}"); hook(p.N[i], f"N_block{i}")
dec = model.decoder
hook(dec.F0_conv, "F0_conv"); hook(dec.N_conv, "N_conv"); hook(dec.asr_res, "asr_res")
hook(dec.encode, "encode", with_input=True)
for i in range(4):
    hook(dec.decode[i], f"decode{i}", with_input=True)

orig_f0n = p.F0Ntrain
def f0n_wrap(x, s):
    put("en", x); put("s_pred", s)
    f0, n = orig_f0n(x, s)
    put("F0_pred", f0); put("N_pred", n)
    return f0, n
p.F0Ntrain = f0n_wrap

orig_dec_fwd = dec.forward
def dec_wrap(asr, F0_curve, N, s):
    put("asr", asr); put("s_dec", s)
    out = orig_dec_fwd(asr, F0_curve, N, s)
    put("audio", out.reshape(1, -1))
    return out
dec.forward = dec_wrap

# Record the three random draws of SineGen / SourceModuleHnNSF.
draws = []
real_rand, real_randn_like = torch.rand, torch.randn_like
def rand_rec(*a, **k):
    t = real_rand(*a, **k); draws.append(("rand", t.clone())); return t
def randn_like_rec(*a, **k):
    t = real_randn_like(*a, **k); draws.append(("randn_like", t.clone())); return t

summary = []
for ci, (name, text, voice, speed) in enumerate(CASES):
    ps = phonemize(text)
    assert 0 < len(ps) <= 510, (name, len(ps))
    pack = load_file(str(ROOT / "fixtures" / "voices" / f"{voice}.safetensors"))["voice"]
    ref_s = pack[len(ps) - 1]  # [1,256]

    # 1) traced run
    rec.clear(); draws.clear()
    gen.forward = types.MethodType(traced_generator_forward, gen)
    torch.manual_seed(1000 + ci)
    torch.rand, torch.randn_like = rand_rec, randn_like_rec
    try:
        out = model(ps, ref_s, speed=speed, return_output=True)
    finally:
        torch.rand, torch.randn_like = real_rand, real_randn_like
        del gen.forward
    assert [d[0] for d in draws] == ["rand", "randn_like", "randn_like"], [d[0] for d in draws]
    rec["rand_ini"] = draws[0][1].float().contiguous()
    rec["sine_noise"] = draws[1][1].float().contiguous()
    rec["uv_noise"] = draws[2][1].float().contiguous()
    traced_audio = out.audio.clone()

    # 2) plain upstream run with the same seed: must be bit-identical
    torch.manual_seed(1000 + ci)
    hooks_saved = dict(rec)
    plain = model(ps, ref_s, speed=speed)
    rec.clear(); rec.update(hooks_saved)
    assert torch.equal(plain, traced_audio), f"{name}: traced generator differs from upstream"

    rec["ref_s"] = ref_s.float().contiguous()
    rec["speed"] = torch.tensor([speed], dtype=torch.float32)
    tensors = {k: v.contiguous() for k, v in rec.items()}
    save_file(tensors, str(out_dir / f"{name}.safetensors"), metadata={"phonemes": ps, "voice": voice, "text": text})
    F_ = tensors["en"].shape[-1]
    secs = tensors["audio"].shape[-1] / 24000
    summary.append(f"{name}: voice={voice} speed={speed} phonemes={len(ps)} F={F_} audio={secs:.2f}s")
    print(summary[-1], flush=True)

for h in hooks:
    h.remove()
(out_dir / "README.txt").write_text("\n".join(summary) + "\n")

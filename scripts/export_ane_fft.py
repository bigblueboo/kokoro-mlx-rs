#!/usr/bin/env python3
"""
Export Hybrid Direct + Spectral-ANE multi-function Core ML bundle directly from
Kokoro-82M weights (`fixtures/weights.safetensors`).

Each of the 48 resblock convolutions selects the Pareto-optimal Apple Neural Engine kernel
for its `(bucket, stage, kernel_size)`:
  - `mode = "direct"`: 1D-as-2D phase-packed `groups=1` `(1, K)` conv on `[1, C, H, W]`
    with zero GPU FFT/IFFT and 11x-42x smaller SRAM-resident FP16 weights (used for all
    `k=3` convs `rb0, rb3` at every length, plus all Stage-0 convs `nr0, rb0..2` on short
    latency buckets `t256, t400`).
  - `mode = "fft64"`: 64-point unitary RFFT overlap-save `groups=32` 1x1 conv on
    `[1, 32 * 2 * C, 1, S]` with branch-specific tight `S_cap` (used for `k=7, 11` on
    long/high-throughput buckets where FFT cuts ANE MACs by 2.2x-3.4x).

1/alpha from the preceding Snake1D is folded directly into the conv weights in both modes.
No external repos or checkpoints needed — self-contained from standard Kokoro-82M weights.
"""
import argparse, hashlib, json, math, os, shutil, time
import numpy as np
import torch
from safetensors.torch import load_file
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction


def fold_wn(sd, prefix):
    v = sd[f"{prefix}.weight_v"].float()
    g = sd[f"{prefix}.weight_g"].float()
    norm = torch.sqrt(torch.sum(v * v, dim=(1, 2), keepdim=True))
    return (v * (g / norm)).numpy(), sd[f"{prefix}.bias"].float().numpy()


def make_fft64_group_weight(w_np):
    """Convert Conv1d weight [C_out, C_in, K] (f32) to ANE groups=32 1x1 conv weight."""
    cout, cin, K = w_np.shape
    N = 64
    w_pad = np.zeros((cout, cin, N), dtype=np.float64)
    w_pad[:, :, 0] = w_np[:, :, 0]
    for k in range(1, K):
        w_pad[:, :, N - k] = w_np[:, :, k]
    W_hat = np.fft.rfft(w_pad, n=N, axis=-1)  # [cout, cin, 33] complex128

    W_ane = np.zeros((32, 2 * cout, 2 * cin), dtype=np.float16)
    W_ane[0, :cout, :cin] = W_hat[:, :, 0].real.astype(np.float16)
    W_ane[0, cout:, cin:] = W_hat[:, :, 32].real.astype(np.float16)
    for f in range(1, 32):
        Wr = W_hat[:, :, f].real
        Wi = W_hat[:, :, f].imag
        W_ane[f, :cout, :cin] = Wr.astype(np.float16)
        W_ane[f, :cout, cin:] = (-Wi).astype(np.float16)
        W_ane[f, cout:, :cin] = Wi.astype(np.float16)
        W_ane[f, cout:, cin:] = Wr.astype(np.float16)
    return W_ane.reshape(32 * 2 * cout, 2 * cin, 1, 1)


def quantize_per_channel_int8(w_f16):
    """Per-output-channel symmetric int8 quantization for M4 ANE W8A8/W8A16."""
    wf = w_f16.astype(np.float32)
    axes = tuple(range(1, wf.ndim))
    amax = np.max(np.abs(wf), axis=axes, keepdims=True)
    scale = np.maximum(amax / 127.0, 1e-6).astype(np.float16)
    q = np.clip(np.round(wf / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale.reshape(-1)


def calibrate_smooth_scales(sd, fx_path, rb_specs, margin=1.15):
    """Run exact PyTorch Kokoro generator on calibration utterances to capture per-channel
    post-Snake activation peaks (p99.99 * margin) for SmoothQuant M4 ANE W8A8."""
    import struct
    p = "decoder.generator"
    with open(fx_path, "rb") as f:
        n_utt = struct.unpack("<i", f.read(4))[0]
        utts = []
        for _ in range(n_utt):
            vx, hf = struct.unpack("<ii", f.read(8))
            ns = vx * 300
            xpre = np.frombuffer(f.read(vx * 512 * 4), dtype=np.float32).reshape(vx, 512).copy()
            har = np.frombuffer(f.read(hf * 22 * 4), dtype=np.float32).reshape(hf, 22).copy()
            style = np.frombuffer(f.read(128 * 4), dtype=np.float32).copy()
            f.seek(ns * 4, 1)  # skip ref audio
            utts.append((xpre, har, style))

    def conv_t1d(x, key, stride, pad):
        w, b = fold_wn(sd, key)
        return torch.nn.functional.conv_transpose1d(x, torch.from_numpy(w), torch.from_numpy(b), stride=stride, padding=pad)

    def conv1d_wn(x, key, dil=1):
        w, b = fold_wn(sd, key)
        pad = ((w.shape[2] - 1) * dil) // 2
        return torch.nn.functional.conv1d(x, torch.from_numpy(w), torch.from_numpy(b), dilation=dil, padding=pad)

    def adain_snake(x, s, pref, which, j, C):
        fw = sd[f"{pref}.adain{which}.{j}.fc.weight"].float()
        fb = sd[f"{pref}.adain{which}.{j}.fc.bias"].float()
        al = sd[f"{pref}.alpha{which}.{j}"].float().reshape(1, C, 1)
        h = torch.nn.functional.linear(s, fw, fb)
        gamma = (1.0 + h[:, :C]).unsqueeze(-1)
        beta = h[:, C:].unsqueeze(-1)
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        xn = (x - mu) * torch.rsqrt(var + 1e-5)
        u = (xn * gamma + beta) * al
        # Note: our folded conv divides W by alpha, so post-Snake BEFORE dividing by alpha is u + sin^2(u)!
        return u + torch.sin(u).pow(2)

    peaks = {}  # cname -> list of per-channel p99.99 tensors
    def rec(cname, act):
        # act: [1, C, T]
        a = act[0].abs()
        q = torch.quantile(a, 0.9999, dim=-1).numpy()
        peaks.setdefault(cname, []).append(q)

    def run_rb(x, s, rb_name, pref, C):
        for j, d in enumerate((1, 3, 5)):
            h = adain_snake(x, s, pref, 1, j, C)
            rec(f"{rb_name}_c1_{j}", h)
            al1 = sd[f"{pref}.alpha1.{j}"].float().reshape(1, C, 1)
            h = conv1d_wn(h / al1, f"{pref}.convs1.{j}", dil=d)
            h = adain_snake(h, s, pref, 2, j, C)
            rec(f"{rb_name}_c2_{j}", h)
            al2 = sd[f"{pref}.alpha2.{j}"].float().reshape(1, C, 1)
            h = conv1d_wn(h / al2, f"{pref}.convs2.{j}", dil=1)
            x = x + h
        return x

    with torch.no_grad():
        for xpre_np, har_np, style_np in utts:
            x0 = torch.nn.functional.leaky_relu(torch.from_numpy(xpre_np.T).unsqueeze(0), 0.1)
            har = torch.from_numpy(har_np.T).unsqueeze(0)
            s = torch.from_numpy(style_np).unsqueeze(0)
            u0 = conv_t1d(x0, f"{p}.ups.0", 10, 5)
            nc0_w = sd[f"{p}.noise_convs.0.weight"].float()
            nc0_b = sd[f"{p}.noise_convs.0.bias"].float()
            xs0 = torch.nn.functional.conv1d(har, nc0_w, nc0_b, stride=6, padding=3)
            xs0 = run_rb(xs0, s, "nr0", f"{p}.noise_res.0", 256)
            x1 = u0 + xs0
            m0 = (run_rb(x1, s, "rb0", f"{p}.resblocks.0", 256) +
                  run_rb(x1, s, "rb1", f"{p}.resblocks.1", 256) +
                  run_rb(x1, s, "rb2", f"{p}.resblocks.2", 256)) / 3.0
            u1 = conv_t1d(torch.nn.functional.leaky_relu(m0, 0.1), f"{p}.ups.1", 6, 3)
            u1 = torch.nn.functional.pad(u1, (1, 0), mode="reflect")
            nc1_w = sd[f"{p}.noise_convs.1.weight"].float()
            nc1_b = sd[f"{p}.noise_convs.1.bias"].float()
            xs1 = torch.nn.functional.conv1d(har, nc1_w, nc1_b, stride=1, padding=0)
            xs1 = run_rb(xs1, s, "nr1", f"{p}.noise_res.1", 128)
            x2 = u1 + xs1
            _ = run_rb(x2, s, "rb3", f"{p}.resblocks.3", 128)
            _ = run_rb(x2, s, "rb4", f"{p}.resblocks.4", 128)
            _ = run_rb(x2, s, "rb5", f"{p}.resblocks.5", 128)

    smooth = {}
    for cname, qs in peaks.items():
        s_ch = np.maximum(np.max(np.stack(qs, axis=0), axis=0) * margin, 1e-2).astype(np.float32)
        smooth[cname] = s_ch
    return smooth


def make_direct_weight(w_np):
    """Convert Conv1d weight [C_out, C_in, K] (f32) to ANE [C_out, C_in, 1, K] (fp16)."""
    cout, cin, K = w_np.shape
    return np.ascontiguousarray(w_np.reshape(cout, cin, 1, K), dtype=np.float16)


def mil_fused_rb(sd, x, s, mask, invf, pref, C, T):
    """Exact masked 6-conv AdaIN+Snake ResBlock inside a single ANE MIL function (55-60 dB SNR)."""
    for j, d in enumerate((1, 3, 5)):
        h = x
        for which, dil in [(1, d), (2, 1)]:
            fw = sd[f"{pref}.adain{which}.{j}.fc.weight"].float().numpy()
            fb = sd[f"{pref}.adain{which}.{j}.fc.bias"].float().numpy()
            al = sd[f"{pref}.alpha{which}.{j}"].float().numpy().reshape(C)
            fw_g = (fw[:C] * al[:, None]).reshape(C, 128, 1, 1).astype(np.float16)
            fb_g = ((1.0 + fb[:C]) * al).astype(np.float16)
            fw_b = (fw[C:] * al[:, None]).reshape(C, 128, 1, 1).astype(np.float16)
            fb_b = (fb[C:] * al).astype(np.float16)
            ga = mb.conv(x=s, weight=mb.const(val=fw_g), bias=mb.const(val=fb_g))
            be = mb.conv(x=s, weight=mb.const(val=fw_b), bias=mb.const(val=fb_b))
            xm = mb.mul(x=h, y=mask)
            mu = mb.mul(x=mb.reduce_mean(x=xm, axes=[3], keep_dims=True), y=invf)
            xc = mb.mul(x=mb.sub(x=h, y=mu), y=mask)
            vr = mb.mul(x=mb.reduce_mean(x=mb.mul(x=xc, y=xc), axes=[3], keep_dims=True), y=invf)
            xn = mb.mul(x=xc, y=mb.rsqrt(x=mb.add(x=vr, y=np.float16(1e-5))))
            u = mb.mul(x=mb.add(x=mb.mul(x=xn, y=ga), y=be), y=mask)
            sn = mb.sin(x=u)
            h = mb.mul(x=mb.add(x=u, y=mb.mul(x=sn, y=sn)), y=mask)
            w, b = fold_wn(sd, f"{pref}.convs{which}.{j}")
            w_f = (w / al[None, :, None]).reshape(C, C, 1, w.shape[2]).astype(np.float16)
            b16 = b.astype(np.float16)
            pad = (w.shape[2] - 1) // 2
            if dil == 1:
                h = mb.conv(x=h, weight=mb.const(val=w_f), bias=mb.const(val=b16), pad_type="custom", pad=[0, 0, pad, pad])
            else:
                Q = T // dil
                xr = mb.reshape(x=h, shape=[1, C, Q, dil])
                xt = mb.transpose(x=xr, perm=[0, 1, 3, 2])
                yt = mb.conv(x=xt, weight=mb.const(val=w_f), bias=mb.const(val=b16), pad_type="custom", pad=[0, 0, pad, pad])
                h = mb.reshape(x=mb.transpose(x=yt, perm=[0, 1, 3, 2]), shape=[1, C, 1, T])
        x = mb.mul(x=mb.add(x=x, y=h), y=mask)
    return x


def round_up(x, m):
    return ((x + m - 1) // m) * m


def pick_rb_spec(t0_max, stage, k, s0_default, s1_default, hybrid_direct, all_direct_short=False, all_direct=False, no_direct_k3=False):
    """Choose Pareto-optimal (mode, h, w, s_cap) for a resblock in bucket t0_max."""
    t1_max = t0_max * 10
    t2_max = t0_max * 60 + 64
    max_utts = 1 if t0_max <= 512 else 16
    if hybrid_direct:
        # Short buckets (t0_max <= 512): Direct for ALL Stage 0 (k=3,7,11) + Stage 1 k=3
        # Long buckets (t0_max > 512): Direct for k=3 (rb0, rb3) unless no_direct_k3, OR all_direct for M4 W8A8 Direct!
        use_direct = all_direct or (k == 3 and not no_direct_k3) or (t0_max <= 512 and (stage == 0 or all_direct_short))
        if use_direct:
            pad = (k - 1) // 2
            t_len = t1_max if stage == 0 else t2_max
            # Guard samples: up to max_utts * 5 phases * (2*pad + 2) plus row wrap halo
            guard = max_utts * 5 * (2 * pad + 2) + 256
            total = t_len + guard
            if stage == 0:
                h = 1 if total <= 4608 else (2 if total <= 12800 else (4 if total <= 48000 else 8))
            else:
                h = 4 if total <= 26000 else (8 if total <= 76000 else (16 if total <= 220000 else 32))
            # Each row holds w - 2*pad usable cols (at minimum)
            w = round_up(math.ceil(total / h) + 2 * pad + 32, 32)
            assert w <= 16384, f"direct w={w} exceeds ANE 16384 limit"
            # Max 64-output tiles for part/tilesBuf sizing
            s_tiles = round_up(math.ceil(t_len / 64) + max_utts * 5 + h * 2 + 32, 32)
            return {"mode": "direct", "h": h, "w": w, "s_cap": s_tiles}

    # Tight branch-specific FFT-64 S_cap
    m_step = 64 - k + 1
    t_len = t1_max if stage == 0 else t2_max
    # Worst-case across dilations {1,3,5} and max_utts packed utterances: ceil(t_len / m_step) + 5 * max_utts
    s_tight = round_up(math.ceil(t_len / m_step) + 5 * max_utts + 8, 32)
    s_def = s0_default if stage == 0 else s1_default
    if hybrid_direct:
        s_use = s_tight
    else:
        assert s_def >= s_tight, f"bucket t0_max={t0_max} stage={stage} k={k}: s_def={s_def} < required s_tight={s_tight}"
        s_use = s_def
    return {"mode": "fft64", "h": 1, "w": s_use, "s_cap": s_use}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/Users/cdeck/.t3/projects/kokoro-rust-mlx/fixtures/weights.safetensors")
    ap.add_argument("--out-dir", default="/tmp/ane_fft_bundle")
    ap.add_argument("--buckets", default="2400:544:2784",
                    help="comma-separated T0max:S0:S1 bucket specs (S0,S1 multiples of 32)")
    ap.add_argument("--all-direct-short", action="store_true", help="Use Direct on all 8 resblocks for t0_max<=512 (requires --hybrid-direct)")
    ap.add_argument("--hybrid-direct", action="store_true",
                    help="Enable Pareto-optimal Direct + FFT-64 per-resblock hybrid mode")
    ap.add_argument("--w8a8-direct", action="store_true",
                    help="Use All-Direct M4 ANE SmoothQuant W8A8 on k=7,11 convs (38 TOPS INT8xINT8, zero FFT)")
    ap.add_argument("--w8a8-stages", default="all", choices=["all", "s0", "s1", "k11", "none"],
                    help="Which k=7,11 resblocks use SmoothQuant W8A8 when --w8a8-direct is set")
    ap.add_argument("--calib-fx", default="/tmp/fx_pack4.bin",
                    help="Binary fixture of (xpre, har, style) utterances for SmoothQuant calibration")
    ap.add_argument("--direct-rbs", default="",
                    help="Comma-separated resblock names (e.g. nr0,rb1,rb4) to force FP16 Direct mode")
    ap.add_argument("--no-direct-k3", action="store_true",
                    help="Keep k=3 resblocks (rb0, rb3) on tight FFT-64 instead of Direct (avoids >32 MB ANE SRAM cliff on super-buckets)")
    args = ap.parse_args()
    if args.all_direct_short and not args.hybrid_direct:
        ap.error("--all-direct-short requires --hybrid-direct")
    if args.w8a8_direct and not args.hybrid_direct:
        ap.error("--w8a8-direct requires --hybrid-direct")

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.perf_counter()
    sd = load_file(args.weights)
    p = "decoder.generator"

    blob = bytearray()
    def append_f32(arr):
        nonlocal blob
        rem = len(blob) % 64
        if rem:
            blob.extend(b"\x00" * (64 - rem))
        off = len(blob)
        blob.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        return off

    def append_f16(arr):
        nonlocal blob
        rem = len(blob) % 64
        if rem:
            blob.extend(b"\x00" * (64 - rem))
        off = len(blob)
        blob.extend(np.ascontiguousarray(arr, dtype=np.float16).tobytes())
        return off

    meta = {"adain": [], "convs": [], "aux": {}}

    for i in range(2):
        w, b = fold_wn(sd, f"{p}.ups.{i}")
        cin, cout, k = w.shape
        wm = np.transpose(w, (2, 1, 0)).reshape(k * cout, cin)
        meta["aux"][f"ups{i}"] = {
            "cin": cin, "cout": cout, "k": k,
            "stride": 10 if i == 0 else 6, "pad": 5 if i == 0 else 3,
            "w_f16": append_f16(wm), "w_f32": append_f32(wm), "b_f32": append_f32(b),
        }
    for i in range(2):
        w = sd[f"{p}.noise_convs.{i}.weight"].float().numpy()
        b = sd[f"{p}.noise_convs.{i}.bias"].float().numpy()
        meta["aux"][f"nc{i}"] = {
            "cout": w.shape[0], "cin": w.shape[1], "k": w.shape[2],
            "stride": 6 if i == 0 else 1, "pad": 3 if i == 0 else 0,
            "w_f32": append_f32(w), "b_f32": append_f32(b),
        }
    wp, bp = fold_wn(sd, f"{p}.conv_post")
    meta["aux"]["post"] = {
        "cout": wp.shape[0], "cin": wp.shape[1], "k": wp.shape[2],
        "stride": 1, "pad": 3,
        "w_f32": append_f32(wp), "b_f32": append_f32(bp),
    }

    rb_specs = [
        ("nr0", f"{p}.noise_res.0", 0, 256, 7),
        ("rb0", f"{p}.resblocks.0", 0, 256, 3),
        ("rb1", f"{p}.resblocks.1", 0, 256, 7),
        ("rb2", f"{p}.resblocks.2", 0, 256, 11),
        ("nr1", f"{p}.noise_res.1", 1, 128, 11),
        ("rb3", f"{p}.resblocks.3", 1, 128, 3),
        ("rb4", f"{p}.resblocks.4", 1, 128, 7),
        ("rb5", f"{p}.resblocks.5", 1, 128, 11),
    ]

    smooth_scales = None
    if args.w8a8_direct:
        tc0 = time.perf_counter()
        smooth_scales = calibrate_smooth_scales(sd, args.calib_fx, rb_specs, margin=1.15)
        print(f"Calibrated SmoothQuant scales for {len(smooth_scales)} convs from {args.calib_fx} in {time.perf_counter()-tc0:.2f}s", flush=True)

    def want_w8a8_conv(rb_name, stage, K):
        if not args.w8a8_direct or K == 3:
            return False
        if args.w8a8_stages == "all":
            return True
        if args.w8a8_stages == "s0":
            return stage == 0
        if args.w8a8_stages == "s1":
            return stage == 1
        if args.w8a8_stages == "k11":
            return K == 11
        return False

    conv_weights = {}  # fn_name -> (rb_name, stage, C, K, W_fft, W_dir, is_w8a8)
    for rb_name, prefix, stage, C, K in rb_specs:
        for j, d in enumerate((1, 3, 5)):
            for step_idx, (cname, aname, alname, dil) in enumerate([
                (f"{rb_name}_c1_{j}", f"adain1.{j}", f"alpha1.{j}", d),
                (f"{rb_name}_c2_{j}", f"adain2.{j}", f"alpha2.{j}", 1),
            ]):
                conv_key = f"{prefix}.convs{step_idx+1}.{j}"
                w, b = fold_wn(sd, conv_key)
                alpha = sd[f"{prefix}.{alname}"].float().numpy().reshape(C)
                w_folded = w / alpha[None, :, None]
                is_w8 = want_w8a8_conv(rb_name, stage, K)
                w_dir_in = w_folded * smooth_scales[cname][None, :, None] if is_w8 else w_folded
                conv_weights[cname] = (rb_name, stage, C, K, make_fft64_group_weight(w_folded), make_direct_weight(w_dir_in), is_w8)

                fw = sd[f"{prefix}.{aname}.fc.weight"].float().numpy()
                fb = sd[f"{prefix}.{aname}.fc.bias"].float().numpy()
                meta["adain"].append({
                    "name": cname, "stage": stage, "channels": C, "eps": 1e-5,
                    "fc_w": append_f32(fw), "fc_b": append_f32(fb), "alpha": append_f32(alpha),
                })
                c_entry = {
                    "name": cname, "rb": rb_name, "stage": stage, "channels": C,
                    "k": K, "dilation": dil, "bias": append_f32(b),
                }
                if is_w8:
                    c_entry["inv_smooth"] = append_f32((1.0 / smooth_scales[cname]).astype(np.float32))
                meta["convs"].append(c_entry)

    meta_sha = hashlib.sha256(blob).hexdigest()[:16]
    with open(os.path.join(args.out_dir, "ane_fft_meta.bin"), "wb") as f:
        f.write(blob)
    print(f"Wrote ane_fft_meta.bin ({len(blob)/1e6:.2f} MB, sha={meta_sha}) in {time.perf_counter()-t0:.2f}s", flush=True)

    # Precompute polyphase ANE ups1 weight [768, 256, 1, 2] + bias [768] (fp16)
    w_u1_raw, b_u1_raw = fold_wn(sd, f"{p}.ups.1")  # [256, 128, 12], [128]
    W_u1_poly = np.zeros((6 * 128, 256, 1, 2), dtype=np.float16)
    B_u1_poly = np.zeros((6 * 128,), dtype=np.float16)
    for r in range(6):
        W_u1_poly[r*128:(r+1)*128, :, 0, 0] = w_u1_raw[:, :, r + 6].T.astype(np.float16)
        W_u1_poly[r*128:(r+1)*128, :, 0, 1] = w_u1_raw[:, :, r].T.astype(np.float16)
        B_u1_poly[r*128:(r+1)*128] = b_u1_raw.astype(np.float16)

    # Precompute polyphase ANE nc0 weight [256, 132, 1, 2] + bias [256] (fp16, 135 KB SRAM-resident)
    w_nc0_raw = sd[f"{p}.noise_convs.0.weight"].float().numpy()  # [256, 22, 12]
    b_nc0_raw = sd[f"{p}.noise_convs.0.bias"].float().numpy()    # [256]
    W_nc0_poly = np.zeros((256, 6 * 22, 1, 2), dtype=np.float16)
    for r in range(6):
        W_nc0_poly[:, r*22:(r+1)*22, 0, 0] = w_nc0_raw[:, :, r].astype(np.float16)
        W_nc0_poly[:, r*22:(r+1)*22, 0, 1] = w_nc0_raw[:, :, r + 6].astype(np.float16)
    B_nc0_poly = b_nc0_raw.astype(np.float16)

    # Precompute polyphase ANE ups0 weight [2560, 512, 1, 2] + bias [2560] (fp16, 5.24 MB SRAM-resident)
    w_u0_raw, b_u0_raw = fold_wn(sd, f"{p}.ups.0")  # [512, 256, 20], [256]
    W_u0_poly = np.zeros((10 * 256, 512, 1, 2), dtype=np.float16)
    B_u0_poly = np.zeros((10 * 256,), dtype=np.float16)
    for r in range(10):
        W_u0_poly[r*256:(r+1)*256, :, 0, 0] = w_u0_raw[:, :, r + 10].T.astype(np.float16)
        W_u0_poly[r*256:(r+1)*256, :, 0, 1] = w_u0_raw[:, :, r].T.astype(np.float16)
        B_u0_poly[r*256:(r+1)*256] = b_u0_raw.astype(np.float16)

    buckets_out = []
    for bspec in args.buckets.split(","):
        T0max, S0, S1 = [int(x) for x in bspec.split(":")]
        assert S0 % 32 == 0 and S1 % 32 == 0
        tb = time.perf_counter()
        pkg_name = f"ane_fft_t{T0max}.mlpackage"
        pkg_path = os.path.join(args.out_dir, pkg_name)
        desc = MultiFunctionDescriptor()
        tmp_dir = os.path.join(args.out_dir, f"_tmp_{T0max}")
        os.makedirs(tmp_dir, exist_ok=True)

        direct_rb_set = {x.strip() for x in args.direct_rbs.split(",") if x.strip()}
        rb_cfg = {}
        for rb_name, _, stage, C, K in rb_specs:
            use_dir_all = (rb_name in direct_rb_set) or (args.w8a8_direct and (args.w8a8_stages == "all" or
                (args.w8a8_stages == "s0" and stage == 0) or
                (args.w8a8_stages == "s1" and stage == 1) or
                (args.w8a8_stages == "k11" and K == 11)))
            rb_cfg[rb_name] = pick_rb_spec(T0max, stage, K, S0, S1, args.hybrid_direct, args.all_direct_short, all_direct=use_dir_all, no_direct_k3=args.no_direct_k3)

        for fn_name, (rb_name, stage, C, K, W_fft, W_dir, is_w8) in conv_weights.items():
            cfg = rb_cfg[rb_name]
            if cfg["mode"] == "direct":
                H, W = cfg["h"], cfg["w"]
                pad_w = (K - 1) // 2
                if is_w8:
                    qw, scw = quantize_per_channel_int8(W_dir)
                    a_sc = np.float16(1.0 / 127.0)
                    @mb.program(
                        input_specs=[mb.TensorSpec(shape=(1, C, H, W), dtype=types.fp16)],
                        opset_version=ct.target.macOS15,
                    )
                    def prog(x):
                        xq = mb.quantize(input=x, scale=a_sc, zero_point=np.int8(0), output_dtype="int8")
                        xd = mb.dequantize(input=xq, scale=a_sc, zero_point=np.int8(0))
                        wc = mb.constexpr_affine_dequantize(quantized_data=qw, zero_point=np.int8(0), scale=scw, axis=0)
                        return mb.conv(x=xd, weight=wc, groups=1, pad_type="custom", pad=[0, 0, pad_w, pad_w])
                else:
                    @mb.program(
                        input_specs=[mb.TensorSpec(shape=(1, C, H, W), dtype=types.fp16)],
                        opset_version=ct.target.macOS15,
                    )
                    def prog(x):
                        return mb.conv(x=x, weight=mb.const(val=W_dir), groups=1,
                                       pad_type="custom", pad=[0, 0, pad_w, pad_w])
            else:
                S = cfg["s_cap"]
                C_tot = 32 * 2 * C
                @mb.program(
                    input_specs=[mb.TensorSpec(shape=(1, C_tot, 1, S), dtype=types.fp16)],
                    opset_version=ct.target.macOS15,
                )
                def prog(x):
                    return mb.conv(x=x, weight=mb.const(val=W_fft), groups=32)

            mlm = ct.convert(
                prog,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                minimum_deployment_target=ct.target.macOS15,
            )
            sub_pkg = os.path.join(tmp_dir, f"{fn_name}.mlpackage")
            mlm.save(sub_pkg)
            desc.add_function(sub_pkg, src_function_name="main", target_function_name=fn_name)

        # Export 49th-52nd functions: polyphase ANE ups1, nc0, ups0, plus selective D1 (s0_pre) on short buckets <= 400
        ups1_cfg = None
        nc0_cfg = None
        ups0_cfg = None
        s0_pre_cfg = None
        if args.hybrid_direct:
            t1_tot = T0max * 10 + 32  # up to 32 packed utterances (+1 col each)
            h_u1 = 1 if t1_tot <= 5200 else (2 if t1_tot <= 12200 else 4)
            w_u1 = round_up(math.ceil(t1_tot / h_u1) + 4, 32)
            @mb.program(
                input_specs=[mb.TensorSpec(shape=(1, 256, h_u1, w_u1), dtype=types.fp16)],
                opset_version=ct.target.macOS15,
            )
            def prog_ups1(x):
                return mb.conv(x=x, weight=mb.const(val=W_u1_poly), bias=mb.const(val=B_u1_poly),
                               groups=1, pad_type="custom", pad=[0, 0, 1, 0])
            mlm_u1 = ct.convert(
                prog_ups1,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                minimum_deployment_target=ct.target.macOS15,
            )
            sub_u1 = os.path.join(tmp_dir, "ups1.mlpackage")
            mlm_u1.save(sub_u1)
            desc.add_function(sub_u1, src_function_name="main", target_function_name="ups1")
            ups1_cfg = {"h": h_u1, "w": w_u1}

            @mb.program(
                input_specs=[mb.TensorSpec(shape=(1, 132, h_u1, w_u1), dtype=types.fp16)],
                opset_version=ct.target.macOS15,
            )
            def prog_nc0(x):
                return mb.conv(x=x, weight=mb.const(val=W_nc0_poly), bias=mb.const(val=B_nc0_poly),
                               groups=1, pad_type="custom", pad=[0, 0, 0, 1])
            mlm_nc0 = ct.convert(
                prog_nc0,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                minimum_deployment_target=ct.target.macOS15,
            )
            sub_nc0 = os.path.join(tmp_dir, "nc0.mlpackage")
            mlm_nc0.save(sub_nc0)
            desc.add_function(sub_nc0, src_function_name="main", target_function_name="nc0")
            nc0_cfg = {"h": h_u1, "w": w_u1}

            w_u0 = round_up(T0max + 36, 32)
            @mb.program(
                input_specs=[mb.TensorSpec(shape=(1, 512, 1, w_u0), dtype=types.fp16)],
                opset_version=ct.target.macOS15,
            )
            def prog_ups0(x):
                return mb.conv(x=x, weight=mb.const(val=W_u0_poly), bias=mb.const(val=B_u0_poly),
                               groups=1, pad_type="custom", pad=[0, 0, 1, 0])
            mlm_u0 = ct.convert(
                prog_ups0,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                minimum_deployment_target=ct.target.macOS15,
            )
            sub_u0 = os.path.join(tmp_dir, "ups0.mlpackage")
            mlm_u0.save(sub_u0)
            desc.add_function(sub_u0, src_function_name="main", target_function_name="ups0")
            ups0_cfg = {"h": 1, "w": w_u0}

            if T0max <= 400:
                t1_d1 = ((T0max * 10 + 15) // 15) * 15
                t0_d1 = T0max + 1
                @mb.program(
                    input_specs=[
                        mb.TensorSpec(shape=(1, 512, 1, t0_d1), dtype=types.fp16),
                        mb.TensorSpec(shape=(1, 132, 1, t1_d1), dtype=types.fp16),
                        mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                        mb.TensorSpec(shape=(1, 1, 1, t1_d1), dtype=types.fp16),
                        mb.TensorSpec(shape=(1, 1, 1, 1), dtype=types.fp16),
                    ],
                    opset_version=ct.target.macOS15,
                )
                def prog_s0_pre(x0_in, har_poly, s_in, mask, invf):
                    u0 = mb.conv(x=x0_in, weight=mb.const(val=W_u0_poly), bias=mb.const(val=B_u0_poly),
                                 groups=1, pad_type="custom", pad=[0, 0, 1, 0])
                    u0 = mb.reshape(x=u0, shape=[1, 10, 256, t0_d1])
                    u0 = mb.transpose(x=u0, perm=[0, 2, 3, 1])
                    u0 = mb.reshape(x=u0, shape=[1, 256, 1, 10 * t0_d1])
                    u0 = mb.slice_by_size(x=u0, begin=[0, 0, 0, 5], size=[1, 256, 1, t1_d1])
                    xs0 = mb.conv(x=har_poly, weight=mb.const(val=W_nc0_poly), bias=mb.const(val=B_nc0_poly),
                                  groups=1, pad_type="custom", pad=[0, 0, 0, 1])
                    xs0 = mb.mul(x=xs0, y=mask)
                    xs0 = mil_fused_rb(sd, xs0, s_in, mask, invf, f"{p}.noise_res.0", 256, t1_d1)
                    return mb.mul(x=mb.add(x=u0, y=xs0), y=mask)
                mlm_d1 = ct.convert(
                    prog_s0_pre,
                    convert_to="mlprogram",
                    compute_precision=ct.precision.FLOAT16,
                    compute_units=ct.ComputeUnit.CPU_AND_NE,
                    minimum_deployment_target=ct.target.macOS15,
                )
                sub_d1 = os.path.join(tmp_dir, "s0_pre.mlpackage")
                mlm_d1.save(sub_d1)
                desc.add_function(sub_d1, src_function_name="main", target_function_name="s0_pre")
                s0_pre_cfg = {"t0_in": t0_d1, "t1": t1_d1}

        desc.default_function_name = "nr0_c1_0"
        save_multifunction(desc, pkg_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        summary = ", ".join(f"{k}:{v['mode']}({v['h']}x{v['w']})" for k, v in rb_cfg.items())
        print(f"Exported {pkg_name} [{summary}, ups1:{ups1_cfg}, nc0:{nc0_cfg}, ups0:{ups0_cfg}] in {time.perf_counter()-tb:.2f}s", flush=True)
        max_utts = 1 if T0max <= 512 else 16
        b_entry = {
            "t0_max": T0max, "s0": S0, "s1": S1, "max_utts": max_utts, "package": pkg_name, "rb_cfg": rb_cfg,
        }
        if ups1_cfg is not None:
            b_entry["ups1_ane"] = ups1_cfg
        if nc0_cfg is not None:
            b_entry["nc0_ane"] = nc0_cfg
        if ups0_cfg is not None:
            b_entry["ups0_ane"] = ups0_cfg
        if s0_pre_cfg is not None:
            b_entry["s0_pre_ane"] = s0_pre_cfg
        # Content-addressed cache key covering format version, metadata blob, bucket spec,
        # and the full saved .mlpackage (all MIL programs + FP16 conv weight blobs).
        pkg_hasher = hashlib.sha256()
        for root, dirs, files in os.walk(pkg_path):
            dirs.sort()
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, pkg_path).encode("utf-8")
                pkg_hasher.update(rel + b"\0")
                with open(fpath, "rb") as pf:
                    while True:
                        chunk = pf.read(1 << 20)
                        if not chunk:
                            break
                        pkg_hasher.update(chunk)
        pkg_sha = pkg_hasher.hexdigest()[:16]
        h_in = json.dumps({"v": 5, "meta_sha": meta_sha, "pkg_sha": pkg_sha, "bucket": b_entry}, sort_keys=True).encode()
        b_entry["plan_hash"] = hashlib.sha256(h_in).hexdigest()[:16]
        buckets_out.append(b_entry)

    meta["buckets"] = buckets_out
    with open(os.path.join(args.out_dir, "ane_fft_plan.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Done in {time.perf_counter()-t0:.2f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

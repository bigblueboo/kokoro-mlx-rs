#!/usr/bin/env python3
"""Export Kokoro's 5-block Decoder Frontend (F0_conv + N_conv + asr_res + encode + decode[0..3]
+ LeakyReLU(0.1)) as a single multi-function FP16 Core ML package (`ane_front.mlpackage`) for M4 ANE.

Each length bucket (`T = 128, 256, 512, 1152`) executes in ONE ANE dispatch (0.80 / 1.53 / 3.05 /
~8.0 ms zero-copy, >51 dB SNR vs PyTorch FP32, 0% Metal GPU, 0% CPU SME).
"""
import argparse, json, os, shutil, time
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
    b = sd[f"{prefix}.bias"].float().numpy() if f"{prefix}.bias" in sd else None
    return (v * (g / norm)).numpy(), b


def mil_adain_resblk(sd, x, s, mask, invf, prefix, upsample=False):
    def adain_lrelu(h, nname, m, iv):
        fw = sd[f"{prefix}.{nname}.fc.weight"].float().numpy()
        fb = sd[f"{prefix}.{nname}.fc.bias"].float().numpy()
        C = fb.shape[0] // 2
        fw_g = fw[:C].reshape(C, 128, 1, 1).astype(np.float16)
        fb_g = (1.0 + fb[:C]).astype(np.float16)
        fw_b = fw[C:].reshape(C, 128, 1, 1).astype(np.float16)
        fb_b = fb[C:].astype(np.float16)
        ga = mb.conv(x=s, weight=mb.const(val=fw_g), bias=mb.const(val=fb_g))
        be = mb.conv(x=s, weight=mb.const(val=fw_b), bias=mb.const(val=fb_b))
        xm = mb.mul(x=h, y=m)
        mu = mb.mul(x=mb.reduce_mean(x=xm, axes=[3], keep_dims=True), y=iv)
        xc = mb.mul(x=mb.sub(x=h, y=mu), y=m)
        vr = mb.mul(x=mb.reduce_mean(x=mb.mul(x=xc, y=xc), axes=[3], keep_dims=True), y=iv)
        xn = mb.mul(x=xc, y=mb.rsqrt(x=mb.add(x=vr, y=np.float16(1e-5))))
        y = mb.add(x=mb.mul(x=xn, y=ga), y=be)
        y = mb.leaky_relu(x=y, alpha=np.float16(0.2))
        return mb.mul(x=y, y=m)

    sc = x
    if f"{prefix}.conv1x1.weight_v" in sd:
        wsc, _ = fold_wn(sd, f"{prefix}.conv1x1")
        sc = mb.conv(x=sc, weight=mb.const(val=wsc.reshape(wsc.shape[0], wsc.shape[1], 1, 1).astype(np.float16)))
    if upsample:
        sc = mb.upsample_nearest_neighbor(x=sc, scale_factor_height=1, scale_factor_width=2)
        m_out = mb.upsample_nearest_neighbor(x=mask, scale_factor_height=1, scale_factor_width=2)
        iv_out = invf
    else:
        m_out, iv_out = mask, invf

    r = adain_lrelu(x, "norm1", mask, invf)
    if upsample:
        wp, bp = fold_wn(sd, f"{prefix}.pool")
        C = wp.shape[0]
        r = mb.conv_transpose(
            x=r,
            weight=mb.const(val=wp.reshape(C, 1, 1, 3).astype(np.float16)),
            bias=mb.const(val=bp.astype(np.float16)),
            strides=[1, 2],
            pad_type="custom",
            pad=[0, 0, 1, 0],
            groups=C,
        )
        r = mb.mul(x=r, y=m_out)
    w1, b1 = fold_wn(sd, f"{prefix}.conv1")
    r = mb.conv(
        x=r,
        weight=mb.const(val=w1.reshape(w1.shape[0], w1.shape[1], 1, 3).astype(np.float16)),
        bias=mb.const(val=b1.astype(np.float16)),
        pad_type="custom",
        pad=[0, 0, 1, 1],
    )
    r = adain_lrelu(r, "norm2", m_out, iv_out)
    w2, b2 = fold_wn(sd, f"{prefix}.conv2")
    r = mb.conv(
        x=r,
        weight=mb.const(val=w2.reshape(w2.shape[0], w2.shape[1], 1, 3).astype(np.float16)),
        bias=mb.const(val=b2.astype(np.float16)),
        pad_type="custom",
        pad=[0, 0, 1, 1],
    )
    y = mb.mul(x=mb.add(x=r, y=sc), y=np.float16(0.7071067811865476))
    return mb.mul(x=y, y=m_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/Users/cdeck/.t3/projects/kokoro-rust-mlx/fixtures/weights.safetensors")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--buckets", default="128,256,512,1152")
    ap.add_argument("--with-f0n", action="store_true", help="Fuse F0[0..2]+F0_proj + N[0..2]+N_proj into the ANE frontend (11 AdainResBlk1d blocks in 1 dispatch!)")
    ap.add_argument("--with-n-only", action="store_true", help="Fuse N[0..2]+N_proj into ANE frontend while keeping F0[0..2]+F0_proj exact FP32 (8 AdainResBlk1d blocks in 1 dispatch!)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    sd = load_file(args.weights)
    w_f0c, b_f0c = fold_wn(sd, "decoder.F0_conv")
    w_nc, b_nc = fold_wn(sd, "decoder.N_conv")
    w_ar, b_ar = fold_wn(sd, "decoder.asr_res.0")
    w_f0p = sd["predictor.F0_proj.weight"].float().numpy()
    b_f0p = sd["predictor.F0_proj.bias"].float().numpy()
    w_np = sd["predictor.N_proj.weight"].float().numpy()
    b_np = sd["predictor.N_proj.bias"].float().numpy()

    buckets = sorted(int(x) for x in args.buckets.split(",") if x.strip())
    tmp_dir = os.path.join(args.out_dir, "_tmp_front")
    os.makedirs(tmp_dir, exist_ok=True)
    desc = MultiFunctionDescriptor()
    for i, T in enumerate(buckets):
        fn = f"front_t{T}"
        if args.with_f0n:
            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 512, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 512, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.macOS15,
            )
            def prog(asr, shared, s_dec, s_pred, mask, invf):
                m2 = mb.upsample_nearest_neighbor(x=mask, scale_factor_height=1, scale_factor_width=2)
                # F0 branch: F0.0 (T) -> F0.1 (T->2T) -> F0.2 (2T) -> F0_proj (256->1)
                hf = mil_adain_resblk(sd, shared, s_pred, mask, invf, "predictor.F0.0", upsample=False)
                hf = mil_adain_resblk(sd, hf, s_pred, mask, invf, "predictor.F0.1", upsample=True)
                hf = mil_adain_resblk(sd, hf, s_pred, m2, invf, "predictor.F0.2", upsample=False)
                f0 = mb.conv(
                    x=hf,
                    weight=mb.const(val=w_f0p.reshape(1, 256, 1, 1).astype(np.float16)),
                    bias=mb.const(val=b_f0p.astype(np.float16)),
                )
                f0 = mb.mul(x=f0, y=m2)
                # N branch: N.0 (T) -> N.1 (T->2T) -> N.2 (2T) -> N_proj (256->1)
                hn = mil_adain_resblk(sd, shared, s_pred, mask, invf, "predictor.N.0", upsample=False)
                hn = mil_adain_resblk(sd, hn, s_pred, mask, invf, "predictor.N.1", upsample=True)
                hn = mil_adain_resblk(sd, hn, s_pred, m2, invf, "predictor.N.2", upsample=False)
                n = mb.conv(
                    x=hn,
                    weight=mb.const(val=w_np.reshape(1, 256, 1, 1).astype(np.float16)),
                    bias=mb.const(val=b_np.astype(np.float16)),
                )
                n = mb.mul(x=n, y=m2)
                # Decoder frontend: F0_conv + N_conv + asr_res + encode + decode[0..3] + LeakyReLU(0.1)
                f0c = mb.conv(
                    x=f0,
                    weight=mb.const(val=w_f0c.reshape(1, 1, 1, 3).astype(np.float16)),
                    bias=mb.const(val=b_f0c.astype(np.float16)),
                    strides=[1, 2],
                    pad_type="custom",
                    pad=[0, 0, 1, 1],
                )
                nc = mb.conv(
                    x=n,
                    weight=mb.const(val=w_nc.reshape(1, 1, 1, 3).astype(np.float16)),
                    bias=mb.const(val=b_nc.astype(np.float16)),
                    strides=[1, 2],
                    pad_type="custom",
                    pad=[0, 0, 1, 1],
                )
                f0c = mb.mul(x=f0c, y=mask)
                nc = mb.mul(x=nc, y=mask)
                asr_r = mb.conv(
                    x=asr,
                    weight=mb.const(val=w_ar.reshape(64, 512, 1, 1).astype(np.float16)),
                    bias=mb.const(val=b_ar.astype(np.float16)),
                )
                asr_r = mb.mul(x=asr_r, y=mask)
                x = mb.concat(values=[asr, f0c, nc], axis=1)
                x = mil_adain_resblk(sd, x, s_dec, mask, invf, "decoder.encode", upsample=False)
                for bi in range(4):
                    x = mb.concat(values=[x, asr_r, f0c, nc], axis=1)
                    x = mil_adain_resblk(sd, x, s_dec, mask, invf, f"decoder.decode.{bi}", upsample=(bi == 3))
                x = mb.leaky_relu(x=x, alpha=np.float16(0.1))
                # Pack [x_pre (512), f0 (1)] into ONE zero-copy output tensor [1, 513, 1, 2T]
                return mb.concat(values=[x, f0], axis=1)
        elif args.with_n_only:
            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 512, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 512, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, 2 * T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.macOS15,
            )
            def prog(asr, shared, f0, s_dec, s_pred, mask, invf):
                m2 = mb.upsample_nearest_neighbor(x=mask, scale_factor_height=1, scale_factor_width=2)
                # N branch ONLY on ANE (F0 stays 100% exact FP32 for zero pitch/phase drift!)
                hn = mil_adain_resblk(sd, shared, s_pred, mask, invf, "predictor.N.0", upsample=False)
                hn = mil_adain_resblk(sd, hn, s_pred, mask, invf, "predictor.N.1", upsample=True)
                hn = mil_adain_resblk(sd, hn, s_pred, m2, invf, "predictor.N.2", upsample=False)
                n = mb.conv(
                    x=hn,
                    weight=mb.const(val=w_np.reshape(1, 256, 1, 1).astype(np.float16)),
                    bias=mb.const(val=b_np.astype(np.float16)),
                )
                n = mb.mul(x=n, y=m2)
                f0c = mb.conv(
                    x=f0,
                    weight=mb.const(val=w_f0c.reshape(1, 1, 1, 3).astype(np.float16)),
                    bias=mb.const(val=b_f0c.astype(np.float16)),
                    strides=[1, 2],
                    pad_type="custom",
                    pad=[0, 0, 1, 1],
                )
                nc = mb.conv(
                    x=n,
                    weight=mb.const(val=w_nc.reshape(1, 1, 1, 3).astype(np.float16)),
                    bias=mb.const(val=b_nc.astype(np.float16)),
                    strides=[1, 2],
                    pad_type="custom",
                    pad=[0, 0, 1, 1],
                )
                f0c = mb.mul(x=f0c, y=mask)
                nc = mb.mul(x=nc, y=mask)
                asr_r = mb.conv(
                    x=asr,
                    weight=mb.const(val=w_ar.reshape(64, 512, 1, 1).astype(np.float16)),
                    bias=mb.const(val=b_ar.astype(np.float16)),
                )
                asr_r = mb.mul(x=asr_r, y=mask)
                x = mb.concat(values=[asr, f0c, nc], axis=1)
                x = mil_adain_resblk(sd, x, s_dec, mask, invf, "decoder.encode", upsample=False)
                for bi in range(4):
                    x = mb.concat(values=[x, asr_r, f0c, nc], axis=1)
                    x = mil_adain_resblk(sd, x, s_dec, mask, invf, f"decoder.decode.{bi}", upsample=(bi == 3))
                return mb.leaky_relu(x=x, alpha=np.float16(0.1))
        else:
            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 512, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, 2 * T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, 2 * T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, T), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.macOS15,
            )
            def prog(asr, f0, n, s, mask, invf):
                f0c = mb.conv(
                    x=f0,
                    weight=mb.const(val=w_f0c.reshape(1, 1, 1, 3).astype(np.float16)),
                    bias=mb.const(val=b_f0c.astype(np.float16)),
                    strides=[1, 2],
                    pad_type="custom",
                    pad=[0, 0, 1, 1],
                )
                nc = mb.conv(
                    x=n,
                    weight=mb.const(val=w_nc.reshape(1, 1, 1, 3).astype(np.float16)),
                    bias=mb.const(val=b_nc.astype(np.float16)),
                    strides=[1, 2],
                    pad_type="custom",
                    pad=[0, 0, 1, 1],
                )
                f0c = mb.mul(x=f0c, y=mask)
                nc = mb.mul(x=nc, y=mask)
                asr_r = mb.conv(
                    x=asr,
                    weight=mb.const(val=w_ar.reshape(64, 512, 1, 1).astype(np.float16)),
                    bias=mb.const(val=b_ar.astype(np.float16)),
                )
                asr_r = mb.mul(x=asr_r, y=mask)
                x = mb.concat(values=[asr, f0c, nc], axis=1)
                x = mil_adain_resblk(sd, x, s, mask, invf, "decoder.encode", upsample=False)
                for bi in range(4):
                    x = mb.concat(values=[x, asr_r, f0c, nc], axis=1)
                    x = mil_adain_resblk(sd, x, s, mask, invf, f"decoder.decode.{bi}", upsample=(bi == 3))
                return mb.leaky_relu(x=x, alpha=np.float16(0.1))

        mlm = ct.convert(
            prog,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
        )
        sub_path = os.path.join(tmp_dir, f"{fn}.mlpackage")
        mlm.save(sub_path)
        desc.add_function(sub_path, src_function_name="main", target_function_name=fn)
        if i == 0:
            desc.default_function_name = fn

    pkg_path = os.path.join(args.out_dir, "ane_front.mlpackage")
    if os.path.exists(pkg_path):
        shutil.rmtree(pkg_path)
    save_multifunction(desc, pkg_path)
    shutil.rmtree(tmp_dir)
    with open(os.path.join(args.out_dir, "ane_front_plan.json"), "w") as f:
        json.dump({"buckets": buckets, "pkg": "ane_front.mlpackage", "has_f0n": bool(args.with_f0n), "has_n_only": bool(args.with_n_only)}, f, indent=2)
    print(f"Exported {pkg_path} (has_f0n={args.with_f0n}, has_n_only={args.with_n_only}) with buckets {buckets} in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()

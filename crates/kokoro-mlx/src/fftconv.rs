//! Fast path for the iSTFTNet generator's resblock convolutions: overlap-save FFT convolution with
//! the AdaIN + Snake prologue, bias / residual epilogue and the next AdaIN's statistics fused into
//! the two transform kernels.
//!
//! Why: MLX's direct conv1d already runs these shapes at ~90% of the GPU's f32 matmul peak
//! (`examples/microbench.rs`), and half precision is only ~10% faster on this GPU, so the only big
//! lever left is doing fewer multiply-adds. A length-`k` conv over `C -> C` channels costs `k C^2`
//! MACs per output sample directly; tiled into `n`-point DFTs (`m = n - k + 1` outputs per tile)
//! it costs `4 (n/2 + 1) / m * C^2` (one complex `C x C` product per frequency, written as a real
//! `[2C, 2C]` block): 2.4 C^2 instead of 11 C^2 for k = 11, n = 64. FFT convolution is well
//! conditioned, so f32 results stay within ~1e-6 of the direct conv (see `tests/acoustic_side.rs`).
//!
//! A conv with dilation `d` is `d` independent undilated convs on the polyphase components
//! `x[d u + r]`; tiles are laid out phase-major, so dilation costs nothing extra.
//!
//! Per conv: `fwd` kernel (load tile, AdaIN affine + Snake, real DFT) -> batched GEMM
//! `[nf, S, 2C] x [nf, 2C, 2C]` (MLX steel matmul) -> `inv` kernel (inverse real DFT, bias,
//! residual add, per-tile mean / M2 of the output). The per-tile statistics are merged (Chan et
//! al.) by `affine`, which emits the next AdaIN's per-channel affine directly.
//!
//! Layout: activations `[1, T, C]` (NLC), contiguous.

use crate::istftnet::Conv1d;
use anyhow::{ensure, Context, Result};
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::ops::indexing::{IndexOp, IntoStrideBy};
use mlx_rs::{ops, Array, Dtype};

/// Channels per threadgroup in the transform kernels.
const CB: i32 = 32;
/// Rows of threads per threadgroup in the transform kernels.
const RY: i32 = 8;
/// Rows per tile in the standalone statistics kernel.
const STAT_ROWS: i32 = 64;

/// Forward transform: one threadgroup per (tile, 32-channel block). Loads the tile's `N` input
/// samples (zero outside `[0, T)`), applies `aff` (AdaIN + Snake) if `PRO`, writes the `N/2 + 1`
/// DFT bins as `Z[f, s, 0..C] = Re`, `Z[f, s, C..2C] = Im`.
/// aff rows: mean, (1 + gamma) * rstd, beta, alpha, 1 / alpha.
const FWD_SRC: &str = r#"
    const int NF = N / 2 + 1;
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int r = s / Q; int q = s - r * Q;
    threadgroup float vs[N * 32];
    float mu = 0.0f, sc = 0.0f, be = 0.0f, al = 0.0f, ial = 0.0f;
    if (PRO) { mu = aff[ch]; sc = aff[C + ch]; be = aff[2 * C + ch]; al = aff[3 * C + ch]; ial = aff[4 * C + ch]; }
    for (int i = int(g); i < N; i += 8) {
        int u = q * M + i - P1;
        float v = 0.0f;
        if (u >= 0) {
            int t = D * u + r;
            if (t < T) {
                v = float(x[t * C + ch]);
                if (PRO) {
                    v = (v - mu) * sc + be;
                    float sn = metal::precise::sin(al * v);
                    v = v + ial * (sn * sn);
                }
            }
        }
        vs[i * 32 + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int f = int(g); f < NF; f += 8) {
        float re = 0.0f, im = 0.0f;
        for (int i = 0; i < N; ++i) {
            int k = (f * i) & (N - 1);
            float v = vs[i * 32 + c];
            re = metal::fma(v, tw[k], re);
            im = metal::fma(v, tw[N + k], im);
        }
        size_t o = (size_t(f) * S + s) * (2 * C) + ch;
        z[o] = OT(re);
        z[o + C] = OT(-im);
    }
"#;

/// Inverse transform: one threadgroup per (tile, 32-channel block). Inverse real DFT of the
/// product spectrum, keep the first `M` (valid, overlap-save) samples, add bias (+ residual),
/// write `y`, and the tile's per-channel (mean, M2, count) to `part[s, 0..3, C]`.
const INV_SRC: &str = r#"
    const int NF = N / 2 + 1;
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int r = s / Q; int q = s - r * Q;
    threadgroup float ys[NF * 2 * 32];
    threadgroup float os[M * 32];
    for (int f = int(g); f < NF; f += 8) {
        size_t o = (size_t(f) * S + s) * (2 * C) + ch;
        ys[(2 * f) * 32 + c] = float(yf[o]);
        ys[(2 * f + 1) * 32 + c] = float(yf[o + C]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = bias[ch];
    const float inv_n = 1.0f / float(N);
    for (int i = int(g); i < M; i += 8) {
        float nyq = ys[(2 * (N / 2)) * 32 + c];
        float acc = 0.0f;
        for (int f = 1; f < N / 2; ++f) {
            int k = (f * i) & (N - 1);
            acc = metal::fma(ys[(2 * f) * 32 + c], tw[k], acc);
            acc = metal::fma(-ys[(2 * f + 1) * 32 + c], tw[N + k], acc);
        }
        float val = (ys[c] + ((i & 1) ? -nyq : nyq) + 2.0f * acc) * inv_n + b;
        int t = D * (q * M + i) + r;
        bool ok = t < T;
        if (ok) {
            if (RES) { val += float(res[t * C + ch]); }
            y[t * C + ch] = AT(val);
        }
        os[i * 32 + c] = ok ? val : 0.0f;
    }
    if (!STATS) { return; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        int cnt = 0; float sm = 0.0f;
        for (int i = 0; i < M; ++i) {
            if (D * (q * M + i) + r < T) { sm += os[i * 32 + c]; cnt += 1; }
        }
        float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
        float m2 = 0.0f;
        for (int i = 0; i < M; ++i) {
            if (D * (q * M + i) + r < T) { float dv = os[i * 32 + c] - mean; m2 = metal::fma(dv, dv, m2); }
        }
        part[(s * 3) * C + ch] = mean;
        part[(s * 3 + 1) * C + ch] = m2;
        part[(s * 3 + 2) * C + ch] = float(cnt);
    }
"#;

/// Complex helpers and an explicit radix-2 FFT-8 (`SG` = -1 forward, +1 inverse; unscaled).
const FFT_HEADER: &str = r#"
struct cpx { float r; float i; };
inline cpx cp(float r, float i) { cpx z; z.r = r; z.i = i; return z; }
inline cpx cadd(cpx a, cpx b) { return cp(a.r + b.r, a.i + b.i); }
inline cpx csub(cpx a, cpx b) { return cp(a.r - b.r, a.i - b.i); }
inline cpx cmul(cpx a, cpx b) { return cp(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r); }
// multiply by e^{SG * i pi / 2} (= -i forward, +i inverse)
template <int SG> inline cpx rot90(cpx a) { return SG < 0 ? cp(a.i, -a.r) : cp(-a.i, a.r); }
template <int SG> inline void fft8(thread cpx* z) {
    const float h = 0.707106781186547524400844362104849f;
    cpx t0 = cadd(z[0], z[4]), t1 = csub(z[0], z[4]), t2 = cadd(z[2], z[6]), t3 = rot90<SG>(csub(z[2], z[6]));
    cpx e0 = cadd(t0, t2), e2 = csub(t0, t2), e1 = cadd(t1, t3), e3 = csub(t1, t3);
    cpx u0 = cadd(z[1], z[5]), u1 = csub(z[1], z[5]), u2 = cadd(z[3], z[7]), u3 = rot90<SG>(csub(z[3], z[7]));
    cpx o0 = cadd(u0, u2), o2 = csub(u0, u2), o1 = cadd(u1, u3), o3 = csub(u1, u3);
    cpx w1 = cmul(o1, cp(h, SG < 0 ? -h : h));
    cpx w2 = rot90<SG>(o2);
    cpx w3 = cmul(o3, cp(-h, SG < 0 ? -h : h));
    z[0] = cadd(e0, o0); z[4] = csub(e0, o0);
    z[1] = cadd(e1, w1); z[5] = csub(e1, w1);
    z[2] = cadd(e2, w2); z[6] = csub(e2, w2);
    z[3] = cadd(e3, w3); z[7] = csub(e3, w3);
}
"#;

/// Forward transform, n = 64 = 8 x 8 (Cooley-Tukey). Thread row g first owns input column
/// b = g (samples i = g + 8a), does an FFT-8 over a, twiddles by w64^(b f1); after an exchange
/// through threadgroup memory it owns f1 = g and does an FFT-8 over b, giving bins f1 + 8 f2.
const FWD64_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int r = s / Q; int q = s - r * Q;
    threadgroup float xs[64 * 2 * 32];
    float mu = 0.0f, sc = 0.0f, be = 0.0f, al = 0.0f, ial = 0.0f;
    if (PRO) { mu = aff[ch]; sc = aff[C + ch]; be = aff[2 * C + ch]; al = aff[3 * C + ch]; ial = aff[4 * C + ch]; }
    cpx z[8];
    for (int a = 0; a < 8; ++a) {
        int u = q * M + int(g) + 8 * a - P1;
        float v = 0.0f;
        if (u >= 0) {
            int t = D * u + r;
            if (t < T) {
                v = float(x[t * C + ch]);
                if (PRO) {
                    v = (v - mu) * sc + be;
                    float sn = metal::precise::sin(al * v);
                    v = v + ial * (sn * sn);
                }
            }
        }
        z[a] = cp(v, 0.0f);
    }
    fft8<-1>(z);
    for (int f1 = 0; f1 < 8; ++f1) {
        int m = int(g) * f1;
        cpx w = cmul(z[f1], cp(tw[m], -tw[64 + m]));
        xs[((g * 8 + f1) * 2) * 32 + c] = w.r;
        xs[((g * 8 + f1) * 2 + 1) * 32 + c] = w.i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < 8; ++b) {
        z[b] = cp(xs[((b * 8 + g) * 2) * 32 + c], xs[((b * 8 + g) * 2 + 1) * 32 + c]);
    }
    fft8<-1>(z);
    // 32 slots: bins 1..31 as (Re, Im); slot 0 packs the two real bins (DC, Nyquist) as (Re, Im).
    // Real-block layout [32, S, 2C] (Re | Im side by side); compact layout (CMP) [32, 2S, C]
    // (Re rows, then Im rows) for the half-size complex weights [Gr | Gi] (see FftConv1d).
    for (int f2 = 0; f2 < 4; ++f2) {
        int f = int(g) + 8 * f2;
        float re = z[f2].r, im = (f == 0) ? z[4].r : z[f2].i;
        if (CMP) {
            size_t o = (size_t(f) * 2 * S + s) * C + ch;
            zf[o] = OT(re);
            zf[o + size_t(S) * C] = OT(im);
        } else {
            size_t o = (size_t(f) * S + s) * (2 * C) + ch;
            zf[o] = OT(re);
            zf[o + C] = OT(im);
        }
    }
"#;

/// Inverse transform, n = 64: thread row g owns a = g (bins a + 8c, Hermitian extension; the
/// imaginary parts of DC and Nyquist are ignored, like a C2R FFT), FFT-8 over c, twiddle by
/// w64^(-a b); after the exchange it owns b = g, FFT-8 over a gives samples i = b + 8e.
/// Then bias (+ residual), store, and per-tile (mean, M2, count) of the stored values.
const INV64_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int r = s / Q; int q = s - r * Q;
    threadgroup float xs[64 * 2 * 32];
    threadgroup float* st = xs;
    cpx z[8];
    for (int cc = 0; cc < 8; ++cc) {
        int f = int(g) + 8 * cc;
        int fm = f <= 32 ? f : 64 - f;
        // slot 0 holds (DC, Nyquist), both real; slots 1..31 hold bins 1..31
        float re, im;
        if (CMP) {
            // products P = [Xr; Xi] x [Gr | Gi]: slot 0 in yf0 [2S, 2C] (X0 G0 | ., . | X32 G32),
            // slot f >= 1 in yf [31, 2S, 2C]: Re = Xr Gr - Xi Gi, Im = Xr Gi + Xi Gr
            if (fm == 0) { re = float(yf0[size_t(s) * (2 * C) + ch]); im = 0.0f; }
            else if (fm == 32) { re = float(yf0[(size_t(S) + s) * (2 * C) + C + ch]); im = 0.0f; }
            else {
                size_t b = size_t(fm - 1) * 2 * S;
                size_t o1 = (b + s) * (2 * C) + ch, o2 = (b + S + s) * (2 * C) + ch;
                re = float(yf[o1]) - float(yf[o2 + C]);
                im = float(yf[o1 + C]) + float(yf[o2]);
            }
        } else {
            size_t o = (size_t(fm == 32 ? 0 : fm) * S + s) * (2 * C) + ch;
            re = float(yf[fm == 32 ? o + C : o]);
            im = (fm == 0 || fm == 32) ? 0.0f : float(yf[o + C]);
        }
        z[cc] = cp(re, f <= 32 ? im : -im);
    }
    fft8<1>(z);
    for (int b = 0; b < 8; ++b) {
        int m = int(g) * b;
        cpx w = cmul(z[b], cp(tw[m], tw[64 + m]));
        xs[((g * 8 + b) * 2) * 32 + c] = w.r;
        xs[((g * 8 + b) * 2 + 1) * 32 + c] = w.i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int a = 0; a < 8; ++a) {
        z[a] = cp(xs[((a * 8 + g) * 2) * 32 + c], xs[((a * 8 + g) * 2 + 1) * 32 + c]);
    }
    fft8<1>(z);
    float bv = bias[ch];
    float vals[8];
    int cnt = 0; float sm = 0.0f;
    for (int e = 0; e < 8; ++e) {
        int i = int(g) + 8 * e;
        int t = D * (q * M + i) + r;
        bool ok = i < M && t < T;
        float val = z[e].r * (1.0f / 64.0f) + bv;
        if (ok) {
            if (RES) { val += float(res[t * C + ch]); }
            if (AVG) {
                // MRF: ((r0 + r1) + r2) / 3, then optionally the consumer's LeakyReLU
                val = ((float(acc0[t * C + ch]) + float(acc1[t * C + ch])) + val) / 3.0f;
                if (LKS > 0) { val = metal::max(val, val * (float(LKS) / 1000.0f)); }
            }
            y[t * C + ch] = AT(val);
            sm += val; cnt += 1;
        }
        vals[e] = ok ? val : 0.0f;
    }
    // STATS = false: the caller discards the statistics (last conv of a resblock)
    if (!STATS) { return; }
    // `st` aliases `xs`: ensure all threads finished reading `xs` above before writing `st`.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
    float m2 = 0.0f;
    for (int e = 0; e < 8; ++e) {
        int i = int(g) + 8 * e;
        if (i < M && D * (q * M + i) + r < T) { float dv = vals[e] - mean; m2 = metal::fma(dv, dv, m2); }
    }
    st[(0 * 8 + g) * 32 + c] = float(cnt);
    st[(1 * 8 + g) * 32 + c] = mean;
    st[(2 * 8 + g) * 32 + c] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float na = 0.0f, ma = 0.0f, qa = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float nb = st[(0 * 8 + k) * 32 + c];
            if (nb == 0.0f) { continue; }
            float mb = st[(1 * 8 + k) * 32 + c], qb = st[(2 * 8 + k) * 32 + c];
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
        part[(s * 3) * C + ch] = ma;
        part[(s * 3 + 1) * C + ch] = qa;
        part[(s * 3 + 2) * C + ch] = na;
    }
"#;

/// Forward transform, n = 128, as a 64-point complex FFT of z[i] = x[2i] + i x[2i+1] (the 8 x 8
/// scheme of `FWD64_SRC`) followed by the real-input split X[k] = E[k] + w128^k O[k] with
/// E = (Z[k] + conj Z[64-k]) / 2, O = (Z[k] - conj Z[64-k]) / 2i. 64 slots: slot 0 = (X[0],
/// X[64]) (both real), slots 1..63 = bins 1..63.
const FWD128_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int r = s / Q; int q = s - r * Q;
    threadgroup float xs[64 * 2 * 32];
    float mu = 0.0f, sc = 0.0f, be = 0.0f, al = 0.0f, ial = 0.0f;
    if (PRO) { mu = aff[ch]; sc = aff[C + ch]; be = aff[2 * C + ch]; al = aff[3 * C + ch]; ial = aff[4 * C + ch]; }
    cpx z[8];
    for (int a = 0; a < 8; ++a) {
        float v2[2];
        for (int h = 0; h < 2; ++h) {
            int u = q * M + 2 * (int(g) + 8 * a) + h - P1;
            float v = 0.0f;
            if (u >= 0) {
                int t = D * u + r;
                if (t < T) {
                    v = float(x[t * C + ch]);
                    if (PRO) {
                        v = (v - mu) * sc + be;
                        float sn = metal::precise::sin(al * v);
                        v = v + ial * (sn * sn);
                    }
                }
            }
            v2[h] = v;
        }
        z[a] = cp(v2[0], v2[1]);
    }
    fft8<-1>(z);
    for (int f1 = 0; f1 < 8; ++f1) {
        int m = 2 * int(g) * f1;
        cpx w = cmul(z[f1], cp(tw[m], -tw[128 + m]));
        xs[((g * 8 + f1) * 2) * 32 + c] = w.r;
        xs[((g * 8 + f1) * 2 + 1) * 32 + c] = w.i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < 8; ++b) {
        z[b] = cp(xs[((b * 8 + g) * 2) * 32 + c], xs[((b * 8 + g) * 2 + 1) * 32 + c]);
    }
    fft8<-1>(z);
    // z[f2] = Z[k], k = g + 8 f2; publish Z for the real-input split
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int f2 = 0; f2 < 8; ++f2) {
        int k = int(g) + 8 * f2;
        xs[(k * 2) * 32 + c] = z[f2].r;
        xs[(k * 2 + 1) * 32 + c] = z[f2].i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int f2 = 0; f2 < 8; ++f2) {
        int k = int(g) + 8 * f2;
        size_t o = (size_t(k) * S + s) * (2 * C) + ch;
        cpx zk = z[f2];
        if (k == 0) {
            zf[o] = OT(zk.r + zk.i);
            zf[o + C] = OT(zk.r - zk.i);
            continue;
        }
        int km = 64 - k;
        cpx zm = cp(xs[(km * 2) * 32 + c], xs[(km * 2 + 1) * 32 + c]);
        cpx e = cp(0.5f * (zk.r + zm.r), 0.5f * (zk.i - zm.i));
        cpx od = cp(0.5f * (zk.i + zm.i), -0.5f * (zk.r - zm.r));
        cpx xk = cadd(e, cmul(od, cp(tw[k], -tw[128 + k])));
        zf[o] = OT(xk.r);
        zf[o + C] = OT(xk.i);
    }
"#;

/// Inverse transform, n = 128: Z[k] = E[k] + i O[k] with E = (X[k] + conj X[64-k]) / 2,
/// O = (X[k] - conj X[64-k]) w128^-k / 2 (k < 64; C2R: the imaginary parts of X[0], X[64] are
/// ignored), a 64-point inverse FFT (8 x 8, as `INV64_SRC`) gives z[i] = 64 (x[2i] + i x[2i+1]).
/// Thread row g ends up with samples 2i, 2i + 1 for i = g + 8e. Epilogue as `INV64_SRC`.
const INV128_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int r = s / Q; int q = s - r * Q;
    threadgroup float xs[64 * 2 * 32];
    threadgroup float* st = xs;
    cpx z[8];
    for (int cc = 0; cc < 8; ++cc) {
        int k = int(g) + 8 * cc;
        cpx a, bm;
        if (k == 0) {
            size_t o = size_t(s) * (2 * C) + ch;
            a = cp(float(yf[o]), 0.0f);
            bm = cp(float(yf[o + C]), 0.0f);
        } else {
            size_t o = (size_t(k) * S + s) * (2 * C) + ch;
            size_t om = (size_t(64 - k) * S + s) * (2 * C) + ch;
            a = cp(float(yf[o]), float(yf[o + C]));
            bm = cp(float(yf[om]), -float(yf[om + C]));
        }
        cpx e = cp(0.5f * (a.r + bm.r), 0.5f * (a.i + bm.i));
        cpx od = cmul(cp(0.5f * (a.r - bm.r), 0.5f * (a.i - bm.i)), cp(tw[k], tw[128 + k]));
        z[cc] = cp(e.r - od.i, e.i + od.r);
    }
    fft8<1>(z);
    for (int b = 0; b < 8; ++b) {
        int m = 2 * int(g) * b;
        cpx w = cmul(z[b], cp(tw[m], tw[128 + m]));
        xs[((g * 8 + b) * 2) * 32 + c] = w.r;
        xs[((g * 8 + b) * 2 + 1) * 32 + c] = w.i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int a = 0; a < 8; ++a) {
        z[a] = cp(xs[((a * 8 + g) * 2) * 32 + c], xs[((a * 8 + g) * 2 + 1) * 32 + c]);
    }
    fft8<1>(z);
    float bv = bias[ch];
    float vals[16];
    int cnt = 0; float sm = 0.0f;
    for (int e = 0; e < 8; ++e) {
        for (int h = 0; h < 2; ++h) {
            int i = 2 * (int(g) + 8 * e) + h;
            int t = D * (q * M + i) + r;
            bool ok = i < M && t < T;
            float val = (h == 0 ? z[e].r : z[e].i) * (1.0f / 64.0f) + bv;
            if (ok) {
                if (RES) { val += float(res[t * C + ch]); }
                if (AVG) {
                    val = ((float(acc0[t * C + ch]) + float(acc1[t * C + ch])) + val) / 3.0f;
                    if (LKS > 0) { val = metal::max(val, val * (float(LKS) / 1000.0f)); }
                }
                y[t * C + ch] = AT(val);
                sm += val; cnt += 1;
            }
            vals[2 * e + h] = ok ? val : 0.0f;
        }
    }
    if (!STATS) { return; }
    // `st` aliases `xs`: ensure all threads finished reading `xs` above before writing `st`.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
    float m2 = 0.0f;
    for (int e = 0; e < 8; ++e) {
        for (int h = 0; h < 2; ++h) {
            int i = 2 * (int(g) + 8 * e) + h;
            if (i < M && D * (q * M + i) + r < T) { float dv = vals[2 * e + h] - mean; m2 = metal::fma(dv, dv, m2); }
        }
    }
    st[(0 * 8 + g) * 32 + c] = float(cnt);
    st[(1 * 8 + g) * 32 + c] = mean;
    st[(2 * 8 + g) * 32 + c] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float na = 0.0f, ma = 0.0f, qa = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float nb = st[(0 * 8 + k) * 32 + c];
            if (nb == 0.0f) { continue; }
            float mb = st[(1 * 8 + k) * 32 + c], qb = st[(2 * 8 + k) * 32 + c];
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
        part[(s * 3) * C + ch] = ma;
        part[(s * 3 + 1) * C + ch] = qa;
        part[(s * 3 + 2) * C + ch] = na;
    }
"#;

/// Epilogue of the generator's upsampling `ConvTranspose1d` (computed as one GEMM producing every
/// tap, `ym [T_in, MU, ST, C]`): overlap-add (taps summed in order q = 0, 1, ...), bias, the
/// optional `ReflectionPad1d((1, 0))` of the last stage, `+ xs` (noise branch), and per-tile
/// (64 rows) statistics of the result for the MRF's first AdaINs. Same arithmetic order as the
/// reference path. Threadgroup per (64-row tile, 32 channels); thread row g owns rows g + 8e.
const UPS_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int s = int(threadgroup_position_in_grid.z);
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T_in = ip[0]; int T_out = ip[1];
    threadgroup float st[3 * 8 * 32];
    float b = bias[ch];
    float vals[8];
    int cnt = 0; float sm = 0.0f;
    for (int e = 0; e < 8; ++e) {
        int tau = s * 64 + int(g) + 8 * e;
        bool ok = tau < T_out;
        float val = 0.0f;
        if (ok) {
            int tt = REFL ? (tau == 0 ? 1 : tau - 1) : tau;
            int tf = tt + PAD;
            int blk = tf / ST; int p = tf - blk * ST;
            float acc = 0.0f;
            for (int q = 0; q < MU; ++q) {
                int ti = blk - q;
                float v = (ti >= 0 && ti < T_in) ? float(ym[((ti * MU + q) * ST + p) * C + ch]) : 0.0f;
                acc = q == 0 ? v : acc + v;
            }
            val = (acc + b) + float(xs[tau * C + ch]);
            out[tau * C + ch] = OT(val);
            sm += val; cnt += 1;
        }
        vals[e] = val;
    }
    float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
    float m2 = 0.0f;
    for (int e = 0; e < 8; ++e) {
        if (s * 64 + int(g) + 8 * e < T_out) { float dv = vals[e] - mean; m2 = metal::fma(dv, dv, m2); }
    }
    st[(0 * 8 + g) * 32 + c] = float(cnt);
    st[(1 * 8 + g) * 32 + c] = mean;
    st[(2 * 8 + g) * 32 + c] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float na = 0.0f, ma = 0.0f, qa = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float nb = st[(0 * 8 + k) * 32 + c];
            if (nb == 0.0f) { continue; }
            float mb = st[(1 * 8 + k) * 32 + c], qb = st[(2 * 8 + k) * 32 + c];
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
        part[(s * 3) * C + ch] = ma;
        part[(s * 3 + 1) * C + ch] = qa;
        part[(s * 3 + 2) * C + ch] = na;
    }
"#;

/// Per-tile (mean, M2, count) of `x [T, C]` over tiles of `R` rows; one thread per (channel, tile).
const PART_SRC: &str = r#"
    int ch = int(thread_position_in_grid.x);
    int s = int(thread_position_in_grid.y);
    int T = ip[0]; int S = ip[1];
    if (ch >= C || s >= S) { return; }
    int t0 = s * R; int t1 = min(t0 + R, T);
    float sm = 0.0f;
    for (int t = t0; t < t1; ++t) { sm += float(x[t * C + ch]); }
    float cnt = float(t1 - t0);
    float mean = sm / cnt;
    float m2 = 0.0f;
    for (int t = t0; t < t1; ++t) { float dv = float(x[t * C + ch]) - mean; m2 = metal::fma(dv, dv, m2); }
    part[(s * 3) * C + ch] = mean;
    part[(s * 3 + 1) * C + ch] = m2;
    part[(s * 3 + 2) * C + ch] = cnt;
"#;

/// Merge per-tile statistics (Chan et al., two passes over the tiles) and emit the AdaIN + Snake
/// affine rows: mean, (1 + gamma) / sqrt(var + 1e-5), beta, alpha, 1 / alpha. One threadgroup per
/// 32-channel block, 16 rows of threads striding over the tiles.
const AFF_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int S = ip[0];
    threadgroup float red_n[16 * 32];
    threadgroup float red_s[16 * 32];
    float n = 0.0f, sm = 0.0f;
    for (int s = int(g); s < S; s += 16) {
        float cnt = part[(s * 3 + 2) * C + ch];
        n += cnt;
        sm = metal::fma(cnt, part[(s * 3) * C + ch], sm);
    }
    red_n[g * 32 + c] = n; red_s[g * 32 + c] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float tn = 0.0f, ts = 0.0f;
        for (int k = 0; k < 16; ++k) { tn += red_n[k * 32 + c]; ts += red_s[k * 32 + c]; }
        red_n[c] = tn;
        red_s[c] = ts / tn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n = red_n[c];
    float mean = red_s[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m2 = 0.0f;
    for (int s = int(g); s < S; s += 16) {
        float cnt = part[(s * 3 + 2) * C + ch];
        float dm = part[(s * 3) * C + ch] - mean;
        m2 += part[(s * 3 + 1) * C + ch] + cnt * dm * dm;
    }
    red_s[g * 32 + c] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        m2 = 0.0f;
        for (int k = 0; k < 16; ++k) { m2 += red_s[k * 32 + c]; }
        float var = m2 / n;
        float rstd = 1.0f / metal::precise::sqrt(var + 1e-5f);
        aff[ch] = mean;
        aff[C + ch] = (1.0f + h[ch]) * rstd;
        aff[2 * C + ch] = h[C + ch];
        aff[3 * C + ch] = alpha[ch];
        aff[4 * C + ch] = ialpha[ch];
    }
"#;

/// Winograd F(4, 3) input transform for a generator k = 3 conv with dilation `D` (review 3.2):
/// the polyphase component `r` of the input (`x_r[u] = x[D u + r]`) is an undilated k = 3, pad 1
/// conv; Winograd tile `j` of phase `r` covers `u = 4j - 1 .. 4j + 4`. One threadgroup per
/// (32 channels, 8 consecutive tiles of one phase): it loads the 34 inputs once (AdaIN affine +
/// Snake applied if `PRO`, zero outside `[0, T)`, as the FFT kernels do) and thread row `g` writes
/// `V[a, s, ch] = (B^T d)[a]` for tile `s = r TT + j`, `j = 8 blk + g`. Same `B^T` as
/// `adain::ADAIN_ACT_SRC` (Lavin & Gray points 0, +-1, +-2, inf).
const WFWD_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int blk = int(threadgroup_position_in_grid.y);
    int T = ip[0]; int TT = ip[1]; int NB = ip[2];
    int r = blk / NB; int j0 = (blk - r * NB) * 8;
    int S = D * TT;
    threadgroup float vs[34 * 32];
    float mu = 0.0f, sc = 0.0f, be = 0.0f, al = 0.0f, ial = 0.0f;
    if (PRO) { mu = aff[ch]; sc = aff[C + ch]; be = aff[2 * C + ch]; al = aff[3 * C + ch]; ial = aff[4 * C + ch]; }
    for (int i = int(g); i < 34; i += 8) {
        int u = 4 * j0 - 1 + i;
        float v = 0.0f;
        if (u >= 0) {
            int t = D * u + r;
            if (t < T) {
                v = float(x[t * C + ch]);
                if (PRO) {
                    v = (v - mu) * sc + be;
                    float sn = metal::precise::sin(al * v);
                    v = v + ial * (sn * sn);
                }
            }
        }
        vs[i * 32 + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int j = j0 + int(g);
    if (j < TT) {
        float d[6];
        for (int i = 0; i < 6; ++i) { d[i] = vs[(4 * int(g) + i) * 32 + c]; }
        size_t s = size_t(r) * TT + j;
        z[(0 * S + s) * C + ch] = OT(4.0f * d[0] - 5.0f * d[2] + d[4]);
        z[(1 * S + s) * C + ch] = OT(-4.0f * d[1] - 4.0f * d[2] + d[3] + d[4]);
        z[(2 * S + s) * C + ch] = OT(4.0f * d[1] - 4.0f * d[2] - d[3] + d[4]);
        z[(3 * S + s) * C + ch] = OT(-2.0f * d[1] - d[2] + 2.0f * d[3] + d[4]);
        z[(4 * S + s) * C + ch] = OT(2.0f * d[1] - d[2] - 2.0f * d[3] + d[4]);
        z[(5 * S + s) * C + ch] = OT(4.0f * d[1] - 5.0f * d[3] + d[5]);
    }
"#;

/// Winograd F(4, 3) output transform `A^T m` + bias (+ residual) (+ MRF average and LeakyReLU),
/// store, and per-threadgroup (mean, M2, count) of the stored values (the epilogue of `INV64_SRC`).
/// Threadgroup / tile mapping as `WFWD_SRC`; thread row `g` owns outputs `u = 4j .. 4j + 3`.
const WINV_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int blk = int(threadgroup_position_in_grid.y);
    int T = ip[0]; int TT = ip[1]; int NB = ip[2];
    int r = blk / NB; int j = (blk - r * NB) * 8 + int(g);
    int S = D * TT;
    threadgroup float st[3 * 8 * 32];
    float vals[4];
    int cnt = 0; float sm = 0.0f;
    float bv = bias[ch];
    for (int i = 0; i < 4; ++i) { vals[i] = 0.0f; }
    if (j < TT) {
        size_t s = size_t(r) * TT + j;
        float m0 = float(yf[(0 * S + s) * C + ch]), m1 = float(yf[(1 * S + s) * C + ch]), m2 = float(yf[(2 * S + s) * C + ch]);
        float m3 = float(yf[(3 * S + s) * C + ch]), m4 = float(yf[(4 * S + s) * C + ch]), m5 = float(yf[(5 * S + s) * C + ch]);
        float o[4];
        o[0] = m0 + m1 + m2 + m3 + m4;
        o[1] = m1 - m2 + 2.0f * (m3 - m4);
        o[2] = m1 + m2 + 4.0f * (m3 + m4);
        o[3] = m1 - m2 + 8.0f * (m3 - m4) + m5;
        for (int i = 0; i < 4; ++i) {
            int t = D * (4 * j + i) + r;
            if (t < T) {
                float val = o[i] + bv;
                if (RES) { val += float(res[t * C + ch]); }
                if (AVG) {
                    val = ((float(acc0[t * C + ch]) + float(acc1[t * C + ch])) + val) / 3.0f;
                    if (LKS > 0) { val = metal::max(val, val * (float(LKS) / 1000.0f)); }
                }
                y[t * C + ch] = AT(val);
                vals[i] = val; sm += val; cnt += 1;
            }
        }
    }
    if (!STATS) { return; }
    float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
    float q = 0.0f;
    for (int i = 0; i < cnt; ++i) { float dv = vals[i] - mean; q = metal::fma(dv, dv, q); }
    st[(0 * 8 + g) * 32 + c] = float(cnt);
    st[(1 * 8 + g) * 32 + c] = mean;
    st[(2 * 8 + g) * 32 + c] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float na = 0.0f, ma = 0.0f, qa = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float nb = st[(0 * 8 + k) * 32 + c];
            if (nb == 0.0f) { continue; }
            float mb = st[(1 * 8 + k) * 32 + c], qb = st[(2 * 8 + k) * 32 + c];
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
        part[(blk * 3) * C + ch] = ma;
        part[(blk * 3 + 1) * C + ch] = qa;
        part[(blk * 3 + 2) * C + ch] = na;
    }
"#;

/// Winograd F(6, 3) input transform (round 4b experiment): as `WFWD_SRC` with 6-output tiles
/// (tile `j` covers `u = 6j - 1 .. 6j + 6`, 8 inputs; a threadgroup's 8 tiles need 50 inputs) and
/// `B^T` for the points 0, +-1, +-2, +-1/2, inf (derived exactly with rational arithmetic; the
/// F(4, 3) matrices fall out of the same construction).
const WFWD6_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int blk = int(threadgroup_position_in_grid.y);
    int T = ip[0]; int TT = ip[1]; int NB = ip[2];
    int r = blk / NB; int j0 = (blk - r * NB) * 8;
    int S = D * TT;
    threadgroup float vs[50 * 32];
    float mu = 0.0f, sc = 0.0f, be = 0.0f, al = 0.0f, ial = 0.0f;
    if (PRO) { mu = aff[ch]; sc = aff[C + ch]; be = aff[2 * C + ch]; al = aff[3 * C + ch]; ial = aff[4 * C + ch]; }
    for (int i = int(g); i < 50; i += 8) {
        int u = 6 * j0 - 1 + i;
        float v = 0.0f;
        if (u >= 0) {
            int t = D * u + r;
            if (t < T) {
                v = float(x[t * C + ch]);
                if (PRO) {
                    v = (v - mu) * sc + be;
                    float sn = metal::precise::sin(al * v);
                    v = v + ial * (sn * sn);
                }
            }
        }
        vs[i * 32 + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int j = j0 + int(g);
    if (j < TT) {
        float d[8];
        for (int i = 0; i < 8; ++i) { d[i] = vs[(6 * int(g) + i) * 32 + c]; }
        size_t s = size_t(r) * TT + j;
        float p1 = d[2] - 4.25f * d[4] + d[6], q1 = d[1] - 4.25f * d[3] + d[5];
        float p2 = 0.25f * d[2] - 1.25f * d[4] + d[6], q2 = 0.5f * d[1] - 2.5f * d[3] + 2.0f * d[5];
        float p3 = 4.0f * d[2] - 5.0f * d[4] + d[6], q3 = 2.0f * d[1] - 2.5f * d[3] + 0.5f * d[5];
        z[(0 * S + s) * C + ch] = OT((d[6] - d[0]) + 5.25f * (d[2] - d[4]));
        z[(1 * S + s) * C + ch] = OT(p1 + q1);
        z[(2 * S + s) * C + ch] = OT(p1 - q1);
        z[(3 * S + s) * C + ch] = OT(p2 + q2);
        z[(4 * S + s) * C + ch] = OT(p2 - q2);
        z[(5 * S + s) * C + ch] = OT(p3 + q3);
        z[(6 * S + s) * C + ch] = OT(p3 - q3);
        z[(7 * S + s) * C + ch] = OT((d[7] - d[1]) + 5.25f * (d[3] - d[5]));
    }
"#;

/// Winograd F(6, 3) output transform `A^T m` + the `WINV_SRC` epilogue (round 4b experiment).
const WINV6_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int blk = int(threadgroup_position_in_grid.y);
    int T = ip[0]; int TT = ip[1]; int NB = ip[2];
    int r = blk / NB; int j = (blk - r * NB) * 8 + int(g);
    int S = D * TT;
    threadgroup float st[3 * 8 * 32];
    float vals[6];
    int cnt = 0; float sm = 0.0f;
    float bv = bias[ch];
    for (int i = 0; i < 6; ++i) { vals[i] = 0.0f; }
    if (j < TT) {
        size_t s = size_t(r) * TT + j;
        float m[8];
        for (int k = 0; k < 8; ++k) { m[k] = float(yf[(size_t(k) * S + s) * C + ch]); }
        float s1 = m[1] + m[2], a1 = m[1] - m[2], s2 = m[3] + m[4], a2 = m[3] - m[4], s3 = m[5] + m[6], a3 = m[5] - m[6];
        float o[6];
        o[0] = m[0] + s1 + s2 + s3;
        o[1] = a1 + 2.0f * a2 + 0.5f * a3;
        o[2] = s1 + 4.0f * s2 + 0.25f * s3;
        o[3] = a1 + 8.0f * a2 + 0.125f * a3;
        o[4] = s1 + 16.0f * s2 + 0.0625f * s3;
        o[5] = a1 + 32.0f * a2 + 0.03125f * a3 + m[7];
        for (int i = 0; i < 6; ++i) {
            int t = D * (6 * j + i) + r;
            if (t < T) {
                float val = o[i] + bv;
                if (RES) { val += float(res[t * C + ch]); }
                if (AVG) {
                    val = ((float(acc0[t * C + ch]) + float(acc1[t * C + ch])) + val) / 3.0f;
                    if (LKS > 0) { val = metal::max(val, val * (float(LKS) / 1000.0f)); }
                }
                y[t * C + ch] = AT(val);
                vals[i] = val; sm += val; cnt += 1;
            }
        }
    }
    if (!STATS) { return; }
    float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
    float q = 0.0f;
    for (int i = 0; i < cnt; ++i) { float dv = vals[i] - mean; q = metal::fma(dv, dv, q); }
    st[(0 * 8 + g) * 32 + c] = float(cnt);
    st[(1 * 8 + g) * 32 + c] = mean;
    st[(2 * 8 + g) * 32 + c] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float na = 0.0f, ma = 0.0f, qa = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float nb = st[(0 * 8 + k) * 32 + c];
            if (nb == 0.0f) { continue; }
            float mb = st[(1 * 8 + k) * 32 + c], qb = st[(2 * 8 + k) * 32 + c];
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
        part[(blk * 3) * C + ch] = ma;
        part[(blk * 3 + 1) * C + ch] = qa;
        part[(blk * 3 + 2) * C + ch] = na;
    }
"#;

/// FFT-16 (two FFT-8 plus a radix-2 step; `SG` = -1 forward, +1 inverse; unscaled, natural
/// order). `tw` is the 32-point table (cos then sin of 2 pi k / 32).
const FFT16_HEADER: &str = r#"
template <int SG> inline void fft16(thread cpx* z, const device float* tw) {
    cpx e[8], o[8];
    for (int i = 0; i < 8; ++i) { e[i] = z[2 * i]; o[i] = z[2 * i + 1]; }
    fft8<SG>(e);
    fft8<SG>(o);
    for (int k = 0; k < 8; ++k) {
        cpx t = cmul(o[k], cp(tw[2 * k], SG < 0 ? -tw[32 + 2 * k] : tw[32 + 2 * k]));
        z[k] = cadd(e[k], t);
        z[k + 8] = csub(e[k], t);
    }
}
"#;

/// Forward transform for short tiles (n = 16 or 32, compact layout only; round 4b): one tile per
/// thread (thread row g of threadgroup z owns tile s = 8 z + g), no threadgroup memory. The n real
/// samples (AdaIN + Snake prologue if `PRO`, zero outside `[0, T)`) are packed as n / 2 complex
/// values z[i] = x[2i] + i x[2i + 1], transformed by an FFT-8 / FFT-16 in registers and split
/// into the real spectrum as `FWD128_SRC` does. Output `[n / 2, 2S, C]`: slot 0 = (X[0], X[n/2])
/// (Re rows, Im rows), slots 1.. = bins 1.. (Re rows then Im rows), as the n = 64 compact layout.
const FWDS_SRC: &str = r#"
    const int H = N / 2;
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int s = int(threadgroup_position_in_grid.z) * 8 + int(g);
    if (s >= S) { return; }
    int r = s / Q; int q = s - r * Q;
    float mu = 0.0f, sc = 0.0f, be = 0.0f, al = 0.0f, ial = 0.0f;
    if (PRO) { mu = aff[ch]; sc = aff[C + ch]; be = aff[2 * C + ch]; al = aff[3 * C + ch]; ial = aff[4 * C + ch]; }
    cpx z[16];
    for (int i = 0; i < H; ++i) {
        float v2[2];
        for (int h = 0; h < 2; ++h) {
            int u = q * M + 2 * i + h - P1;
            float v = 0.0f;
            if (u >= 0) {
                int t = D * u + r;
                if (t < T) {
                    v = float(x[t * C + ch]);
                    if (PRO) {
                        v = (v - mu) * sc + be;
                        float sn = metal::precise::sin(al * v);
                        v = v + ial * (sn * sn);
                    }
                }
            }
            v2[h] = v;
        }
        z[i] = cp(v2[0], v2[1]);
    }
    if (H == 16) { fft16<-1>(z, tw); } else { fft8<-1>(z); }
    size_t sc2 = size_t(S) * C;
    size_t o = size_t(s) * C + ch;
    zf[o] = OT(z[0].r + z[0].i);
    zf[o + sc2] = OT(z[0].r - z[0].i);
    for (int k = 1; k < H; ++k) {
        cpx zk = z[k];
        cpx zm = z[H - k];
        cpx e = cp(0.5f * (zk.r + zm.r), 0.5f * (zk.i - zm.i));
        cpx od = cp(0.5f * (zk.i + zm.i), -0.5f * (zk.r - zm.r));
        cpx xk = cadd(e, cmul(od, cp(tw[k], -tw[N + k])));
        size_t ok = size_t(k) * 2 * sc2 + o;
        zf[ok] = OT(xk.r);
        zf[ok + sc2] = OT(xk.i);
    }
"#;

/// Inverse transform for short tiles (n = 16 or 32, compact products; round 4b): one tile per
/// thread as `FWDS_SRC`. Combines the compact products (slot 0 in `yf0` `[2S, 2C]`, slots 1.. in
/// `yf` `[n/2 - 1, 2S, 2C]`, as `INV64_SRC`'s CMP branch), C2R as `INV128_SRC` (n / 2-point
/// inverse FFT of Z = E + i O), then the `INV64_SRC` epilogue (bias, residual, MRF average +
/// LeakyReLU, store) and, if `STATS`, the threadgroup's (mean, M2, count) over its 8 tiles in
/// `part[z, 0..3, C]`.
const INVS_SRC: &str = r#"
    const int H = N / 2;
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int blk = int(threadgroup_position_in_grid.z);
    int T = ip[0]; int Q = ip[1];
    int S = D * Q;
    int s = blk * 8 + int(g);
    threadgroup float st[3 * 8 * 32];
    float vals[32];
    int cnt = 0; float sm = 0.0f;
    if (s < S) {
        int r = s / Q; int q = s - r * Q;
        cpx X[17];
        X[0] = cp(float(yf0[size_t(s) * (2 * C) + ch]), 0.0f);
        X[H] = cp(float(yf0[(size_t(S) + s) * (2 * C) + C + ch]), 0.0f);
        for (int f = 1; f < H; ++f) {
            size_t b = size_t(f - 1) * 2 * S;
            size_t o1 = (b + s) * (2 * C) + ch, o2 = (b + S + s) * (2 * C) + ch;
            X[f] = cp(float(yf[o1]) - float(yf[o2 + C]), float(yf[o1 + C]) + float(yf[o2]));
        }
        cpx z[16];
        for (int k = 0; k < H; ++k) {
            cpx a = X[k];
            cpx bm = cp(X[H - k].r, -X[H - k].i);
            cpx e = cp(0.5f * (a.r + bm.r), 0.5f * (a.i + bm.i));
            cpx od = cmul(cp(0.5f * (a.r - bm.r), 0.5f * (a.i - bm.i)), cp(tw[k], tw[N + k]));
            z[k] = cp(e.r - od.i, e.i + od.r);
        }
        if (H == 16) { fft16<1>(z, tw); } else { fft8<1>(z); }
        float bv = bias[ch];
        for (int i = 0; i < M; ++i) {
            int t = D * (q * M + i) + r;
            float val = ((i & 1) ? z[i >> 1].i : z[i >> 1].r) * (1.0f / float(H)) + bv;
            vals[i] = 0.0f;
            if (t < T) {
                if (RES) { val += float(res[t * C + ch]); }
                if (AVG) {
                    val = ((float(acc0[t * C + ch]) + float(acc1[t * C + ch])) + val) / 3.0f;
                    if (LKS > 0) { val = metal::max(val, val * (float(LKS) / 1000.0f)); }
                }
                y[t * C + ch] = AT(val);
                vals[i] = val; sm += val; cnt += 1;
            }
        }
    }
    if (!STATS) { return; }
    float mean = cnt > 0 ? sm / float(cnt) : 0.0f;
    float m2 = 0.0f;
    for (int i = 0; i < cnt; ++i) { float dv = vals[i] - mean; m2 = metal::fma(dv, dv, m2); }
    st[(0 * 8 + g) * 32 + c] = float(cnt);
    st[(1 * 8 + g) * 32 + c] = mean;
    st[(2 * 8 + g) * 32 + c] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float na = 0.0f, ma = 0.0f, qa = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float nb = st[(0 * 8 + k) * 32 + c];
            if (nb == 0.0f) { continue; }
            float mb = st[(1 * 8 + k) * 32 + c], qb = st[(2 * 8 + k) * 32 + c];
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
        part[(blk * 3) * C + ch] = ma;
        part[(blk * 3 + 1) * C + ch] = qa;
        part[(blk * 3 + 2) * C + ch] = na;
    }
"#;

fn opts() -> MetalKernelOptions {
    MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false }
}

fn hdr() -> MetalKernelOptions {
    MetalKernelOptions { header: FFT_HEADER.to_string(), ..opts() }
}

fn hdr16() -> MetalKernelOptions {
    MetalKernelOptions { header: format!("{FFT_HEADER}{FFT16_HEADER}"), ..opts() }
}

/// The compiled transform / statistics kernels (shared by every `FftConv1d`).
pub struct FftKernels {
    fwd: MetalKernel,
    inv: MetalKernel,
    fwd64: MetalKernel,
    inv64: MetalKernel,
    fwd128: MetalKernel,
    inv128: MetalKernel,
    ups: MetalKernel,
    part: MetalKernel,
    aff: MetalKernel,
    wfwd: MetalKernel,
    winv: MetalKernel,
    fwds: MetalKernel,
    invs: MetalKernel,
    wfwd6: MetalKernel,
    winv6: MetalKernel,
    /// Pre-evaluated 1-element f32 / f16 zeros used as dummy inputs for optional kernel args.
    zero: Array,
    zero_f16: Array,
}

impl FftKernels {
    pub fn new() -> Result<Self> {
        let zero = Array::zeros::<f32>(&[1])?;
        zero.eval()?;
        zero.eval()?;
        let zero_f16 = zero.as_dtype(Dtype::Float16)?;
        zero_f16.eval()?;
        zero_f16.eval()?;
        Ok(Self {
            fwd: MetalKernel::new("kokoro_fftconv_fwd", &["x", "aff", "tw", "ip"], &["z"], FWD_SRC, opts())?,
            inv: MetalKernel::new("kokoro_fftconv_inv", &["yf", "bias", "res", "tw", "ip"], &["y", "part"], INV_SRC, opts())?,
            fwd64: MetalKernel::new("kokoro_fftconv_fwd64", &["x", "aff", "tw", "ip"], &["zf"], FWD64_SRC, hdr())?,
            inv64: MetalKernel::new("kokoro_fftconv_inv64", &["yf", "yf0", "bias", "res", "acc0", "acc1", "tw", "ip"], &["y", "part"], INV64_SRC, hdr())?,
            fwd128: MetalKernel::new("kokoro_fftconv_fwd128", &["x", "aff", "tw", "ip"], &["zf"], FWD128_SRC, hdr())?,
            inv128: MetalKernel::new("kokoro_fftconv_inv128", &["yf", "bias", "res", "acc0", "acc1", "tw", "ip"], &["y", "part"], INV128_SRC, hdr())?,
            ups: MetalKernel::new("kokoro_ups_epilogue", &["ym", "bias", "xs", "ip"], &["out", "part"], UPS_SRC, opts())?,
            part: MetalKernel::new("kokoro_stat_partials", &["x", "ip"], &["part"], PART_SRC, opts())?,
            aff: MetalKernel::new("kokoro_adain_affine", &["part", "h", "alpha", "ialpha", "ip"], &["aff"], AFF_SRC, opts())?,
            wfwd: MetalKernel::new("kokoro_winoconv_fwd", &["x", "aff", "ip"], &["z"], WFWD_SRC, opts())?,
            winv: MetalKernel::new("kokoro_winoconv_inv", &["yf", "bias", "res", "acc0", "acc1", "ip"], &["y", "part"], WINV_SRC, opts())?,
            fwds: MetalKernel::new("kokoro_fftconv_fwd_short", &["x", "aff", "tw", "ip"], &["zf"], FWDS_SRC, hdr16())?,
            invs: MetalKernel::new("kokoro_fftconv_inv_short", &["yf", "yf0", "bias", "res", "acc0", "acc1", "tw", "ip"], &["y", "part"], INVS_SRC, hdr16())?,
            wfwd6: MetalKernel::new("kokoro_winoconv6_fwd", &["x", "aff", "ip"], &["z"], WFWD6_SRC, opts())?,
            winv6: MetalKernel::new("kokoro_winoconv6_inv", &["yf", "bias", "res", "acc0", "acc1", "ip"], &["y", "part"], WINV6_SRC, opts())?,
            zero,
            zero_f16,
        })
    }

    fn zero_for(&self, dt: Dtype) -> &Array {
        match dt {
            Dtype::Float16 => &self.zero_f16,
            _ => &self.zero,
        }
    }

    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.zero);
        f(&self.zero_f16);
    }

    /// Per-tile statistics of `x` `[1, T, C]` (f32): `[S, 3, C]`.
    pub fn partials(&self, x: &Array) -> Result<Array> {
        ensure!(x.ndim() == 3, "partials: expected [1, T, C], got {:?}", x.shape());
        let c = x.shape()[2];
        ensure!(c >= 1, "partials: no channels");
        check_act(x, c, "partials input")?;
        self.partials_act(x)
    }

    /// Per-tile statistics of `x` `[1, T, C]` (f32 or f16): `[S, 3, C]` f32.
    pub fn partials_act(&self, x: &Array) -> Result<Array> {
        ensure!(x.ndim() == 3, "partials: expected [1, T, C], got {:?}", x.shape());
        let (t, c) = (x.shape()[1], x.shape()[2]);
        ensure!(c >= 1, "partials: no channels");
        ensure!(matches!(x.dtype(), Dtype::Float32 | Dtype::Float16), "partials: expected f32/f16, got {:?}", x.dtype());
        check_act_dtype(x, c, x.dtype(), "partials input")?;
        let s = (t + STAT_ROWS - 1) / STAT_ROWS;
        let ip = Array::from_slice(&[t, s], &[2]);
        // SAFETY: x is [1, T, C] f32/f16 with T >= 1 (checked). Thread (ch, s) reads rows
        // [s*R, min(s*R+R, T)) of channel ch < C and writes
        // part[s, 0..3, ch]; the grid covers every (ch < C, s < S) exactly once (guarded).
        let out = unsafe {
            self.part.apply(
                &[x, &ip],
                &[MetalKernelOutput { shape: vec![s, 3, c], dtype: Dtype::Float32 }],
                (c, s, 1),
                (c.min(256), 1, 1),
                MetalKernelApplyOptions { template_args: vec![("C".into(), TemplateArg::Int(c)), ("R".into(), TemplateArg::Int(STAT_ROWS))], ..Default::default() },
            )?
        };
        out.into_iter().next().context("partials output")
    }

    /// Fused upsampling epilogue (see `UPS_SRC`), emitting f32 output.
    #[allow(clippy::too_many_arguments)]
    pub fn ups_epilogue(&self, ym: &Array, bias: &Array, xs: &Array, mu: i32, st: i32, pad: i32, refl: bool) -> Result<(Array, Array)> {
        self.ups_epilogue_dtype(ym, bias, xs, mu, st, pad, refl, Dtype::Float32)
    }

    /// Fused upsampling epilogue emitting `out_dtype` (`Float32` or `Float16`), accepting `ym` and `xs` in `f32`/`f16`.
    #[allow(clippy::too_many_arguments)]
    pub fn ups_epilogue_dtype(&self, ym: &Array, bias: &Array, xs: &Array, mu: i32, st: i32, pad: i32, refl: bool, out_dtype: Dtype) -> Result<(Array, Array)> {
        ensure!(mu >= 1 && st >= 1 && pad >= 0, "ups_epilogue: bad taps / stride / padding {mu} {st} {pad}");
        ensure!(xs.ndim() == 3 && ym.ndim() == 3 && ym.shape()[0] == 1 && ym.shape()[1] >= 1, "ups_epilogue: bad ranks {:?} {:?}", ym.shape(), xs.shape());
        let t_in = ym.shape()[1];
        let (t_out, c) = (xs.shape()[1], xs.shape()[2]);
        ensure!(c > 0 && c % CB == 0 && ym.shape()[2] == mu * st * c, "ups_epilogue: bad shapes {:?} {:?}", ym.shape(), xs.shape());
        ensure!(matches!(xs.dtype(), Dtype::Float32 | Dtype::Float16), "ups_epilogue source dtype {:?}", xs.dtype());
        ensure!(matches!(ym.dtype(), Dtype::Float32 | Dtype::Float16), "ups_epilogue taps dtype {:?}", ym.dtype());
        ensure!(matches!(out_dtype, Dtype::Float32 | Dtype::Float16), "ups_epilogue out dtype {:?}", out_dtype);
        check_act_dtype(xs, c, xs.dtype(), "ups_epilogue source")?;
        ensure!(ym.shape() == [1, t_in, mu * st * c], "ups_epilogue taps shape {:?}", ym.shape());
        ensure!((t_in as i64) * ((mu * st * c) as i64) < (i32::MAX as i64), "ups_epilogue: too long for 32-bit indexing");
        check(bias, &[c], "ups_epilogue bias")?;
        ensure!(t_out == (t_in - 1) * st + mu * st - 2 * pad + refl as i32, "ups_epilogue: length mismatch");
        let s = (t_out + 63) / 64;
        let ip = Array::from_slice(&[t_in, t_out], &[2]);
        // SAFETY: ym [1, T_in, MU ST C], xs [1, T_out, C], bias [C] validated above, with T_out equal to
        // the transposed conv's output length. Threadgroup (channel block, 64-row tile);
        // reads ym rows ti in [0, T_in) only, xs/out rows tau < T_out; writes out[tau, ch] once per tau < T_out
        // and part[s, .., ch] (always f32).
        let mut out = unsafe {
            self.ups.apply(
                &[ym, bias, xs, &ip],
                &[MetalKernelOutput { shape: vec![1, t_out, c], dtype: out_dtype }, MetalKernelOutput { shape: vec![s, 3, c], dtype: Dtype::Float32 }],
                (c, RY, s),
                (CB, RY, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("OT".into(), TemplateArg::Dtype(out_dtype)),
                        ("MU".into(), TemplateArg::Int(mu)),
                        ("ST".into(), TemplateArg::Int(st)),
                        ("PAD".into(), TemplateArg::Int(pad)),
                        ("C".into(), TemplateArg::Int(c)),
                        ("REFL".into(), TemplateArg::Bool(refl)),
                    ],
                    ..Default::default()
                },
            )?
        };
        let part = out.pop().context("ups part")?;
        let y = out.pop().context("ups out")?;
        Ok((y, part))
    }

    /// AdaIN (+ Snake) affine rows `[5, C]` from per-tile statistics `part` `[S, 3, C]`, the
    /// AdaIN `fc(s)` output `h` (`[2C]`: gamma then beta) and Snake `alpha`, `1/alpha` (`[C]`).
    pub fn affine(&self, part: &Array, h: &Array, alpha: &Array, ialpha: &Array) -> Result<Array> {
        ensure!(part.ndim() == 3 && part.shape()[1] == 3, "affine: statistics must be [S, 3, C], got {:?}", part.shape());
        let (s, c) = (part.shape()[0], part.shape()[2]);
        ensure!(s >= 1 && c > 0 && c % CB == 0, "affine: need S >= 1 tiles and C % {CB} == 0, got {:?}", part.shape());
        ensure!(part.dtype() == Dtype::Float32, "affine: statistics must be f32");
        check(h, &[2 * c], "affine style (gamma, beta)")?;
        for (a, n) in [(alpha, "alpha"), (ialpha, "1/alpha")] {
            ensure!(a.size() == c as usize && a.dtype() == Dtype::Float32, "affine: Snake {n} must have {c} f32 values, got {:?} {:?}", a.shape(), a.dtype());
        }
        let ip = Array::from_slice(&[s, 0], &[2]);
        // SAFETY: part [S, 3, C], h [2C], alpha / ialpha C values, all f32 (checked; inputs are
        // made row-contiguous by MLX). Threadgroup per 32-channel block (C % 32 == 0); thread (c, g) reads part rows
        // s = g, g+16, ... < S of its channel; thread g == 0 writes aff[0..5, ch].
        let out = unsafe {
            self.aff.apply(
                &[part, h, alpha, ialpha, &ip],
                &[MetalKernelOutput { shape: vec![5, c], dtype: Dtype::Float32 }],
                (c, 16, 1),
                (CB, 16, 1),
                MetalKernelApplyOptions { template_args: vec![("C".into(), TemplateArg::Int(c))], ..Default::default() },
            )?
        };
        out.into_iter().next().context("affine output")
    }
}

/// One `Conv1d` (stride 1, "same" padding, `C -> C`) prepared for overlap-save FFT convolution.
///
/// Supported (checked by `from_conv`): odd `k >= 1`, dilation `>= 1`, `C % 32 == 0`, tile length
/// `n` = 64 or 128 (the FFT kernels; MRF averaging and compact weights need these) or 8 / 16 / 32
/// (the naive-DFT kernels), `n > k`. Fields are private: the kernels rely on them.
pub struct FftConv1d {
    /// `[slots, 2C, 2C]`: per frequency, `[[Gr, Gi], [-Gi, Gr]]` (slot 0 for n = 64:
    /// `diag(G_0, G_32)`, see `slots`) with `G[f, c, o] = sum_j w[o, j, c]
    /// e^{+2 pi i f j / n}` (the conjugate DFT of the kernel: conv = cross-correlation).
    wf: Array,
    /// compact mode (n = 64 only): slot 0's `[1, C, 2C]` = `[G_0 | G_32]`; slots 1..31 use the top
    /// half `[Gr | Gi]` of `wf` as a strided view (no extra copy)
    wc0: Option<Array>,
    /// use the compact layout when the signal has at most this many tiles (0 = never)
    compact_max: i32,
    bias: Array,
    /// `[2n]`: cos(2 pi k / n), then sin(2 pi k / n)
    tw: Array,
    n: i32,
    k: i32,
    m: i32,
    d: i32,
    c: i32,
    /// storage / GEMM dtype of the frequency-domain tensors (transforms always compute in f32)
    dtype: Dtype,
}

impl FftConv1d {
    /// Same as `from_conv` but with the frequency-domain operands (tile spectra, weight blocks,
    /// product spectra) stored and multiplied in `dtype` (f16 / bf16; GEMM accumulates in f32).
    pub fn from_conv_dtype(conv: &Conv1d, n: i32, dtype: Dtype) -> Result<Self> {
        ensure!(matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16), "fftconv: unsupported dtype {dtype:?}");
        let mut f = Self::from_conv(conv, n)?;
        if dtype != Dtype::Float32 {
            f.wf = f.wf.as_dtype(dtype)?;
        }
        f.dtype = dtype;
        Ok(f)
    }

    pub fn from_conv(conv: &Conv1d, n: i32) -> Result<Self> {
        let sh = conv.w.shape().to_vec(); // [out, k, in]
        ensure!(sh.len() == 3, "fftconv: weight must be [out, k, in], got {sh:?}");
        let (o, k, ci) = (sh[0], sh[1], sh[2]);
        ensure!(o == ci && ci > 0 && ci % CB == 0, "fftconv needs C -> C with C % 32 == 0, got {:?}", sh);
        ensure!(k >= 1 && k % 2 == 1, "fftconv needs an odd kernel size, got {k}");
        ensure!(conv.dilation >= 1, "fftconv needs dilation >= 1, got {}", conv.dilation);
        ensure!(conv.stride == 1 && conv.padding == conv.dilation * (k - 1) / 2, "fftconv needs stride 1, same padding");
        ensure!(matches!(n, 8 | 16 | 32 | 64 | 128) && n > k, "fftconv: tile length must be 8, 16, 32, 64 or 128 and > k = {k}, got {n}");
        if let Some(b) = &conv.b {
            ensure!(b.shape() == [ci], "fftconv: bias must be [{ci}], got {:?}", b.shape());
        }
        let (nu, ku) = (n as usize, k as usize);
        let nf = nu / 2 + 1;
        // G[f, c, o] = sum_j w[o, j, c] e^{+2 pi i f j / n}: two small GEMMs on the GPU against the
        // tabulated (f64 -> f32) cos / sin basis. Left lazy (the caller evaluates; a host loop in
        // f64 took ~5 s for the generator's convs, this ~0.2 s).
        let tau = 2.0 * std::f64::consts::PI / n as f64;
        let mut cs = vec![0f32; nf * ku];
        let mut sn = vec![0f32; nf * ku];
        for f in 0..nf {
            for j in 0..ku {
                let (s_, c_) = (tau * ((f * j) % nu) as f64).sin_cos();
                cs[f * ku + j] = c_ as f32;
                sn[f * ku + j] = s_ as f32;
            }
        }
        let w2 = conv.w.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 2, 0])?.reshape(&[k, ci * o])?; // [k, (c, o)]
        let gr = ops::matmul(&Array::from_slice(&cs, &[nf as i32, k]), &w2)?.reshape(&[nf as i32, ci, o])?;
        let gi = ops::matmul(&Array::from_slice(&sn, &[nf as i32, k]), &w2)?.reshape(&[nf as i32, ci, o])?;
        let top = ops::concatenate(&[&gr, &gi], 2)?;
        let bot = ops::concatenate(&[&gi.negative()?, &gr], 2)?;
        let mut wf = ops::concatenate(&[top, bot], 1)?; // [nf, 2C, 2C]
        if n == 64 || n == 128 {
            // The n = 64 / 128 kernels pack the two real bins (DC, Nyquist) into slot 0 as
            // (Re, Im): its block is diag(G_0, G_n/2) (both real: sin(0) = sin(pi j) = 0), n / 2
            // slots in all.
            let h = n / 2;
            let z = Array::zeros::<f32>(&[ci, o])?;
            let g0 = gr.index((0, .., ..));
            let gh = gr.index((h, .., ..));
            let b0 = ops::concatenate(&[ops::concatenate(&[&g0, &z], 1)?, ops::concatenate(&[&z, &gh], 1)?], 0)?;
            wf = ops::concatenate(&[b0.expand_dims(0)?, wf.index((1..h, .., ..))], 0)?;
        }
        let tw = twiddles(n);
        let bias = match &conv.b {
            Some(b) => b.as_dtype(Dtype::Float32)?,
            None => Array::zeros::<f32>(&[ci])?,
        };
        for a in [&tw, &bias] {
            a.eval()?;
        }
        Ok(Self { wf, wc0: None, compact_max: 0, bias, tw, n, k, m: n - k + 1, d: conv.dilation, c: ci, dtype: Dtype::Float32 })
    }

    /// The slot stride of a shorter tile length `n_small` (round 4b): for a kernel of length
    /// k < n_small, `G_n[f] = G_{n_big}[f n_big / n_small]`, so the smaller transform's slots are
    /// every (n_big / n_small)-th slot of this one (slot 0 of both packs (DC, Nyquist)).
    fn slot_step(&self, n_small: i32) -> Result<i32> {
        ensure!(self.n == 64 || self.n == 128, "fftconv: shorter tiles derive from n = 64 or 128, not {}", self.n);
        ensure!(matches!(n_small, 16 | 32 | 64) && n_small < self.n && n_small > self.k, "fftconv: cannot derive n = {n_small} from n = {} with k = {}", self.n, self.k);
        Ok(self.n / n_small)
    }

    /// This conv at the shorter tile length `n_small` = 64 (from n = 128), real-block layout. The
    /// weights are a strided view of this conv's (every other slot; `slot_step`): no new DFT and
    /// no extra memory.
    pub fn derive(&self, n_small: i32) -> Result<Self> {
        ensure!(n_small == 64, "fftconv: derive supports n = 64 (shorter tiles: ShortFftConv1d)");
        let step = self.slot_step(n_small)?;
        let wf = self.wf.index((..).stride_by(step));
        wf.eval()?;
        let tw = twiddles(n_small);
        tw.eval()?;
        Ok(Self { wf, wc0: None, compact_max: 0, bias: self.bias.clone(), tw, n: n_small, k: self.k, m: n_small - self.k + 1, d: self.d, c: self.c, dtype: self.dtype })
    }

    /// Use the compact complex weight layout (review 3.5) for signals of at most `max_tiles`
    /// tiles (n = 64 only; 0 = never). Compact: spectra `[32, 2S, C]` (Re rows, then Im rows) times
    /// `[Gr | Gi]` `[C, 2C]` per slot: half the weight bytes (what bounds the GEMM for short
    /// signals at C = 256), twice the product rows (the inverse kernel combines the four blocks).
    pub fn set_compact(&mut self, max_tiles: i32) -> Result<()> {
        ensure!(max_tiles >= 0, "fftconv: negative compact threshold");
        ensure!(max_tiles == 0 || self.n == 64, "fftconv: compact weights need n = 64");
        self.compact_max = max_tiles;
        if max_tiles > 0 && self.wc0.is_none() {
            let (c, c2) = (self.c, 2 * self.c);
            let w0 = ops::concatenate(&[self.wf.index((0, 0..c, 0..c)), self.wf.index((0, c..c2, c..c2))], 1)?.expand_dims(0)?;
            w0.eval()?;
            self.wc0 = Some(w0);
        }
        Ok(())
    }

    fn compact_for(&self, t: i32) -> bool {
        self.compact_max > 0 && self.tiles(t).1 <= self.compact_max
    }

    #[allow(clippy::too_many_arguments)]
    fn template(&self, pro: bool, res: bool, avg: bool, lks: i32, cmp: bool, stats: bool) -> Vec<(String, TemplateArg)> {
        vec![
            ("STATS".into(), TemplateArg::Bool(stats)),
            ("OT".into(), TemplateArg::Dtype(self.dtype)),
            ("AVG".into(), TemplateArg::Bool(avg)),
            ("LKS".into(), TemplateArg::Int(lks)),
            ("N".into(), TemplateArg::Int(self.n)),
            ("M".into(), TemplateArg::Int(self.m)),
            ("D".into(), TemplateArg::Int(self.d)),
            ("P1".into(), TemplateArg::Int((self.k - 1) / 2)),
            ("C".into(), TemplateArg::Int(self.c)),
            ("PRO".into(), TemplateArg::Bool(pro)),
            ("RES".into(), TemplateArg::Bool(res)),
            ("CMP".into(), TemplateArg::Bool(cmp)),
        ]
    }

    pub fn n(&self) -> i32 {
        self.n
    }
    pub fn k(&self) -> i32 {
        self.k
    }
    pub fn dilation(&self) -> i32 {
        self.d
    }
    pub fn channels(&self) -> i32 {
        self.c
    }
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Frequency slots of the spectra: `n / 2 + 1` bins, or `n / 2` for n = 64 / 128 (DC and
    /// Nyquist share slot 0).
    pub fn slots(&self) -> i32 {
        if self.n == 64 || self.n == 128 { self.n / 2 } else { self.n / 2 + 1 }
    }

    /// Tiles per phase and total tiles for a signal of `t` samples.
    pub fn tiles(&self, t: i32) -> (i32, i32) {
        let u = (t + self.d - 1) / self.d; // samples per phase
        let q = (u + self.m - 1) / self.m;
        (q, self.d * q)
    }

    /// Forward transform (with optional AdaIN + Snake prologue `aff` `[5, C]`): `[nf, S, 2C]`, or
    /// in compact mode `[32, 2S, C]`.
    pub fn transform_in(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>) -> Result<Array> {
        check_act_dtype(x, self.c, act_dtype(self.dtype), "fftconv input")?;
        if let Some(a) = aff {
            check(a, &[5, self.c], "fftconv affine")?;
        }
        let t = x.shape()[1];
        let (q, s) = self.tiles(t);
        let nf = self.slots();
        let cmp = self.compact_for(t);
        let ip = Array::from_slice(&[t, q], &[2]);
        let aff_in = aff.unwrap_or(&kern.zero);
        let fwd = match self.n {
            64 => &kern.fwd64,
            128 => &kern.fwd128,
            _ => &kern.fwd,
        };
        let shape = if cmp { vec![nf, 2 * s, self.c] } else { vec![nf, s, 2 * self.c] };
        // SAFETY: x is [1, T, C] f32 and aff [5, C] f32 (checked), C % 32 == 0, n and k as
        // validated by `from_conv`. Threadgroup (channel block, tile s); thread (c, g) reads
        // x[t, ch] only for 0 <= t < T, ch < C, aff[0..5C) only when PRO, tw[0..2N); writes the
        // (Re, Im) of its bins of tile s (z[f, s, ch], z[f, s, C + ch], or with CMP z[f, s, ch],
        // z[f, S + s, ch]): together every element of `shape` exactly once.
        let z = unsafe {
            fwd.apply(
                &[x, aff_in, &self.tw, &ip],
                &[MetalKernelOutput { shape, dtype: self.dtype }],
                (self.c, RY, s),
                (CB, RY, 1),
                MetalKernelApplyOptions { template_args: self.template(aff.is_some(), false, false, 0, cmp, true), ..Default::default() },
            )?
        }
        .pop()
        .context("fftconv fwd output")?;
        Ok(z)
    }

    /// The precomputed per-frequency weight blocks (lazy until first evaluated).
    pub fn weights(&self) -> &Array {
        &self.wf
    }

    /// The per-frequency channel mixing in the real-block layout: `[nf, S, 2C] x [nf, 2C, 2C]`.
    pub fn mix(&self, z: &Array) -> Result<Array> {
        ensure!(z.ndim() == 3 && z.shape()[0] == self.slots() && z.shape()[2] == 2 * self.c, "fftconv mix: bad spectrum {:?}", z.shape());
        Ok(ops::matmul(z, &self.wf)?)
    }

    /// The channel mixing for either layout (`transform_in`'s output): one product, or in compact
    /// mode two (slot 0 `[1, 2S, 2C]`, slots 1.. `[31, 2S, 2C]`).
    pub fn mix_parts(&self, z: &Array) -> Result<Vec<Array>> {
        if z.ndim() == 3 && z.shape()[2] == self.c {
            let w0 = self.wc0.as_ref().context("fftconv: compact spectrum but compact weights not prepared")?;
            ensure!(z.shape()[0] == 32, "fftconv mix: bad compact spectrum {:?}", z.shape());
            let p0 = ops::matmul(&z.index(0..1), w0)?;
            let p1 = ops::matmul(&z.index(1..32), &self.wf.index((1..32, 0..self.c, ..)))?;
            Ok(vec![p1, p0])
        } else {
            Ok(vec![self.mix(z)?])
        }
    }

    /// Inverse transform + bias (+ residual) -> (`[1, T, C]`, per-tile statistics `[S, 3, C]`).
    pub fn transform_out(&self, kern: &FftKernels, yf: &Array, t: i32, res: Option<&Array>) -> Result<(Array, Array)> {
        self.transform_out_avg(kern, yf, t, res, None)
    }

    /// `transform_out`, optionally finishing an MRF: `avg = (r0, r1, lks)` stores
    /// `((r0 + r1) + this) / 3`, then LeakyReLU with slope `lks / 1000` if `lks > 0`.
    pub fn transform_out_avg(&self, kern: &FftKernels, yf: &Array, t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        self.transform_out_parts(kern, std::slice::from_ref(yf), t, res, avg)
    }

    /// `transform_out_avg` on `mix_parts`' output.
    pub fn transform_out_parts(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        let (y, part) = self.transform_out_impl(kern, yf, t, res, avg, true)?;
        Ok((y, part.context("fftconv part")?))
    }

    /// `transform_out_parts` without the output statistics (the kernel skips the reduction and
    /// its stores): for the last conv of a resblock, whose statistics nobody reads.
    pub fn transform_out_nostats(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<Array> {
        Ok(self.transform_out_impl(kern, yf, t, res, avg, false)?.0)
    }

    fn transform_out_impl(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>, stats: bool) -> Result<(Array, Option<Array>)> {
        ensure!(t >= 1, "fftconv: empty signal");
        let (q, s) = self.tiles(t);
        let nf = self.slots();
        let cmp = yf.len() == 2;
        ensure!(cmp == self.compact_for(t), "fftconv: product layout does not match the signal length");
        let c2 = 2 * self.c;
        if cmp {
            ensure!(yf[0].shape() == [31, 2 * s, c2] && yf[1].shape() == [1, 2 * s, c2], "fftconv: bad compact products {:?} {:?}", yf[0].shape(), yf[1].shape());
        } else {
            ensure!(yf.len() == 1 && yf[0].shape() == [nf, s, c2], "fftconv: product must be [{nf}, {s}, {c2}], got {:?}", yf.iter().map(|a| a.shape().to_vec()).collect::<Vec<_>>());
        }
        for a in yf {
            ensure!(a.dtype() == self.dtype, "fftconv: product dtype {:?}, expected {:?}", a.dtype(), self.dtype);
        }
        let act_dt = act_dtype(self.dtype);
        let want = [1, t, self.c];
        if let Some(r) = res {
            check_dtype(r, &want, act_dt, "fftconv residual")?;
        }
        if let Some((a, b, lks)) = avg {
            ensure!(self.n == 64 || self.n == 128, "MRF averaging needs n = 64 or 128");
            check_dtype(a, &want, act_dt, "fftconv MRF acc0")?;
            check_dtype(b, &want, act_dt, "fftconv MRF acc1")?;
            ensure!((0..1000).contains(&lks), "fftconv: LeakyReLU slope x1000 must be in [0, 1000)");
        }
        let ip = Array::from_slice(&[t, q], &[2]);
        let res_in = res.unwrap_or_else(|| kern.zero_for(act_dt));
        let (acc0, acc1, lks) = match avg {
            Some((a, b, l)) => (a, b, l),
            None => (res_in, res_in, 0),
        };
        let y0 = if cmp { &yf[1] } else { &yf[0] };
        let v64 = [&yf[0], y0, &self.bias, res_in, acc0, acc1, &self.tw, &ip];
        let v128 = [&yf[0], &self.bias, res_in, acc0, acc1, &self.tw, &ip];
        let vgen = [&yf[0], &self.bias, res_in, &self.tw, &ip];
        let (inv, inputs): (_, &[&Array]) = match self.n {
            64 => (&kern.inv64, &v64),
            128 => (&kern.inv128, &v128),
            _ => (&kern.inv, &vgen),
        };
        let part_shape = if stats { vec![s, 3, self.c] } else { vec![1] };
        let mut targs = self.template(false, res.is_some(), avg.is_some(), lks, cmp, stats);
        targs.push(("AT".into(), TemplateArg::Dtype(act_dt)));
        let mut out = unsafe {
            inv.apply(
                inputs,
                &[
                    MetalKernelOutput { shape: vec![1, t, self.c], dtype: act_dt },
                    MetalKernelOutput { shape: part_shape, dtype: Dtype::Float32 },
                ],
                (self.c, RY, s),
                (CB, RY, 1),
                MetalKernelApplyOptions { template_args: targs, ..Default::default() },
            )?
        };
        let part = out.pop().context("fftconv part")?;
        let y = out.pop().context("fftconv y")?;
        Ok((y, stats.then_some(part)))
    }

    /// `conv(prologue(x)) + bias (+ res)`, plus the output's per-tile statistics `[S, 3, C]`.
    /// `aff`: optional AdaIN + Snake prologue rows `[5, C]` (from `FftKernels::affine`).
    pub fn forward(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>, res: Option<&Array>) -> Result<(Array, Array)> {
        let z = self.transform_in(kern, x, aff)?;
        self.transform_out_parts(kern, &self.mix_parts(&z)?, x.shape()[1], res, None)
    }
}

/// One generator `Conv1d` with k = 3 (stride 1, "same" padding, any dilation, `C -> C`) as
/// Winograd F(4, 3) on the polyphase components (review 3.2): `transform_in` (AdaIN + Snake
/// prologue fused, `[6, S, C]`) -> 6 batched GEMMs `[6, S, C] x [6, C, C]` -> `transform_out`
/// (bias, residual, MRF average, statistics). 1.5 instead of 2.06 (FFT, n = 64) channel MACs per
/// output sample, and 6 C^2 weights instead of 128 C^2: for the short signals of stage 0 the FFT
/// path's GEMMs are bound by streaming those weights (`docs/perf/ACOUSTIC_LOG.md` R3.2).
pub struct WinoConv1d {
    /// `[6, C, C]` (`adain::winograd_weights`), or `[8, C, C]` for F(6, 3)
    u: Array,
    bias: Array,
    d: i32,
    c: i32,
    dtype: Dtype,
    /// outputs per Winograd tile: 4 (F(4, 3), the default) or 6 (F(6, 3), round 4b experiment)
    m: i32,
}

/// `G` of Winograd F(6, 3), points 0, +-1, +-2, +-1/2, inf (`[8, 3]`, exact rationals rounded
/// once to f32).
#[rustfmt::skip]
const G63: [f64; 24] = [
    -1.0, 0.0, 0.0,
    -2.0 / 9.0, -2.0 / 9.0, -2.0 / 9.0,
    -2.0 / 9.0, 2.0 / 9.0, -2.0 / 9.0,
    1.0 / 90.0, 1.0 / 45.0, 2.0 / 45.0,
    1.0 / 90.0, -1.0 / 45.0, 2.0 / 45.0,
    32.0 / 45.0, 16.0 / 45.0, 8.0 / 45.0,
    32.0 / 45.0, -16.0 / 45.0, 8.0 / 45.0,
    0.0, 0.0, 1.0,
];

/// Tiles of 8 Winograd tiles per threadgroup in the Winograd transform kernels.
const WTG: i32 = 8;

impl WinoConv1d {
    pub fn from_conv(conv: &Conv1d, dtype: Dtype) -> Result<Self> {
        Self::from_conv_tile(conv, dtype, 4)
    }

    /// `from_conv` with `m` outputs per tile: 4 = F(4, 3), 6 = F(6, 3) (8 GEMMs of `[S, C] x
    /// [C, C]` with S = T / 6: 1.33 instead of 1.5 MACs per output).
    pub fn from_conv_tile(conv: &Conv1d, dtype: Dtype, m: i32) -> Result<Self> {
        ensure!(m == 4 || m == 6, "winoconv: tile must be 4 or 6 outputs, got {m}");
        let sh = conv.w.shape().to_vec();
        ensure!(sh.len() == 3, "winoconv: weight must be [out, k, in], got {sh:?}");
        let (o, k, ci) = (sh[0], sh[1], sh[2]);
        ensure!(k == 3 && o == ci && ci > 0 && ci % CB == 0, "winoconv needs k = 3, C -> C with C % 32 == 0, got {sh:?}");
        ensure!(conv.dilation >= 1 && conv.stride == 1 && conv.padding == conv.dilation, "winoconv needs stride 1, dilation >= 1, same padding");
        ensure!(matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16), "winoconv: unsupported dtype {dtype:?}");
        let mut u = if m == 4 {
            crate::adain::winograd_weights(&conv.w)?
        } else {
            let g: Vec<f32> = G63.iter().map(|&v| v as f32).collect();
            let wr = conv.w.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 2, 0])?.reshape(&[3, ci * o])?;
            let u = ops::matmul(&Array::from_slice(&g, &[8, 3]), &wr)?.reshape(&[8, ci, o])?;
            u.eval()?;
            u
        };
        if dtype != Dtype::Float32 {
            u = u.as_dtype(dtype)?;
            u.eval()?;
        }
        let bias = match &conv.b {
            Some(b) => b.as_dtype(Dtype::Float32)?,
            None => Array::zeros::<f32>(&[ci])?,
        };
        ensure!(bias.shape() == [ci], "winoconv: bias must be [{ci}], got {:?}", bias.shape());
        bias.eval()?;
        Ok(Self { u, bias, d: conv.dilation, c: ci, dtype, m })
    }

    /// Transform points per tile (`m + 2`).
    fn pts(&self) -> i32 {
        self.m + 2
    }

    pub fn dilation(&self) -> i32 {
        self.d
    }
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }
    /// The transformed weights `[m + 2, C, C]` (evaluated at construction).
    pub fn weights(&self) -> &Array {
        &self.u
    }

    /// (Winograd tiles per phase `TT`, threadgroup blocks per phase `NB`, total tiles `S`).
    fn tiles(&self, t: i32) -> (i32, i32, i32) {
        let u = (t + self.d - 1) / self.d;
        let tt = (u + self.m - 1) / self.m;
        let nb = (tt + WTG - 1) / WTG;
        (tt, nb, self.d * tt)
    }

    /// Input transform (optional AdaIN + Snake prologue `aff` `[5, C]`): `[6, S, C]`.
    pub fn transform_in(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>) -> Result<Array> {
        check_act_dtype(x, self.c, act_dtype(self.dtype), "winoconv input")?;
        if let Some(a) = aff {
            check(a, &[5, self.c], "winoconv affine")?;
        }
        let t = x.shape()[1];
        let (tt, nb, s) = self.tiles(t);
        let ip = Array::from_slice(&[t, tt, nb], &[3]);
        let aff_in = aff.unwrap_or(&kern.zero);
        let fwd = if self.m == 4 { &kern.wfwd } else { &kern.wfwd6 };
        // SAFETY: shapes checked above (x [1, T, C] f32, aff [5, C] f32 when PRO, C % 32 == 0).
        // Threadgroup (channel block, phase r, tile block): reads x[t, ch] only for 0 <= t < T,
        // ch < C, aff[0..5C) only when PRO; thread g writes z[a, r TT + j, ch] for a < m + 2 and
        // its own tile j < TT: every element of the [m + 2, D TT, C] output exactly once.
        let z = unsafe {
            fwd.apply(
                &[x, aff_in, &ip],
                &[MetalKernelOutput { shape: vec![self.pts(), s, self.c], dtype: self.dtype }],
                (self.c, WTG * self.d * nb, 1),
                (CB, WTG, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("OT".into(), TemplateArg::Dtype(self.dtype)),
                        ("D".into(), TemplateArg::Int(self.d)),
                        ("C".into(), TemplateArg::Int(self.c)),
                        ("PRO".into(), TemplateArg::Bool(aff.is_some())),
                    ],
                    ..Default::default()
                },
            )?
        }
        .pop()
        .context("winoconv fwd output")?;
        Ok(z)
    }

    /// The channel mixing: `[6, S, C] x [6, C, C]`.
    pub fn mix(&self, z: &Array) -> Result<Array> {
        ensure!(z.ndim() == 3 && z.shape()[0] == self.pts() && z.shape()[2] == self.c, "winoconv mix: bad input {:?}", z.shape());
        Ok(ops::matmul(z, &self.u)?)
    }

    /// Output transform + bias (+ residual) (+ MRF average): (`[1, T, C]`, statistics `[P, 3, C]`).
    pub fn transform_out_avg(&self, kern: &FftKernels, yf: &Array, t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        let (y, part) = self.transform_out_impl(kern, yf, t, res, avg, true)?;
        Ok((y, part.context("winoconv part")?))
    }

    /// `transform_out_avg` without the output statistics.
    pub fn transform_out_nostats(&self, kern: &FftKernels, yf: &Array, t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<Array> {
        Ok(self.transform_out_impl(kern, yf, t, res, avg, false)?.0)
    }

    fn transform_out_impl(&self, kern: &FftKernels, yf: &Array, t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>, stats: bool) -> Result<(Array, Option<Array>)> {
        ensure!(t >= 1, "winoconv: empty signal");
        let (tt, nb, s) = self.tiles(t);
        ensure!(yf.shape() == [self.pts(), s, self.c] && yf.dtype() == self.dtype, "winoconv: product must be [{}, {s}, {}] {:?}, got {:?} {:?}", self.pts(), self.c, self.dtype, yf.shape(), yf.dtype());
        let act_dt = act_dtype(self.dtype);
        let want = [1, t, self.c];
        if let Some(r) = res {
            check_dtype(r, &want, act_dt, "winoconv residual")?;
        }
        if let Some((a, b, lks)) = avg {
            check_dtype(a, &want, act_dt, "winoconv MRF acc0")?;
            check_dtype(b, &want, act_dt, "winoconv MRF acc1")?;
            ensure!((0..1000).contains(&lks), "winoconv: LeakyReLU slope x1000 must be in [0, 1000)");
        }
        let ip = Array::from_slice(&[t, tt, nb], &[3]);
        let res_in = res.unwrap_or_else(|| kern.zero_for(act_dt));
        let (acc0, acc1, lks) = match avg {
            Some((a, b, l)) => (a, b, l),
            None => (res_in, res_in, 0),
        };
        let blocks = self.d * nb;
        let part_shape = if stats { vec![blocks, 3, self.c] } else { vec![1] };
        let inv = if self.m == 4 { &kern.winv } else { &kern.winv6 };
        let mut out = unsafe {
            inv.apply(
                &[yf, &self.bias, res_in, acc0, acc1, &ip],
                &[
                    MetalKernelOutput { shape: vec![1, t, self.c], dtype: act_dt },
                    MetalKernelOutput { shape: part_shape, dtype: Dtype::Float32 },
                ],
                (self.c, WTG * blocks, 1),
                (CB, WTG, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("AT".into(), TemplateArg::Dtype(act_dt)),
                        ("AVG".into(), TemplateArg::Bool(avg.is_some())),
                        ("LKS".into(), TemplateArg::Int(lks)),
                        ("D".into(), TemplateArg::Int(self.d)),
                        ("C".into(), TemplateArg::Int(self.c)),
                        ("RES".into(), TemplateArg::Bool(res.is_some())),
                        ("STATS".into(), TemplateArg::Bool(stats)),
                    ],
                    ..Default::default()
                },
            )?
        };
        let part = out.pop().context("winoconv part")?;
        let y = out.pop().context("winoconv y")?;
        Ok((y, stats.then_some(part)))
    }
}

/// A generator conv on short tiles (n = 16 or 32) in the compact complex layout (round 4b): for
/// short signals the n = 64 GEMMs are bound by streaming 32 C x 2C weight slots per conv; n = 32
/// streams half of that and n = 16 a quarter, at 4 (n/2) / (n - k + 1) instead of 128 / (65 - k)
/// complex-channel MACs per output (k = 7: 2.46 (n = 32) / 3.2 (n = 16) vs 2.21 C^2). The
/// weights are gathered from the n = 64 conv's (`FftConv1d::gather_slots`), so no new DFT is
/// computed. Transforms: `FWDS_SRC` / `INVS_SRC` (one tile per thread, fused prologue /
/// epilogue as the n = 64 kernels).
pub struct ShortFftConv1d {
    /// slot 0: `[1, C, 2C]` = `[G_0 | G_{n/2}]`
    wc0: Array,
    /// slots 1 .. n/2 - 1: `[n/2 - 1, C, 2C]` = `[Gr | Gi]`
    wct: Array,
    bias: Array,
    tw: Array,
    n: i32,
    k: i32,
    m: i32,
    d: i32,
    c: i32,
    dtype: Dtype,
}

impl ShortFftConv1d {
    /// From an n = 64 / 128 `FftConv1d` of the same conv (k < n_small). The weights are views of
    /// `f`'s: slots 1.. are the top halves `[Gr | Gi]` of every (64 / n_small)-th real block
    /// (`FftConv1d::slot_step`), slot 0 is `f`'s compact slot 0 (shared when `f` has one).
    pub fn from_fft(f: &FftConv1d, n_small: i32) -> Result<Self> {
        ensure!(matches!(n_small, 16 | 32), "short fftconv: n must be 16 or 32, got {n_small}");
        let step = f.slot_step(n_small)?;
        let (c, c2) = (f.c, 2 * f.c);
        let wc0 = match &f.wc0 {
            Some(w) => w.clone(),
            None => ops::concatenate(&[f.wf.index((0, 0..c, 0..c)), f.wf.index((0, c..c2, c..c2))], 1)?.expand_dims(0)?,
        };
        let wct = f.wf.index(((step..).stride_by(step), 0..c, ..));
        ensure!(wct.shape()[0] == n_small / 2 - 1, "short fftconv: slot view {:?}", wct.shape());
        let tw = twiddles(n_small);
        for a in [&wc0, &wct, &tw] {
            a.eval()?;
        }
        Ok(Self { wc0, wct, bias: f.bias.clone(), tw, n: n_small, k: f.k, m: n_small - f.k + 1, d: f.d, c: f.c, dtype: f.dtype })
    }

    pub fn n(&self) -> i32 {
        self.n
    }

    /// (tiles per phase, total tiles, threadgroups of 8 tiles)
    fn tiles(&self, t: i32) -> (i32, i32, i32) {
        let u = (t + self.d - 1) / self.d;
        let q = (u + self.m - 1) / self.m;
        let s = self.d * q;
        (q, s, (s + 7) / 8)
    }

    fn template(&self, pro: bool, res: bool, avg: bool, lks: i32, stats: bool) -> Vec<(String, TemplateArg)> {
        vec![
            ("OT".into(), TemplateArg::Dtype(self.dtype)),
            ("STATS".into(), TemplateArg::Bool(stats)),
            ("AVG".into(), TemplateArg::Bool(avg)),
            ("LKS".into(), TemplateArg::Int(lks)),
            ("N".into(), TemplateArg::Int(self.n)),
            ("M".into(), TemplateArg::Int(self.m)),
            ("D".into(), TemplateArg::Int(self.d)),
            ("P1".into(), TemplateArg::Int((self.k - 1) / 2)),
            ("C".into(), TemplateArg::Int(self.c)),
            ("PRO".into(), TemplateArg::Bool(pro)),
            ("RES".into(), TemplateArg::Bool(res)),
        ]
    }

    /// Forward transform (optional AdaIN + Snake prologue `aff` `[5, C]`): `[n/2, 2S, C]`.
    pub fn transform_in(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>) -> Result<Array> {
        check_act_dtype(x, self.c, act_dtype(self.dtype), "short fftconv input")?;
        if let Some(a) = aff {
            check(a, &[5, self.c], "short fftconv affine")?;
        }
        let t = x.shape()[1];
        let (q, s, nb) = self.tiles(t);
        ensure!((self.n as i64 / 2) * 2 * (s as i64) * (self.c as i64) < i32::MAX as i64, "short fftconv: spectrum too large");
        let ip = Array::from_slice(&[t, q], &[2]);
        let aff_in = aff.unwrap_or(&kern.zero);
        // SAFETY: x is [1, T, C] f32 and aff [5, C] f32 (checked), C % 32 == 0, n in {16, 32},
        // k < n (from_fft). Thread (c, g) of threadgroup (channel block, z) owns tile
        // s = 8 z + g and returns if s >= S; it reads x[t, ch] only for 0 <= t < T, aff only
        // when PRO, tw[0..2N), and writes zf[f, s, ch] and zf[f, S + s, ch] for f < n/2: every
        // element of the [n/2, 2S, C] output exactly once.
        let z = unsafe {
            kern.fwds.apply(
                &[x, aff_in, &self.tw, &ip],
                &[MetalKernelOutput { shape: vec![self.n / 2, 2 * s, self.c], dtype: self.dtype }],
                (self.c, RY, nb),
                (CB, RY, 1),
                MetalKernelApplyOptions { template_args: self.template(aff.is_some(), false, false, 0, true), ..Default::default() },
            )?
        }
        .pop()
        .context("short fftconv fwd output")?;
        Ok(z)
    }

    /// The channel mixing: (slots 1.. `[n/2 - 1, 2S, 2C]`, slot 0 `[1, 2S, 2C]`).
    pub fn mix(&self, z: &Array) -> Result<Vec<Array>> {
        let h = self.n / 2;
        ensure!(z.ndim() == 3 && z.shape()[0] == h && z.shape()[2] == self.c, "short fftconv mix: bad spectrum {:?}", z.shape());
        let p0 = ops::matmul(&z.index(0..1), &self.wc0)?;
        let p1 = ops::matmul(&z.index(1..h), &self.wct)?;
        Ok(vec![p1, p0])
    }

    fn transform_out_impl(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>, stats: bool) -> Result<(Array, Option<Array>)> {
        ensure!(t >= 1, "short fftconv: empty signal");
        let (q, s, nb) = self.tiles(t);
        let (h, c2) = (self.n / 2, 2 * self.c);
        ensure!(yf.len() == 2 && yf[0].shape() == [h - 1, 2 * s, c2] && yf[1].shape() == [1, 2 * s, c2], "short fftconv: bad products {:?}", yf.iter().map(|a| a.shape().to_vec()).collect::<Vec<_>>());
        for a in yf {
            ensure!(a.dtype() == self.dtype, "short fftconv: product dtype {:?}, expected {:?}", a.dtype(), self.dtype);
        }
        let act_dt = act_dtype(self.dtype);
        let want = [1, t, self.c];
        if let Some(r) = res {
            check_dtype(r, &want, act_dt, "short fftconv residual")?;
        }
        if let Some((a, b, lks)) = avg {
            check_dtype(a, &want, act_dt, "short fftconv MRF acc0")?;
            check_dtype(b, &want, act_dt, "short fftconv MRF acc1")?;
            ensure!((0..1000).contains(&lks), "short fftconv: LeakyReLU slope x1000 must be in [0, 1000)");
        }
        let ip = Array::from_slice(&[t, q], &[2]);
        let res_in = res.unwrap_or_else(|| kern.zero_for(act_dt));
        let (acc0, acc1, lks) = match avg {
            Some((a, b, l)) => (a, b, l),
            None => (res_in, res_in, 0),
        };
        let part_shape = if stats { vec![nb, 3, self.c] } else { vec![1] };
        let mut targs = self.template(false, res.is_some(), avg.is_some(), lks, stats);
        targs.push(("AT".into(), TemplateArg::Dtype(act_dt)));
        let mut out = unsafe {
            kern.invs.apply(
                &[&yf[0], &yf[1], &self.bias, res_in, acc0, acc1, &self.tw, &ip],
                &[
                    MetalKernelOutput { shape: vec![1, t, self.c], dtype: act_dt },
                    MetalKernelOutput { shape: part_shape, dtype: Dtype::Float32 },
                ],
                (self.c, RY, nb),
                (CB, RY, 1),
                MetalKernelApplyOptions { template_args: targs, ..Default::default() },
            )?
        };
        let part = out.pop().context("short fftconv part")?;
        let y = out.pop().context("short fftconv y")?;
        Ok((y, stats.then_some(part)))
    }

    /// Inverse transform + bias (+ residual) (+ MRF average): (`[1, T, C]`, statistics
    /// `[ceil(S / 8), 3, C]`).
    pub fn transform_out_avg(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        let (y, part) = self.transform_out_impl(kern, yf, t, res, avg, true)?;
        Ok((y, part.context("short fftconv part")?))
    }

    /// `conv(prologue(x)) + bias (+ res)` and the output's statistics.
    pub fn forward(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>, res: Option<&Array>) -> Result<(Array, Array)> {
        let z = self.transform_in(kern, x, aff)?;
        self.transform_out_avg(kern, &self.mix(&z)?, x.shape()[1], res, None)
    }

    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        for a in [&self.wc0, &self.wct, &self.bias, &self.tw] {
            f(a);
        }
    }
}

/// One generator conv with length-dependent variants (round 4b): `alts` (ascending `max_t`) are
/// used for signals of at most `max_t` samples, `main` otherwise. The choice is a pure function
/// of the signal length.
pub struct GenConvSet {
    pub main: GenConv,
    alts: Vec<(i32, GenConv)>,
}

impl GenConvSet {
    pub fn new(main: GenConv) -> Self {
        Self { main, alts: vec![] }
    }

    /// Add a variant for signals of at most `max_t` samples (kept sorted by `max_t`).
    pub fn add(&mut self, max_t: i32, conv: GenConv) {
        self.alts.push((max_t, conv));
        self.alts.sort_by_key(|a| a.0);
    }

    pub fn clear_alts(&mut self) {
        self.alts.clear();
    }

    pub fn pick(&self, t: i32) -> &GenConv {
        self.alts.iter().find(|a| t <= a.0).map(|a| &a.1).unwrap_or(&self.main)
    }

    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        self.main.for_each_array(f);
        for (_, c) in &self.alts {
            c.for_each_array(f);
        }
    }
}

/// A generator resblock convolution on the fast path: overlap-save FFT, short-tile FFT or
/// Winograd (k = 3).
pub enum GenConv {
    Fft(FftConv1d),
    Wino(WinoConv1d),
    Short(ShortFftConv1d),
}

impl GenConv {
    /// The weights to evaluate once at load time.
    pub fn weights(&self) -> &Array {
        match self {
            Self::Fft(f) => f.weights(),
            Self::Wino(w) => &w.u,
            Self::Short(s) => &s.wct,
        }
    }
    pub fn transform_in(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>) -> Result<Array> {
        match self {
            Self::Fft(f) => f.transform_in(kern, x, aff),
            Self::Wino(w) => w.transform_in(kern, x, aff),
            Self::Short(s) => s.transform_in(kern, x, aff),
        }
    }
    /// The channel mixing (one product, or two in `FftConv1d`'s compact mode).
    pub fn mix(&self, z: &Array) -> Result<Vec<Array>> {
        let out = match self {
            Self::Fft(f) => f.mix_parts(z)?,
            Self::Wino(w) => vec![w.mix(z)?],
            Self::Short(s) => s.mix(z)?,
        };
        if range_probe::active() {
            range_probe::observe(self, z, &out)?;
        }
        Ok(out)
    }

    /// A short description for the range probe: `fft n=64 k=7 d=3 C=256` / `wino d=3 C=256`.
    pub fn describe(&self) -> String {
        match self {
            Self::Fft(f) => format!("fft n={} k={} d={} C={}", f.n, f.k, f.d, f.c),
            Self::Wino(w) => format!("wino k=3 d={} C={}", w.d, w.c),
            Self::Short(s) => format!("short-fft n={} k={} d={} C={}", s.n, s.k, s.d, s.c),
        }
    }
    pub fn transform_out_avg(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        match self {
            Self::Fft(f) => f.transform_out_parts(kern, yf, t, res, avg),
            Self::Wino(w) => {
                ensure!(yf.len() == 1, "winoconv: one product expected");
                w.transform_out_avg(kern, &yf[0], t, res, avg)
            }
            Self::Short(s) => s.transform_out_avg(kern, yf, t, res, avg),
        }
    }
    /// `transform_out_avg` without the output statistics (see `FftConv1d::transform_out_nostats`).
    pub fn transform_out_nostats(&self, kern: &FftKernels, yf: &[Array], t: i32, res: Option<&Array>, avg: Option<(&Array, &Array, i32)>) -> Result<Array> {
        match self {
            Self::Fft(f) => f.transform_out_nostats(kern, yf, t, res, avg),
            Self::Wino(w) => {
                ensure!(yf.len() == 1, "winoconv: one product expected");
                w.transform_out_nostats(kern, &yf[0], t, res, avg)
            }
            Self::Short(s) => Ok(s.transform_out_impl(kern, yf, t, res, avg, false)?.0),
        }
    }
    /// `conv(prologue(x)) + bias (+ res)` and the output's per-tile statistics.
    pub fn forward(&self, kern: &FftKernels, x: &Array, aff: Option<&Array>, res: Option<&Array>) -> Result<(Array, Array)> {
        let z = self.transform_in(kern, x, aff)?;
        self.transform_out_avg(kern, &self.mix(&z)?, x.shape()[1], res, None)
    }
}

/// `[2n]`: cos(2 pi k / n), then sin(2 pi k / n) (computed in f64).
fn twiddles(n: i32) -> Array {
    let nu = n as usize;
    let tau = 2.0 * std::f64::consts::PI / n as f64;
    let mut tw = vec![0f32; 2 * nu];
    for kk in 0..nu {
        let (sn, cs) = (tau * kk as f64).sin_cos();
        tw[kk] = cs as f32;
        tw[nu + kk] = sn as f32;
    }
    Array::from_slice(&tw, &[2 * n])
}

fn act_dtype(dt: Dtype) -> Dtype {
    if dt == Dtype::Float16 { Dtype::Float16 } else { Dtype::Float32 }
}

/// `a` must be a `[1, T, C]` f32 activation with `T >= 1`.
/// The kernels index rows with 32-bit `t * C + ch`, so `T * C` must fit in an `i32`.
pub(crate) fn check_act(a: &Array, c: i32, what: &str) -> Result<()> {
    check_act_dtype(a, c, Dtype::Float32, what)
}

pub(crate) fn check_act_dtype(a: &Array, c: i32, dt: Dtype, what: &str) -> Result<()> {
    ensure!(a.ndim() == 3 && a.shape()[0] == 1 && a.shape()[1] >= 1 && a.shape()[2] == c && a.dtype() == dt, "{what}: expected [1, T >= 1, {c}] {dt:?}, got {:?} {:?}", a.shape(), a.dtype());
    ensure!((a.shape()[1] as i64) * (c as i64) < i32::MAX as i64, "{what}: {} x {c} elements exceed the kernels' 32-bit indexing", a.shape()[1]);
    Ok(())
}

/// `a` must have exactly `shape` and dtype f32.
pub(crate) fn check(a: &Array, shape: &[i32], what: &str) -> Result<()> {
    check_dtype(a, shape, Dtype::Float32, what)
}

pub(crate) fn check_dtype(a: &Array, shape: &[i32], dt: Dtype, what: &str) -> Result<()> {
    ensure!(a.shape() == shape && a.dtype() == dt, "{what}: expected {shape:?} {dt:?}, got {:?} {:?}", a.shape(), a.dtype());
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Array visitors (docs/THREADING.md: the model asserts / seals that every stored array is
// materialised before it is shared across threads)
// ---------------------------------------------------------------------------------------------

impl FftConv1d {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        for a in [&self.wf, &self.bias, &self.tw] {
            f(a);
        }
        if let Some(a) = &self.wc0 {
            f(a);
        }
    }
}

impl WinoConv1d {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.u);
        f(&self.bias);
    }
}

impl GenConv {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        match self {
            Self::Fft(c) => c.for_each_array(f),
            Self::Wino(c) => c.for_each_array(f),
            Self::Short(c) => c.for_each_array(f),
        }
    }
}

/// f16 range instrumentation (review 1.11): when started, every `GenConv::mix` records the
/// magnitude range of its input spectrum, its weights (once per conv) and its products. Off by
/// default; while active, `mix` evaluates (synchronously) to read the statistics back, so it is
/// for `examples/f16_range.rs` only, never for serving. Process-global; one run at a time.
pub mod range_probe {
    use super::GenConv;
    use anyhow::Result;
    use mlx_rs::{ops, Array, Dtype};
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    /// f16's largest finite value, smallest normal and the threshold below which a value
    /// rounds to zero (half the smallest subnormal).
    pub const F16_MAX: f32 = 65504.0;
    pub const F16_MIN_NORMAL: f32 = 6.103_515_6e-5;
    pub const F16_UNDERFLOW: f32 = 2.980_232_2e-8;

    #[derive(Clone, Debug)]
    pub struct Record {
        /// `GenConv::describe()`
        pub conv: String,
        /// "spectrum", "weights" or "product"
        pub what: &'static str,
        pub dtype: Dtype,
        pub elems: u64,
        /// max |v| over the finite values
        pub max_abs: f32,
        pub nonfinite: u64,
        /// nonzero values below f16's smallest normal (subnormal in f16)
        pub subnormal: u64,
        /// nonzero values below half f16's smallest subnormal (zero in f16)
        pub underflow: u64,
        pub nonzero: u64,
    }

    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static STATE: Mutex<(Vec<Record>, Option<HashSet<usize>>)> = Mutex::new((Vec::new(), None));

    pub fn start() {
        let mut s = STATE.lock().unwrap();
        *s = (Vec::new(), Some(HashSet::new()));
        ACTIVE.store(true, Ordering::SeqCst);
    }

    /// Stop recording and return the records.
    pub fn stop() -> Vec<Record> {
        ACTIVE.store(false, Ordering::SeqCst);
        let mut s = STATE.lock().unwrap();
        s.1 = None;
        std::mem::take(&mut s.0)
    }

    pub(crate) fn active() -> bool {
        ACTIVE.load(Ordering::Relaxed)
    }

    pub fn measure(conv: &str, what: &'static str, a: &Array) -> Result<Record> {
        let x = a.as_dtype(Dtype::Float32)?.abs()?;
        let fin = x.is_finite()?;
        let xf = ops::select(&fin, &x, &Array::from_f32(0.0))?;
        let cnt = |m: &Array| -> Result<Array> { Ok(m.as_dtype(Dtype::Int32)?.sum(None)?) };
        let nz = x.gt(&Array::from_f32(0.0))?.logical_and(&fin)?;
        let sub = nz.logical_and(&x.lt(&Array::from_f32(F16_MIN_NORMAL))?)?;
        let und = nz.logical_and(&x.lt(&Array::from_f32(F16_UNDERFLOW))?)?;
        let vals = [xf.max(None)?, cnt(&fin.logical_not()?)?, cnt(&sub)?, cnt(&und)?, cnt(&nz)?];
        mlx_rs::transforms::eval(vals.iter())?;
        let i = |k: usize| vals[k].item_exact::<i32>() as u64;
        Ok(Record { conv: conv.to_string(), what, dtype: a.dtype(), elems: a.size() as u64, max_abs: vals[0].item_exact::<f32>(), nonfinite: i(1), subnormal: i(2), underflow: i(3), nonzero: i(4) })
    }

    pub(crate) fn observe(conv: &GenConv, z: &Array, out: &[Array]) -> Result<()> {
        let name = conv.describe();
        let mut recs = vec![measure(&name, "spectrum", z)?];
        let first = {
            let mut s = STATE.lock().unwrap();
            s.1.as_mut().map(|seen| seen.insert(conv as *const GenConv as usize)).unwrap_or(false)
        };
        if first {
            recs.push(measure(&name, "weights", conv.weights())?);
        }
        for p in out {
            recs.push(measure(&name, "product", p)?);
        }
        STATE.lock().unwrap().0.extend(recs);
        Ok(())
    }
}

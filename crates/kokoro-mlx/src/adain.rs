//! Fused kernels for `AdainResBlk1d` (F0/N predictor and decoder front end), which otherwise runs
//! as ~30 small MLX ops per block on `[T <= ~2000, C <= 1090]` tensors (launch/latency bound).
//!
//! * `adain_act`: InstanceNorm statistics + AdaIN affine + LeakyReLU in one kernel (one
//!   threadgroup per 32 channels sweeps all T), optionally followed by the block's depthwise
//!   2x transposed conv (`pool`), written straight to the `2T`-row output.
//! * `combine`: `((conv2 + b2) + shortcut) * rsqrt(2)`, the shortcut being `x`, its 2x nearest
//!   repeat, or a 1x1 conv computed at the low rate (it commutes with the nearest repeat, so it
//!   costs half and is bit-identical per element) plus its bias.

use anyhow::{ensure, Context, Result};
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::{Array, Dtype};

/// One threadgroup (32 channels x 32 rows of threads) per 32-channel block; three sweeps over T
/// (sum, centred sum of squares, apply). Upstream order: (x - mean) / sqrt(var + eps), then
/// (1 + gamma) * . + beta, folded here into (x - mean) * ((1 + gamma) / sqrt(var + eps)) + beta.
const ADAIN_ACT_SRC: &str = r#"
    uint c = thread_position_in_threadgroup.x;
    uint g = thread_position_in_threadgroup.y;
    int ch = int(threadgroup_position_in_grid.x) * 32 + int(c);
    int T = x_shape[1];
    bool live = ch < C;
    threadgroup float red[32 * 32];
    float sm = 0.0f;
    if (live) { for (int t = int(g); t < T; t += 32) { sm += x[t * C + ch]; } }
    red[g * 32 + c] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 32; ++k) { tot += red[k * 32 + c]; }
        red[c] = tot / float(T);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = red[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m2 = 0.0f;
    if (live) { for (int t = int(g); t < T; t += 32) { float d = x[t * C + ch] - mean; m2 = metal::fma(d, d, m2); } }
    red[g * 32 + c] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float q = 0.0f;
        for (int k = 0; k < 32; ++k) { q += red[k * 32 + c]; }
        red[c] = q / float(T);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) {
        // zero padding columns C <= ch < CP of the output rows (feeds a channel-padded conv)
        if (ch < CP) {
            int tout = POOL ? 2 * T : T;
            int rows = WINO ? 6 * ((tout + 3) / 4) : tout;
            for (int t = int(g); t < rows; t += 32) { y[t * CP + ch] = 0.0f; }
        }
        return;
    }
    float var = red[c];
    float sc = (1.0f + h[ch]) / metal::precise::sqrt(var + 1e-5f);
    float be = h[C + ch];
    const float slope = float(LKS) / 1000.0f;
    if (WINO) {
        // Winograd F(4, 3) input transform of the conv input (rows u in [0, tout), zero outside,
        // conv padding 1): tile j covers rows 4j - 1 .. 4j + 4; V[a, j, ch] = (B^T d)[a].
        int tout = POOL ? 2 * T : T;
        int TT = (tout + 3) / 4;
        float pw0v = POOL ? pw0[ch] : 0.0f, pw1v = POOL ? pw1[ch] : 0.0f, pw2v = POOL ? pw2[ch] : 0.0f, pbv = POOL ? pb[ch] : 0.0f;
        for (int j = int(g); j < TT; j += 32) {
            float d[6];
            for (int i = 0; i < 6; ++i) {
                int u = 4 * j - 1 + i;
                float v = 0.0f;
                if (u >= 0 && u < tout) {
                    if (!POOL) {
                        v = act_at(x, u, C, ch, mean, sc, be, slope);
                    } else {
                        int t = u >> 1;
                        float vt = act_at(x, t, C, ch, mean, sc, be, slope);
                        if ((u & 1) == 0) {
                            v = vt * pw1v + pbv;
                        } else {
                            float vn = (t + 1 < T) ? act_at(x, t + 1, C, ch, mean, sc, be, slope) : 0.0f;
                            v = (vt * pw2v + vn * pw0v) + pbv;
                        }
                    }
                }
                d[i] = v;
            }
            y[(0 * TT + j) * CP + ch] = 4.0f * d[0] - 5.0f * d[2] + d[4];
            y[(1 * TT + j) * CP + ch] = -4.0f * d[1] - 4.0f * d[2] + d[3] + d[4];
            y[(2 * TT + j) * CP + ch] = 4.0f * d[1] - 4.0f * d[2] - d[3] + d[4];
            y[(3 * TT + j) * CP + ch] = -2.0f * d[1] - d[2] + 2.0f * d[3] + d[4];
            y[(4 * TT + j) * CP + ch] = 2.0f * d[1] - d[2] - 2.0f * d[3] + d[4];
            y[(5 * TT + j) * CP + ch] = 4.0f * d[1] - 5.0f * d[3] + d[5];
        }
        return;
    }
    for (int t = int(g); t < T; t += 32) {
        float v = (x[t * C + ch] - mean) * sc + be;
        v = metal::max(v, v * slope);
        if (!POOL) {
            y[t * CP + ch] = v;
        } else {
            float vn = 0.0f;
            if (t + 1 < T) { vn = (x[(t + 1) * C + ch] - mean) * sc + be; vn = metal::max(vn, vn * slope); }
            y[(2 * t) * CP + ch] = v * pw1[ch] + pb[ch];
            y[(2 * t + 1) * CP + ch] = (v * pw2[ch] + vn * pw0[ch]) + pb[ch];
        }
    }
"#;

/// Winograd F(4, 3) output transform `A^T m` for row `t` of a conv output held as the six
/// transform-domain planes `m [6, TT, C]`.
const WINO_HEADER: &str = r#"
inline float act_at(const device float* x, int t, int C, int ch, float mean, float sc, float be, float slope) {
    float v = (x[t * C + ch] - mean) * sc + be;
    return metal::max(v, v * slope);
}
inline float wino_row(const device float* m, int t, int TT, int C, int ch) {
    int j = t >> 2; int r = t & 3;
    float m0 = m[(0 * TT + j) * C + ch], m1 = m[(1 * TT + j) * C + ch], m2 = m[(2 * TT + j) * C + ch];
    float m3 = m[(3 * TT + j) * C + ch], m4 = m[(4 * TT + j) * C + ch], m5 = m[(5 * TT + j) * C + ch];
    if (r == 0) { return m0 + m1 + m2 + m3 + m4; }
    if (r == 1) { return m1 - m2 + 2.0f * (m3 - m4); }
    if (r == 2) { return m1 + m2 + 4.0f * (m3 + m4); }
    return m1 - m2 + 8.0f * (m3 - m4) + m5;
}
"#;

/// `y [T, C]` from the transform-domain conv output `m [6, TT, C]`; one thread per `(ch, tile j)`
/// loads the 6 planes once and emits all 4 tile rows (4x fewer global reads than per-element).
const WINO_OUT_SRC: &str = r#"
    int ch = int(thread_position_in_grid.x);
    int j = int(thread_position_in_grid.y);
    int T = ip[0];
    int TT = (T + 3) / 4;
    if (ch >= C || j >= TT) { return; }
    float m0 = m[(0 * TT + j) * C + ch], m1 = m[(1 * TT + j) * C + ch], m2 = m[(2 * TT + j) * C + ch];
    float m3 = m[(3 * TT + j) * C + ch], m4 = m[(4 * TT + j) * C + ch], m5 = m[(5 * TT + j) * C + ch];
    int t0 = 4 * j;
    y[t0 * C + ch] = m0 + m1 + m2 + m3 + m4;
    if (t0 + 1 < T) { y[(t0 + 1) * C + ch] = m1 - m2 + 2.0f * (m3 - m4); }
    if (t0 + 2 < T) { y[(t0 + 2) * C + ch] = m1 + m2 + 4.0f * (m3 + m4); }
    if (t0 + 3 < T) { y[(t0 + 3) * C + ch] = m1 - m2 + 8.0f * (m3 - m4) + m5; }
"#;

/// `y[t] = ((r[t] + b2) + sc[t / (UPS ? 2 : 1)] (+ bsc)) * rsqrt(2)`. When `WIN`, one thread per
/// `(ch, tile j)` loads the 6 Winograd planes once and emits all 4 tile rows (4x fewer global reads).
const COMBINE_SRC: &str = r#"
    int ch = int(thread_position_in_grid.x);
    int g = int(thread_position_in_grid.y);
    int T = ip[0];
    if (ch >= C) { return; }
    float b2v = b2[ch];
    float bscv = SCB ? bsc[ch] : 0.0f;
    if (WIN) {
        int TT = (T + 3) / 4;
        if (g >= TT) { return; }
        float m0 = r[(0 * TT + g) * C + ch], m1 = r[(1 * TT + g) * C + ch], m2 = r[(2 * TT + g) * C + ch];
        float m3 = r[(3 * TT + g) * C + ch], m4 = r[(4 * TT + g) * C + ch], m5 = r[(5 * TT + g) * C + ch];
        float r0 = m0 + m1 + m2 + m3 + m4;
        float r1 = m1 - m2 + 2.0f * (m3 - m4);
        float r2 = m1 + m2 + 4.0f * (m3 + m4);
        float r3 = m1 - m2 + 8.0f * (m3 - m4) + m5;
        float rvs[4] = { r0, r1, r2, r3 };
        int t0 = 4 * g;
        for (int k = 0; k < 4; ++k) {
            int t = t0 + k;
            if (t >= T) { break; }
            int ts = UPS ? (t >> 1) : t;
            float sv = scx[ts * C + ch];
            if (SCB) { sv = sv + bscv; }
            y[t * C + ch] = ((rvs[k] + b2v) + sv) * 0.707106781186547524f;
        }
        return;
    }
    if (g >= T) { return; }
    int ts = UPS ? (g >> 1) : g;
    float rv = r[g * C + ch] + b2v;
    float sv = scx[ts * C + ch];
    if (SCB) { sv = sv + bscv; }
    y[g * C + ch] = (rv + sv) * 0.707106781186547524f;
"#;

fn opts() -> MetalKernelOptions {
    MetalKernelOptions { header: WINO_HEADER.to_string(), ensure_row_contiguous: true, atomic_outputs: false }
}

pub struct AdainKernels {
    act: MetalKernel,
    combine: MetalKernel,
    wino_out: MetalKernel,
    /// Pre-evaluated 1-element f32 zero used as dummy input for optional kernel args.
    zero: Array,
}

/// Winograd F(4, 3) form of a k = 3, padding 1, stride 1 `Conv1d` (weights `[out, 3, in]`):
/// `U [6, in, out] = G w` (Lavin & Gray's interpolation points 0, +-1, +-2, inf). A conv becomes
/// `adain_act(.., wino)` (input transform `B^T d` fused) -> 6 batched GEMMs `V U` -> output
/// transform `A^T m` (`wino_out`, or fused into `combine`): 1.5 instead of 3 multiply-adds per
/// channel pair and output sample.
pub fn winograd_weights(w: &Array) -> Result<Array> {
    let sh = w.shape().to_vec();
    anyhow::ensure!(sh.len() == 3 && sh[1] == 3, "winograd_weights: expected [out, 3, in], got {sh:?}");
    let (o, ci) = (sh[0], sh[2]);
    #[rustfmt::skip]
    let g: [f32; 18] = [
        0.25, 0.0, 0.0,
        -1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0,
        -1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0,
        1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0,
        1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0,
        0.0, 0.0, 1.0,
    ];
    let wr = w.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 2, 0])?.reshape(&[3, ci * o])?;
    let u = mlx_rs::ops::matmul(&Array::from_slice(&g, &[6, 3]), &wr)?.reshape(&[6, ci, o])?;
    u.eval()?;
    Ok(u)
}

/// Depthwise 2x upsampler taps (`DepthwiseUp2`), each `[C]`.
pub struct PoolTaps<'a> {
    pub w0: &'a Array,
    pub w1: &'a Array,
    pub w2: &'a Array,
    pub b: &'a Array,
}

impl AdainKernels {
    pub fn new() -> Result<Self> {
        let zero = Array::zeros::<f32>(&[1])?;
        zero.eval()?;
        zero.eval()?;
        Ok(Self {
            act: MetalKernel::new("kokoro_adain_act", &["x", "h", "pw0", "pw1", "pw2", "pb"], &["y"], ADAIN_ACT_SRC, opts())?,
            combine: MetalKernel::new("kokoro_resblk_combine", &["r", "b2", "scx", "bsc", "ip"], &["y"], COMBINE_SRC, opts())?,
            wino_out: MetalKernel::new("kokoro_wino_out", &["m", "ip"], &["y"], WINO_OUT_SRC, opts())?,
            zero,
        })
    }

    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.zero);
    }

    /// Winograd output transform: `m [6, TT, C]` -> `[1, t, C]` (`TT = ceil(t / 4)`).
    pub fn wino_out(&self, m: &Array, t: i32) -> Result<Array> {
        ensure!(t >= 1 && m.ndim() == 3 && m.dtype() == Dtype::Float32, "wino_out: expected [6, ceil(t / 4), C] f32 with t >= 1, got {:?} {:?} (t = {t})", m.shape(), m.dtype());
        let c = m.shape()[2];
        let tt = (t + 3) / 4;
        ensure!(c >= 1 && m.shape()[0] == 6 && m.shape()[1] == tt, "wino_out: bad shape {:?} for t = {t}", m.shape());
        ensure!((t as i64) * (c as i64) < i32::MAX as i64, "wino_out: too long for 32-bit indexing");
        let ip = Array::from_slice(&[t, 0], &[2]);
        // SAFETY: one thread per (ch < C, j < TT) (guarded; C = m's last dim, TT = m's dim 1);
        // reads m[a, j, ch] for a < 6 and writes y[4*j + k, ch] only when 4*j + k < t.
        let out = unsafe {
            self.wino_out.apply(
                &[m, &ip],
                &[MetalKernelOutput { shape: vec![1, t, c], dtype: Dtype::Float32 }],
                (c, tt, 1),
                (c.min(256), 1, 1),
                MetalKernelApplyOptions { template_args: vec![("C".into(), TemplateArg::Int(c))], ..Default::default() },
            )?
        };
        out.into_iter().next().context("wino_out output")
    }

    /// `LeakyReLU(AdaIN(x; h), slope)` (then `pool` if given). `x`: `[1, T, C]`, `h`: `[2C]`
    /// (gamma then beta). `slope_milli`: slope x 1000 (200 = 0.2). The output has `cp >= C`
    /// channels, the extra ones zero (for a conv whose input channels are padded to a multiple
    /// of 16, which MLX runs ~1.3-4x faster here); `cp` must not exceed C rounded up to 32.
    pub fn adain_act(&self, x: &Array, h: &Array, slope_milli: i32, pool: Option<PoolTaps>, cp: i32) -> Result<Array> {
        self.adain_act_wino(x, h, slope_milli, pool, cp, false)
    }

    /// `adain_act`; with `wino` the output is the Winograd F(4, 3) input transform of the result
    /// for a k = 3, padding 1 conv: `[6, ceil(rows / 4), cp]` (see `winograd_weights`).
    pub fn adain_act_wino(&self, x: &Array, h: &Array, slope_milli: i32, pool: Option<PoolTaps>, cp: i32, wino: bool) -> Result<Array> {
        ensure!(x.ndim() == 3 && x.shape()[0] == 1 && x.shape()[1] >= 1 && x.shape()[2] >= 1 && x.dtype() == Dtype::Float32, "adain_act: x must be [1, T >= 1, C] f32, got {:?} {:?}", x.shape(), x.dtype());
        let (t, c) = (x.shape()[1], x.shape()[2]);
        ensure!(cp >= c && cp <= (c + 31) / 32 * 32, "adain_act: bad padded width {cp} for {c}");
        ensure!(h.shape() == [2 * c] && h.dtype() == Dtype::Float32, "adain_act: h must be [{}] f32, got {:?} {:?}", 2 * c, h.shape(), h.dtype());
        ensure!((0..1000).contains(&slope_milli), "adain_act: LeakyReLU slope x1000 must be in [0, 1000)");
        ensure!((t as i64) * 6 * (cp.max(c) as i64) < i32::MAX as i64, "adain_act: too long for 32-bit indexing");
        if let Some(p) = &pool {
            for (a, n) in [(p.w0, "w0"), (p.w1, "w1"), (p.w2, "w2"), (p.b, "b")] {
                ensure!(a.size() == c as usize && a.dtype() == Dtype::Float32, "adain_act: pool {n} must have {c} f32 values, got {:?}", a.shape());
            }
        }
        let (w0, w1, w2, b) = match &pool {
            Some(p) => (p.w0, p.w1, p.w2, p.b),
            None => (&self.zero, &self.zero, &self.zero, &self.zero),
        };
        let tout = if pool.is_some() { 2 * t } else { t };
        let shape = if wino { vec![6, (tout + 3) / 4, cp] } else { vec![1, tout, cp] };
        let nb = (c + 31) / 32;
        // SAFETY: x [1, T, C], h [2C], pool taps C values, all f32 (checked above).
        // Threadgroup per 32-channel block (32 * nb >= cp); reads x[t, ch] for t < T,
        // ch < C (guarded; the WINO branch reads only rows u in [0, tout), i.e. t = u or u / 2
        // and t + 1 < T), h[ch], h[C + ch], pool taps [ch] only when POOL. Writes, for every
        // ch < CP exactly once per row (zeros for ch >= C): y[t, ch] for t < tout, or with WINO
        // y[a * TT + j, ch] for a < 6, j < TT = ceil(tout / 4) -- the 6 * TT rows of `shape`.
        let out = unsafe {
            self.act.apply(
                &[x, h, w0, w1, w2, b],
                &[MetalKernelOutput { shape, dtype: Dtype::Float32 }],
                (32 * nb, 32, 1),
                (32, 32, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("C".into(), TemplateArg::Int(c)),
                        ("CP".into(), TemplateArg::Int(cp)),
                        ("LKS".into(), TemplateArg::Int(slope_milli)),
                        ("POOL".into(), TemplateArg::Bool(pool.is_some())),
                        ("WINO".into(), TemplateArg::Bool(wino)),
                    ],
                    ..Default::default()
                },
            )?
        };
        out.into_iter().next().context("adain_act output")
    }

    /// `((r + b2) + sc (+ bsc)) * rsqrt(2)`; `sc` has `T` rows, or `T / 2` if `ups` (nearest 2x).
    pub fn combine(&self, r: &Array, b2: &Array, sc: &Array, bsc: Option<&Array>, ups: bool) -> Result<Array> {
        self.combine_wino(r, b2, sc, bsc, ups, None)
    }

    /// `combine` with `r` given as Winograd planes `[6, ceil(t / 4), C]` when `wino_t = Some(t)`.
    pub fn combine_wino(&self, r: &Array, b2: &Array, sc: &Array, bsc: Option<&Array>, ups: bool, wino_t: Option<i32>) -> Result<Array> {
        ensure!(r.ndim() == 3 && r.dtype() == Dtype::Float32, "combine: r must be rank 3 f32, got {:?} {:?}", r.shape(), r.dtype());
        let (t, c) = match wino_t {
            Some(t) => {
                ensure!(t >= 1 && r.shape()[0] == 6 && r.shape()[1] == (t + 3) / 4, "combine: bad Winograd shape {:?}", r.shape());
                (t, r.shape()[2])
            }
            None => {
                ensure!(r.shape()[0] == 1 && r.shape()[1] >= 1, "combine: r must be [1, T >= 1, C], got {:?}", r.shape());
                (r.shape()[1], r.shape()[2])
            }
        };
        ensure!(c >= 1 && (t as i64) * (c as i64) < i32::MAX as i64, "combine: bad size {t} x {c}");
        ensure!(sc.ndim() == 3 && sc.shape()[0] == 1 && sc.dtype() == Dtype::Float32, "combine: shortcut must be [1, T', C] f32, got {:?}", sc.shape());
        ensure!(sc.shape()[2] == c && sc.shape()[1] * if ups { 2 } else { 1 } == t, "combine: shapes {:?} {:?}", r.shape(), sc.shape());
        ensure!(b2.size() == c as usize && b2.dtype() == Dtype::Float32, "combine: bias must have {c} f32 values");
        if let Some(b) = bsc {
            ensure!(b.size() == c as usize && b.dtype() == Dtype::Float32, "combine: shortcut bias must have {c} f32 values");
        }
        let ip = Array::from_slice(&[t, 0], &[2]);
        let gy = if wino_t.is_some() { (t + 3) / 4 } else { t };
        // SAFETY: one thread per (ch < C, tile j < TT) when WIN, else per (ch < C, t < T)
        // (all guarded); reads r[.., ch], b2[ch], sc[t or t/2, ch] (in bounds by shape check),
        // bsc[ch] only when SCB; writes y[t, ch] for t < T.
        let out = unsafe {
            self.combine.apply(
                &[r, b2, sc, bsc.unwrap_or(&self.zero), &ip],
                &[MetalKernelOutput { shape: vec![1, t, c], dtype: Dtype::Float32 }],
                (c, gy, 1),
                (c.min(256), 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![("C".into(), TemplateArg::Int(c)), ("UPS".into(), TemplateArg::Bool(ups)), ("SCB".into(), TemplateArg::Bool(bsc.is_some())), ("WIN".into(), TemplateArg::Bool(wino_t.is_some()))],
                    ..Default::default()
                },
            )?
        };
        out.into_iter().next().context("combine output")
    }
}

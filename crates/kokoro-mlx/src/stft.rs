//! STFT / iSTFT for the iSTFTNet generator (upstream `TorchSTFT`: n_fft = win = 20, hop = 5,
//! periodic Hann window, `center=True` with reflect padding, onesided).
//!
//! Layouts are channels-last: spectra are `[1, frames, 11]`.
//!
//! **Forward** (`torch.stft` + `abs` + `angle`): a custom Metal kernel, one thread per frame, that
//! replays PyTorch's CPU FFT (pocketfft's real FFT, factors 5 then 4: `radf5` then `radf4`) with
//! the same operation order and the same fused multiply-adds clang emits for it on arm64. The
//! spectrum is therefore bit-identical to upstream's. This matters: the generator feeds the
//! *phase* of the harmonic source to a conv, and for bins whose imaginary part is rounding noise
//! (every bin of the first frame, which reflect padding makes symmetric, and occasional others)
//! `atan2` returns +pi or -pi depending on the sign of that noise. A different-but-equally-accurate
//! DFT (e.g. a matmul against a DFT basis) flips some of those, which is a 2*pi input error to
//! the noise conv. Magnitude uses `sqrt(re^2 + im^2)` (upstream: `hypot`; <= 1 ulp apart).
//!
//! **Inverse** (`torch.istft`): a `[frames, 20] x [20, 20]` matmul against the windowed
//! inverse-real-DFT basis (C2R: imaginary parts of DC and Nyquist ignored), overlap-add with four
//! shifted slices (20 = 4 x hop), division by the summed squared window, trim n_fft/2 per side.
//! Its output is not fed back through anything ill-conditioned, so f32 rounding differences from
//! pocketfft's C2R are harmless (relative error ~6e-7).
//!
//! The forward kernel is a port of pocketfft's `radf5` / `radf4` (as vendored by PyTorch):
//! Copyright (C) 2010-2018 Max-Planck-Society. All rights reserved. Redistributed under the
//! BSD-3-Clause licence; the conditions and disclaimer are reproduced in THIRD_PARTY.md.

use anyhow::{ensure, Context, Result};
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array, Dtype};

pub const N_FFT: usize = 20;
pub const HOP: usize = 5;
pub const N_BINS: usize = N_FFT / 2 + 1; // 11

/// `torch.hann_window(20, periodic=True, dtype=torch.float32)`, bit-exact (it is not
/// bit-symmetric, so it is tabulated rather than recomputed).
const HANN20: [f32; N_FFT] = [
    0.0,
    0.024471759796142578,
    0.09549152851104736,
    0.20610737800598145,
    0.34549152851104736,
    0.5,
    0.6545085310935974,
    0.7938926219940186,
    0.9045085310935974,
    0.9755282998085022,
    1.0,
    0.9755282402038574,
    0.9045084714889526,
    0.793892502784729,
    0.6545085906982422,
    0.5,
    0.3454914391040802,
    0.2061072587966919,
    0.09549140930175781,
    0.024471759796142578,
];

/// pocketfft `rfftp<float>` forward for n = 20 (radf5 with ido=1, l1=4; then radf4 with ido=5,
/// l1=1), then `abs` / `angle`. `tw` holds the radf4 twiddles `WA(x, i)` (`[3 * 4]`).
const STFT_SRC: &str = r#"
    int t = int(thread_position_in_grid.x);
    int T = (sig_shape[1] - 20) / 5 + 1;
    if (t >= T) { return; }
    const float TR11 = 0.309016994374947424102293417182819f;
    const float TI11 = 0.951056516295153572116439333379382f;
    const float TR12 = -0.809016994374947424102293417182819f;
    const float TI12 = 0.587785252292473129168705954639073f;
    float x[20];
    for (int n = 0; n < 20; ++n) { x[n] = sig[5 * t + n] * win[n]; }
    // radf5: CC(0,k,c) = x[k + 4c], CH(0,b,k) = ch[b + 5k]
    float ch[20];
    for (int k = 0; k < 4; ++k) {
        float c0 = x[k], c1 = x[k + 4], c2 = x[k + 8], c3 = x[k + 12], c4 = x[k + 16];
        float cr2 = c4 + c1, ci5 = c4 - c1;
        float cr3 = c3 + c2, ci4 = c3 - c2;
        ch[5 * k + 0] = (c0 + cr2) + cr3;
        ch[5 * k + 1] = metal::fma(TR12, cr3, metal::fma(TR11, cr2, c0));
        ch[5 * k + 2] = metal::fma(TI11, ci5, TI12 * ci4);
        ch[5 * k + 3] = metal::fma(TR11, cr3, metal::fma(TR12, cr2, c0));
        ch[5 * k + 4] = metal::fma(TI12, ci5, -(TI11 * ci4));
    }
    // radf4: CC(a,0,c) = ch[a + 5c], CH(a,b,0) = o[a + 5b]
    float o[20];
    {
        float tr1 = ch[15] + ch[5];  o[10] = ch[15] - ch[5];
        float tr2 = ch[0] + ch[10];  o[9] = ch[0] - ch[10];
        o[0] = tr2 + tr1;            o[19] = tr2 - tr1;
    }
    for (int q = 0; q < 2; ++q) {
        int i = 2 + 2 * q;
        int ic = 5 - i;
        // MULPM(a,b,c,d,e,f): a = c*e + d*f; b = c*f - d*e   (c = WA(x,i-2), d = WA(x,i-1))
        float cr[3], ci[3];
        for (int j = 0; j < 3; ++j) {
            float wr = tw[4 * j + 2 * q];
            float wi = tw[4 * j + 2 * q + 1];
            float er = ch[i - 1 + 5 * (j + 1)];
            float ei = ch[i + 5 * (j + 1)];
            cr[j] = metal::fma(wr, er, wi * ei);
            ci[j] = metal::fma(wr, ei, -(wi * er));
        }
        float tr1 = cr[2] + cr[0], tr4 = cr[2] - cr[0];
        float ti1 = ci[0] + ci[2], ti4 = ci[0] - ci[2];
        float tr2 = ch[i - 1] + cr[1], tr3 = ch[i - 1] - cr[1];
        float ti2 = ch[i] + ci[1], ti3 = ch[i] - ci[1];
        o[i - 1] = tr2 + tr1;       o[ic - 1 + 15] = tr2 - tr1;
        o[i] = ti1 + ti2;           o[ic + 15] = ti1 - ti2;
        o[i - 1 + 10] = tr3 + ti4;  o[ic - 1 + 5] = tr3 - ti4;
        o[i + 10] = tr4 + ti3;      o[ic + 5] = tr4 - ti3;
    }
    // halfcomplex o = [r0, r1, i1, ..., r9, i9, r10]
    device float* dst = out + t * OUT_C;
    for (int k = 0; k < 11; ++k) {
        float re = k == 0 ? o[0] : (k == 10 ? o[19] : o[2 * k - 1]);
        float im = (k == 0 || k == 10) ? 0.0f : o[2 * k];
        dst[k] = metal::precise::sqrt(re * re + im * im);
        dst[11 + k] = metal::precise::atan2(im, re);
    }
    for (int k = 22; k < OUT_C; ++k) { dst[k] = 0.0f; }
"#;

/// Fused tail of the generator (fast path): `conv_post` logits `[1, T, ld]` (columns 0..11 log
/// magnitude, 11..22 phase argument) -> `exp` / `sin` -> iSTFT. Each threadgroup of 128 threads
/// computes the 131 contributing frames ONCE into threadgroup memory (`131 * 20` floats = 10.5 KB),
/// cutting transcendentals and 20-term dot products by ~4x while keeping bit-identical sum order
/// (q = 0..3) and window-envelope division.
const ISTFT_SRC: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    int j0 = int(threadgroup_position_in_grid.x) * 128 + 2; // hop block of untrimmed signal (trim = 10 = 2 hops)
    int T = x_shape[1]; int LD = x_shape[2];
    int out_len = 5 * (T - 1);
    threadgroup float fr_tg[131 * 20];
    for (int idx = int(tid); idx < 131; idx += 128) {
        int t = j0 - 3 + idx;
        threadgroup float* dst = fr_tg + idx * 20;
        if (t < 0 || t >= T) {
            for (int u = 0; u < 20; ++u) { dst[u] = 0.0f; }
        } else {
            float X[20];
            for (int k = 0; k < 11; ++k) {
                float mag = metal::precise::exp(x[t * LD + k]);
                float ph = metal::precise::sin(x[t * LD + 11 + k]);
                X[k] = mag * metal::precise::cos(ph);
                if (k >= 1 && k <= 9) { X[10 + k] = mag * metal::precise::sin(ph); }
            }
            for (int u = 0; u < 20; ++u) {
                float acc = 0.0f;
                for (int k = 0; k < 20; ++k) { acc = metal::fma(X[k], inv[k * 20 + u], acc); }
                dst[u] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int j = j0 + int(tid);
    if (5 * (j - 2) >= out_len) { return; }
    for (int p = 0; p < 5; ++p) {
        int n = 5 * (j - 2) + p;
        if (n >= out_len) { break; }
        float y = fr_tg[(tid + 3) * 20 + p];
        for (int q = 1; q < 4; ++q) { y = y + fr_tg[(tid + 3 - q) * 20 + 5 * q + p]; }
        float env = 0.0f;
        for (int q = 3; q >= 0; --q) {
            int t = j - q;
            if (t >= 0 && t < T) { float w = win[5 * q + p]; env += w * w; }
        }
        audio[n] = y / env;
    }
"#;

pub struct Stft {
    win: Array,
    tw: Array,
    kernel: MetalKernel,
    istft: MetalKernel,
    /// `[20, 20]`: inverse basis; rows 0..11 take Re X_k (k = 0..=10), rows 11..20 take Im X_k
    /// (k = 1..=9); columns are the windowed time samples.
    inv: Array,
}

impl Stft {
    pub fn new() -> Result<Self> {
        let n = N_FFT as f64;
        let mut inv = vec![0f32; N_FFT * N_FFT];
        for t in 0..N_FFT {
            let w = HANN20[t] as f64;
            for k in 0..N_BINS {
                let ang = 2.0 * std::f64::consts::PI * ((k * t) % N_FFT) as f64 / n;
                // x[t] = (1/N) sum_k c_k (Re X_k cos - Im X_k sin), then windowed
                let c = if k == 0 || k == N_BINS - 1 { 1.0 } else { 2.0 };
                inv[k * N_FFT + t] = (w * c * ang.cos() / n) as f32;
                if k >= 1 && k <= N_BINS - 2 {
                    inv[(N_BINS + k - 1) * N_FFT + t] = (-w * c * ang.sin() / n) as f32;
                }
            }
        }
        // radf4 twiddles WA(x, i) for x = 0..3 (j = x + 1), i = 0..4: e^{2 pi i * j * (i/2 + 1) / 20}
        let mut tw = vec![0f32; 12];
        for x in 0..3 {
            for i in 0..4 {
                let m = ((x + 1) * (i / 2 + 1)) % N_FFT;
                let ang = 2.0 * std::f64::consts::PI * m as f64 / n;
                tw[4 * x + i] = if i % 2 == 0 { ang.cos() as f32 } else { ang.sin() as f32 };
            }
        }
        let inv = Array::from_slice(&inv, &[N_FFT as i32, N_FFT as i32]);
        let win = Array::from_slice(&HANN20, &[N_FFT as i32]);
        let tw = Array::from_slice(&tw, &[12]);
        for a in [&inv, &win, &tw] {
            a.eval()?;
        }
        let kernel = MetalKernel::new(
            "kokoro_stft20_pocketfft",
            &["sig", "win", "tw"],
            &["out"],
            STFT_SRC,
            MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false },
        )?;
        let istft = MetalKernel::new(
            "kokoro_istft20_fused",
            &["x", "inv", "win"],
            &["audio"],
            ISTFT_SRC,
            MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false },
        )?;
        Ok(Self { win, tw, kernel, istft, inv })
    }

    /// Number of STFT frames for a signal of `len` samples (center=True).
    pub fn n_frames(len: usize) -> usize {
        len / HOP + 1
    }

    /// `torch.stft(x, 20, 5, 20, hann, center=True, reflect)` -> `cat([abs, angle], channels)`.
    /// `padded`: the signal already reflect-padded by n_fft/2 on each side, `[1, L + 20]`.
    /// Returns `[1, frames, 22]` (11 magnitudes then 11 phases).
    pub fn transform_padded(&self, padded: &Array) -> Result<Array> {
        self.transform_padded_cols(padded, 2 * N_BINS as i32)
    }

    /// Same as `transform_padded`, emitting `out_c >= 22` channels with zero padding in `22..out_c`
    /// (avoids a separate `ops::pad` copy before channel-32 noise convolutions).
    pub fn transform_padded_cols(&self, padded: &Array, out_c: i32) -> Result<Array> {
        let plen = padded.shape()[1] as usize;
        ensure!(out_c >= 2 * N_BINS as i32, "stft: out_c {out_c} < 22");
        ensure!(padded.ndim() == 2 && padded.shape()[0] == 1 && plen >= N_FFT && padded.dtype() == Dtype::Float32, "stft: expected [1, L >= 20] f32, got {:?} {:?}", padded.shape(), padded.dtype());
        let frames = ((plen - N_FFT) / HOP + 1) as i32;
        // SAFETY: thread t < frames reads sig[5t .. 5t+20) (in bounds: 5(frames-1)+20 <= plen),
        // win[0..20), tw[0..12) and writes out[t*out_c .. t*out_c+out_c).
        let out = unsafe {
            self.kernel.apply(
                &[padded, &self.win, &self.tw],
                &[MetalKernelOutput { shape: vec![1, frames, out_c], dtype: Dtype::Float32 }],
                (frames, 1, 1),
                (256, 1, 1),
                MetalKernelApplyOptions { template_args: vec![("OUT_C".into(), TemplateArg::Int(out_c))], ..Default::default() },
            )?
        }
        .pop()
        .context("stft kernel output")?;
        Ok(out)
    }

    /// Reflect-pad `[1, L]` by n_fft/2 on each side (`torch.stft(center=True, pad_mode='reflect')`).
    pub fn reflect_pad(x: &Array) -> Result<Array> {
        let l = x.shape()[1];
        let p = (N_FFT / 2) as i32;
        ensure!(l > p, "signal too short for reflect padding");
        let left: Vec<i32> = (1..=p).rev().collect();
        let right: Vec<i32> = (l - 1 - p..l - 1).rev().collect();
        let li = Array::from_slice(&left, &[p]);
        let ri = Array::from_slice(&right, &[p]);
        Ok(ops::concatenate(&[x.take_axis(&li, 1)?, x.clone(), x.take_axis(&ri, 1)?], 1)?)
    }

    /// `torch.stft` + abs/angle on an unpadded `[1, L]` signal: `(magnitude, phase)`, each `[1, T, 11]`.
    pub fn transform(&self, x: &Array) -> Result<(Array, Array)> {
        let har = self.transform_padded(&Self::reflect_pad(x)?)?;
        Ok((har.index((.., .., 0..N_BINS as i32)), har.index((.., .., N_BINS as i32..))))
    }

    /// `torch.istft(mag * exp(i * phase), 20, 5, 20, hann, center=True)`.
    /// `mag`, `phase`: `[1, T, 11]`. Returns `[1, 5 * (T - 1)]`.
    pub fn inverse(&self, mag: &Array, phase: &Array) -> Result<Array> {
        let t = mag.shape()[1];
        let re = mag.multiply(phase.cos()?)?;
        let im = mag.multiply(phase.sin()?)?;
        let im_mid = im.index((.., .., 1..(N_BINS as i32 - 1)));
        let x = ops::concatenate(&[&re, &im_mid], 2)?.reshape(&[t, N_FFT as i32])?;
        let frames = ops::matmul(&x, &self.inv)?.reshape(&[t, 4, HOP as i32])?; // windowed frames
        // overlap-add: output block j = sum_q frames[j - q, q]
        let mut y: Option<Array> = None;
        for q in 0..4i32 {
            let part = frames.index((.., q, ..));
            let padded = ops::pad(&part, &[(q, 3 - q), (0, 0)], None, None)?;
            y = Some(match y {
                None => padded,
                Some(acc) => acc.add(&padded)?,
            });
        }
        let y = y.unwrap().reshape(&[1, (t + 3) * HOP as i32])?;
        let out_len = (t - 1) * HOP as i32;
        let start = (N_FFT / 2) as i32;
        let y = y.index((.., start..start + out_len));
        let env = Array::from_slice(&window_envelope(t as usize), &[1, out_len]);
        Ok(y.divide(&env)?)
    }
}

impl Stft {
    /// `inverse(exp(x[.., 0..11]), sin(x[.., 11..22]))` in one kernel. `x`: `[1, T, ld]` with
    /// `ld >= 22` (extra columns ignored). Returns `[1, 5 * (T - 1)]`.
    pub fn inverse_from_logits(&self, x: &Array) -> Result<Array> {
        ensure!(x.ndim() == 3 && x.shape()[0] == 1 && x.dtype() == Dtype::Float32, "istft: expected [1, T, ld] f32, got {:?} {:?}", x.shape(), x.dtype());
        let (t, ld) = (x.shape()[1], x.shape()[2]);
        ensure!(ld >= 22 && t >= 2 && (t as i64) * (ld as i64) < i32::MAX as i64, "istft: bad input {:?}", x.shape());
        let out_len = 5 * (t - 1);
        let blocks = (out_len + 4) / 5;
        let tg = 128i32;
        let grid_x = ((blocks + tg - 1) / tg) * tg;
        // SAFETY: every threadgroup has `tg = 128` threads (none skips the barrier); frames
        // `t in [0, T)` are guarded before reading `x[t * LD + 0..22)` (LD >= 22 checked above),
        // `inv[0..400)`, `win[0..20)`, and `audio[n]` is written only for `n < out_len`.
        let out = unsafe {
            self.istft.apply(
                &[x, &self.inv, &self.win],
                &[MetalKernelOutput { shape: vec![1, out_len], dtype: Dtype::Float32 }],
                (grid_x, 1, 1),
                (tg, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        out.into_iter().next().context("istft output")
    }
}

/// Sum of squared windows at each output sample of the trimmed istft (`window_envelop[10:-10]`).
fn window_envelope(frames: usize) -> Vec<f32> {
    let full = N_FFT + HOP * (frames - 1);
    let mut env = vec![0f32; full];
    for f in 0..frames {
        for (n, w) in HANN20.iter().enumerate() {
            env[f * HOP + n] += w * w;
        }
    }
    env[N_FFT / 2..full - N_FFT / 2].to_vec()
}

impl Stft {
    /// Every stored array (see `docs/THREADING.md`).
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        for a in [&self.win, &self.tw, &self.inv] {
            f(a);
        }
    }
}

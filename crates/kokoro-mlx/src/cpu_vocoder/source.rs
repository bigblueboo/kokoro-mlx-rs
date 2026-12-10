//! Host (CPU) ports of the generator's harmonic source, its STFT and the output iSTFT: the same
//! operation sequences as the Metal kernels in `istftnet.rs` (`PHASE_LO_SRC`, `SOURCE_SRC`) and
//! `stft.rs` (`STFT_SRC`, `ISTFT_SRC`), which in turn replay PyTorch's CPU kernels. Every `fma`
//! there is a `mul_add` here, every other operation is one IEEE f32 operation, so the harmonic
//! source is bit-identical to the GPU's (and to upstream's single-threaded CPU result).
//!
//! The SLEEF 3.9 `sinf_u35` / `tanhf_u10` ports below (and `SLEEF_REMPITABSP` in `istftnet.rs`):
//! Copyright Naoki Shibata and contributors 2010 - 2024, Boost Software License 1.0 (text in
//! THIRD_PARTY.md). The STFT is a port of pocketfft's `radf5` / `radf4` (as vendored by PyTorch):
//! Copyright (C) 2010-2018 Max-Planck-Society, BSD-3-Clause (THIRD_PARTY.md).

use super::tables::{HANN20, SLEEF_REMPITABSP};
use crate::istftnet::{HARMONICS, UPSAMPLE_SCALE};
use crate::stft::{HOP, N_BINS, N_FFT};

#[derive(Clone, Copy)]
struct Df {
    x: f32,
    y: f32,
}

#[inline(always)]
fn mk(x: f32, y: f32) -> Df {
    Df { x, y }
}
#[inline(always)]
fn mulsign(x: f32, y: f32) -> f32 {
    f32::from_bits(x.to_bits() ^ (y.to_bits() & 0x8000_0000))
}
#[inline(always)]
fn mul_ff(x: f32, y: f32) -> Df {
    let s = x * y;
    mk(s, x.mul_add(y, -s))
}
#[inline(always)]
fn mul_df_f(x: Df, y: f32) -> Df {
    let s = x.x * y;
    mk(s, x.y.mul_add(y, x.x.mul_add(y, -s)))
}
#[inline(always)]
fn mul_df_df(x: Df, y: Df) -> Df {
    let s = x.x * y.x;
    mk(s, x.x.mul_add(y.y, x.y.mul_add(y.x, x.x.mul_add(y.x, -s))))
}
#[inline(always)]
fn squ(x: Df) -> Df {
    let s = x.x * x.x;
    let xx = x.x + x.x;
    mk(s, xx.mul_add(x.y, x.x.mul_add(x.x, -s)))
}
#[inline(always)]
fn normalize(t: Df) -> Df {
    let s = t.x + t.y;
    let a = t.x - s;
    mk(s, a + t.y)
}
#[inline(always)]
fn add2_df_df(x: Df, y: Df) -> Df {
    let s = x.x + y.x;
    let v = s - x.x;
    let a = s - v;
    let b = x.x - a;
    let c = y.x - v;
    let t = b + c;
    let d = x.y + y.y;
    mk(s, t + d)
}
#[inline(always)]
fn add2_df_f(x: Df, y: f32) -> Df {
    let s = x.x + y;
    let v = s - x.x;
    let a = s - v;
    let b = x.x - a;
    let c = y - v;
    let t = b + c;
    mk(s, t + x.y)
}
#[inline(always)]
fn add_f_df(x: f32, y: Df) -> Df {
    let s = x + y.x;
    let mut a = x - s;
    a += y.x;
    mk(s, a + y.y)
}
#[inline(always)]
fn add_df_df(x: Df, y: Df) -> Df {
    let s = x.x + y.x;
    let mut a = x.x - s;
    a += y.x;
    a += x.y;
    mk(s, a + y.y)
}
#[inline(always)]
fn rec_df(d: Df) -> Df {
    let s = 1.0 / d.x;
    let e = (-d.y).mul_add(s, (-d.x).mul_add(s, 1.0));
    mk(s, s * e)
}
#[inline(always)]
fn div_df(n: Df, d: Df) -> Df {
    let t = 1.0 / d.x;
    let s = n.x * t;
    let u = t.mul_add(n.x, -s);
    let v = (-d.y).mul_add(t, (-d.x).mul_add(t, 1.0));
    mk(s, s.mul_add(v, n.y.mul_add(t, u)))
}
#[inline(always)]
fn pow2i(q: i32) -> f32 {
    f32::from_bits(((q + 0x7f) << 23) as u32)
}
#[inline(always)]
fn ldexp2(d: f32, e: i32) -> f32 {
    let a = d * pow2i(e >> 1);
    a * pow2i(e - (e >> 1))
}

/// `rempisubf`: returns (x - rint(4x)/4, trunc(rint(4x) - 4 rint(x))).
#[inline(always)]
fn rempisub(x: f32) -> (f32, i32) {
    let y = (x * 4.0).round_ties_even();
    let rx = x.round_ties_even() * 4.0;
    let vi = (y - rx).trunc() as i32;
    let y4 = y * 0.25;
    (x - y4, vi)
}

/// `rempif` (Payne-Hanek reduction for |x| >= 39000).
fn rempif(a: f32) -> (Df, i32) {
    let tab = &SLEEF_REMPITABSP;
    let mut ex = ((a.to_bits() >> 23) & 0xff) as i32 - 0x7f;
    ex -= 25;
    let q = if ex > 90 - 25 { -64 } else { 0 };
    let a = f32::from_bits((a.to_bits() as i32).wrapping_add(q << 23) as u32);
    ex &= !(ex >> 31);
    ex <<= 2;
    let ex = ex as usize;
    let mut x = mul_ff(a, tab[ex]);
    let (fx, di) = rempisub(x.x);
    let mut q = di;
    x.x = fx;
    x = normalize(x);
    let y = mul_ff(a, tab[ex + 1]);
    x = add2_df_df(x, y);
    let (fx, di) = rempisub(x.x);
    q += di;
    x.x = fx;
    x = normalize(x);
    let y = mul_df_f(mk(tab[ex + 2], tab[ex + 3]), a);
    x = add2_df_df(x, y);
    x = normalize(x);
    x = mul_df_df(x, mk(std::f32::consts::PI * 2.0, -8.742_277_657_347_585_773_1e-8 * 2.0));
    if a.abs() < 0.7 {
        x = mk(a, 0.0);
    }
    (x, q)
}

/// SLEEF `sinf_u35` with the reduction path chosen by the caller (0: all |x| < 125 in the lane
/// group, 1: all < 39000, 2: otherwise).
fn sinf_u35(d0: f32, path: u32) -> f32 {
    let r = d0;
    let mut d = d0;
    let q: i32;
    match path {
        0 => {
            q = (d * 0.318_309_886_183_790_671_537_767_526_745_028_724).round_ties_even() as i32;
            let u = q as f32;
            d = u.mul_add(-3.141_479_492_187_5, d);
            d = u.mul_add(-0.000_113_159_418_106_079_101_56, d);
            d = u.mul_add(-1.984_187_258_941_005_893_6e-9, d);
        }
        1 => {
            q = (d * 0.318_309_886_183_790_671_537_767_526_745_028_724).round_ties_even() as i32;
            let u = q as f32;
            d = u.mul_add(-3.140_625, d);
            d = u.mul_add(-0.000_967_025_756_835_937_5, d);
            d = u.mul_add(-6.277_114_152_908_325_195_3e-7, d);
            d = u.mul_add(-1.215_420_125_655_342_076_2e-10, d);
        }
        _ => {
            let (mut df, qi) = rempif(d);
            let mut qq = qi & 3;
            qq = qq + qq + if df.x > 0.0 { 2 } else { 1 };
            q = qq >> 2;
            let o = (qi & 1) == 1;
            let x = mk(mulsign(std::f32::consts::PI * -0.5, df.x), mulsign(-8.742_277_657_347_585_773_1e-8 * -0.5, df.x));
            let x = add2_df_df(df, x);
            if o {
                df = x;
            }
            d = df.x + df.y;
            if r.is_infinite() || r.is_nan() {
                d = f32::from_bits(0xffff_ffff);
            }
        }
    }
    let s = d * d;
    if (q & 1) == 1 {
        d = -d;
    }
    let mut u = 2.608_315_980_978_659_354_150_3e-6f32;
    u = u.mul_add(s, -0.000_198_106_907_191_686_332_225_8);
    u = u.mul_add(s, 0.008_333_078_585_565_090_179_443_36);
    u = u.mul_add(s, -0.166_666_597_127_914_428_710_938);
    let ud = u * d;
    let sud = s * ud;
    let mut u = sud + d;
    if r == 0.0 && r.is_sign_negative() {
        u = r;
    }
    u
}

fn expk2f(d: Df) -> Df {
    let mut u = d.x + d.y;
    u *= 1.442_695_040_888_963_407_359_924_681_001_892_137_426_645_954_152_985_934_135_449_406_931;
    let q = u.round_ties_even() as i32;
    let fq = q as f32;
    let p1 = fq * -0.693_145_751_953_125;
    let mut s = add2_df_f(d, p1);
    let p2 = fq * -1.428_606_765_330_187_045e-6;
    s = add2_df_f(s, p2);
    let mut u = 0.198_096_022_4e-3f32;
    u = u.mul_add(s.x, 0.139_425_648_4e-2);
    u = u.mul_add(s.x, 0.833_345_670_3e-2);
    u = u.mul_add(s.x, 0.416_663_736_1e-1);
    let mut t = add2_df_f(mul_df_f(s, u), 0.166_666_659_414_234_244_790_680_580_464);
    t = add2_df_f(mul_df_df(s, t), 0.5);
    t = add2_df_df(s, mul_df_df(squ(s), t));
    t = add_f_df(1.0, t);
    t.x = ldexp2(t.x, q);
    t.y = ldexp2(t.y, q);
    if d.x < -104.0 {
        t = mk(0.0, 0.0);
    }
    t
}

/// SLEEF `tanhf_u10`.
fn tanhf_u10(x: f32) -> f32 {
    let y = x.abs();
    let mut d = expk2f(mk(y, 0.0));
    let e = rec_df(d);
    d = div_df(add_df_df(d, mk(-e.x, -e.y)), add_df_df(d, e));
    let mut y = d.x + d.y;
    if x.abs() > 8.664_339_742 || y.is_nan() {
        y = 1.0;
    }
    y = mulsign(y, x);
    if x.is_nan() {
        y = f32::from_bits(0xffff_ffff);
    }
    y
}

/// Index of the `nn.Upsample(scale_factor=300, mode='nearest')` source sample.
#[inline(always)]
fn nearest_src(i: usize, sc: f32, n_in: usize) -> usize {
    ((i as f32 * sc).floor() as usize).min(n_in - 1)
}

#[inline(always)]
fn rad_at(f0: &[f32], i: usize, h: usize, sc_near: f32, rand_ini: &[f32]) -> f32 {
    let fv = f0[nearest_src(i, sc_near, f0.len())];
    let fnv = fv * (h + 1) as f32;
    let mut r = fnv / 24000.0;
    r %= 1.0;
    if r != 0.0 && r < 0.0 {
        r += 1.0;
    }
    if i == 0 && h != 0 {
        r += rand_ini[h];
    }
    r
}

/// `F.interpolate(mode='linear', align_corners=False)` source index / weights, as torch's CPU
/// kernel computes them.
#[inline(always)]
fn lin_src(dst: usize, scale: f32, n_in: usize) -> (usize, usize, f32, f32) {
    let mut src = scale.mul_add(dst as f32 + 0.5, -0.5);
    if src < 0.0 {
        src = 0.0;
    }
    let i0 = (src.floor() as usize).min(n_in - 1);
    let l1 = (src - i0 as f32).max(0.0).min(1.0);
    let i1 = i0 + usize::from(i0 < n_in - 1);
    (i0, i1, 1.0 - l1, l1)
}

/// Scale factors as `SourceModule::forward_padded` computes them (Python floats, then f32).
fn scales() -> (f32, f32, f32) {
    let sc = UPSAMPLE_SCALE as f64;
    ((1.0 / sc) as f32, (1.0 / (1.0 / sc)) as f32, (1.0 / sc) as f32)
}

/// Phase at the low (frame) rate, `[D][9]` (`PHASE_LO_SRC`). `f0`: `[D0]`; `rand_ini`: `[9]`.
pub(crate) fn phase_lo(f0: &[f32], rand_ini: &[f32]) -> Vec<f32> {
    let d0 = f0.len();
    let l = d0 * UPSAMPLE_SCALE;
    let d = d0;
    let (sc_near, sc_down, _) = scales();
    let mut out = vec![0f32; d * HARMONICS];
    for h in 0..HARMONICS {
        let mut acc: i64 = 0;
        for dd in 0..d {
            let (i0, i1, l0, l1) = lin_src(dd, sc_down, l);
            let r0 = rad_at(f0, i0, h, sc_near, rand_ini);
            let r1 = rad_at(f0, i1, h, sc_near, rand_ini);
            let v = l0.mul_add(r0, l1 * r1);
            acc += (v * 281_474_976_710_656.0) as i64;
            let cs = acc as f32 * 3.552_713_678_800_501e-15;
            out[dd * HARMONICS + h] = ((cs * 2.0) * std::f32::consts::PI) * 300.0;
        }
    }
    out
}

/// Harmonic source samples `[g0 * 4, g1 * 4)` (`SOURCE_SRC`, groups of 4), written to
/// `out[i - 4 g0]`. `noise`: `[L][9]`. Returns nothing; the caller reflect-pads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn source_range(f0: &[f32], phase: &[f32], noise: &[f32], lin_w: &[f32], lin_b: f32, g0: usize, g1: usize, out: &mut [f32]) {
    let d0 = f0.len();
    let d = d0;
    let (sc_near, _, sc_up) = scales();
    for g in g0..g1 {
        let mut uv = [0f32; 4];
        let mut amp = [0f32; 4];
        let mut lw = [(0usize, 0usize, 0f32, 0f32); 4];
        for k in 0..4 {
            let i = 4 * g + k;
            let fv = f0[nearest_src(i, sc_near, d0)];
            uv[k] = if fv > 10.0 { 1.0 } else { 0.0 };
            amp[k] = if uv[k] > 0.0 { 0.003 } else { 0.1f32 / 3.0 };
            lw[k] = lin_src(i, sc_up, d);
        }
        let mut acc = [0f32; 4];
        for h in 0..HARMONICS {
            let mut ph = [0f32; 4];
            let mut mx = 0f32;
            for k in 0..4 {
                let (i0, i1, l0, l1) = lw[k];
                ph[k] = l0.mul_add(phase[i0 * HARMONICS + h], l1 * phase[i1 * HARMONICS + h]);
                mx = mx.max(ph[k].abs());
            }
            let path = if mx < 125.0 {
                0
            } else if mx < 39000.0 {
                1
            } else {
                2
            };
            for k in 0..4 {
                let i = 4 * g + k;
                let mut sw = sinf_u35(ph[k], path) * 0.1;
                let nz = amp[k] * noise[i * HARMONICS + h];
                sw *= uv[k];
                sw += nz;
                let p = lin_w[h] * sw;
                acc[k] = if h == 0 { p } else { lin_w[h].mul_add(sw, acc[k]) };
            }
        }
        for k in 0..4 {
            out[4 * (g - g0) + k] = tanhf_u10(acc[k] + lin_b);
        }
    }
}

/// radf4 twiddles `WA(x, i)` (as `Stft::new`).
fn twiddles() -> [f32; 12] {
    let n = N_FFT as f64;
    let mut tw = [0f32; 12];
    for x in 0..3 {
        for i in 0..4 {
            let m = ((x + 1) * (i / 2 + 1)) % N_FFT;
            let ang = 2.0 * std::f64::consts::PI * m as f64 / n;
            tw[4 * x + i] = if i % 2 == 0 { ang.cos() as f32 } else { ang.sin() as f32 };
        }
    }
    tw
}

/// STFT of the reflect-padded signal `sig` for frames `[f0, f1)`, written to `out[(t - f0) * 22..]`
/// as 11 magnitudes then 11 phases (`STFT_SRC`).
pub(crate) fn stft_range(sig: &[f32], f0: usize, f1: usize, out: &mut [f32]) {
    const TR11: f32 = 0.309_016_994_374_947_424_102_293_417_182_819;
    const TI11: f32 = 0.951_056_516_295_153_572_116_439_333_379_382;
    const TR12: f32 = -0.809_016_994_374_947_424_102_293_417_182_819;
    const TI12: f32 = 0.587_785_252_292_473_129_168_705_954_639_073;
    let tw = twiddles();
    for t in f0..f1 {
        let mut x = [0f32; 20];
        for n in 0..20 {
            x[n] = sig[5 * t + n] * HANN20[n];
        }
        let mut ch = [0f32; 20];
        for k in 0..4 {
            let (c0, c1, c2, c3, c4) = (x[k], x[k + 4], x[k + 8], x[k + 12], x[k + 16]);
            let (cr2, ci5) = (c4 + c1, c4 - c1);
            let (cr3, ci4) = (c3 + c2, c3 - c2);
            ch[5 * k] = (c0 + cr2) + cr3;
            ch[5 * k + 1] = TR12.mul_add(cr3, TR11.mul_add(cr2, c0));
            ch[5 * k + 2] = TI11.mul_add(ci5, TI12 * ci4);
            ch[5 * k + 3] = TR11.mul_add(cr3, TR12.mul_add(cr2, c0));
            ch[5 * k + 4] = TI12.mul_add(ci5, -(TI11 * ci4));
        }
        let mut o = [0f32; 20];
        {
            let tr1 = ch[15] + ch[5];
            o[10] = ch[15] - ch[5];
            let tr2 = ch[0] + ch[10];
            o[9] = ch[0] - ch[10];
            o[0] = tr2 + tr1;
            o[19] = tr2 - tr1;
        }
        for q in 0..2 {
            let i = 2 + 2 * q;
            let ic = 5 - i;
            let (mut cr, mut ci) = ([0f32; 3], [0f32; 3]);
            for j in 0..3 {
                let wr = tw[4 * j + 2 * q];
                let wi = tw[4 * j + 2 * q + 1];
                let er = ch[i - 1 + 5 * (j + 1)];
                let ei = ch[i + 5 * (j + 1)];
                cr[j] = wr.mul_add(er, wi * ei);
                ci[j] = wr.mul_add(ei, -(wi * er));
            }
            let (tr1, tr4) = (cr[2] + cr[0], cr[2] - cr[0]);
            let (ti1, ti4) = (ci[0] + ci[2], ci[0] - ci[2]);
            let (tr2, tr3) = (ch[i - 1] + cr[1], ch[i - 1] - cr[1]);
            let (ti2, ti3) = (ch[i] + ci[1], ch[i] - ci[1]);
            o[i - 1] = tr2 + tr1;
            o[ic - 1 + 15] = tr2 - tr1;
            o[i] = ti1 + ti2;
            o[ic + 15] = ti1 - ti2;
            o[i - 1 + 10] = tr3 + ti4;
            o[ic - 1 + 5] = tr3 - ti4;
            o[i + 10] = tr4 + ti3;
            o[ic + 5] = tr4 - ti3;
        }
        let dst = &mut out[(t - f0) * 2 * N_BINS..(t - f0 + 1) * 2 * N_BINS];
        for k in 0..N_BINS {
            let re = if k == 0 {
                o[0]
            } else if k == 10 {
                o[19]
            } else {
                o[2 * k - 1]
            };
            let im = if k == 0 || k == 10 { 0.0 } else { o[2 * k] };
            dst[k] = (re * re + im * im).sqrt();
            dst[N_BINS + k] = im.atan2(re);
        }
    }
}

/// The windowed inverse real-DFT basis `[20][20]` (as `Stft::new`).
pub(crate) fn istft_basis() -> Vec<f32> {
    let n = N_FFT as f64;
    let mut inv = vec![0f32; N_FFT * N_FFT];
    for t in 0..N_FFT {
        let w = HANN20[t] as f64;
        for k in 0..N_BINS {
            let ang = 2.0 * std::f64::consts::PI * ((k * t) % N_FFT) as f64 / n;
            let c = if k == 0 || k == N_BINS - 1 { 1.0 } else { 2.0 };
            inv[k * N_FFT + t] = (w * c * ang.cos() / n) as f32;
            if (1..=N_BINS - 2).contains(&k) {
                inv[(N_BINS + k - 1) * N_FFT + t] = (-w * c * ang.sin() / n) as f32;
            }
        }
    }
    inv
}

/// Windowed frame `t` of the iSTFT from `conv_post` logits (`x [T][ld]`: 11 log magnitudes,
/// 11 phase arguments): `fr[j] = sum_k X_k inv[k][j]`, `j < 20` (`ISTFT_SRC`).
#[inline]
pub(crate) fn istft_frame(x: &[f32], inv: &[f32], fr: &mut [f32; 20]) {
    let mut xx = [0f32; 20];
    for k in 0..N_BINS {
        let mag = x[k].exp();
        let ph = x[N_BINS + k].sin();
        xx[k] = mag * ph.cos();
        if (1..=9).contains(&k) {
            xx[10 + k] = mag * ph.sin();
        }
    }
    for (j, f) in fr.iter_mut().enumerate() {
        let mut acc = 0f32;
        for k in 0..20 {
            acc = xx[k].mul_add(inv[k * 20 + j], acc);
        }
        *f = acc;
    }
}

/// Audio samples `[n0, n1)` of the iSTFT (`5 (T - 1)` samples) from the frames `fr [T][20]`.
pub(crate) fn istft_overlap(fr: &[f32], t: usize, n0: usize, n1: usize, out: &mut [f32]) {
    for n in n0..n1 {
        let j = n / HOP + 2;
        let p = n % HOP;
        let mut y = 0f32;
        let mut env = 0f32;
        for q in 0..4usize {
            let v = if j >= q && j - q < t { fr[(j - q) * 20 + 5 * q + p] } else { 0.0 };
            y = if q == 0 { v } else { y + v };
        }
        for q in (0..4usize).rev() {
            if j >= q && j - q < t {
                let w = HANN20[5 * q + p];
                env += w * w;
            }
        }
        out[n - n0] = y / env;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_and_tanh_match_libm_closely() {
        let mut worst = 0f64;
        for i in 0..200_000 {
            let x = -2.0e5 + i as f32 * 2.0;
            for path in [0, 1, 2] {
                if (path == 0 && x.abs() >= 125.0) || (path == 1 && x.abs() >= 39000.0) {
                    continue;
                }
                let e = (sinf_u35(x, path) as f64 - (x as f64).sin()).abs();
                worst = worst.max(e);
            }
        }
        assert!(worst < 4e-7, "sin worst {worst}");
        for i in 0..20000 {
            let x = -10.0 + i as f32 * 1e-3;
            assert!((tanhf_u10(x) as f64 - (x as f64).tanh()).abs() < 2e-7);
        }
    }
}

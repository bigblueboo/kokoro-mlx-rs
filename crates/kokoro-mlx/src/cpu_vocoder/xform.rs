//! NEON tile transforms of the SME conv path (round 4c): every function works on 4 channels at
//! once (one `float32x4_t` lane per channel), so the forward transform of a tile is a handful of
//! vector loads and arithmetic, and its result is written straight into the packed-A layout of
//! the SME mixing kernel (`sme::kernel_planes`).
//!
//! * `Fft32`: 32-point real DFT (overlap-save) as a 16-point complex FFT (radix 4 x 4) plus the
//!   real split. The 15 complex frequencies use Gauss's 3-multiplication product, so the
//!   forward transform emits, per complex frequency, the planes `Re + Im`, `Re`, `Im` (47 planes
//!   in all: DC, Nyquist, 15 x 3), and the inverse combines the three products
//!   `K1 = (Re + Im) Hr`, `K2 = Re (Hi - Hr)`, `K3 = Im (Hr + Hi)` as `Re = K1 - K3`,
//!   `Im = K1 + K2`. Constant per-frequency scales (`2 X_f`, `1 / n`) are folded into the mixing
//!   weights (`GenConv`).
//! * `Wino6` / `Wino4`: Winograd F(6, 3) / F(4, 3) for k = 3 (8 / 6 planes; the matrices of
//!   the GPU kernels, `fftconv.rs` `WFWD6_SRC` / `WINV6_SRC` and `conv.rs`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::arch::aarch64::*;

/// A tile transform of the SME conv path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Xf {
    /// 32-point real DFT, Gauss 3M mixing (47 planes)
    Fft32,
    /// Winograd F(6, 3) (8 planes, 6 outputs per tile)
    Wino6,
    /// Winograd F(4, 3) (6 planes, 4 outputs per tile)
    Wino4,
}

/// Largest plane count of any transform (scratch arrays).
pub(crate) const MAX_PLANES: usize = 47;
/// Largest tile input length.
pub(crate) const MAX_N: usize = 32;

impl Xf {
    /// Inputs per tile.
    pub(crate) fn n(self) -> usize {
        match self {
            Xf::Fft32 => 32,
            Xf::Wino6 => 8,
            Xf::Wino4 => 6,
        }
    }
    /// Planes (mixing GEMMs) per tile.
    pub(crate) fn planes(self) -> usize {
        match self {
            Xf::Fft32 => 47,
            Xf::Wino6 => 8,
            Xf::Wino4 => 6,
        }
    }
    /// Valid outputs per tile for a k-tap conv.
    pub(crate) fn m(self, k: usize) -> usize {
        match self {
            Xf::Fft32 => 32 - k + 1,
            Xf::Wino6 => 6,
            Xf::Wino4 => 4,
        }
    }

    /// The mixing weights `[planes][C_in][C_out]` (row-major per plane) for taps `[k][C][C]`
    /// (`taps[j][c][o]`, correlation: `out[u] = sum_j x[u - p1 + j] w_j`), in f64 then rounded
    /// once.
    pub(crate) fn mix_weights(self, taps: &[f32], k: usize, c: usize) -> Vec<f32> {
        let cc = c * c;
        assert_eq!(taps.len(), k * cc);
        let np = self.planes();
        let mut out = vec![0f32; np * cc];
        match self {
            Xf::Fft32 => {
                let n = 32usize;
                let ang = |f: usize, j: usize| 2.0 * std::f64::consts::PI * ((f * j) % n) as f64 / n as f64;
                let (mut gr, mut gi) = (vec![0f64; cc], vec![0f64; cc]);
                for f in 0..=n / 2 {
                    gr.fill(0.0);
                    gi.fill(0.0);
                    for j in 0..k {
                        let (co, si) = (ang(f, j).cos(), ang(f, j).sin());
                        let t = &taps[j * cc..(j + 1) * cc];
                        for i in 0..cc {
                            gr[i] += co * t[i] as f64;
                            gi[i] += si * t[i] as f64;
                        }
                    }
                    // forward planes: X_0, X_16 (scale 1), 2 X_f; inverse: Q_0 + (-1)^i Q_16 +
                    // 2 sum Re(Q_f e^{+i th}), so Q_0 = Y_0 / n, Q_16 = Y_16 / n, Q_f = Y_f / n
                    let mut put = |p: usize, v: &dyn Fn(usize) -> f64| out[p * cc..(p + 1) * cc].iter_mut().enumerate().for_each(|(i, d)| *d = v(i) as f32);
                    if f == 0 {
                        put(0, &|i| gr[i] / n as f64);
                    } else if f == n / 2 {
                        put(1, &|i| gr[i] / n as f64);
                    } else {
                        let s = 1.0 / (2.0 * n as f64);
                        let p = 2 + 3 * (f - 1);
                        put(p, &|i| gr[i] * s);
                        put(p + 1, &|i| (gi[i] - gr[i]) * s);
                        put(p + 2, &|i| (gr[i] + gi[i]) * s);
                    }
                }
            }
            Xf::Wino6 | Xf::Wino4 => {
                assert_eq!(k, 3, "Winograd needs k = 3");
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
                #[rustfmt::skip]
                const G43: [f64; 18] = [
                    0.25, 0.0, 0.0,
                    -1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0,
                    -1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0,
                    1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0,
                    1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0,
                    0.0, 0.0, 1.0,
                ];
                let g: &[f64] = if self == Xf::Wino6 { &G63 } else { &G43 };
                for a in 0..np {
                    for i in 0..cc {
                        let s: f64 = (0..3).map(|j| g[a * 3 + j] * taps[j * cc + i] as f64).sum();
                        out[a * cc + i] = s as f32;
                    }
                }
            }
        }
        out
    }

    /// Forward transform of one tile (4 channels): `x[0..n]` -> `z[0..planes]`.
    #[inline(always)]
    pub(crate) fn fwd(self, x: &[float32x4_t; MAX_N], z: &mut [float32x4_t; MAX_PLANES]) {
        match self {
            Xf::Fft32 => fwd_r32(x, z),
            Xf::Wino6 => wino6_fwd(x, z),
            Xf::Wino4 => wino4_fwd(x, z),
        }
    }

    /// Inverse transform of one tile (4 channels): planes `y` -> outputs `o[0..m]` (the
    /// 32-point transform writes all 32 circular outputs; the first `m` are valid).
    #[inline(always)]
    pub(crate) fn inv(self, y: &[float32x4_t; MAX_PLANES], o: &mut [float32x4_t; MAX_N]) {
        match self {
            Xf::Fft32 => inv_r32(y, o),
            Xf::Wino6 => wino6_inv(y, o),
            Xf::Wino4 => wino4_inv(y, o),
        }
    }
}

#[derive(Clone, Copy)]
struct Cx {
    re: float32x4_t,
    im: float32x4_t,
}

#[inline(always)]
fn add(a: Cx, b: Cx) -> Cx {
    // SAFETY: NEON is always present on aarch64-apple-darwin; register-only intrinsics.
    unsafe { Cx { re: vaddq_f32(a.re, b.re), im: vaddq_f32(a.im, b.im) } }
}
#[inline(always)]
fn sub(a: Cx, b: Cx) -> Cx {
    // SAFETY: as `add`.
    unsafe { Cx { re: vsubq_f32(a.re, b.re), im: vsubq_f32(a.im, b.im) } }
}
/// `a * (cr + i ci)` (constant twiddle).
#[inline(always)]
fn mulc(a: Cx, cr: f32, ci: f32) -> Cx {
    // SAFETY: as `add`.
    unsafe { Cx { re: vfmsq_n_f32(vmulq_n_f32(a.re, cr), a.im, ci), im: vfmaq_n_f32(vmulq_n_f32(a.im, cr), a.re, ci) } }
}
/// `a * (-i)` if `!INV`, else `a * i`.
#[inline(always)]
fn rot<const INV: bool>(a: Cx) -> Cx {
    // SAFETY: as `add`.
    unsafe {
        if INV {
            Cx { re: vnegq_f32(a.im), im: a.re }
        } else {
            Cx { re: a.im, im: vnegq_f32(a.re) }
        }
    }
}

/// 4-point DFT (forward kernel e^{-i...} unless INV).
#[inline(always)]
fn dft4<const INV: bool>(a0: Cx, a1: Cx, a2: Cx, a3: Cx) -> [Cx; 4] {
    let t0 = add(a0, a2);
    let t1 = sub(a0, a2);
    let t2 = add(a1, a3);
    let t3 = rot::<INV>(sub(a1, a3));
    [add(t0, t2), add(t1, t3), sub(t0, t2), sub(t1, t3)]
}

const C1: f32 = 0.923_879_5; // cos(pi / 8)
const S1: f32 = 0.382_683_43; // sin(pi / 8)
const H: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// In-place 16-point complex DFT, natural order in and out (`Z_k = sum_j z_j e^{-+2 pi i jk/16}`,
/// unnormalised), radix 4 x 4.
#[inline(always)]
fn fft16<const INV: bool>(z: &mut [Cx; 16]) {
    let sg = if INV { -1.0f32 } else { 1.0 };
    // W16^e = cos - i sg sin
    let tw = |a: Cx, e: usize| -> Cx {
        match e {
            1 => mulc(a, C1, -sg * S1),
            2 => {
                // (a.re + i a.im) * h (1 - i sg)
                // SAFETY: as `add`.
                unsafe {
                    if INV {
                        Cx { re: vmulq_n_f32(vsubq_f32(a.re, a.im), H), im: vmulq_n_f32(vaddq_f32(a.im, a.re), H) }
                    } else {
                        Cx { re: vmulq_n_f32(vaddq_f32(a.re, a.im), H), im: vmulq_n_f32(vsubq_f32(a.im, a.re), H) }
                    }
                }
            }
            3 => mulc(a, S1, -sg * C1),
            4 => rot::<INV>(a),
            6 => {
                // h (-1 - i sg)
                // SAFETY: as `add`.
                unsafe {
                    if INV {
                        Cx { re: vmulq_n_f32(vaddq_f32(a.re, a.im), -H), im: vmulq_n_f32(vsubq_f32(a.re, a.im), H) }
                    } else {
                        Cx { re: vmulq_n_f32(vsubq_f32(a.im, a.re), H), im: vmulq_n_f32(vaddq_f32(a.re, a.im), -H) }
                    }
                }
            }
            9 => mulc(a, -C1, sg * S1),
            _ => a,
        }
    };
    let mut b = [[z[0]; 4]; 4];
    for j1 in 0..4 {
        let a = dft4::<INV>(z[j1], z[j1 + 4], z[j1 + 8], z[j1 + 12]);
        for k1 in 0..4 {
            b[j1][k1] = tw(a[k1], j1 * k1);
        }
    }
    for k1 in 0..4 {
        let y = dft4::<INV>(b[0][k1], b[1][k1], b[2][k1], b[3][k1]);
        for k2 in 0..4 {
            z[k1 + 4 * k2] = y[k2];
        }
    }
}

/// cos / sin of 2 pi f / 32, f = 0..16.
const CS32: [(f32, f32); 17] = [
    (1.0, 0.0),
    (0.980_785_25, 0.195_090_32),
    (0.923_879_5, 0.382_683_43),
    (0.831_469_6, 0.555_570_24),
    (0.707_106_77, 0.707_106_77),
    (0.555_570_24, 0.831_469_6),
    (0.382_683_43, 0.923_879_5),
    (0.195_090_32, 0.980_785_25),
    (0.0, 1.0),
    (-0.195_090_32, 0.980_785_25),
    (-0.382_683_43, 0.923_879_5),
    (-0.555_570_24, 0.831_469_6),
    (-0.707_106_77, 0.707_106_77),
    (-0.831_469_6, 0.555_570_24),
    (-0.923_879_5, 0.382_683_43),
    (-0.980_785_25, 0.195_090_32),
    (-1.0, 0.0),
];

/// Forward 32-point real DFT into Gauss planes: `z[0] = X_0`, `z[1] = X_16`, and for f = 1..15
/// at `p = 2 + 3 (f - 1)`: `(2 Re X_f + 2 Im X_f, 2 Re X_f, 2 Im X_f)`.
#[inline(always)]
fn fwd_r32(x: &[float32x4_t; MAX_N], z: &mut [float32x4_t; MAX_PLANES]) {
    let mut c = [Cx { re: x[0], im: x[1] }; 16];
    for (j, cj) in c.iter_mut().enumerate() {
        *cj = Cx { re: x[2 * j], im: x[2 * j + 1] };
    }
    fft16::<false>(&mut c);
    // SAFETY: register-only NEON arithmetic.
    unsafe {
        z[0] = vaddq_f32(c[0].re, c[0].im);
        z[1] = vsubq_f32(c[0].re, c[0].im);
        let mut put = |f: usize, v: Cx| {
            let p = 2 + 3 * (f - 1);
            z[p] = vaddq_f32(v.re, v.im);
            z[p + 1] = v.re;
            z[p + 2] = v.im;
        };
        for f in 1..=8 {
            let g = 16 - f;
            // E = Z_f + conj Z_g, D = Z_f - conj Z_g; X'_f = E + (-sf + -i cf) D
            let a = c[f];
            let b = c[g];
            let e = Cx { re: vaddq_f32(a.re, b.re), im: vsubq_f32(a.im, b.im) };
            let d = Cx { re: vsubq_f32(a.re, b.re), im: vaddq_f32(a.im, b.im) };
            let (cf, sf) = CS32[f];
            let xf = Cx { re: vfmaq_n_f32(vfmsq_n_f32(e.re, d.re, sf), d.im, cf), im: vfmsq_n_f32(vfmsq_n_f32(e.im, d.im, sf), d.re, cf) };
            put(f, xf);
            if g != f {
                // E_g = conj E_f, D_g = -conj D_f
                let (cg, sg) = CS32[g];
                let xg = Cx { re: vfmaq_n_f32(vfmaq_n_f32(e.re, d.re, sg), d.im, cg), im: vfmaq_n_f32(vfmsq_n_f32(vnegq_f32(e.im), d.im, sg), d.re, cg) };
                put(g, xg);
            }
        }
    }
}

/// Inverse of the Gauss planes after mixing: `y[0] = Q_0`, `y[1] = Q_16`, per f the products
/// `K1, K2, K3` (`Q_f = (K1 - K3) + i (K1 + K2)`); output
/// `o[i] = Q_0 + (-1)^i Q_16 + 2 sum_f Re(Q_f e^{+2 pi i f i / 32})`, i = 0..31.
#[inline(always)]
fn inv_r32(y: &[float32x4_t; MAX_PLANES], o: &mut [float32x4_t; MAX_N]) {
    // SAFETY: register-only NEON arithmetic.
    unsafe {
        let q = |f: usize| -> Cx {
            let p = 2 + 3 * (f - 1);
            Cx { re: vsubq_f32(y[p], y[p + 2]), im: vaddq_f32(y[p], y[p + 1]) }
        };
        let mut c = [Cx { re: y[0], im: y[1] }; 16];
        c[0] = Cx { re: vaddq_f32(y[0], y[1]), im: vsubq_f32(y[0], y[1]) };
        for k in 1..=8 {
            let g = 16 - k;
            let a = q(k);
            let b = q(g);
            // E = Q_k + conj Q_g, D = Q_k - conj Q_g; C_k = E + (-sk + i ck) D
            let e = Cx { re: vaddq_f32(a.re, b.re), im: vsubq_f32(a.im, b.im) };
            let d = Cx { re: vsubq_f32(a.re, b.re), im: vaddq_f32(a.im, b.im) };
            let (ck, sk) = CS32[k];
            c[k] = Cx { re: vfmsq_n_f32(vfmsq_n_f32(e.re, d.re, sk), d.im, ck), im: vfmaq_n_f32(vfmsq_n_f32(e.im, d.im, sk), d.re, ck) };
            if g != k {
                // E_g = conj E_k, D_g = -conj D_k
                let (cg, sg) = CS32[g];
                c[g] = Cx { re: vfmsq_n_f32(vfmaq_n_f32(e.re, d.re, sg), d.im, cg), im: vfmsq_n_f32(vfmsq_n_f32(vnegq_f32(e.im), d.im, sg), d.re, cg) };
            }
        }
        fft16::<true>(&mut c);
        for j in 0..16 {
            o[2 * j] = c[j].re;
            o[2 * j + 1] = c[j].im;
        }
    }
}

/// Winograd F(6, 3) input transform `B^T d` (points 0, +-1, +-2, +-1/2, inf).
#[inline(always)]
fn wino6_fwd(x: &[float32x4_t; MAX_N], z: &mut [float32x4_t; MAX_PLANES]) {
    // SAFETY: register-only NEON arithmetic.
    unsafe {
        let d = |i: usize| x[i];
        let p1 = vaddq_f32(vfmsq_n_f32(d(2), d(4), 4.25), d(6));
        let q1 = vaddq_f32(vfmsq_n_f32(d(1), d(3), 4.25), d(5));
        let p2 = vaddq_f32(vfmsq_n_f32(vmulq_n_f32(d(2), 0.25), d(4), 1.25), d(6));
        let q2 = vfmaq_n_f32(vfmsq_n_f32(vmulq_n_f32(d(1), 0.5), d(3), 2.5), d(5), 2.0);
        let p3 = vaddq_f32(vfmsq_n_f32(vmulq_n_f32(d(2), 4.0), d(4), 5.0), d(6));
        let q3 = vfmaq_n_f32(vfmsq_n_f32(vmulq_n_f32(d(1), 2.0), d(3), 2.5), d(5), 0.5);
        z[0] = vfmaq_n_f32(vsubq_f32(d(6), d(0)), vsubq_f32(d(2), d(4)), 5.25);
        z[1] = vaddq_f32(p1, q1);
        z[2] = vsubq_f32(p1, q1);
        z[3] = vaddq_f32(p2, q2);
        z[4] = vsubq_f32(p2, q2);
        z[5] = vaddq_f32(p3, q3);
        z[6] = vsubq_f32(p3, q3);
        z[7] = vfmaq_n_f32(vsubq_f32(d(7), d(1)), vsubq_f32(d(3), d(5)), 5.25);
    }
}

/// Winograd F(6, 3) output transform `A^T m`.
#[inline(always)]
fn wino6_inv(m: &[float32x4_t; MAX_PLANES], o: &mut [float32x4_t; MAX_N]) {
    // SAFETY: register-only NEON arithmetic.
    unsafe {
        let s1 = vaddq_f32(m[1], m[2]);
        let a1 = vsubq_f32(m[1], m[2]);
        let s2 = vaddq_f32(m[3], m[4]);
        let a2 = vsubq_f32(m[3], m[4]);
        let s3 = vaddq_f32(m[5], m[6]);
        let a3 = vsubq_f32(m[5], m[6]);
        o[0] = vaddq_f32(vaddq_f32(vaddq_f32(m[0], s1), s2), s3);
        o[1] = vfmaq_n_f32(vfmaq_n_f32(a1, a2, 2.0), a3, 0.5);
        o[2] = vfmaq_n_f32(vfmaq_n_f32(s1, s2, 4.0), s3, 0.25);
        o[3] = vfmaq_n_f32(vfmaq_n_f32(a1, a2, 8.0), a3, 0.125);
        o[4] = vfmaq_n_f32(vfmaq_n_f32(s1, s2, 16.0), s3, 0.0625);
        o[5] = vaddq_f32(vfmaq_n_f32(vfmaq_n_f32(a1, a2, 32.0), a3, 0.03125), m[7]);
    }
}

/// Winograd F(4, 3) input transform (points 0, +-1, +-2, inf; `conv.rs`'s `bt`).
#[inline(always)]
fn wino4_fwd(x: &[float32x4_t; MAX_N], z: &mut [float32x4_t; MAX_PLANES]) {
    // SAFETY: register-only NEON arithmetic.
    unsafe {
        let d = |i: usize| x[i];
        z[0] = vaddq_f32(vfmsq_n_f32(vmulq_n_f32(d(0), 4.0), d(2), 5.0), d(4));
        let a = vfmaq_n_f32(d(4), d(2), -4.0); // d4 - 4 d2
        let b = vfmaq_n_f32(d(3), d(1), -4.0); // d3 - 4 d1
        z[1] = vaddq_f32(a, b);
        z[2] = vsubq_f32(a, b);
        let e = vsubq_f32(d(4), d(2));
        let f = vmulq_n_f32(vsubq_f32(d(3), d(1)), 2.0);
        z[3] = vaddq_f32(e, f);
        z[4] = vsubq_f32(e, f);
        z[5] = vaddq_f32(vfmsq_n_f32(vmulq_n_f32(d(1), 4.0), d(3), 5.0), d(5));
    }
}

/// Winograd F(4, 3) output transform (`conv.rs`'s `at`).
#[inline(always)]
fn wino4_inv(m: &[float32x4_t; MAX_PLANES], o: &mut [float32x4_t; MAX_N]) {
    // SAFETY: register-only NEON arithmetic.
    unsafe {
        let s1 = vaddq_f32(m[1], m[2]);
        let a1 = vsubq_f32(m[1], m[2]);
        let s2 = vaddq_f32(m[3], m[4]);
        let a2 = vsubq_f32(m[3], m[4]);
        o[0] = vaddq_f32(vaddq_f32(m[0], s1), s2);
        o[1] = vfmaq_n_f32(a1, a2, 2.0);
        o[2] = vfmaq_n_f32(s1, s2, 4.0);
        o[3] = vaddq_f32(vfmaq_n_f32(a1, a2, 8.0), m[5]);
    }
}

/// 4x4 transpose: `v[r]` lane `l` -> `out[l]` lane `r`.
#[inline(always)]
pub(crate) fn transpose4(v: [float32x4_t; 4]) -> [float32x4_t; 4] {
    // SAFETY: register-only NEON permutes.
    unsafe {
        let t0 = vtrn1q_f32(v[0], v[1]);
        let t1 = vtrn2q_f32(v[0], v[1]);
        let t2 = vtrn1q_f32(v[2], v[3]);
        let t3 = vtrn2q_f32(v[2], v[3]);
        [
            vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))),
            vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))),
            vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))),
            vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lanes(v: float32x4_t) -> [f32; 4] {
        let mut o = [0f32; 4];
        // SAFETY: 4 floats.
        unsafe { vst1q_f32(o.as_mut_ptr(), v) };
        o
    }
    fn splat4(a: [f32; 4]) -> float32x4_t {
        // SAFETY: 4 floats.
        unsafe { vld1q_f32(a.as_ptr()) }
    }

    /// Forward then a diagonal "mix" then inverse equals a circular correlation (FFT32) / a
    /// linear one (Winograd) computed in f64, for 4 independent lanes.
    #[test]
    fn transforms_compute_correlation() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        for (xf, k) in [(Xf::Fft32, 11usize), (Xf::Fft32, 7), (Xf::Fft32, 1), (Xf::Wino6, 3), (Xf::Wino4, 3)] {
            let n = xf.n();
            let m = xf.m(k);
            // a 1x1-channel conv per lane: weights w[j] per lane; mix_weights with C = 1 gives
            // per-plane scalars, applied lane-wise
            let w: Vec<[f32; 4]> = (0..k).map(|_| [rnd(), rnd(), rnd(), rnd()]).collect();
            let x: Vec<[f32; 4]> = (0..n).map(|_| [rnd(), rnd(), rnd(), rnd()]).collect();
            let mut xin = [splat4([0.0; 4]); MAX_N];
            for i in 0..n {
                xin[i] = splat4(x[i]);
            }
            let mut z = [splat4([0.0; 4]); MAX_PLANES];
            xf.fwd(&xin, &mut z);
            let mut y = [splat4([0.0; 4]); MAX_PLANES];
            let mut hw = vec![[0f32; 4]; xf.planes()];
            for l in 0..4 {
                let taps: Vec<f32> = (0..k).map(|j| w[j][l]).collect();
                let h = xf.mix_weights(&taps, k, 1);
                for p in 0..xf.planes() {
                    hw[p][l] = h[p];
                }
            }
            for p in 0..xf.planes() {
                let zl = lanes(z[p]);
                y[p] = splat4([zl[0] * hw[p][0], zl[1] * hw[p][1], zl[2] * hw[p][2], zl[3] * hw[p][3]]);
            }
            let mut o = [splat4([0.0; 4]); MAX_N];
            xf.inv(&y, &mut o);
            for i in 0..m {
                let ol = lanes(o[i]);
                for l in 0..4 {
                    let want: f64 = (0..k).map(|j| x[i + j][l] as f64 * w[j][l] as f64).sum();
                    assert!((ol[l] as f64 - want).abs() < 2e-5, "{xf:?} k {k} i {i} lane {l}: {} vs {want}", ol[l]);
                }
            }
        }
    }

    #[test]
    fn transpose4_is_a_transpose() {
        let v = [splat4([0.0, 1.0, 2.0, 3.0]), splat4([4.0, 5.0, 6.0, 7.0]), splat4([8.0, 9.0, 10.0, 11.0]), splat4([12.0, 13.0, 14.0, 15.0])];
        let t = transpose4(v);
        for (l, tl) in t.iter().enumerate() {
            assert_eq!(lanes(*tl), [l as f32, (4 + l) as f32, (8 + l) as f32, (12 + l) as f32]);
        }
    }
}

/// Probe (`examples/probe_c4c.rs xform`): ns per forward and per inverse transform of one tile
/// x 4 channels, for each transform.
#[doc(hidden)]
pub fn bench_transforms(iters: usize) -> Vec<(String, f64, f64)> {
    let mut res = vec![];
    for xf in [Xf::Fft32, Xf::Wino6, Xf::Wino4] {
        // SAFETY: register-only NEON arithmetic on local arrays.
        let (tf, ti) = unsafe {
            let mut x = [vdupq_n_f32(0.0); MAX_N];
            for (i, xi) in x.iter_mut().enumerate() {
                *xi = vdupq_n_f32(i as f32 * 0.01);
            }
            let mut z = [vdupq_n_f32(0.0); MAX_PLANES];
            let mut o = [vdupq_n_f32(0.0); MAX_N];
            let t = std::time::Instant::now();
            for it in 0..iters {
                x[it % 7] = vaddq_f32(x[it % 7], z[3]);
                xf.fwd(std::hint::black_box(&x), &mut z);
                std::hint::black_box(&z);
            }
            let tf = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
            let t = std::time::Instant::now();
            for it in 0..iters {
                z[it % 5] = vaddq_f32(z[it % 5], o[1]);
                xf.inv(std::hint::black_box(&z), &mut o);
                std::hint::black_box(&o);
            }
            (tf, t.elapsed().as_secs_f64() * 1e9 / iters as f64)
        };
        res.push((format!("{xf:?}"), tf, ti));
    }
    res
}

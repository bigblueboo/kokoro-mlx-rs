//! Branch-free f32 `exp` / `tanh` / `sigmoid` that LLVM vectorises (NEON), for the CPU text
//! side's hot elementwise loops (LSTM cells, GELU). Cephes single-precision algorithms: `exp`
//! and `tanh` are within ~2 ulp of the correctly rounded result over the ranges used here
//! (checked against f64 in the unit tests below).

const LOG2E: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_359_4; // 0.693359375 (exact in 9 bits)
const LN2_LO: f32 = -2.121_944_4e-4;

/// `e^x` (x clamped to [-87.3, 88.0], i.e. results stay normal and finite).
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.3, 88.0);
    let n = (x * LOG2E).round_ties_even();
    let r = n.mul_add(-LN2_LO, n.mul_add(-LN2_HI, x));
    let z = r * r;
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_9e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 1.666_666_5e-1);
    p = p.mul_add(r, 5.000_000_1e-1);
    let y = p.mul_add(z, r) + 1.0;
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    y * scale
}

/// Logistic sigmoid `1 / (1 + e^-x)`.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `tanh(x)`: odd polynomial for |x| < 0.625, else `1 - 2 / (e^{2|x|} + 1)` with the sign of x.
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let ax = x.abs();
    let z = x * x;
    let mut p = -5.704_988_7e-3f32;
    p = p.mul_add(z, 2.063_908_9e-2);
    p = p.mul_add(z, -5.373_971_6e-2);
    p = p.mul_add(z, 1.333_144_2e-1);
    p = p.mul_add(z, -3.333_328_2e-1);
    let small = (x * z).mul_add(p, x);
    let big = 1.0 - 2.0 / (exp(2.0 * ax) + 1.0);
    let big = big.copysign(x);
    if ax < 0.625 {
        small
    } else {
        big
    }
}

/// NEON versions (4 lanes), bit-identical to the scalar functions above (same FMA sequence).
#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::{LN2_HI, LN2_LO, LOG2E};
    use std::arch::aarch64::*;

    /// # Safety
    /// Register-only NEON arithmetic; NEON is a baseline feature of every aarch64 target, so any
    /// call is sound. (`unsafe` only because the intrinsics are declared so.)
    #[inline(always)]
    unsafe fn c(v: f32) -> float32x4_t {
        vdupq_n_f32(v)
    }

    /// # Safety
    /// Register-only NEON arithmetic; NEON is a baseline feature of every aarch64 target, so any
    /// call is sound. (`unsafe` only because the intrinsics are declared so.)
    #[inline(always)]
    pub unsafe fn exp4(x: float32x4_t) -> float32x4_t {
        // SAFETY: plain register arithmetic.
        unsafe { exp4_clamped(vminq_f32(vmaxq_f32(x, c(-87.3)), c(88.0))) }
    }

    /// `exp4` for inputs known to be <= 0 (softmax: `s - max`), without the upper clamp. Same
    /// result as `exp4` for every such input.
    #[inline(always)]
    pub unsafe fn exp4_nonpos(x: float32x4_t) -> float32x4_t {
        // SAFETY: plain register arithmetic.
        unsafe { exp4_clamped(vmaxq_f32(x, c(-87.3))) }
    }

    /// `exp4` after the clamp to [-87.3, 88.0]. The scale `2^n` is applied by adding `n` to the
    /// exponent field of `y` (one integer add instead of building `2^n` and multiplying): on
    /// the clamped range `n` is in [-126, 127] and `y` in (0.7, 1.42) with `y > 1` whenever
    /// `n = -126` (r = x + 126 ln 2 >= 0.036 there), so `y * 2^n` is always normal and finite,
    /// where multiplying by a power of two is exact: both forms give the same bits (unit test
    /// `exp4_scale_by_exponent_add_matches_scalar`).
    #[inline(always)]
    unsafe fn exp4_clamped(x: float32x4_t) -> float32x4_t {
        let n = vrndnq_f32(vmulq_f32(x, c(LOG2E)));
        let r = vfmaq_f32(vfmaq_f32(x, n, c(-LN2_HI)), n, c(-LN2_LO));
        let z = vmulq_f32(r, r);
        let mut p = c(1.987_569_1e-4);
        p = vfmaq_f32(c(1.398_199_9e-3), p, r);
        p = vfmaq_f32(c(8.333_452e-3), p, r);
        p = vfmaq_f32(c(4.166_579_6e-2), p, r);
        p = vfmaq_f32(c(1.666_666_5e-1), p, r);
        p = vfmaq_f32(c(5.000_000_1e-1), p, r);
        let y = vaddq_f32(vfmaq_f32(r, p, z), c(1.0));
        let e = vshlq_n_s32::<23>(vcvtq_s32_f32(n));
        vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), e))
    }

    /// # Safety
    /// Register-only NEON arithmetic; NEON is a baseline feature of every aarch64 target, so any
    /// call is sound. (`unsafe` only because the intrinsics are declared so.)
    #[inline(always)]
    pub unsafe fn sigmoid4(x: float32x4_t) -> float32x4_t {
        vdivq_f32(c(1.0), vaddq_f32(c(1.0), exp4(vnegq_f32(x))))
    }

    /// # Safety
    /// Register-only NEON arithmetic; NEON is a baseline feature of every aarch64 target, so any
    /// call is sound. (`unsafe` only because the intrinsics are declared so.)
    #[inline(always)]
    pub unsafe fn tanh4(x: float32x4_t) -> float32x4_t {
        let ax = vabsq_f32(x);
        let z = vmulq_f32(x, x);
        let mut p = c(-5.704_988_7e-3);
        p = vfmaq_f32(c(2.063_908_9e-2), p, z);
        p = vfmaq_f32(c(-5.373_971_6e-2), p, z);
        p = vfmaq_f32(c(1.333_144_2e-1), p, z);
        p = vfmaq_f32(c(-3.333_328_2e-1), p, z);
        let small = vfmaq_f32(x, vmulq_f32(x, z), p);
        let big = vsubq_f32(c(1.0), vdivq_f32(c(2.0), vaddq_f32(exp4(vmulq_f32(c(2.0), ax)), c(1.0))));
        let sign = vdupq_n_u32(0x8000_0000);
        let big = vbslq_f32(sign, x, big);
        vbslq_f32(vcltq_f32(ax, c(0.625)), small, big)
    }

    /// One LSTM cell for one row: gates = `x + g` (i, f, g, o blocks of `h`), updates `c`, `h`.
    #[inline]
    pub fn lstm_cell(x: &[f32], g: &[f32], c: &mut [f32], h: &mut [f32]) {
        let hs = h.len();
        assert!(hs % 4 == 0 && x.len() >= 4 * hs && g.len() >= 4 * hs && c.len() == hs);
        // SAFETY: all loads/stores are at k..k+4 <= hs within blocks checked above.
        unsafe {
            let (xp, gp, cp, hp) = (x.as_ptr(), g.as_ptr(), c.as_mut_ptr(), h.as_mut_ptr());
            for k in (0..hs).step_by(4) {
                let pre = |blk: usize| vaddq_f32(vld1q_f32(xp.add(blk * hs + k)), vld1q_f32(gp.add(blk * hs + k)));
                let i = sigmoid4(pre(0));
                let f = sigmoid4(pre(1));
                let gg = tanh4(pre(2));
                let o = sigmoid4(pre(3));
                let cn = vaddq_f32(vmulq_f32(f, vld1q_f32(cp.add(k))), vmulq_f32(i, gg));
                vst1q_f32(cp.add(k), cn);
                vst1q_f32(hp.add(k), vmulq_f32(o, tanh4(cn)));
            }
        }
    }

    /// The LSTM cell for 16 hidden units of one row: pre-activations `x_q + g_q` for the gate
    /// blocks q = i, f, g, o (`x` blocks `xs` floats apart, `g` blocks 16 apart), updating `c`
    /// (16) and writing the new hidden state to `h` (16). Same operations as `lstm_cell`.
    ///
    /// # Safety
    /// `x + q * xs .. + 16` (q < 4), `g .. + 64`, `c .. + 16` and `h .. + 16` must be valid, and
    /// `c`/`h` not overlap the inputs.
    #[inline]
    pub unsafe fn lstm_cell16(x: *const f32, xs: usize, g: *const f32, c: *mut f32, h: *mut f32) {
        for k in (0..16).step_by(4) {
            let pre = |q: usize| vaddq_f32(vld1q_f32(x.add(q * xs + k)), vld1q_f32(g.add(q * 16 + k)));
            let i = sigmoid4(pre(0));
            let f = sigmoid4(pre(1));
            let gg = tanh4(pre(2));
            let o = sigmoid4(pre(3));
            let cn = vaddq_f32(vmulq_f32(f, vld1q_f32(c.add(k))), vmulq_f32(i, gg));
            vst1q_f32(c.add(k), cn);
            vst1q_f32(h.add(k), vmulq_f32(o, tanh4(cn)));
        }
    }

    /// `out[r][0..64] = h[r][0..k] @ w` for `rows` rows (`h` rows `ldh` apart, `out` rows 64
    /// apart), `w` = `[k][64]` row-major, `k % 4 == 0`. Every output element is one fp32 FMA
    /// chain over `k` in increasing order starting from 0 -- the same arithmetic whichever row
    /// group (4-row or 1-row kernel) computes it, so results do not depend on the number of rows
    /// (packed batches equal single utterances bit for bit) and equal the SME kernel's (also one
    /// FMA chain from 0). This is the LSTM recurrent product of the SME back end: with W_hh
    /// split over 8 cores each core's 128 KB share stays in its L1, and the product is bound by
    /// L1 load bandwidth (~1 us per 128 KB) instead of L2 bandwidth.
    ///
    /// # Safety
    /// `h` must be readable for `(rows - 1) * ldh + k` floats, `w` for `k * 64`, `out` writable
    /// for `rows * 64`, not overlapping the inputs.
    pub unsafe fn gemm_rows_x64(h: *const f32, ldh: usize, rows: usize, w: *const f32, k: usize, out: *mut f32) {
        debug_assert!(k % 4 == 0);
        let quads = rows / 4 * 4;
        for r0 in (0..quads).step_by(4) {
            for cb in 0..4 {
                gemm4x16(h.add(r0 * ldh), ldh, w.add(16 * cb), k, out.add(r0 * 64 + 16 * cb));
            }
        }
        for r in quads..rows {
            gemv64(h.add(r * ldh), w, k, out.add(r * 64));
        }
    }

    /// 4 rows x 16 columns (`w` rows 64 apart, `out` rows 64 apart).
    /// # Safety
    /// `h` must be readable for the rows used (`k` floats per row, rows `ldh` apart where given),
    /// `w` for `k` rows of 64 contiguous floats, `out` writable for the 64-float rows written;
    /// `k` is a multiple of 4. The callers in this module derive all three from slices whose
    /// lengths they assert.
    #[inline(always)]
    unsafe fn gemm4x16(h: *const f32, ldh: usize, w: *const f32, k: usize, out: *mut f32) {
        let mut a = [[vdupq_n_f32(0.0); 4]; 4];
        let mut kk = 0;
        while kk < k {
            let hv = [vld1q_f32(h.add(kk)), vld1q_f32(h.add(ldh + kk)), vld1q_f32(h.add(2 * ldh + kk)), vld1q_f32(h.add(3 * ldh + kk))];
            macro_rules! lane {
                ($l:literal) => {
                    let row = w.add((kk + $l) * 64);
                    let wv = [vld1q_f32(row), vld1q_f32(row.add(4)), vld1q_f32(row.add(8)), vld1q_f32(row.add(12))];
                    for r in 0..4 {
                        for q in 0..4 {
                            a[r][q] = vfmaq_laneq_f32::<$l>(a[r][q], wv[q], hv[r]);
                        }
                    }
                };
            }
            lane!(0);
            lane!(1);
            lane!(2);
            lane!(3);
            kk += 4;
        }
        for r in 0..4 {
            for q in 0..4 {
                vst1q_f32(out.add(r * 64 + 4 * q), a[r][q]);
            }
        }
    }

    /// 1 row x 64 columns.
    /// # Safety
    /// `h` must be readable for the rows used (`k` floats per row, rows `ldh` apart where given),
    /// `w` for `k` rows of 64 contiguous floats, `out` writable for the 64-float rows written;
    /// `k` is a multiple of 4. The callers in this module derive all three from slices whose
    /// lengths they assert.
    #[inline(always)]
    unsafe fn gemv64(h: *const f32, w: *const f32, k: usize, out: *mut f32) {
        let mut a = [vdupq_n_f32(0.0); 16];
        let mut kk = 0;
        while kk < k {
            let hv = vld1q_f32(h.add(kk));
            macro_rules! lane {
                ($l:literal) => {
                    let row = w.add((kk + $l) * 64);
                    for j in 0..16 {
                        a[j] = vfmaq_laneq_f32::<$l>(a[j], vld1q_f32(row.add(4 * j)), hv);
                    }
                };
            }
            lane!(0);
            lane!(1);
            lane!(2);
            lane!(3);
            kk += 4;
        }
        for j in 0..16 {
            vst1q_f32(out.add(4 * j), a[j]);
        }
    }

    /// In-place `tanh` over a slice (tail handled by the scalar version).
    pub fn tanh_slice(x: &mut [f32]) {
        let n4 = x.len() / 4 * 4;
        // SAFETY: k + 4 <= n4 <= len.
        unsafe {
            for k in (0..n4).step_by(4) {
                vst1q_f32(x.as_mut_ptr().add(k), tanh4(vld1q_f32(x.as_ptr().add(k))));
            }
        }
        for v in &mut x[n4..] {
            *v = super::tanh(*v);
        }
    }

    /// In-place `exp` over a slice.
    pub fn exp_slice(x: &mut [f32]) {
        let mut it = x.chunks_exact_mut(8);
        // SAFETY: each chunk has exactly 8 elements.
        unsafe {
            for c in &mut it {
                let p = c.as_mut_ptr();
                let (a, b) = (exp4(vld1q_f32(p)), exp4(vld1q_f32(p.add(4))));
                vst1q_f32(p, a);
                vst1q_f32(p.add(4), b);
            }
        }
        for v in it.into_remainder() {
            *v = super::exp(*v);
        }
    }

    /// HF `gelu_new` in place, as `x * sigmoid(2u) = x / (1 + exp(-2u))` with
    /// `u = sqrt(2/pi) (x + 0.044715 x^3)`: the same function as `0.5 x (1 + tanh(u))`, one `exp`
    /// and one division instead of a `tanh` (2x faster; differs by rounding only, and is the
    /// more accurate of the two where `1 + tanh(u)` cancels).
    pub fn gelu_slice(x: &mut [f32]) {
        let k2 = -2.0 * (2.0f32 / std::f32::consts::PI).sqrt();
        /// # Safety
        /// Register-only NEON arithmetic; NEON is a baseline feature of every aarch64 target, so any
        /// call is sound. (`unsafe` only because the intrinsics are declared so.)
        #[inline(always)]
        unsafe fn one(v: float32x4_t, k2: float32x4_t) -> float32x4_t {
            let u = vmulq_f32(k2, vfmaq_f32(v, vdupq_n_f32(0.044715), vmulq_f32(vmulq_f32(v, v), v)));
            vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.0), exp4(u)))
        }
        let mut it = x.chunks_exact_mut(8);
        // SAFETY: each chunk has exactly 8 elements.
        unsafe {
            let kv = vdupq_n_f32(k2);
            for c in &mut it {
                let p = c.as_mut_ptr();
                let (a, b) = (one(vld1q_f32(p), kv), one(vld1q_f32(p.add(4)), kv));
                vst1q_f32(p, a);
                vst1q_f32(p.add(4), b);
            }
        }
        for v in it.into_remainder() {
            let u = k2 * 0.044715f32.mul_add(*v * *v * *v, *v);
            *v /= 1.0 + super::exp(u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f64) -> f64 {
        let bf = b as f32;
        let ulp = (f32::from_bits(bf.abs().to_bits() + 1) - bf.abs()) as f64;
        ((a as f64) - b).abs() / ulp
    }

    #[test]
    fn accuracy() {
        let (mut me, mut mt) = (0f64, 0f64);
        let mut x = -30.0f32;
        while x < 30.0 {
            me = me.max(ulps(exp(x), (x as f64).exp()));
            if (x as f64).tanh().abs() > 1e-30 {
                mt = mt.max(ulps(tanh(x), (x as f64).tanh()));
            }
            x += 1.37e-4;
        }
        println!("max ulp: exp {me:.2}, tanh {mt:.2}");
        // NEON == scalar, bit for bit.
        let xs: Vec<f32> = (0..40000).map(|i| -100.0 + i as f32 * 0.005).collect();
        let (mut e, mut t) = (xs.clone(), xs.clone());
        neon::exp_slice(&mut e);
        neon::tanh_slice(&mut t);
        for (k, &x) in xs.iter().enumerate() {
            assert_eq!(e[k].to_bits(), exp(x).to_bits(), "exp({x})");
            assert_eq!(t[k].to_bits(), tanh(x).to_bits(), "tanh({x})");
        }
        assert!(me <= 2.0 && mt <= 3.0, "exp {me} tanh {mt}");
    }

    /// `neon::exp4` (exponent-add scaling) and `exp4_nonpos` equal the scalar `exp` (multiply
    /// scaling) bit for bit, on a sweep of every 13th float in [-100, 100] plus the clamp edges.
    #[test]
    fn exp4_scale_by_exponent_add_matches_scalar() {
        let lo = (-100f32).to_bits();
        let hi = 100f32.to_bits();
        let mut xs: Vec<f32> = Vec::new();
        // negative floats: bit patterns from 0x8000_0000 (-0) up to -100
        xs.extend((0x8000_0000u32..=lo).step_by(13).map(f32::from_bits));
        xs.extend((0u32..=hi).step_by(13).map(f32::from_bits));
        xs.extend([-87.3f32, -87.29999, -87.30001, -86.98, -86.99, -87.0, 88.0, 87.99999, 88.00001, 0.0, -0.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE]);
        while xs.len() % 4 != 0 {
            xs.push(1.0);
        }
        for ch in xs.chunks_exact(4) {
            // SAFETY: loads / stores 4 floats from / to 4-element arrays.
            let (e, enp) = unsafe {
                let v = std::arch::aarch64::vld1q_f32(ch.as_ptr());
                let mut e = [0f32; 4];
                let mut enp = [0f32; 4];
                std::arch::aarch64::vst1q_f32(e.as_mut_ptr(), neon::exp4(v));
                std::arch::aarch64::vst1q_f32(enp.as_mut_ptr(), neon::exp4_nonpos(v));
                (e, enp)
            };
            for i in 0..4 {
                let want = exp(ch[i]);
                assert_eq!(e[i].to_bits(), want.to_bits(), "exp4({})", ch[i]);
                if ch[i] <= 0.0 {
                    assert_eq!(enp[i].to_bits(), want.to_bits(), "exp4_nonpos({})", ch[i]);
                }
            }
        }
    }

    /// The recurrent-product kernel: one FMA chain per element, whatever the row count.
    #[test]
    fn gemm_rows_x64_is_one_fma_chain() {
        let k = 256;
        let w: Vec<f32> = (0..k * 64).map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.007).collect();
        for rows in [1usize, 3, 4, 5, 8, 9] {
            let h: Vec<f32> = (0..rows * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            let mut out = vec![f32::NAN; rows * 64];
            // SAFETY: sizes as documented.
            unsafe { neon::gemm_rows_x64(h.as_ptr(), k, rows, w.as_ptr(), k, out.as_mut_ptr()) };
            for r in 0..rows {
                for c in 0..64 {
                    let mut acc = 0f32;
                    for p in 0..k {
                        acc = w[p * 64 + c].mul_add(h[r * k + p], acc);
                    }
                    assert_eq!(out[r * 64 + c].to_bits(), acc.to_bits(), "rows {rows} r {r} c {c}");
                }
            }
        }
    }
}

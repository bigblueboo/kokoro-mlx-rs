//! Minimal Accelerate (vecLib) bindings for the CPU text side: BLAS `sgemm` (the macOS 13.3+
//! "new LAPACK" LP64 interface) and vForce `vvexpf` / `vvtanhf`. All of these are thread-safe.

#![allow(non_camel_case_types)]

use std::os::raw::c_int;

#[repr(C)]
#[derive(Clone, Copy)]
enum CblasOrder {
    RowMajor = 101,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub enum Trans {
    No = 111,
    Yes = 112,
}

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[link_name = "cblas_sgemm$NEWLAPACK"]
    fn cblas_sgemm(
        order: CblasOrder,
        ta: Trans,
        tb: Trans,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
    fn vvexpf(y: *mut f32, x: *const f32, n: *const c_int);
    fn vvtanhf(y: *mut f32, x: *const f32, n: *const c_int);
    fn BLASSetThreading(t: u32) -> c_int;
}

/// Elements an operand of `rows x cols` stored with leading dimension `ld` spans in a row-major
/// slice: `(rows - 1) * ld + cols`, or 0 when it has no elements. `None` on overflow.
fn span(rows: usize, cols: usize, ld: usize) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return Some(0);
    }
    (rows - 1).checked_mul(ld)?.checked_add(cols)
}

/// Row-major `C[m, n] = alpha * op(A) @ op(B) + beta * C` with explicit leading dimensions.
/// `op(A)` is `[m, k]`, `op(B)` is `[k, n]`.
///
/// Panics (before calling BLAS) if a dimension or leading dimension does not fit a C `int`, if a
/// leading dimension is smaller than its row length, or if an operand's span does not fit its
/// slice; all span arithmetic is checked. `m == 0 || n == 0` does nothing. `k == 0` sets
/// `C = beta * C` (BLAS's definition; `beta == 0` writes zeros without reading C) without
/// calling BLAS, whose argument checks would otherwise reject `lda = 0`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sgemm(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let int = |v: usize, what: &str| -> c_int { c_int::try_from(v).unwrap_or_else(|_| panic!("sgemm: {what} = {v} exceeds C int")) };
    let c_span = span(m, n, ldc).expect("sgemm: C span overflows");
    assert!(n <= ldc && c.len() >= c_span, "sgemm: C out of bounds");
    if k == 0 {
        for row in 0..m {
            let r = &mut c[row * ldc..row * ldc + n];
            if beta == 0.0 {
                r.fill(0.0);
            } else {
                r.iter_mut().for_each(|v| *v *= beta);
            }
        }
        return;
    }
    // Bounds: the last element each operand touches must be inside its slice.
    let (ar, ac) = if ta == Trans::No { (m, k) } else { (k, m) };
    let (br, bc) = if tb == Trans::No { (k, n) } else { (n, k) };
    let a_span = span(ar, ac, lda).expect("sgemm: A span overflows");
    let b_span = span(br, bc, ldb).expect("sgemm: B span overflows");
    assert!(ac <= lda && a.len() >= a_span, "sgemm: A out of bounds");
    assert!(bc <= ldb && b.len() >= b_span, "sgemm: B out of bounds");
    let (mi, ni, ki) = (int(m, "m"), int(n, "n"), int(k, "k"));
    let (lda, ldb, ldc) = (int(lda, "lda"), int(ldb, "ldb"), int(ldc, "ldc"));
    // SAFETY: every dimension and leading dimension fits a C int, ld >= row length, and each
    // operand's last touched element (checked span) is inside its slice; Accelerate reads A/B
    // and writes C only within those spans. `c` is a unique borrow, so C does not alias A or B.
    unsafe { cblas_sgemm(CblasOrder::RowMajor, ta, tb, mi, ni, ki, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc) }
}

/// `y = x @ w + bias` for row-major `x [m, k]`, `w [k, n]`, `y [m, n]` (bias broadcast per row).
pub fn linear(x: &[f32], m: usize, k: usize, w: &[f32], bias: Option<&[f32]>, n: usize, y: &mut [f32]) {
    match bias {
        Some(b) => {
            assert_eq!(b.len(), n, "linear: bias length");
            for r in 0..m {
                y[r * n..(r + 1) * n].copy_from_slice(b);
            }
            sgemm(Trans::No, Trans::No, m, n, k, 1.0, x, k, w, n, 1.0, y, n);
        }
        None => sgemm(Trans::No, Trans::No, m, n, k, 1.0, x, k, w, n, 0.0, y, n),
    }
}

/// In-place `exp` (vForce).
pub fn exp_inplace(x: &mut [f32]) {
    for c in x.chunks_mut(1 << 20) {
        let n = c.len() as c_int;
        // SAFETY: vForce supports in-place operation; n matches the slice length.
        unsafe { vvexpf(c.as_mut_ptr(), c.as_ptr(), &n) }
    }
}

/// In-place `tanh` (vForce).
pub fn tanh_inplace(x: &mut [f32]) {
    for c in x.chunks_mut(1 << 20) {
        let n = c.len() as c_int;
        // SAFETY: as above.
        unsafe { vvtanhf(c.as_mut_ptr(), c.as_ptr(), &n) }
    }
}

/// Process-wide BLAS threading: `true` lets Accelerate use several threads per call.
///
/// For benchmark programs only, called once at start-up before any BLAS work: it changes the
/// setting for every thread of the process, and `BLASSetThreading` only exists on macOS 15+ (a
/// binary that references it does not load on older systems). The engine never calls it: the CPU
/// text side runs with Accelerate's default.
pub fn set_blas_multithreaded(multi: bool) -> bool {
    // SAFETY: plain C call with a valid enum value; returns 0 on success.
    unsafe { BLASSetThreading(if multi { 0 } else { 1 }) == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(ta: Trans, tb: Trans, m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize) -> Vec<f32> {
        let mut c = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f64;
                for p in 0..k {
                    let av = if ta == Trans::No { a[i * lda + p] } else { a[p * lda + i] };
                    let bv = if tb == Trans::No { b[p * ldb + j] } else { b[j * ldb + p] };
                    s += av as f64 * bv as f64;
                }
                c[i * n + j] = s as f32;
            }
        }
        c
    }

    #[test]
    fn sgemm_matches_naive_with_padding_and_transposes() {
        for (ta, tb) in [(Trans::No, Trans::No), (Trans::Yes, Trans::No), (Trans::No, Trans::Yes), (Trans::Yes, Trans::Yes)] {
            let (m, n, k) = (5, 7, 3);
            let (ar, ac) = if ta == Trans::No { (m, k) } else { (k, m) };
            let (br, bc) = if tb == Trans::No { (k, n) } else { (n, k) };
            let (lda, ldb) = (ac + 2, bc + 1);
            let a: Vec<f32> = (0..(ar - 1) * lda + ac).map(|i| (i % 13) as f32 - 6.0).collect();
            let b: Vec<f32> = (0..(br - 1) * ldb + bc).map(|i| (i % 7) as f32 * 0.5).collect();
            let mut c = vec![0f32; m * n];
            sgemm(ta, tb, m, n, k, 1.0, &a, lda, &b, ldb, 0.0, &mut c, n);
            assert_eq!(c, naive(ta, tb, m, n, k, &a, lda, &b, ldb));
        }
    }

    #[test]
    fn sgemm_k_zero_is_beta_scaling() {
        let mut c = vec![2.0f32; 6];
        sgemm(Trans::Yes, Trans::No, 2, 3, 0, 1.0, &[], 0, &[], 3, 0.5, &mut c, 3);
        assert_eq!(c, vec![1.0; 6]);
        let mut c = vec![f32::NAN; 6];
        sgemm(Trans::No, Trans::No, 2, 3, 0, 1.0, &[], 0, &[], 3, 0.0, &mut c, 3);
        assert_eq!(c, vec![0.0; 6]);
        // m == 0 / n == 0: nothing happens, whatever the other arguments
        sgemm(Trans::No, Trans::No, 0, 3, 4, 1.0, &[], 0, &[], 0, 0.0, &mut [], 0);
    }

    #[test]
    #[should_panic(expected = "A out of bounds")]
    fn sgemm_rejects_short_a() {
        let mut c = vec![0f32; 4];
        sgemm(Trans::No, Trans::No, 2, 2, 3, 1.0, &[0.0; 5], 3, &[0.0; 6], 2, 0.0, &mut c, 2);
    }

    #[test]
    #[should_panic(expected = "span overflows")]
    fn sgemm_rejects_overflowing_leading_dimension() {
        let mut c = vec![0f32; 4];
        sgemm(Trans::No, Trans::No, 2, 2, 3, 1.0, &[0.0; 6], usize::MAX, &[0.0; 6], 2, 0.0, &mut c, 2);
    }

    #[test]
    #[should_panic(expected = "exceeds C int")]
    fn sgemm_rejects_dimensions_beyond_c_int() {
        // one row of C: its span is n whatever ldc is, so only the C int check can reject it
        let mut c = vec![0f32; 1];
        sgemm(Trans::No, Trans::No, 1, 1, 1, 1.0, &[1.0], 1, &[1.0], 1, 0.0, &mut c, c_int::MAX as usize + 1);
    }
}

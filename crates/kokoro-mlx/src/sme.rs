//! fp32 GEMM on the Apple M4 SME2 unit (`FMOPA` outer products into the ZA tiles), for the CPU
//! text side.
//!
//! Why not Accelerate: `cblas_sgemm` reaches ~1.65 TFLOP/s on one thread at ALBERT's shapes;
//! this kernel reaches ~2.0 (the unit's peak is one 16x16 fp32 outer product per cycle), and the
//! caller controls which thread runs which output columns, so two threads on the two P clusters
//! each keep half of a weight matrix in their cluster's L2 (see `docs/perf/TEXT_SIDE_LOG.md`,
//! round 4).
//!
//! Layout: `C [m, n] = X [m, k] @ W [k, n] (+ bias)`.
//! * `W` is packed once (`PackedB`) into column panels of 64: panel `q` is `[k][64]`, zero
//!   padded past `n`.
//! * `X` is packed per call (`pack_a`) into row blocks of 16: block `r` is `[k][16]` (row-block
//!   transposed), zero padded past `m`.
//! * One kernel call computes one panel's 16 x 64 tiles for a range of row blocks, entirely in
//!   streaming mode (one `smstart`/`smstop` per call).
//!
//! Every output element is a single fp32 FMA chain over `k` in increasing order (starting from 0,
//! or from the bias: `bias + x0*w0 + x1*w1 + ...`), independent of `m`, of the row's position and
//! of the thread that computes it: results are bit-identical for any batch composition or
//! column split.
//!
//! Availability: `available()` checks `hw.optional.arm.FEAT_SME2` once; callers fall back to
//! Accelerate when it is false (M1-M3) or when `KOKORO_NO_SME` is set.

#![deny(unsafe_op_in_unsafe_fn)]

use std::arch::asm;
use std::ops::Range;
use std::sync::OnceLock;

/// Rows per tile / A block.
pub const MR: usize = 16;
/// Columns per tile / B panel.
pub const NR: usize = 64;

/// True when the CPU has SME2 and `KOKORO_NO_SME` is not set (checked once). Callers choose
/// between the SME and the fallback code paths with this.
pub fn available() -> bool {
    static AVAIL: OnceLock<bool> = OnceLock::new();
    *AVAIL.get_or_init(|| std::env::var_os("KOKORO_NO_SME").is_none() && hw_sme2())
}

/// True when the CPU implements SME2 (`hw.optional.arm.FEAT_SME2`, checked once), whatever
/// `KOKORO_NO_SME` says.
pub fn hw_sme2() -> bool {
    static HW: OnceLock<bool> = OnceLock::new();
    *HW.get_or_init(|| sysctl_flag(c"hw.optional.arm.FEAT_SME2"))
}

/// Runtime guard in front of every `smstart` in this module: executing an SME instruction on
/// a CPU without SME is an undefined-instruction fault, so the kernels refuse to run there even
/// if a caller skipped the `available()` check. (A cached flag: ~1 ns per kernel call.)
#[inline(always)]
fn require_sme2() {
    assert!(hw_sme2(), "SME2 kernel called on a CPU without SME2");
}

fn sysctl_flag(name: &std::ffi::CStr) -> bool {
    extern "C" {
        fn sysctlbyname(name: *const std::os::raw::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize, newp: *mut std::ffi::c_void, newlen: usize) -> i32;
    }
    let mut v: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: `name` is NUL-terminated; `oldp` points to an i32 and `oldlenp` holds its size, so
    // the kernel writes at most 4 bytes; no new value is set.
    let r = unsafe { sysctlbyname(name.as_ptr(), (&mut v as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
    r == 0 && v == 1
}

/// `W [k, n]` (row-major) packed into column panels of `NR`, plus an optional bias padded to
/// `panels * NR`.
pub struct PackedB {
    pub k: usize,
    pub n: usize,
    data: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl PackedB {
    pub fn new(w: &[f32], k: usize, n: usize, bias: Option<&[f32]>) -> Self {
        assert_eq!(w.len(), k * n, "PackedB: weight shape");
        let panels = n.div_ceil(NR);
        let mut data = vec![0f32; panels * k * NR];
        for q in 0..panels {
            let c0 = q * NR;
            let w_cols = NR.min(n - c0);
            for r in 0..k {
                data[(q * k + r) * NR..(q * k + r) * NR + w_cols].copy_from_slice(&w[r * n + c0..r * n + c0 + w_cols]);
            }
        }
        let bias = bias.map(|b| {
            assert_eq!(b.len(), n, "PackedB: bias length");
            let mut v = vec![0f32; panels * NR];
            v[..n].copy_from_slice(b);
            v
        });
        Self { k, n, data, bias }
    }

    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }

    /// Panel `q` (`[k][NR]`).
    fn panel(&self, q: usize) -> &[f32] {
        &self.data[q * self.k * NR..(q + 1) * self.k * NR]
    }

    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Half-open panel range of member `i` of `parts` (contiguous, balanced).
    pub fn split(&self, i: usize, parts: usize) -> Range<usize> {
        let p = self.panels();
        (p * i / parts)..(p * (i + 1) / parts)
    }
}

/// Packs rows `[0, m)` of `x` (row-major, leading dimension `lda`, `k` columns used) into
/// `ceil(m / 16)` blocks of `[k][16]`, zero padded. `out` is resized as needed.
pub fn pack_a(x: &[f32], lda: usize, m: usize, k: usize, out: &mut Vec<f32>) {
    let blocks = m.div_ceil(MR);
    assert!(k <= lda && (m == 0 || x.len() >= (m - 1) * lda + k), "pack_a: x out of bounds");
    out.clear();
    out.resize(blocks * k * MR, 0.0);
    for b in 0..blocks {
        let rows = MR.min(m - b * MR);
        pack_block(&x[b * MR * lda..], lda, rows, k, &mut out[b * k * MR..(b + 1) * k * MR], MR);
    }
}

/// One block: `out[kk * ldo + r] = x[r * lda + kk]` for `r < rows (<= 16)`, `kk < k`, and 0 for
/// `rows <= r < 16`. (`ldo = 16` gives `pack_a`'s `[k][16]` block; `ldo = 64` with 4 calls at
/// column offsets 0, 16, 32, 48 gives a `[k][64]` B panel of a transposed matrix.)
pub fn pack_block(x: &[f32], lda: usize, rows: usize, k: usize, out: &mut [f32], ldo: usize) {
    use std::arch::aarch64::*;
    assert!(rows <= MR && ldo >= MR && (k == 0 || out.len() >= (k - 1) * ldo + MR), "pack_block: out bounds");
    assert!(rows == 0 || (k <= lda && x.len() >= (rows - 1) * lda + k), "pack_block: x bounds");
    let k4 = k / 4 * 4;
    let full = rows / 4 * 4;
    // SAFETY: loads read x[(r0 + i) * lda + kk .. + 4] with r0 + i < full <= rows and
    // kk + 4 <= k4 <= k, inside the checked span; stores write out[(kk + j) * ldo + r0 .. + 4]
    // with kk + j < k and r0 + 4 <= 16 <= ldo, inside the checked span of out.
    unsafe {
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        // kk outer: each 64-byte output line (one k, 16 rows) is completed before moving on.
        for kk in (0..k4).step_by(4) {
            for r0 in (0..full).step_by(4) {
                let v0 = vld1q_f32(xp.add(r0 * lda + kk));
                let v1 = vld1q_f32(xp.add((r0 + 1) * lda + kk));
                let v2 = vld1q_f32(xp.add((r0 + 2) * lda + kk));
                let v3 = vld1q_f32(xp.add((r0 + 3) * lda + kk));
                let t0 = vtrn1q_f32(v0, v1);
                let t1 = vtrn2q_f32(v0, v1);
                let t2 = vtrn1q_f32(v2, v3);
                let t3 = vtrn2q_f32(v2, v3);
                let o0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                let o1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                let o2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                let o3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                vst1q_f32(op.add(kk * ldo + r0), o0);
                vst1q_f32(op.add((kk + 1) * ldo + r0), o1);
                vst1q_f32(op.add((kk + 2) * ldo + r0), o2);
                vst1q_f32(op.add((kk + 3) * ldo + r0), o3);
            }
        }
    }
    for r in 0..MR {
        let kstart = if r < full { k4 } else { 0 };
        for kk in kstart..k {
            out[kk * ldo + r] = if r < rows { x[r * lda + kk] } else { 0.0 };
        }
    }
}

/// Store mode of a kernel call.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Store {
    /// `C[row][col]` at `c + row * ldc + col` (row-major), valid columns only.
    Rows,
    /// Overwrite with `C + existing C` semantics: ZA is loaded from C before accumulating
    /// (`C = C + X @ W`, the FMA chain starts from the existing value). Row-major.
    RowsAcc,
    /// Column `col` of a block written as 16 contiguous rows at `c + col * ldc` (the `[n][16]`
    /// layout that `pack_a` produces, i.e. the result can feed another GEMM as its A operand).
    /// All 64 columns of every panel are written (padding columns hold 0 or bias).
    Cols,
}

/// Raw kernel: for `nblocks` row blocks (A block stride `a_bs` floats, C block stride `c_bs`
/// floats), `C tile = (bias) + A_block @ B_panel`, `k` steps, B rows `ldb` floats apart (64
/// contiguous floats per row), last block has `last_rows` valid rows, `ncols` valid columns.
///
/// # Safety
/// * Callers check `available()` first; the CPU must implement SME2 (asserted at run time:
///   the function panics before entering streaming mode otherwise).
/// * `a` must be readable for `(nblocks - 1) * a_bs + k * 16` floats; `b` for
///   `(k - 1) * ldb + 64` floats; `bias` (if non-null) for 64 floats.
/// * For `Rows`/`RowsAcc`: every `c + (blk * c_bs) + row * ldc + col` with `row < rows(blk)`,
///   `col < ncols` must be writable (and readable for `RowsAcc`).
/// * For `Cols`: every `c + blk * c_bs + col * ldc + row` with `col < 64`, `row < rows(blk)`
///   must be writable.
/// * `1 <= ncols <= 64`, `1 <= last_rows <= 16`, `nblocks >= 1`, `k >= 1`; no other thread
///   accesses the written elements concurrently.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe fn kernel(
    a: *const f32,
    a_bs: usize,
    b: *const f32,
    ldb: usize,
    k: usize,
    c: *mut f32,
    ldc: usize,
    c_bs: usize,
    nblocks: usize,
    last_rows: usize,
    ncols: usize,
    bias: *const f32,
    store: Store,
) {
    require_sme2();
    assert!(k >= 1 && nblocks >= 1 && (1..=16).contains(&last_rows) && (1..=64).contains(&ncols), "sme::kernel: shape");
    let flags: usize = match store {
        Store::Rows => 0,
        Store::RowsAcc => 1,
        Store::Cols => 2,
    };
    // SAFETY: `require_sme2()` above guarantees the CPU implements SME2, so every instruction
    // below exists. Streaming mode and ZA are entered (`smstart`) and left (`smstop`) inside
    // this one asm block: no Rust code runs in streaming mode and no ZA state is live outside.
    // `smstart` / `smstop` reset the Z/P registers, so all of v0-v31 / p0-p15 are declared
    // clobbered, as is every general register the code writes; it uses no stack (`nostack`).
    // Memory: the loads and stores touch exactly the A / B / bias / C ranges of this function's
    // `# Safety` contract, which the caller upholds; the shape asserts above keep the loop counts
    // (blocks, k pairs, rows, columns) inside the ranges that contract describes.
    unsafe {
    asm!(
        ".arch_extension sme2",
        "smstart",
        "ptrue p0.s",
        "ptrue pn8.s",
        "whilelt p4.s, xzr, {ncols}",
        "mov x10, #16",
        "whilelt p5.s, x10, {ncols}",
        "mov x10, #32",
        "whilelt p6.s, x10, {ncols}",
        "mov x10, #48",
        "whilelt p7.s, x10, {ncols}",
        "fmov z16.s, #1.0",
        "cbz {bias}, 10f",
        "ld1w {{z20.s-z23.s}}, pn8/z, [{bias}]",
        "10:",
        "mov x11, {nblocks}",
        "mov x14, {a}",
        "mov x15, {c}",
        // ---- block loop
        "20:",
        "mov x10, #16",
        "cmp x11, #1",
        "csel x10, {last_rows}, x10, eq",
        "whilelt p3.s, xzr, x10",
        "zero {{za}}",
        "cbz {bias}, 21f",
        "fmopa za0.s, p0/m, p0/m, z16.s, z20.s",
        "fmopa za1.s, p0/m, p0/m, z16.s, z21.s",
        "fmopa za2.s, p0/m, p0/m, z16.s, z22.s",
        "fmopa za3.s, p0/m, p0/m, z16.s, z23.s",
        "21:",
        "tbz {flags}, #0, 23f",
        "mov w12, #0",
        "mov x16, x15",
        "22:",
        "ld1w {{za0h.s[w12, 0]}}, p4/z, [x16]",
        "add x17, x16, #64",
        "ld1w {{za1h.s[w12, 0]}}, p5/z, [x17]",
        "add x17, x16, #128",
        "ld1w {{za2h.s[w12, 0]}}, p6/z, [x17]",
        "add x17, x16, #192",
        "ld1w {{za3h.s[w12, 0]}}, p7/z, [x17]",
        "add x16, x16, {ldc}",
        "add w12, w12, #1",
        "cmp w12, w10",
        "b.lt 22b",
        "23:",
        // ---- k loop, unrolled by 2
        "mov x16, x14",
        "mov x17, {b}",
        "lsr x20, {k}, #1",
        "cbz x20, 25f",
        "24:",
        "ld1w {{z0.s-z1.s}}, pn8/z, [x16]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17]",
        "add x17, x17, {ldb}",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x17]",
        "add x17, x17, {ldb}",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "fmopa za0.s, p0/m, p0/m, z1.s, z8.s",
        "fmopa za1.s, p0/m, p0/m, z1.s, z9.s",
        "fmopa za2.s, p0/m, p0/m, z1.s, z10.s",
        "fmopa za3.s, p0/m, p0/m, z1.s, z11.s",
        "add x16, x16, #128",
        "subs x20, x20, #1",
        "b.ne 24b",
        "25:",
        "tbz {k}, #0, 26f",
        "ld1w {{z0.s}}, p0/z, [x16]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "26:",
        "tbnz {flags}, #1, 30f",
        // ---- row-major store
        "mov w12, #0",
        "mov x16, x15",
        "27:",
        "st1w {{za0h.s[w12, 0]}}, p4, [x16]",
        "add x17, x16, #64",
        "st1w {{za1h.s[w12, 0]}}, p5, [x17]",
        "add x17, x16, #128",
        "st1w {{za2h.s[w12, 0]}}, p6, [x17]",
        "add x17, x16, #192",
        "st1w {{za3h.s[w12, 0]}}, p7, [x17]",
        "add x16, x16, {ldc}",
        "add w12, w12, #1",
        "cmp w12, w10",
        "b.lt 27b",
        "b 40f",
        // ---- column store: column j of tile t at c + (16 t + j) * ldc, rows predicated
        "30:",
        "mov w12, #0",
        "mov x16, x15",
        "lsl x21, {ldc}, #4",
        "31:",
        "st1w {{za0v.s[w12, 0]}}, p3, [x16]",
        "add x17, x16, x21",
        "st1w {{za1v.s[w12, 0]}}, p3, [x17]",
        "add x17, x17, x21",
        "st1w {{za2v.s[w12, 0]}}, p3, [x17]",
        "add x17, x17, x21",
        "st1w {{za3v.s[w12, 0]}}, p3, [x17]",
        "add x16, x16, {ldc}",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.lt 31b",
        "40:",
        "add x14, x14, {a_bs}",
        "add x15, x15, {c_bs}",
        "subs x11, x11, #1",
        "b.ne 20b",
        "smstop",
        a = in(reg) a,
        a_bs = in(reg) a_bs * 4,
        b = in(reg) b,
        ldb = in(reg) ldb * 4,
        k = in(reg) k,
        c = in(reg) c,
        ldc = in(reg) ldc * 4,
        c_bs = in(reg) c_bs * 4,
        nblocks = in(reg) nblocks,
        last_rows = in(reg) last_rows,
        ncols = in(reg) ncols,
        bias = in(reg) bias,
        flags = in(reg) flags,
        out("x10") _, out("x11") _, out("x12") _, out("x14") _, out("x15") _, out("x16") _, out("x17") _,
        out("x20") _, out("x21") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack)
    )
    };
}

/// `out[64 g + c] = sum_k h[k] * w[k * ldw + 64 g + c]` for the last `ng` column groups
/// `16 - ng <= g < 16`, `c < 64`: one row times the tail of a `[k, 1024]` matrix (rows `ldw`
/// floats apart), the SME share of an LSTM recurrent product (`text_cpu::lstm_team`). The
/// accumulators are ZA vector groups `16 - ng .. 16` (`FMLA` multi-vector indexed, 64 floats
/// per instruction); the weights stream from L2 at the SME unit's load bandwidth (~400 GB/s,
/// about 5x a NEON core). Implementation: the k loop body holds all 16 groups unrolled and is
/// entered `ng` groups before its end (computed branch), and so is the store sequence.
/// Every element is one fused FMA chain over `k` in increasing order from 0: bit-identical to
/// `cpu_math::neon::gemm_rows_x64` and to `kernel`.
///
/// # Safety
/// * Callers check `available()` first; the CPU must implement SME2 (asserted at run time:
///   the function panics before entering streaming mode otherwise).
/// * `1 <= ng <= 16`, `k >= 4`, `k % 4 == 0`, `ldw >= 1024`.
/// * `h` readable for `k` floats; `w` readable for `(k - 1) * ldw + 1024` floats; `out`
///   writable for 1024 floats (only `[64 (16 - ng), 1024)` is written), not accessed by anyone
///   else during the call.
#[inline(never)]
pub unsafe fn gemv_tail(h: *const f32, w: *const f32, ldw: usize, k: usize, ng: usize, out: *mut f32) {
    require_sme2();
    assert!((1..=16).contains(&ng) && k >= 4 && k % 4 == 0 && ldw >= 1024, "gemv_tail: shape");
    // SAFETY: `require_sme2()` above guarantees the CPU implements SME2, so every instruction
    // below exists. Streaming mode and ZA are entered (`smstart`) and left (`smstop`) inside
    // this one asm block: no Rust code runs in streaming mode and no ZA state is live outside.
    // `smstart` / `smstop` reset the Z/P registers, so all of v0-v31 / p0-p15 are declared
    // clobbered, as is every general register the code writes; it uses no stack (`nostack`).
    // Memory: loads read `h[0..k]` and rows `kk < k` of `w` within `[64 (16 - ng), 1024)` (the
    // computed branches enter the unrolled bodies exactly `ng` groups before their ends: 32
    // bytes per group in the k loop, 8 in the store sequence, as generated), stores write
    // `out[64 (16 - ng) .. 1024)`; all inside the caller's contract given the asserted shape.
    unsafe {
    asm!(
        ".arch_extension sme2",
        "smstart",
        "ptrue p0.s",
        "ptrue pn8.s",
        "zero {{za}}",
        "mov w8, #0",
        "mov w9, #8",
        // row bases kk + l (l = 0..3) for groups 0..7 and (+ 2048 bytes) 8..15
        "mov x11, {w}",
        "add x12, x11, {ldw}",
        "add x13, x12, {ldw}",
        "add x14, x13, {ldw}",
        "add x15, x11, #2048",
        "add x16, x12, #2048",
        "add x17, x13, #2048",
        "add x20, x14, #2048",
        "lsl x21, {ldw}, #2",
        // entry: 32 bytes (4 loads + 4 FMLAs) per group before the end of the block
        "adr x22, 4f",
        "sub x22, x22, {ng}, lsl #5",
        "mov x10, {h}",
        "mov x23, {k4}",
        "1:",
        "ld1rqw {{z12.s}}, p0/z, [x10]",
        "add x10, x10, #16",
        "br x22",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x11, #0, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x12, #0, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x13, #0, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x14, #0, mul vl]",
        "fmla za.s[w8, 0, vgx4], {{z0.s-z3.s}}, z12.s[0]",
        "fmla za.s[w8, 0, vgx4], {{z4.s-z7.s}}, z12.s[1]",
        "fmla za.s[w8, 0, vgx4], {{z8.s-z11.s}}, z12.s[2]",
        "fmla za.s[w8, 0, vgx4], {{z16.s-z19.s}}, z12.s[3]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x11, #4, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x12, #4, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x13, #4, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x14, #4, mul vl]",
        "fmla za.s[w8, 1, vgx4], {{z20.s-z23.s}}, z12.s[0]",
        "fmla za.s[w8, 1, vgx4], {{z24.s-z27.s}}, z12.s[1]",
        "fmla za.s[w8, 1, vgx4], {{z28.s-z31.s}}, z12.s[2]",
        "fmla za.s[w8, 1, vgx4], {{z0.s-z3.s}}, z12.s[3]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x11, #8, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x12, #8, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x13, #8, mul vl]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x14, #8, mul vl]",
        "fmla za.s[w8, 2, vgx4], {{z4.s-z7.s}}, z12.s[0]",
        "fmla za.s[w8, 2, vgx4], {{z8.s-z11.s}}, z12.s[1]",
        "fmla za.s[w8, 2, vgx4], {{z16.s-z19.s}}, z12.s[2]",
        "fmla za.s[w8, 2, vgx4], {{z20.s-z23.s}}, z12.s[3]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x11, #12, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x12, #12, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x13, #12, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x14, #12, mul vl]",
        "fmla za.s[w8, 3, vgx4], {{z24.s-z27.s}}, z12.s[0]",
        "fmla za.s[w8, 3, vgx4], {{z28.s-z31.s}}, z12.s[1]",
        "fmla za.s[w8, 3, vgx4], {{z0.s-z3.s}}, z12.s[2]",
        "fmla za.s[w8, 3, vgx4], {{z4.s-z7.s}}, z12.s[3]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x11, #16, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x12, #16, mul vl]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x13, #16, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x14, #16, mul vl]",
        "fmla za.s[w8, 4, vgx4], {{z8.s-z11.s}}, z12.s[0]",
        "fmla za.s[w8, 4, vgx4], {{z16.s-z19.s}}, z12.s[1]",
        "fmla za.s[w8, 4, vgx4], {{z20.s-z23.s}}, z12.s[2]",
        "fmla za.s[w8, 4, vgx4], {{z24.s-z27.s}}, z12.s[3]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x11, #20, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x12, #20, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x13, #20, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x14, #20, mul vl]",
        "fmla za.s[w8, 5, vgx4], {{z28.s-z31.s}}, z12.s[0]",
        "fmla za.s[w8, 5, vgx4], {{z0.s-z3.s}}, z12.s[1]",
        "fmla za.s[w8, 5, vgx4], {{z4.s-z7.s}}, z12.s[2]",
        "fmla za.s[w8, 5, vgx4], {{z8.s-z11.s}}, z12.s[3]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x11, #24, mul vl]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x12, #24, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x13, #24, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x14, #24, mul vl]",
        "fmla za.s[w8, 6, vgx4], {{z16.s-z19.s}}, z12.s[0]",
        "fmla za.s[w8, 6, vgx4], {{z20.s-z23.s}}, z12.s[1]",
        "fmla za.s[w8, 6, vgx4], {{z24.s-z27.s}}, z12.s[2]",
        "fmla za.s[w8, 6, vgx4], {{z28.s-z31.s}}, z12.s[3]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x11, #28, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x12, #28, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x13, #28, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x14, #28, mul vl]",
        "fmla za.s[w8, 7, vgx4], {{z0.s-z3.s}}, z12.s[0]",
        "fmla za.s[w8, 7, vgx4], {{z4.s-z7.s}}, z12.s[1]",
        "fmla za.s[w8, 7, vgx4], {{z8.s-z11.s}}, z12.s[2]",
        "fmla za.s[w8, 7, vgx4], {{z16.s-z19.s}}, z12.s[3]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x15, #0, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x16, #0, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x17, #0, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x20, #0, mul vl]",
        "fmla za.s[w9, 0, vgx4], {{z20.s-z23.s}}, z12.s[0]",
        "fmla za.s[w9, 0, vgx4], {{z24.s-z27.s}}, z12.s[1]",
        "fmla za.s[w9, 0, vgx4], {{z28.s-z31.s}}, z12.s[2]",
        "fmla za.s[w9, 0, vgx4], {{z0.s-z3.s}}, z12.s[3]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x15, #4, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x16, #4, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x17, #4, mul vl]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x20, #4, mul vl]",
        "fmla za.s[w9, 1, vgx4], {{z4.s-z7.s}}, z12.s[0]",
        "fmla za.s[w9, 1, vgx4], {{z8.s-z11.s}}, z12.s[1]",
        "fmla za.s[w9, 1, vgx4], {{z16.s-z19.s}}, z12.s[2]",
        "fmla za.s[w9, 1, vgx4], {{z20.s-z23.s}}, z12.s[3]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x15, #8, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x16, #8, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x17, #8, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x20, #8, mul vl]",
        "fmla za.s[w9, 2, vgx4], {{z24.s-z27.s}}, z12.s[0]",
        "fmla za.s[w9, 2, vgx4], {{z28.s-z31.s}}, z12.s[1]",
        "fmla za.s[w9, 2, vgx4], {{z0.s-z3.s}}, z12.s[2]",
        "fmla za.s[w9, 2, vgx4], {{z4.s-z7.s}}, z12.s[3]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x15, #12, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x16, #12, mul vl]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x17, #12, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x20, #12, mul vl]",
        "fmla za.s[w9, 3, vgx4], {{z8.s-z11.s}}, z12.s[0]",
        "fmla za.s[w9, 3, vgx4], {{z16.s-z19.s}}, z12.s[1]",
        "fmla za.s[w9, 3, vgx4], {{z20.s-z23.s}}, z12.s[2]",
        "fmla za.s[w9, 3, vgx4], {{z24.s-z27.s}}, z12.s[3]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x15, #16, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x16, #16, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17, #16, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x20, #16, mul vl]",
        "fmla za.s[w9, 4, vgx4], {{z28.s-z31.s}}, z12.s[0]",
        "fmla za.s[w9, 4, vgx4], {{z0.s-z3.s}}, z12.s[1]",
        "fmla za.s[w9, 4, vgx4], {{z4.s-z7.s}}, z12.s[2]",
        "fmla za.s[w9, 4, vgx4], {{z8.s-z11.s}}, z12.s[3]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x15, #20, mul vl]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x16, #20, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x17, #20, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x20, #20, mul vl]",
        "fmla za.s[w9, 5, vgx4], {{z16.s-z19.s}}, z12.s[0]",
        "fmla za.s[w9, 5, vgx4], {{z20.s-z23.s}}, z12.s[1]",
        "fmla za.s[w9, 5, vgx4], {{z24.s-z27.s}}, z12.s[2]",
        "fmla za.s[w9, 5, vgx4], {{z28.s-z31.s}}, z12.s[3]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x15, #24, mul vl]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x16, #24, mul vl]",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x17, #24, mul vl]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [x20, #24, mul vl]",
        "fmla za.s[w9, 6, vgx4], {{z0.s-z3.s}}, z12.s[0]",
        "fmla za.s[w9, 6, vgx4], {{z4.s-z7.s}}, z12.s[1]",
        "fmla za.s[w9, 6, vgx4], {{z8.s-z11.s}}, z12.s[2]",
        "fmla za.s[w9, 6, vgx4], {{z16.s-z19.s}}, z12.s[3]",
        "ld1w {{z20.s-z23.s}}, pn8/z, [x15, #28, mul vl]",
        "ld1w {{z24.s-z27.s}}, pn8/z, [x16, #28, mul vl]",
        "ld1w {{z28.s-z31.s}}, pn8/z, [x17, #28, mul vl]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [x20, #28, mul vl]",
        "fmla za.s[w9, 7, vgx4], {{z20.s-z23.s}}, z12.s[0]",
        "fmla za.s[w9, 7, vgx4], {{z24.s-z27.s}}, z12.s[1]",
        "fmla za.s[w9, 7, vgx4], {{z28.s-z31.s}}, z12.s[2]",
        "fmla za.s[w9, 7, vgx4], {{z0.s-z3.s}}, z12.s[3]",
        "4:",
        "add x11, x11, x21",
        "add x12, x12, x21",
        "add x13, x13, x21",
        "add x14, x14, x21",
        "add x15, x15, x21",
        "add x16, x16, x21",
        "add x17, x17, x21",
        "add x20, x20, x21",
        "subs x23, x23, #1",
        "b.ne 1b",
        // stores: 8 bytes (mova + st1w) per group before the end of the sequence
        "mov x22, {out}",
        "add x23, x22, #2048",
        "adr x24, 5f",
        "sub x24, x24, {ng}, lsl #3",
        "br x24",
        "mova {{z0.d-z3.d}}, za.d[w8, 0, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #0, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 1, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #4, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 2, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #8, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 3, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #12, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 4, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #16, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 5, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #20, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 6, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #24, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w8, 7, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x22, #28, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 0, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #0, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 1, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #4, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 2, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #8, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 3, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #12, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 4, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #16, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 5, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #20, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 6, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #24, mul vl]",
        "mova {{z0.d-z3.d}}, za.d[w9, 7, vgx4]",
        "st1w {{z0.s-z3.s}}, pn8, [x23, #28, mul vl]",
        "5:",
        "smstop",
        w = in(reg) w,
        h = in(reg) h,
        k4 = in(reg) k / 4,
        ldw = in(reg) ldw * 4,
        ng = in(reg) ng,
        out = in(reg) out,
        out("x8") _, out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
        out("x16") _, out("x17") _, out("x20") _, out("x21") _, out("x22") _, out("x23") _, out("x24") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack)
    )
    };
}

/// For `npanels` column panels `q` (B panel at `b + q * b_ps`, rows `ldb` floats apart; C at
/// `c + q * c_ps`, row-major with leading dimension `ldc`): `C tile = A_block @ B_panel` for one
/// block of `rows <= 16` rows of packed A (`[k][16]`), all 64 columns, in one streaming-mode
/// session (`kernel` costs ~75 ns of `smstart` / `smstop` and setup per call; the LSTM recurrent
/// product of several rows needs one 64-column panel per 16 hidden units). Same arithmetic as
/// `kernel`: every element one FMA chain over `k` from 0.
///
/// # Safety
/// * Callers check `available()` first; the CPU must implement SME2 (asserted at run time:
///   the function panics before entering streaming mode otherwise).
/// * `1 <= rows <= 16`, `k >= 1`, `npanels >= 1`.
/// * `a` readable for `k * 16` floats; every `b + q * b_ps + kk * ldb .. + 64` (`q < npanels`,
///   `kk < k`) readable; every `c + q * c_ps + r * ldc .. + 64` (`r < rows`) writable and not
///   accessed by anyone else during the call.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe fn kernel_panels(a: *const f32, b: *const f32, ldb: usize, b_ps: usize, k: usize, c: *mut f32, ldc: usize, c_ps: usize, npanels: usize, rows: usize) {
    require_sme2();
    assert!(k >= 1 && npanels >= 1 && (1..=16).contains(&rows), "sme::kernel_panels: shape");
    // SAFETY: `require_sme2()` above guarantees the CPU implements SME2, so every instruction
    // below exists. Streaming mode and ZA are entered (`smstart`) and left (`smstop`) inside
    // this one asm block: no Rust code runs in streaming mode and no ZA state is live outside.
    // `smstart` / `smstop` reset the Z/P registers, so all of v0-v31 / p0-p15 are declared
    // clobbered, as is every general register the code writes; it uses no stack (`nostack`).
    // Memory: loads read `a[0 .. k * 16]` and `b + q * b_ps + kk * ldb .. + 64` for
    // `q < npanels`, `kk < k`; stores write `c + q * c_ps + r * ldc .. + 64` for `r < rows`
    // (predicate p0 = all 16 lanes; `rows <= 16` asserted): the caller's contract.
    unsafe {
    asm!(
        ".arch_extension sme2",
        "smstart",
        "ptrue p0.s",
        "ptrue pn8.s",
        "mov x11, {npanels}",
        "mov x14, {b}",
        "mov x15, {c}",
        // ---- panel loop
        "20:",
        "zero {{za}}",
        "mov x16, {a}",
        "mov x17, x14",
        "lsr x20, {k}, #1",
        "cbz x20, 25f",
        "24:",
        "ld1w {{z0.s-z1.s}}, pn8/z, [x16]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17]",
        "add x17, x17, {ldb}",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x17]",
        "add x17, x17, {ldb}",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "fmopa za0.s, p0/m, p0/m, z1.s, z8.s",
        "fmopa za1.s, p0/m, p0/m, z1.s, z9.s",
        "fmopa za2.s, p0/m, p0/m, z1.s, z10.s",
        "fmopa za3.s, p0/m, p0/m, z1.s, z11.s",
        "add x16, x16, #128",
        "subs x20, x20, #1",
        "b.ne 24b",
        "25:",
        "tbz {k}, #0, 26f",
        "ld1w {{z0.s}}, p0/z, [x16]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "26:",
        // ---- row-major store of `rows` rows, 64 columns
        "mov w12, #0",
        "mov x16, x15",
        "27:",
        "st1w {{za0h.s[w12, 0]}}, p0, [x16]",
        "add x17, x16, #64",
        "st1w {{za1h.s[w12, 0]}}, p0, [x17]",
        "add x17, x16, #128",
        "st1w {{za2h.s[w12, 0]}}, p0, [x17]",
        "add x17, x16, #192",
        "st1w {{za3h.s[w12, 0]}}, p0, [x17]",
        "add x16, x16, {ldc}",
        "add w12, w12, #1",
        "cmp w12, {rows:w}",
        "b.lt 27b",
        "add x14, x14, {b_ps}",
        "add x15, x15, {c_ps}",
        "subs x11, x11, #1",
        "b.ne 20b",
        "smstop",
        a = in(reg) a,
        b = in(reg) b,
        ldb = in(reg) ldb * 4,
        b_ps = in(reg) b_ps * 4,
        k = in(reg) k,
        c = in(reg) c,
        ldc = in(reg) ldc * 4,
        c_ps = in(reg) c_ps * 4,
        npanels = in(reg) npanels,
        rows = in(reg) rows,
        out("x11") _, out("x12") _, out("x14") _, out("x15") _, out("x16") _, out("x17") _, out("x20") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack)
    )
    };
}

/// Batched GEMM over "planes" in one streaming-mode session (the CPU vocoder's transform-domain
/// mixing: one `[M, K] x [K, N]` product per transform point / frequency plane). For every
/// plane `p < nplanes`, panel `q < npanels` and row block `r < nblocks`:
/// `C_p[16 r .. 16 r + 16][64 q .. 64 q + 64] = A_p,r^T B_p,q` where
/// * `A_p,r` is a packed `[k][16]` block at `a + p * a_ps + r * a_bs` (as `pack_a` writes),
/// * `B_p,q` is a `[k][64]` panel at `b + p * b_ps + q * b_qs`, row `kk` at `+ kk * ldb`
///   (64 contiguous floats; `ldb = 64` for packed panels),
/// * `C` is row-major at `c + p * c_ps + (16 r) * ldc + 64 q`, all 16 rows and 64 columns
///   stored (callers pad M to a multiple of 16 and N to a multiple of 64).
///
/// Every element is one fp32 FMA chain over `k` in increasing order from 0, the same
/// arithmetic as `kernel` (so a result does not depend on which thread computes it, or on how
/// planes / blocks are grouped into calls). Strides are in floats.
///
/// # Safety
/// * Callers check `available()` first; the CPU must implement SME2 (asserted at run time:
///   the function panics before entering streaming mode otherwise).
/// * `k >= 1`, `nplanes, npanels, nblocks >= 1`.
/// * Every A block (`k * 16` floats), B panel row (64 floats) named above is readable; every
///   C tile row (`64` floats at each of the 16 rows) is writable and not accessed by anyone
///   else during the call.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe fn kernel_planes(
    a: *const f32,
    a_ps: usize,
    a_bs: usize,
    b: *const f32,
    b_ps: usize,
    b_qs: usize,
    ldb: usize,
    k: usize,
    c: *mut f32,
    c_ps: usize,
    ldc: usize,
    nplanes: usize,
    npanels: usize,
    nblocks: usize,
) {
    require_sme2();
    assert!(k >= 1 && nplanes >= 1 && npanels >= 1 && nblocks >= 1, "sme::kernel_planes: shape");
    // SAFETY: `require_sme2()` above guarantees the CPU implements SME2, so every instruction
    // below exists. Streaming mode and ZA are entered (`smstart`) and left (`smstop`) inside
    // this one asm block: no Rust code runs in streaming mode and no ZA state is live outside.
    // `smstart` / `smstop` reset the Z/P registers, so all of v0-v31 / p0-p15 are declared
    // clobbered, as is every general register the code writes; it uses no stack (`nostack`).
    // Memory: the loop counts are exactly nplanes x npanels x nblocks tiles (all >= 1, asserted)
    // and k steps per tile; loads read the A blocks / B panels and stores write the C tiles of
    // this function's `# Safety` contract, which the caller upholds.
    unsafe {
    asm!(
        ".arch_extension sme2",
        "smstart",
        "ptrue p0.s",
        "ptrue pn8.s",
        "mov x8, {np}",
        "mov x13, {a}",
        "mov x24, {b}",
        "mov x25, {c}",
        // ---- plane loop
        "1:",
        "mov x9, {nq}",
        "mov x22, x24",
        "mov x23, x25",
        // ---- panel loop
        "2:",
        "mov x11, {nb}",
        "mov x14, x13",
        "mov x15, x23",
        // ---- block loop
        "3:",
        "zero {{za}}",
        "mov x16, x14",
        "mov x17, x22",
        "lsr x20, {k}, #1",
        "cbz x20, 5f",
        "4:",
        "ld1w {{z0.s-z1.s}}, pn8/z, [x16]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17]",
        "add x17, x17, {ldb}",
        "ld1w {{z8.s-z11.s}}, pn8/z, [x17]",
        "add x17, x17, {ldb}",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "fmopa za0.s, p0/m, p0/m, z1.s, z8.s",
        "fmopa za1.s, p0/m, p0/m, z1.s, z9.s",
        "fmopa za2.s, p0/m, p0/m, z1.s, z10.s",
        "fmopa za3.s, p0/m, p0/m, z1.s, z11.s",
        "add x16, x16, #128",
        "subs x20, x20, #1",
        "b.ne 4b",
        "5:",
        "tbz {k}, #0, 6f",
        "ld1w {{z0.s}}, p0/z, [x16]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [x17]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "6:",
        // ---- store 16 rows x 64 columns
        "mov w12, #0",
        "mov x16, x15",
        "7:",
        "st1w {{za0h.s[w12, 0]}}, p0, [x16]",
        "add x17, x16, #64",
        "st1w {{za1h.s[w12, 0]}}, p0, [x17]",
        "add x17, x16, #128",
        "st1w {{za2h.s[w12, 0]}}, p0, [x17]",
        "add x17, x16, #192",
        "st1w {{za3h.s[w12, 0]}}, p0, [x17]",
        "add x16, x16, {ldc}",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.lt 7b",
        "add x14, x14, {a_bs}",
        "add x15, x15, {c_bs}",
        "subs x11, x11, #1",
        "b.ne 3b",
        "add x22, x22, {b_qs}",
        "add x23, x23, #256",
        "subs x9, x9, #1",
        "b.ne 2b",
        "add x13, x13, {a_ps}",
        "add x24, x24, {b_ps}",
        "add x25, x25, {c_ps}",
        "subs x8, x8, #1",
        "b.ne 1b",
        "smstop",
        a = in(reg) a,
        a_ps = in(reg) a_ps * 4,
        a_bs = in(reg) a_bs * 4,
        b = in(reg) b,
        b_ps = in(reg) b_ps * 4,
        b_qs = in(reg) b_qs * 4,
        ldb = in(reg) ldb * 4,
        k = in(reg) k,
        c = in(reg) c,
        c_ps = in(reg) c_ps * 4,
        ldc = in(reg) ldc * 4,
        c_bs = in(reg) ldc * 64,
        np = in(reg) nplanes,
        nq = in(reg) npanels,
        nb = in(reg) nblocks,
        out("x8") _, out("x9") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
        out("x16") _, out("x17") _, out("x20") _, out("x22") _, out("x23") _, out("x24") _, out("x25") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack)
    )
    };
}

/// Integer element type of `kernel_planes_int`: 8-bit operands with the 4-way `SMOPA`
/// (`i8 x i8 -> i32`, four products per lane per instruction) or 16-bit operands with the
/// 2-way `SMOPA` (`i16 x i16 -> i32`, SME2). M4 implements both (`SME_I8I32`, `SME_I16I32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntKind {
    I8,
    I16,
}

impl IntKind {
    /// Operand values per 32-bit lane (the "way" of the outer product): 4 for i8, 2 for i16.
    pub fn way(self) -> usize {
        match self {
            IntKind::I8 => 4,
            IntKind::I16 => 2,
        }
    }
}

/// Integer version of `kernel_planes` (round 5, opt-in int8 lane): for every plane `p`, panel
/// `q` and row block `r`, `C_p[16 r .. + 16][64 q .. + 64] = A_p,r^T B_p,q` with `i32`
/// accumulation in the four ZA tiles (exact: no rounding, callers keep `k` small enough that no
/// sum overflows, e.g. `k * 127 * 127 < 2^31` for i8, `k * 32767 * 127 < 2^31` for i16 x i8
/// values).
/// * operands are bytes; with `w = kind.way()` an A block is `[ks][16][w]` (`ks = k / w` steps
///   of 64 bytes) at `a + p * a_ps + r * a_bs`, a B panel is `[ks][64][w]` (256 bytes per step,
///   step `kk` at `+ kk * ldb` bytes) at `b + p * b_ps + q * b_qs`;
/// * `C` is `i32`, row-major at `c + p * c_ps + (16 r) * ldc + 64 q` (`c_ps`, `ldc` in `i32`
///   elements), all 16 rows and 64 columns stored.
///
/// `a_ps`, `a_bs`, `b_ps`, `b_qs`, `ldb` are in bytes.
///
/// # Safety
/// * Callers check `available()` first; the CPU must implement SME2 (asserted at run time).
/// * `ks >= 1`, `nplanes, npanels, nblocks >= 1`.
/// * Every A block (`ks * 64` bytes) and B panel step (256 bytes) named above is readable;
///   every C tile row (64 `i32` at each of the 16 rows) is writable and not accessed by anyone
///   else during the call.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe fn kernel_planes_int(
    kind: IntKind,
    a: *const u8,
    a_ps: usize,
    a_bs: usize,
    b: *const u8,
    b_ps: usize,
    b_qs: usize,
    ldb: usize,
    ks: usize,
    c: *mut i32,
    c_ps: usize,
    ldc: usize,
    nplanes: usize,
    npanels: usize,
    nblocks: usize,
) {
    require_sme2();
    assert!(ks >= 1 && nplanes >= 1 && npanels >= 1 && nblocks >= 1, "sme::kernel_planes_int: shape");
    macro_rules! body {
        ($ptrue:literal, $ld:literal, $t:literal) => {
            // SAFETY: `require_sme2()` above guarantees the CPU implements SME2 (which includes
            // the 4-way i8 and 2-way i16 SMOPA), so every instruction below exists. Streaming
            // mode and ZA are entered and left inside this one asm block; all of v0-v31 /
            // p0-p15 and every general register written are declared clobbered; no stack.
            // Memory: exactly nplanes x npanels x nblocks tiles of `ks` steps each (all >= 1,
            // asserted); loads read the A blocks / B panel steps and stores write the C tiles of
            // this function's `# Safety` contract, which the caller upholds.
            unsafe {
                asm!(
                    ".arch_extension sme2",
                    "smstart",
                    "ptrue p0.s",
                    $ptrue,
                    "mov x8, {np}",
                    "mov x13, {a}",
                    "mov x24, {b}",
                    "mov x25, {c}",
                    "1:",
                    "mov x9, {nq}",
                    "mov x22, x24",
                    "mov x23, x25",
                    "2:",
                    "mov x11, {nb}",
                    "mov x14, x13",
                    "mov x15, x23",
                    "3:",
                    "zero {{za}}",
                    "mov x16, x14",
                    "mov x17, x22",
                    "lsr x20, {k}, #1",
                    "cbz x20, 5f",
                    "4:",
                    concat!($ld, " {{z0.", $t, "-z1.", $t, "}}, pn9/z, [x16]"),
                    concat!($ld, " {{z4.", $t, "-z7.", $t, "}}, pn9/z, [x17]"),
                    "add x17, x17, {ldb}",
                    concat!($ld, " {{z8.", $t, "-z11.", $t, "}}, pn9/z, [x17]"),
                    "add x17, x17, {ldb}",
                    concat!("smopa za0.s, p1/m, p1/m, z0.", $t, ", z4.", $t),
                    concat!("smopa za1.s, p1/m, p1/m, z0.", $t, ", z5.", $t),
                    concat!("smopa za2.s, p1/m, p1/m, z0.", $t, ", z6.", $t),
                    concat!("smopa za3.s, p1/m, p1/m, z0.", $t, ", z7.", $t),
                    concat!("smopa za0.s, p1/m, p1/m, z1.", $t, ", z8.", $t),
                    concat!("smopa za1.s, p1/m, p1/m, z1.", $t, ", z9.", $t),
                    concat!("smopa za2.s, p1/m, p1/m, z1.", $t, ", z10.", $t),
                    concat!("smopa za3.s, p1/m, p1/m, z1.", $t, ", z11.", $t),
                    "add x16, x16, #128",
                    "subs x20, x20, #1",
                    "b.ne 4b",
                    "5:",
                    "tbz {k}, #0, 6f",
                    concat!($ld, " {{z0.", $t, "}}, p1/z, [x16]"),
                    concat!($ld, " {{z4.", $t, "-z7.", $t, "}}, pn9/z, [x17]"),
                    concat!("smopa za0.s, p1/m, p1/m, z0.", $t, ", z4.", $t),
                    concat!("smopa za1.s, p1/m, p1/m, z0.", $t, ", z5.", $t),
                    concat!("smopa za2.s, p1/m, p1/m, z0.", $t, ", z6.", $t),
                    concat!("smopa za3.s, p1/m, p1/m, z0.", $t, ", z7.", $t),
                    "6:",
                    "mov w12, #0",
                    "mov x16, x15",
                    "7:",
                    "st1w {{za0h.s[w12, 0]}}, p0, [x16]",
                    "add x17, x16, #64",
                    "st1w {{za1h.s[w12, 0]}}, p0, [x17]",
                    "add x17, x16, #128",
                    "st1w {{za2h.s[w12, 0]}}, p0, [x17]",
                    "add x17, x16, #192",
                    "st1w {{za3h.s[w12, 0]}}, p0, [x17]",
                    "add x16, x16, {ldc}",
                    "add w12, w12, #1",
                    "cmp w12, #16",
                    "b.lt 7b",
                    "add x14, x14, {a_bs}",
                    "add x15, x15, {c_bs}",
                    "subs x11, x11, #1",
                    "b.ne 3b",
                    "add x22, x22, {b_qs}",
                    "add x23, x23, #256",
                    "subs x9, x9, #1",
                    "b.ne 2b",
                    "add x13, x13, {a_ps}",
                    "add x24, x24, {b_ps}",
                    "add x25, x25, {c_ps}",
                    "subs x8, x8, #1",
                    "b.ne 1b",
                    "smstop",
                    a = in(reg) a,
                    a_ps = in(reg) a_ps,
                    a_bs = in(reg) a_bs,
                    b = in(reg) b,
                    b_ps = in(reg) b_ps,
                    b_qs = in(reg) b_qs,
                    ldb = in(reg) ldb,
                    k = in(reg) ks,
                    c = in(reg) c,
                    c_ps = in(reg) c_ps * 4,
                    ldc = in(reg) ldc * 4,
                    c_bs = in(reg) ldc * 64,
                    np = in(reg) nplanes,
                    nq = in(reg) npanels,
                    nb = in(reg) nblocks,
                    out("x8") _, out("x9") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                    out("x16") _, out("x17") _, out("x20") _, out("x22") _, out("x23") _, out("x24") _, out("x25") _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                    out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
                    out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
                    options(nostack)
                )
            }
        };
    }
    match kind {
        IntKind::I8 => body!("ptrue p1.b\nptrue pn9.b", "ld1b", "b"),
        IntKind::I16 => body!("ptrue p1.h\nptrue pn9.h", "ld1h", "h"),
    }
}

/// A row-major output buffer that several threads write disjoint column ranges of.
#[derive(Clone, Copy)]
pub struct OutPtr {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: an `OutPtr` is only a pointer + length; every function that writes through it
// documents that concurrent users write disjoint elements (see `gemm_cols`).
unsafe impl Send for OutPtr {}
// SAFETY: as above.
unsafe impl Sync for OutPtr {}

impl OutPtr {
    pub fn new(c: &mut [f32]) -> Self {
        Self { ptr: c.as_mut_ptr(), len: c.len() }
    }

    /// # Safety
    /// `ptr` must be valid for reads and writes of `len` floats for as long as the `OutPtr` (or
    /// a copy) is used.
    pub unsafe fn from_raw(ptr: *mut f32, len: usize) -> Self {
        Self { ptr, len }
    }

    pub fn as_ptr(&self) -> *mut f32 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// `C[:, panels] = (bias) + X @ W` for the given panel range, X already packed (`pack_a` over
/// `m` rows), C row-major with leading dimension `ldc` (`ldc >= w.n`). With `acc`, C's existing
/// values are the starting point (`C += X @ W`; no bias allowed then).
///
/// # Safety
/// `c` must stay valid for the call, and no other thread may read or write the columns
/// `[panels.start * 64, min(panels.end * 64, n))` of rows `[0, m)` of `c` during the call
/// (threads splitting one GEMM pass disjoint panel ranges). `c` must be valid (`OutPtr`
/// contract). Panics without SME2 (see `kernel`).
pub unsafe fn gemm_cols(apack: &[f32], m: usize, w: &PackedB, panels: Range<usize>, c: OutPtr, ldc: usize, acc: bool) {
    if m == 0 || panels.is_empty() {
        return;
    }
    let k = w.k;
    let nblocks = m.div_ceil(MR);
    assert!(apack.len() >= nblocks * k * MR, "gemm: packed A too short");
    assert!(panels.end <= w.panels() && ldc >= w.n, "gemm: panels / ldc");
    assert!(c.len >= (m - 1) * ldc + w.n, "gemm: C out of bounds");
    assert!(!(acc && w.bias.is_some()), "gemm: acc with bias");
    assert!(k >= 1);
    let last_rows = m - (nblocks - 1) * MR;
    for q in panels {
        let ncols = NR.min(w.n - q * NR);
        let bias = w.bias.as_ref().map_or(std::ptr::null(), |b| b[q * NR..].as_ptr());
        // SAFETY: A spans nblocks * k * 16 floats (checked); the panel is k * 64 floats with
        // ldb = 64; the bias slice has >= 64 floats left (padded to panels * 64); C rows < m and
        // columns q*64 + col < q*64 + ncols <= n are inside c (checked span) and, by this
        // function's contract, not accessed by anyone else. `c.ptr` is valid for `c.len` floats
        // (`OutPtr` contract). The shape (k >= 1, 1 <= last_rows <= 16, 1 <= ncols <= 64,
        // nblocks >= 1) holds by construction.
        unsafe {
            kernel(
            apack.as_ptr(),
            k * MR,
            w.panel(q).as_ptr(),
            NR,
            k,
            c.ptr.add(q * NR),
            ldc,
            MR * ldc,
            nblocks,
            last_rows,
            ncols,
            bias,
            if acc { Store::RowsAcc } else { Store::Rows },
            )
        };
    }
}

/// Panel `q` of `Y = (bias) + X @ W`, written straight into the packed-A layout of `Y` (what
/// `pack_a(Y)` would produce: block `b`, column `j` at `out[(b * w.n + j) * 16 ..][..16]`), so `Y`
/// can feed the next GEMM without a packing pass. Needs `w.n % 64 == 0`. Rows past `m` in the
/// last block are not written.
///
/// # Safety
/// No other thread may access columns `[64 q, 64 q + 64)` of any block of `out` during the call;
/// `out` must be valid (`OutPtr` contract). Panics without SME2 (see `kernel`).
pub unsafe fn gemm_panel_packed(apack: &[f32], m: usize, w: &PackedB, q: usize, out: OutPtr) {
    if m == 0 {
        return;
    }
    let k = w.k;
    let nblocks = m.div_ceil(MR);
    assert!(w.n % NR == 0 && q < w.panels(), "gemm_panel_packed: n / panel");
    assert!(apack.len() >= nblocks * k * MR && out.len >= nblocks * w.n * MR, "gemm_panel_packed: bounds");
    let bias = w.bias.as_ref().map_or(std::ptr::null(), |b| b[q * NR..].as_ptr());
    // SAFETY: A and the panel are in bounds as in `gemm_cols`; Cols stores write
    // out[b * n * 16 + (64 q + j) * 16 + r] for b < nblocks, j < 64, r < 16, all < nblocks * n * 16
    // (checked), and by contract nobody else touches these columns; `out.ptr` is valid for
    // `out.len` floats (`OutPtr` contract).
    unsafe { kernel(apack.as_ptr(), k * MR, w.panel(q).as_ptr(), NR, k, out.ptr.add(q * NR * MR), MR, w.n * MR, nblocks, m - (nblocks - 1) * MR, NR, bias, Store::Cols) };
}

/// Single-threaded `C = (bias) + X @ W` into a row-major `c` (`ldc = w.n`), packing X into
/// `scratch`.
pub fn gemm(x: &[f32], m: usize, lda: usize, w: &PackedB, c: &mut [f32], scratch: &mut Vec<f32>) {
    assert!(available(), "sme::gemm without SME2");
    pack_a(x, lda, m, w.k, scratch);
    assert!(c.len() >= m * w.n);
    // SAFETY: `c` is exclusively borrowed for the call, so nobody else accesses it.
    unsafe { gemm_cols(scratch, m, w, 0..w.panels(), OutPtr::new(c), w.n, false) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = bias.map_or(0.0, |b| b[j]);
                for p in 0..k {
                    s = x[i * k + p].mul_add(w[p * n + j], s);
                }
                y[i * n + j] = s;
            }
        }
        y
    }

    #[test]
    fn gemm_bit_exact_vs_fma_chain() {
        if !available() {
            return;
        }
        let mut s = Vec::new();
        for &(m, k, n) in &[(1usize, 1usize, 1usize), (13, 768, 200), (16, 64, 64), (17, 63, 130), (40, 5, 50), (33, 2048, 70)] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            let w: Vec<f32> = (0..k * n).map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.007).collect();
            let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.1 - 2.0).collect();
            for bias in [None, Some(&b[..])] {
                let pw = PackedB::new(&w, k, n, bias);
                let mut c = vec![f32::NAN; m * n];
                gemm(&x, m, k, &pw, &mut c, &mut s);
                let want = naive(&x, m, k, &w, n, bias);
                assert_eq!(c, want, "m={m} k={k} n={n} bias={}", bias.is_some());
            }
            // accumulate mode: C0 + X @ W
            let pw = PackedB::new(&w, k, n, None);
            let mut c: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32).collect();
            pack_a(&x, k, m, k, &mut s);
            // SAFETY: exclusive borrow of c.
            unsafe { gemm_cols(&s, m, &pw, 0..pw.panels(), OutPtr::new(&mut c), n, true) };
            let mut want = vec![0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = ((i * n + j) % 7) as f32;
                    for p in 0..k {
                        acc = x[i * k + p].mul_add(w[p * n + j], acc);
                    }
                    want[i * n + j] = acc;
                }
            }
            assert_eq!(c, want, "acc m={m} k={k} n={n}");
        }
    }

    #[test]
    fn gemv_tail_bit_exact_vs_fma_chain() {
        if !available() {
            return;
        }
        for &(k, ldw) in &[(4usize, 1024usize), (256, 1024), (256, 1100)] {
            let h: Vec<f32> = (0..k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            let w: Vec<f32> = (0..k * ldw).map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.007).collect();
            for ng in 1..=16 {
                let mut out = vec![f32::NAN; 1024];
                // SAFETY: sizes as documented; exclusive output.
                unsafe { gemv_tail(h.as_ptr(), w.as_ptr(), ldw, k, ng, out.as_mut_ptr()) };
                for c in 0..1024 {
                    if c < 64 * (16 - ng) {
                        assert!(out[c].is_nan(), "written outside the tail: ng={ng} c={c}");
                        continue;
                    }
                    let mut acc = 0f32;
                    for p in 0..k {
                        acc = h[p].mul_add(w[p * ldw + c], acc);
                    }
                    assert_eq!(out[c].to_bits(), acc.to_bits(), "k={k} ldw={ldw} ng={ng} c={c}");
                }
            }
        }
    }

    #[test]
    fn kernel_panels_bit_exact_vs_fma_chain() {
        if !available() {
            return;
        }
        let (k, np) = (256usize, 5usize);
        let b_ps = k * 64 + 8; // panels apart
        let w: Vec<f32> = (0..np * b_ps).map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.007).collect();
        for rows in [1usize, 2, 8, 16] {
            let x: Vec<f32> = (0..rows * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            let mut pa = Vec::new();
            pack_a(&x, k, rows, k, &mut pa);
            let ldc = np * 64 + 3;
            let mut c = vec![f32::NAN; rows * ldc];
            // SAFETY: sizes as documented; exclusive output.
            unsafe { kernel_panels(pa.as_ptr(), w.as_ptr(), 64, b_ps, k, c.as_mut_ptr(), ldc, 64, np, rows) };
            for r in 0..rows {
                for q in 0..np {
                    for j in 0..64 {
                        let mut acc = 0f32;
                        for p in 0..k {
                            acc = x[r * k + p].mul_add(w[q * b_ps + p * 64 + j], acc);
                        }
                        assert_eq!(c[r * ldc + q * 64 + j].to_bits(), acc.to_bits(), "rows {rows} r {r} q {q} j {j}");
                    }
                }
            }
        }
    }

    #[test]
    fn kernel_planes_bit_exact_vs_fma_chain() {
        if !available() {
            return;
        }
        for &(k, np, nq, nb, ldb) in &[(1usize, 1usize, 1usize, 1usize, 64usize), (7, 3, 2, 2, 64), (128, 2, 2, 3, 64), (47, 1, 3, 2, 200)] {
            let (a_bs, a_ps) = (k * 16 + 16, (k * 16 + 16) * nb + 32);
            let (b_qs, b_ps) = (k * ldb + 8, (k * ldb + 8) * nq + 24);
            let ldc = nq * 64 + 5;
            let c_ps = 16 * nb * ldc + 40;
            let a: Vec<f32> = (0..np * a_ps).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            let b: Vec<f32> = (0..np * b_ps).map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.007).collect();
            let mut c = vec![f32::NAN; np * c_ps];
            // SAFETY: sizes as documented; exclusive output.
            unsafe { kernel_planes(a.as_ptr(), a_ps, a_bs, b.as_ptr(), b_ps, b_qs, ldb, k, c.as_mut_ptr(), c_ps, ldc, np, nq, nb) };
            for p in 0..np {
                for r in 0..nb {
                    for i in 0..16 {
                        for j in 0..nq * 64 {
                            let (q, jj) = (j / 64, j % 64);
                            let mut acc = 0f32;
                            for kk in 0..k {
                                acc = a[p * a_ps + r * a_bs + kk * 16 + i].mul_add(b[p * b_ps + q * b_qs + kk * ldb + jj], acc);
                            }
                            assert_eq!(c[p * c_ps + (16 * r + i) * ldc + j].to_bits(), acc.to_bits(), "k {k} p {p} r {r} i {i} j {j}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn kernel_planes_int_exact() {
        if !available() {
            return;
        }
        for kind in [IntKind::I8, IntKind::I16] {
            let w = kind.way();
            let eb = 4 / w; // bytes per element
            for &(ks, np, nq, nb) in &[(1usize, 1usize, 1usize, 1usize), (3, 2, 2, 3), (32, 3, 2, 2), (64, 1, 4, 1)] {
                let a_bs = ks * 64 + 64;
                let a_ps = a_bs * nb + 128;
                let ldb = 256 + 64;
                let b_qs = ks * ldb + 128;
                let b_ps = b_qs * nq + 64;
                let ldc = nq * 64 + 3;
                let c_ps = 16 * nb * ldc + 40;
                let mut seed = 7u64;
                let mut rnd = |m: i64| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as i64 % (2 * m + 1)) - m
                };
                let mx = if kind == IntKind::I8 { 127 } else { 32767 };
                let mut a = vec![0u8; np * a_ps];
                let mut b = vec![0u8; np * b_ps];
                let put = |buf: &mut [u8], off: usize, v: i64| {
                    if eb == 1 {
                        buf[off] = v as i8 as u8;
                    } else {
                        buf[off..off + 2].copy_from_slice(&(v as i16).to_le_bytes());
                    }
                };
                let get = |buf: &[u8], off: usize| -> i64 { if eb == 1 { buf[off] as i8 as i64 } else { i16::from_le_bytes([buf[off], buf[off + 1]]) as i64 } };
                for x in (0..a.len()).step_by(eb) {
                    let v = rnd(mx);
                    put(&mut a, x, v);
                }
                for x in (0..b.len()).step_by(eb) {
                    let v = rnd(if kind == IntKind::I8 { 127 } else { 200 });
                    put(&mut b, x, v);
                }
                let mut c = vec![i32::MIN; np * c_ps];
                // SAFETY: sizes as documented; exclusive output.
                unsafe { kernel_planes_int(kind, a.as_ptr(), a_ps, a_bs, b.as_ptr(), b_ps, b_qs, ldb, ks, c.as_mut_ptr(), c_ps, ldc, np, nq, nb) };
                for p in 0..np {
                    for r in 0..nb {
                        for i in 0..16 {
                            for j in 0..nq * 64 {
                                let (q, jj) = (j / 64, j % 64);
                                let mut acc = 0i64;
                                for kk in 0..ks {
                                    for l in 0..w {
                                        let av = get(&a, p * a_ps + r * a_bs + kk * 64 + (i * w + l) * eb);
                                        let bv = get(&b, p * b_ps + q * b_qs + kk * ldb + (jj * w + l) * eb);
                                        acc += av * bv;
                                    }
                                }
                                assert_eq!(c[p * c_ps + (16 * r + i) * ldc + j] as i64, acc, "{kind:?} ks {ks} p {p} r {r} i {i} j {j}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cols_store_layout() {
        if !available() {
            return;
        }
        let (m, k, n) = (20usize, 9usize, 64usize);
        let x: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.5).collect();
        let w: Vec<f32> = (0..k * n).map(|i| (i % 11) as f32).collect();
        let pw = PackedB::new(&w, k, n, None);
        let mut s = Vec::new();
        pack_a(&x, k, m, k, &mut s);
        let blocks = m.div_ceil(MR);
        let mut out = vec![-1f32; blocks * n * MR];
        // SAFETY: out holds blocks * 64 columns * 16 rows; exclusive.
        unsafe { kernel(s.as_ptr(), k * MR, pw.panel(0).as_ptr(), NR, k, out.as_mut_ptr(), MR, n * MR, blocks, m - (blocks - 1) * MR, n, std::ptr::null(), Store::Cols) };
        let want = naive(&x, m, k, &w, n, None);
        for i in 0..m {
            for j in 0..n {
                assert_eq!(out[(i / MR) * n * MR + j * MR + i % MR], want[i * n + j]);
            }
        }
    }
}

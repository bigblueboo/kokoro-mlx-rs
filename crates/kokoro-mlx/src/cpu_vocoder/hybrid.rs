//! Entry points of the CPU engine for the hybrid decoder (`Decoder::forward_hybrid`): single
//! generator branches that are independent of the GPU's main path until a join.
//!
//! * `noise_branch(i, ..)`: `noise_res[i](noise_convs[i](har), s)`, the source branch of stage
//!   `i`, which the GPU adds to the upsampled signal (`ups_epilogue`). It depends only on the
//!   harmonic spectrum and the style.
//! * `mrf_resblock(i, j, ..)`: one MRF resblock of stage `i` on a given stage input (priced for
//!   round 4c; not used by the hybrid decoder).
//!
//! Both run on a team of `workers` threads (the caller is worker 0) with the same blocks,
//! statistics merge order and kernels as `CpuAcoustic::forward`, so the output does not depend
//! on the team size or on timing.

use super::conv::{block_stats, slot_len, Epi, Scratch, Stats};
use super::team::{self, Buf};
use super::{rb_style, CpuAcoustic, ROWS};
use anyhow::{ensure, Result};

/// Reusable host buffers of the side branch (one per concurrent caller).
#[derive(Default)]
pub struct SideScratch {
    /// harmonic spectrum with the engine's zero rows: `[3 + th + 2][22]`
    har: Vec<f32>,
    xn: Vec<f32>,
    xt: Vec<f32>,
    slots: [Vec<f32>; 3],
}

fn grow(v: &mut Vec<f32>, n: usize) -> Buf {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    Buf::of(&mut v[..n])
}

impl CpuAcoustic {
    /// Signal lengths of the two generator stages for `frames` decoder frames: `(t0, th)`, with
    /// `th` = STFT frames of the harmonic source = stage-1 length.
    pub fn stage_lengths(&self, frames: usize) -> (usize, usize) {
        let t2 = 2 * frames;
        let t0 = self.ups[0].out_len(t2, false);
        (t0, self.ups[1].out_len(t0, true))
    }

    /// Channels of stage `i` (256, 128).
    pub fn stage_channels(&self, i: usize) -> usize {
        self.ups[i].cout
    }

    /// Stage `i`'s noise branch `noise_res[i](noise_convs[i](har), s)` into `out` (`[t_i][C_i]`,
    /// row-major, i.e. the MLX `[1, t_i, C_i]` layout). `har`: the harmonic spectrum `[th][22]`
    /// (magnitudes then phases, as `Generator::harmonic_spec` returns it), `s`: `s_dec` `[128]`.
    #[allow(clippy::too_many_arguments)]
    pub fn noise_branch(&self, i: usize, har: &[f32], frames: usize, s: &[f32], workers: usize, out: &mut [f32], sc: &mut SideScratch) -> Result<()> {
        ensure!(i < 2, "noise_branch: stage {i}");
        let (t0, th) = self.stage_lengths(frames);
        let t = [t0, th][i];
        let c = self.stage_channels(i);
        ensure!(har.len() == th * 22, "noise_branch: har has {} values, expected {th} x 22", har.len());
        ensure!(s.len() == 128, "noise_branch: s must have 128 values");
        ensure!(out.len() == t * c, "noise_branch: out has {} values, expected {t} x {c}", out.len());
        // the engine's layout: 3 zero rows in front (noise_convs.0's padding), 2 behind
        let hb = grow(&mut sc.har, (th + 5) * 22);
        {
            // SAFETY: no team is running; this is the only view of sc.har.
            let h = unsafe { hb.part(0, (th + 5) * 22) };
            h[..3 * 22].fill(0.0);
            h[3 * 22..(3 + th) * 22].copy_from_slice(har);
            h[(3 + th) * 22..].fill(0.0);
        }
        let style = rb_style(&self.noise_res[i], s);
        let xn = grow(&mut sc.xn, t * c);
        let xt = grow(&mut sc.xt, t * c);
        let nb = self.max_blocks(t0, th);
        let slots: Vec<Buf> = sc.slots.iter_mut().map(|v| grow(v, nb * slot_len(256))).collect();
        let xa = Buf::of(out);
        team::run(workers, |ctx| {
            let mut scr = Scratch::default();
            if i == 0 {
                self.noise_conv0(ctx, t, hb, xn, slots[2]);
            } else {
                self.noise_conv1(ctx, t, hb, xn, slots[2]);
            }
            ctx.barrier();
            let st = self.slot_stats(slots[2], t.div_ceil(ROWS), c);
            self.resblock(ctx, &self.noise_res[i], &style, t, xn, &st, xt, xa, None, Epi::Store, &slots[..2], &mut scr);
        });
        Ok(())
    }

    /// MRF resblock `j` of stage `i` (`resblocks[3 i + j]`) on the stage input `x` (`[t][C_i]`,
    /// the upsampled signal plus the noise branch) into `out` (`[t][C_i]`).
    #[allow(clippy::too_many_arguments)]
    pub fn mrf_resblock(&self, i: usize, j: usize, x: &[f32], t: usize, s: &[f32], workers: usize, out: &mut [f32], sc: &mut SideScratch) -> Result<()> {
        ensure!(i < 2 && j < 3, "mrf_resblock: stage {i}, branch {j}");
        let c = self.stage_channels(i);
        ensure!(x.len() == t * c && out.len() == t * c, "mrf_resblock: sizes");
        ensure!(s.len() == 128, "mrf_resblock: s must have 128 values");
        let rb = &self.resblocks[3 * i + j];
        let style = rb_style(rb, s);
        let xt = grow(&mut sc.xt, t * c);
        // `resblock` only reads `xin` (j == 0 conv1 input and conv2 residual), never mutates it,
        // so we read `x` directly without copying (saves ~30 MB copy at stage 1 on 12.5 s clips).
        let xin = Buf::of_ref(x);
        let nb = rb.conv1.iter().chain(&rb.conv2).map(|cv| cv.blocks(t)).max().unwrap_or(1).max(t.div_ceil(ROWS));
        let slots: Vec<Buf> = sc.slots.iter_mut().map(|v| grow(v, nb * slot_len(c))).collect();
        let xa = Buf::of(out);
        team::run(workers, |ctx| {
            let mut scr = Scratch::default();
            // input statistics in ROWS-row blocks, as the upsampling epilogue computes them
            {
                // SAFETY: xin is read-only in this phase; slot `blk` belongs to the claimer of block `blk`.
                let xr = unsafe { xin.read() };
                let w = slot_len(c);
                let mut rows = vec![];
                for blk in ctx.items(t.div_ceil(ROWS)) {
                    let (r0, r1) = (blk * ROWS, ((blk + 1) * ROWS).min(t));
                    rows.clear();
                    rows.extend((0..r1 - r0).map(|k| (k, k)));
                    // SAFETY: as above.
                    block_stats(&xr[r0 * c..r1 * c], &rows, c, unsafe { slots[2].part(blk * w, (blk + 1) * w) });
                }
            }
            ctx.barrier();
            let st: Stats = self.slot_stats(slots[2], t.div_ceil(ROWS), c);
            self.resblock(ctx, rb, &style, t, xin, &st, xt, xa, None, Epi::Store, &slots[..2], &mut scr);
        });
        Ok(())
    }
}

//! Pipelined conv pass of the SME path (round 4c).
//!
//! A conv's blocks go through three stages, each a task that any worker may run:
//! `F` (NEON: prologue + forward transform into the block's slot), `S` (SME unit: mixing GEMM
//! and, for the FFT path, the inverse GEMM) and `E` (NEON: epilogue + statistics). A P
//! cluster has one SME unit, shared by its cores, so `S` tasks run under a per-cluster token:
//! a worker that gets its cluster's token runs `S` tasks back to back while any are ready, and
//! the cluster's other cores run `F` and `E` tasks meanwhile. That keeps the SME units busy
//! without four cores queueing on one unit (round 4c log).
//!
//! Blocks live in a ring of `K` slots (block `b` in slot `b % K`): `F(b)` waits until `E(b - K)`
//! has finished. Every task computes the same bits whoever runs it and whenever it runs (the
//! block geometry is a function of the conv and `t` only, statistics go to per-block slots), so
//! the output does not depend on the team size or on timing.
//!
//! Per-block states carry a generation (a new one for every pass), so the shared state never
//! needs a reset between passes.

use super::conv::{Aff, GenConv, Io, Scratch};
use super::team::Ctx;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};

const F_RUN: u64 = 1;
const F_DONE: u64 = 2;
const S_RUN: u64 = 3;
const S_DONE: u64 = 4;
const E_RUN: u64 = 5;
const E_DONE: u64 = 6;

/// SME tokens of one cluster: how many workers run S tasks on its unit right now.
#[repr(align(128))]
struct Token(AtomicUsize);

/// In-flight blocks (F claimed, E not finished) owned by one cluster.
#[repr(align(128))]
struct Inflight(AtomicUsize);

/// Shared state of the pipelined passes of one forward call (`prepare` before `team::run`,
/// then `&Pipe` from every worker).
pub(crate) struct Pipe {
    /// incremented by `prepare` (one per forward call)
    epoch: u64,
    /// per block: generation << 8 | stage
    state: Vec<AtomicU64>,
    /// per block: the cluster that ran its last finished stage (its data sits in that cluster's
    /// L2), for cluster-affine claiming; scheduling only, never affects the bits
    home: Vec<AtomicU8>,
    /// generation (low 32 bits) << 32 | next block to start
    next_f: AtomicU64,
    /// generation (low 32 bits) << 32 | blocks finished
    done: AtomicU64,
    /// SME unit tokens: P cluster 0, P cluster 1, E cluster
    token: [Token; 3],
    /// round 5 (`Knobs`): per block, the cluster whose worker claimed its F task (its owner);
    /// per cluster, its in-flight blocks
    own: Vec<AtomicU8>,
    inflight: [Inflight; 3],
    slots: Vec<UnsafeCell<Vec<f32>>>,
    /// diagnostics (`KOKORO_CPU_ACOUSTIC_PROFILE=3`): S tasks per cluster, nanoseconds of
    /// F / S / E work and of waiting; [8 + 3 i + cl]: ns of F (i = 0) / E (i = 1) tasks and F
    /// task counts (i = 2) per cluster
    pub(crate) diag: [AtomicU64; 17],
}

// SAFETY: the slot buffers are handed from task to task through the release / acquire stage
// transitions of `state` (F(b) writes slot b % K, then S(b), then E(b) use it; F(b + K) starts
// only after E(b) is done), so no two threads ever access one slot concurrently; everything
// else is atomics.
unsafe impl Sync for Pipe {}

impl Default for Pipe {
    fn default() -> Self {
        Pipe {
            epoch: 0,
            state: vec![],
            home: vec![],
            next_f: AtomicU64::new(0),
            done: AtomicU64::new(0),
            token: [Token(AtomicUsize::new(0)), Token(AtomicUsize::new(0)), Token(AtomicUsize::new(0))],
            own: vec![],
            inflight: [Inflight(AtomicUsize::new(0)), Inflight(AtomicUsize::new(0)), Inflight(AtomicUsize::new(0))],
            slots: vec![],
            diag: Default::default(),
        }
    }
}

/// Slots in the ring for a team of `nw` (env `KOKORO_CPU_PIPE_SLOTS` overrides).
/// Unstarted blocks below which E-cluster workers stop taking tasks (env
/// `KOKORO_CPU_PIPE_TAIL_E`, default 2 per worker).
fn tail_e(nw: usize) -> usize {
    std::env::var("KOKORO_CPU_PIPE_TAIL_E").ok().and_then(|v| v.parse::<usize>().ok()).map_or(2 * nw, |m| m * nw)
}

/// Cluster-affine claiming (env `KOKORO_CPU_PIPE_AFFINE=0` turns it off).
fn affine() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("KOKORO_CPU_PIPE_AFFINE").is_ok_and(|v| v == "0"))
}

/// Round 5 scheduling knobs (scheduling only: none of them changes what a task computes).
/// * `KOKORO_CPU_SME_TOKENS` (default 1): workers per P cluster that may run S tasks at once.
/// * `KOKORO_CPU_PIPE_CL_SLOTS` (default 0 = off): most in-flight blocks per cluster, which
///   bounds the transform-domain working set each cluster's L2 holds.
/// * `KOKORO_CPU_PIPE_STRICT=1`: a block's S and E tasks run only on the cluster that ran its F
///   task, and E-cluster workers take no F tasks (fallback after a 500 us idle spell, so the
///   pass always progresses).
#[derive(Clone, Copy)]
struct Knobs {
    tokens: usize,
    cl_slots: usize,
    strict: bool,
}

fn knobs() -> Knobs {
    static V: std::sync::OnceLock<Knobs> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let num = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Knobs { tokens: num("KOKORO_CPU_SME_TOKENS", 1).max(1), cl_slots: num("KOKORO_CPU_PIPE_CL_SLOTS", 0), strict: std::env::var("KOKORO_CPU_PIPE_STRICT").is_ok_and(|v| v == "1") }
    })
}

/// The SME conv path runs pipelined (default), or with `KOKORO_CPU_PIPE=0` block by block on
/// one worker each (`GenConv::run`; F, S, E of a block on the same core).
fn piped() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("KOKORO_CPU_PIPE").is_ok_and(|v| v == "0"))
}

pub(crate) fn slots_for(nw: usize) -> usize {
    std::env::var("KOKORO_CPU_PIPE_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(nw + 3).max(2)
}

impl Pipe {
    /// Size for passes of up to `max_blocks` blocks with `nslots` slots; a new epoch.
    pub(crate) fn prepare(&mut self, max_blocks: usize, nslots: usize) {
        self.epoch += 1;
        if self.state.len() < max_blocks {
            self.state.resize_with(max_blocks, || AtomicU64::new(0));
            self.home.resize_with(max_blocks, || AtomicU8::new(0));
            self.own.resize_with(max_blocks, || AtomicU8::new(0));
        }
        while self.slots.len() < nslots {
            self.slots.push(UnsafeCell::new(vec![]));
        }
        self.slots.truncate(nslots);
        for d in &self.diag {
            d.store(0, Ordering::Relaxed);
        }
    }

    fn k(&self) -> usize {
        self.slots.len()
    }

    /// Whether no F task can start now (all started, or the next one's slot is still busy):
    /// then a worker may as well run another cluster's E task.
    fn next_f_blocked(&self, g32: u64, nb: usize, k: usize, e_done: u64, state: &[AtomicU64]) -> bool {
        let v = self.next_f.load(Ordering::Acquire);
        let f = if v >> 32 == g32 { (v & 0xffff_ffff) as usize } else { 0 };
        f >= nb || (f >= k && state[f - k].load(Ordering::Acquire) != e_done)
    }
}

/// Per-worker pass counter (every worker makes the same sequence of pipelined passes).
#[derive(Default)]
pub(crate) struct PipeLocal {
    passes: u64,
}

impl GenConv {
    /// This worker's part of the conv, pipelined (module documentation) when the conv runs the
    /// SME path at this length, else `run`. Every worker must call this; it returns once every
    /// block is finished (callers still end the phase with a barrier, as after `run`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_piped(&self, ctx: &Ctx, t: usize, aff: Option<&Aff>, io: &Io, sc: &mut Scratch, pipe: &Pipe, pl: &mut PipeLocal) {
        if !self.is_sme(t) || pipe.k() < 2 || ctx.nw == 1 || !piped() {
            self.run(ctx, t, aff, io, sc);
            return;
        }
        let cv = self.variant(t);
        pl.passes += 1;
        let gen = (pipe.epoch << 24) | (pl.passes & 0xff_ffff);
        let g32 = gen & 0xffff_ffff;
        let tag = |st: u64| (gen << 8) | st;
        let nb = cv.blocks(t);
        assert!(nb <= pipe.state.len(), "pipe: {nb} blocks > {}", pipe.state.len());
        let k = pipe.k();
        let diag = super::conv::PARTS_ON.load(Ordering::Relaxed);
        let clock = || if diag { Some(std::time::Instant::now()) } else { None };
        let lap = |i: usize, t0: Option<std::time::Instant>| {
            if let Some(t0) = t0 {
                pipe.diag[i].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        };
        // started blocks (`next_f` of this generation)
        let started = || {
            let v = pipe.next_f.load(Ordering::Acquire);
            if v >> 32 == g32 {
                (v & 0xffff_ffff) as usize
            } else {
                0
            }
        };
        // the lowest block in stage `from` whose home is `cl` (any home when `cl` is None, or
        // home E for a P cluster: the E cluster's L2 is no better placed for anyone)
        let kn = knobs();
        let claim_on = |from: u64, to: u64, cl: Option<usize>| -> Option<usize> {
            let hi = started().min(nb);
            let lo = hi.saturating_sub(k);
            (lo..hi).find(|&b| {
                pipe.state[b].load(Ordering::Relaxed) == tag(from)
                    && cl.is_none_or(|c| {
                        if kn.strict {
                            return pipe.own[b].load(Ordering::Relaxed) as usize == c;
                        }
                        let h = pipe.home[b].load(Ordering::Relaxed) as usize;
                        h == c || h == 2
                    })
                    && pipe.state[b].compare_exchange(tag(from), tag(to), Ordering::Acquire, Ordering::Relaxed).is_ok()
            })
        };
        let affine = affine();
        // F claims count against the claiming cluster's in-flight budget (`Knobs::cl_slots`)
        let claim_f = |cl: usize, force: bool| -> Option<usize> {
            let limited = kn.cl_slots > 0 && !force;
            if limited && pipe.inflight[cl].0.fetch_add(1, Ordering::AcqRel) >= kn.cl_slots {
                pipe.inflight[cl].0.fetch_sub(1, Ordering::AcqRel);
                return None;
            }
            loop {
                let v = pipe.next_f.load(Ordering::Acquire);
                let f = if v >> 32 == g32 { (v & 0xffff_ffff) as usize } else { 0 };
                if f >= nb || (f >= k && pipe.state[f - k].load(Ordering::Acquire) != tag(E_DONE)) {
                    if limited {
                        pipe.inflight[cl].0.fetch_sub(1, Ordering::AcqRel);
                    }
                    return None;
                }
                if pipe.next_f.compare_exchange(v, (g32 << 32) | (f as u64 + 1), Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                    if !limited {
                        pipe.inflight[cl].0.fetch_add(1, Ordering::AcqRel);
                    }
                    pipe.own[f].store(cl as u8, Ordering::Relaxed);
                    pipe.state[f].store(tag(F_RUN), Ordering::Relaxed);
                    return Some(f);
                }
            }
        };
        let finished = || {
            let v = pipe.done.load(Ordering::Acquire);
            v >> 32 == g32 && (v & 0xffff_ffff) as usize == nb
        };
        let slot = |b: usize| -> &mut Vec<f32> {
            // SAFETY: the caller owns block b's current stage (claimed through `state` /
            // `next_f`), and the ring protocol gives the stage owner of block b exclusive use
            // of slot b % k (module documentation).
            unsafe { &mut *pipe.slots[b % k].get() }
        };
        let tail_e = tail_e(ctx.nw);
        let mut idle_since: Option<std::time::Instant> = None;
        let mut spins = 0u32;
        let trace = diag && std::env::var("KOKORO_CPU_PIPE_TRACE").is_ok();
        let tpass = std::time::Instant::now();
        let mut cnt = [0usize; 3];
        let mut busy = [0f64; 3];
        let mut cls = [0usize; 3];
        loop {
            let cl = crate::cpu_team::cluster_of(crate::cpu_team::cpu_now());
            if trace {
                cls[cl] += 1;
            }
            // 1. S tasks under this cluster's SME token (E-cluster workers only when idle)
            // an S task on the E cluster's SME unit takes ~5x as long and holds up its block, so
            // E-cluster workers run one only if nothing else has moved for a while (progress
            // when every worker sits on the E cluster)
            let may_sme = cl < 2 || idle_since.is_some_and(|t0| t0.elapsed().as_micros() > 2000);
            let max_tok = if cl < 2 { kn.tokens } else { 1 };
            let got_token = may_sme && {
                let tk = &pipe.token[cl].0;
                let mut cur = tk.load(Ordering::Relaxed);
                loop {
                    if cur >= max_tok {
                        break false;
                    }
                    match tk.compare_exchange_weak(cur, cur + 1, Ordering::Acquire, Ordering::Relaxed) {
                        Ok(_) => break true,
                        Err(v) => cur = v,
                    }
                }
            };
            // strict ownership: a block's S / E stay on its owner cluster unless this worker has
            // been idle for a while (progress)
            let lost = kn.strict && idle_since.is_some_and(|t0| t0.elapsed().as_micros() > 500);
            if got_token {
                let mut did = false;
                // own-cluster blocks; another cluster's only after a short idle spell (its
                // SME unit is behind)
                let steal = if kn.strict { lost } else { !affine || cl == 2 || idle_since.is_some_and(|t0| t0.elapsed().as_micros() > 30) };
                while let Some(b) = claim_on(F_DONE, S_RUN, if steal { None } else { Some(cl) }) {
                    let t0 = clock();
                    let mut dg = super::diag::start();
                    let g = cv.sme_geom(b, t);
                    let (nz, _) = cv.sme_buf_lens(&g);
                    let buf = slot(b);
                    let (z, y) = buf.split_at_mut(nz);
                    cv.sme_mix(&g, z, y);
                    super::diag::lap(super::diag::Cat::SmeS, &mut dg);
                    pipe.home[b].store(cl as u8, Ordering::Relaxed);
                    pipe.state[b].store(tag(S_DONE), Ordering::Release);
                    if let Some(t0) = t0 {
                        cnt[1] += 1;
                        busy[1] += t0.elapsed().as_secs_f64() * 1e6;
                    }
                    lap(1, t0);
                    if diag {
                        pipe.diag[4 + cl].fetch_add(1, Ordering::Relaxed);
                    }
                    did = true;
                }
                pipe.token[cl].0.fetch_sub(1, Ordering::Release);
                if did {
                    idle_since = None;
                    continue;
                }
            }
            // E-cluster cores run F / E tasks ~3x slower than P cores: they help only while
            // many blocks are still to start, not in the tail of the pass, where a slow task
            // would hold up the end (or after a long idle spell, as a progress guarantee)
            let slow_ok = cl < 2 || nb - started().min(nb) >= tail_e || idle_since.is_some_and(|t0| t0.elapsed().as_micros() > 2000);
            // 2. E tasks (they free slots)
            if !slow_ok {
            } else if let Some(b) = if kn.strict {
                claim_on(S_DONE, E_RUN, Some(cl)).or_else(|| if lost { claim_on(S_DONE, E_RUN, None) } else { None })
            } else {
                claim_on(S_DONE, E_RUN, if affine && cl < 2 { Some(cl) } else { None }).or_else(|| if affine && cl < 2 && pipe.next_f_blocked(g32, nb, k, tag(E_DONE), &pipe.state) { claim_on(S_DONE, E_RUN, None) } else { None })
            } {
                let t0 = clock();
                let mut dg = super::diag::start();
                let g = cv.sme_geom(b, t);
                let (nz, _) = cv.sme_buf_lens(&g);
                let buf = slot(b);
                let (z, y) = buf.split_at(nz);
                cv.sme_epi(&g, t, io, b, z, y, &mut sc.sm, &mut sc.sq);
                super::diag::lap(super::diag::Cat::SmeE, &mut dg);
                pipe.inflight[pipe.own[b].load(Ordering::Relaxed) as usize].0.fetch_sub(1, Ordering::AcqRel);
                pipe.state[b].store(tag(E_DONE), Ordering::Release);
                if let Some(t0) = t0 {
                    cnt[2] += 1;
                    busy[2] += t0.elapsed().as_secs_f64() * 1e6;
                }
                let _ = pipe.done.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| Some(if v >> 32 == g32 { v + 1 } else { (g32 << 32) | 1 }));
                lap(2, t0);
                if let Some(t0) = t0 {
                    pipe.diag[11 + cl].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                idle_since = None;
                continue;
            }
            // 3. F tasks
            if !slow_ok {
            } else if let Some(b) = if kn.strict && cl == 2 && !lost { None } else { claim_f(cl, lost) } {
                let t0 = clock();
                let mut dg = super::diag::start();
                let g = cv.sme_geom(b, t);
                let (nz, ny) = cv.sme_buf_lens(&g);
                let buf = slot(b);
                if buf.len() < nz + ny {
                    buf.resize(nz + ny, 0.0);
                }
                cv.sme_fwd(&g, t, aff, io, &mut sc.s, &mut buf[..nz]);
                super::diag::lap(super::diag::Cat::SmeF, &mut dg);
                pipe.home[b].store(cl as u8, Ordering::Relaxed);
                pipe.state[b].store(tag(F_DONE), Ordering::Release);
                if let Some(t0) = t0 {
                    cnt[0] += 1;
                    busy[0] += t0.elapsed().as_secs_f64() * 1e6;
                }
                lap(0, t0);
                if let Some(t0) = t0 {
                    pipe.diag[8 + cl].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    pipe.diag[14 + cl].fetch_add(1, Ordering::Relaxed);
                }
                idle_since = None;
                continue;
            }
            if finished() {
                if trace {
                    eprintln!(
                        "pass {} k {} c {} t {t} nb {nb} w {} [P0 {} P1 {} E {}]: {:.0} us; F {} {:.0} us, S {} {:.0} us, E {} {:.0} us",
                        pl.passes, cv.k, cv.c, ctx.w, cls[0], cls[1], cls[2], tpass.elapsed().as_secs_f64() * 1e6, cnt[0], busy[0], cnt[1], busy[1], cnt[2], busy[2]
                    );
                }
                break;
            }
            let t0 = *idle_since.get_or_insert_with(std::time::Instant::now);
            spins += 1;
            if spins % 1024 == 0 {
                ctx.check_poison();
            }
            if spins % 64 == 0 && t0.elapsed().as_micros() > 200 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
            if diag && spins % 64 == 0 {
                pipe.diag[3].fetch_add(64, Ordering::Relaxed);
            }
        }
    }
}

//! Diagnostics of the CPU acoustic engine (round 5): per-thread hardware counters around its
//! work items, without root.
//!
//! `thread_selfcounts(THSC_TIME_CPI_PER_PERF_LEVEL, ..)` (libsystem_kernel, the call
//! `os_signpost` uses) returns, for the calling thread and per perf level (0 = P cores,
//! 1 = E cores), retired instructions, core cycles and user / system time. The configurable PMU
//! events (cache misses, ...) need `kpc` and root; these fixed counters do not. With them a slow
//! work item can be told apart as
//! * more cycles for the same instructions (stalls: memory, or the SME unit busy with another
//!   core's work),
//! * fewer cycles per second of CPU time (a lower clock),
//! * less CPU time than wall time (the thread was preempted),
//! * cycles on the E level (the item ran on an E core).
//!
//! Off unless `KOKORO_CPU_DIAG=1`. Reading the counters is a system call (~1 us), so the
//! instrumented items are blocks / tasks of tens of microseconds or more. Nothing here changes
//! what any item computes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Work-item categories.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum Cat {
    /// Accelerate conv block: prologue + tile gather (NEON)
    ConvPre,
    /// Accelerate conv block: forward / mixing / inverse `sgemm`s (SME through Accelerate)
    ConvGemm,
    /// Accelerate conv block: epilogue + statistics (NEON)
    ConvPost,
    /// SME conv path: F / S / E tasks (pipelined or per-block)
    SmeF,
    SmeS,
    SmeE,
    /// front-end / F0N residual blocks (whole `ResBlk::forward` per worker, barriers included)
    Blk,
    /// waits in the team barrier
    Barrier,
    /// the whole team body of a forward pass, per worker
    Team,
}

pub(crate) const NCAT: usize = 9;
const NAMES: [&str; NCAT] = ["conv.pre", "conv.gemm", "conv.post", "sme.F", "sme.S", "sme.E", "blk", "barrier", "team"];

/// Fields per category: items, wall, then per level (P, E): time, cycles, instructions.
const NF: usize = 8;

static ACC: [[AtomicU64; NF]; NCAT] = [const { [const { AtomicU64::new(0) }; NF] }; NCAT];

/// `KOKORO_CPU_DIAG=1` (read once).
pub(crate) fn on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("KOKORO_CPU_DIAG").is_ok_and(|v| v == "1") && counters().is_some())
}

type SelfCounts = unsafe extern "C" fn(i32, *mut u64, usize) -> i32;

fn counters() -> Option<SelfCounts> {
    static F: OnceLock<Option<usize>> = OnceLock::new();
    let p = *F.get_or_init(|| {
        extern "C" {
            fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::os::raw::c_char) -> *mut std::ffi::c_void;
        }
        // RTLD_DEFAULT is (void *) -2 on Darwin
        // SAFETY: dlsym with a NUL-terminated name and the RTLD_DEFAULT pseudo-handle only looks
        // the symbol up.
        let p = unsafe { dlsym(-2isize as *mut std::ffi::c_void, c"thread_selfcounts".as_ptr()) };
        (!p.is_null()).then_some(p as usize)
    });
    // SAFETY: the symbol is libsystem_kernel's `int thread_selfcounts(int, void *, size_t)`.
    p.map(|p| unsafe { std::mem::transmute::<usize, SelfCounts>(p) })
}

/// Nanoseconds per mach tick.
fn tick_ns() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        #[repr(C)]
        struct Tb {
            numer: u32,
            denom: u32,
        }
        extern "C" {
            fn mach_timebase_info(info: *mut Tb) -> i32;
        }
        let mut tb = Tb { numer: 0, denom: 0 };
        // SAFETY: writes the two fields of a valid, exclusive struct.
        unsafe { mach_timebase_info(&mut tb) };
        if tb.denom == 0 {
            1.0
        } else {
            tb.numer as f64 / tb.denom as f64
        }
    })
}

fn now_ticks() -> u64 {
    extern "C" {
        fn mach_absolute_time() -> u64;
    }
    // SAFETY: no arguments, no side effects.
    unsafe { mach_absolute_time() }
}

/// Counter snapshot of the calling thread.
#[derive(Clone, Copy, Default)]
pub(crate) struct Snap {
    wall: u64,
    /// per level: instructions, cycles, user time, system time (mach ticks)
    v: [[u64; 4]; 2],
}

pub(crate) fn snap() -> Snap {
    let mut s = Snap { wall: now_ticks(), v: [[0; 4]; 2] };
    if let Some(f) = counters() {
        let mut buf = [0u64; 8];
        // SAFETY: THSC_TIME_CPI_PER_PERF_LEVEL (4) writes at most `nbytes` = 64 bytes (two perf
        // levels of four u64) into the buffer, which has exactly that size.
        let r = unsafe { f(4, buf.as_mut_ptr(), 64) };
        if r == 0 {
            s.v[0].copy_from_slice(&buf[..4]);
            s.v[1].copy_from_slice(&buf[4..]);
        }
    }
    s
}

/// Adds the work between `a` and `b` (both of this thread) to category `cat`.
pub(crate) fn add(cat: Cat, a: &Snap, b: &Snap) {
    let acc = &ACC[cat as usize];
    acc[0].fetch_add(1, Ordering::Relaxed);
    acc[1].fetch_add(b.wall.wrapping_sub(a.wall), Ordering::Relaxed);
    for l in 0..2 {
        let d = |i: usize| b.v[l][i].wrapping_sub(a.v[l][i]);
        acc[2 + 3 * l].fetch_add(d(2) + d(3), Ordering::Relaxed);
        acc[3 + 3 * l].fetch_add(d(1), Ordering::Relaxed);
        acc[4 + 3 * l].fetch_add(d(0), Ordering::Relaxed);
    }
}

/// A snapshot when diagnostics are on.
#[inline]
pub(crate) fn start() -> Option<Snap> {
    if on() {
        Some(snap())
    } else {
        None
    }
}

/// Ends an item begun with `start` (no-op when off); returns the new snapshot for chaining.
#[inline]
pub(crate) fn lap(cat: Cat, s: &mut Option<Snap>) {
    if let Some(a) = s {
        let b = snap();
        add(cat, a, &b);
        *a = b;
    }
}

/// Clears the accumulators.
pub fn reset() {
    for c in &ACC {
        for f in c {
            f.store(0, Ordering::Relaxed);
        }
    }
}

/// One line per category with items: count, wall ms, CPU ms on P / E, cycles (G) on P / E,
/// instructions (G), IPC, GHz (cycles per CPU second), on-CPU fraction (CPU time / wall) and
/// the E share of cycles. None when diagnostics are off.
pub fn report() -> Option<String> {
    if !on() {
        return None;
    }
    let ms = tick_ns() / 1e6;
    let mut out = String::from("cpu acoustic diag: cat n wall_ms cpuP_ms cpuE_ms cycP_G cycE_G insP_G insE_G IPC_P IPC_E GHz_P GHz_E oncpu Eshare\n");
    for (i, c) in ACC.iter().enumerate() {
        let v: Vec<u64> = c.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        if v[0] == 0 {
            continue;
        }
        let wall = v[1] as f64 * ms;
        let (tp, te) = (v[2] as f64 * ms, v[5] as f64 * ms);
        let (cp, ce) = (v[3] as f64 / 1e9, v[6] as f64 / 1e9);
        let (ip, ie) = (v[4] as f64 / 1e9, v[7] as f64 / 1e9);
        let ipc = |i: f64, c: f64| if c > 0.0 { i / c } else { 0.0 };
        let ghz = |c: f64, t: f64| if t > 0.0 { c / (t / 1e3) } else { 0.0 };
        out += &format!(
            "  {:10} {:7} {:9.1} {:9.1} {:8.1} {:7.3} {:7.3} {:7.3} {:7.3} {:5.2} {:5.2} {:5.2} {:5.2} {:5.2} {:5.2}\n",
            NAMES[i],
            v[0],
            wall,
            tp,
            te,
            cp,
            ce,
            ip,
            ie,
            ipc(ip, cp),
            ipc(ie, ce),
            ghz(cp, tp),
            ghz(ce, te),
            if wall > 0.0 { (tp + te) / wall } else { 0.0 },
            if cp + ce > 0.0 { ce / (cp + ce) } else { 0.0 }
        );
    }
    Some(out)
}

//! SPMD worker team for the CPU acoustic engine: `run(nw, f)` calls `f` on `nw` threads (the
//! caller is worker 0), which synchronise with a barrier (spin, then sleep) and share buffers through
//! [`Buf`].
//!
//! The sharing protocol every caller follows: between two barriers, a shared buffer is either
//! read-only for everybody, or each worker writes only rows (or column blocks) that no other
//! worker touches in that phase. The barrier orders every write before every later read.
//!
//! Work within a phase is a fixed list of items (blocks whose extent depends only on the
//! problem, never on the team), handed out either statically (`share`) or dynamically
//! (`items`: each worker claims the next item from a shared counter, so a worker on a slower or
//! busier core simply does fewer). Which worker computes an item never changes what the item
//! computes, so the output does not depend on the team size or on timing either way.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Barrier (sense by generation) that spins briefly, then sleeps: a phase boundary costs
/// ~a microsecond when the team is balanced, and a worker that waits long (a slow or descheduled
/// team mate) gives its core to the rest of the process (the text side, the GPU threads) instead
/// of burning it.
pub(crate) struct SpinBarrier {
    n: usize,
    count: AtomicUsize,
    gen: AtomicUsize,
    poison: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

/// Spin iterations before a waiter sleeps (a few microseconds).
const SPINS: u32 = 2000;

impl SpinBarrier {
    pub(crate) fn new(n: usize) -> Self {
        Self { n, count: AtomicUsize::new(0), gen: AtomicUsize::new(0), poison: AtomicBool::new(false), lock: Mutex::new(()), cv: Condvar::new() }
    }

    /// Wait for all `n` workers. Panics if another worker panicked (so that nobody waits forever).
    pub(crate) fn wait(&self) {
        if self.n == 1 {
            return;
        }
        let g = self.gen.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.gen.fetch_add(1, Ordering::AcqRel);
            // a sleeper checks `gen` under the lock before it waits, so taking the lock here
            // (after the increment) means none can miss this notification
            drop(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
            self.cv.notify_all();
            return;
        }
        for _ in 0..SPINS {
            if self.gen.load(Ordering::Acquire) != g {
                return;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.gen.load(Ordering::Acquire) == g {
            if self.poison.load(Ordering::Relaxed) {
                panic!("cpu acoustic team: another worker panicked");
            }
            // the timeout only bounds how late a poisoning is noticed
            guard = self.cv.wait_timeout(guard, std::time::Duration::from_millis(20)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn poison(&self) {
        self.poison.store(true, Ordering::Relaxed);
        drop(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
        self.cv.notify_all();
    }
}

/// What a worker knows about the team.
pub(crate) struct Ctx<'a> {
    pub w: usize,
    pub nw: usize,
    bar: &'a SpinBarrier,
    /// the team's claim counter (monotonic over the whole `run`)
    next: &'a AtomicUsize,
    /// the counter value at which the current `items` phase starts (same on every worker)
    base: Cell<usize>,
}

impl Ctx<'_> {
    pub(crate) fn barrier(&self) {
        let mut dg = super::diag::start();
        self.bar.wait();
        super::diag::lap(super::diag::Cat::Barrier, &mut dg);
    }
    /// Panics if another worker panicked (for waits outside the barrier, e.g. the pipelined
    /// passes), so that nobody waits forever.
    pub(crate) fn check_poison(&self) {
        if self.bar.poison.load(Ordering::Relaxed) {
            panic!("cpu acoustic team: another worker panicked");
        }
    }
    /// The contiguous share `[a, b)` of `0..n` items for this worker.
    pub(crate) fn share(&self, n: usize) -> (usize, usize) {
        (n * self.w / self.nw, n * (self.w + 1) / self.nw)
    }

    /// Items `0..n` of this phase, claimed dynamically: every worker must call this once per
    /// such phase and run the iterator to its end, and phases must be separated by barriers.
    /// (Every worker's last claim overshoots by one, so the phase consumes exactly `n + nw`
    /// tickets and every worker can advance its base alike.)
    pub(crate) fn items(&self, n: usize) -> Items<'_> {
        let base = self.base.get();
        self.base.set(base + n + self.nw);
        Items { next: self.next, base, n }
    }
}

/// Iterator of `Ctx::items`.
pub(crate) struct Items<'a> {
    next: &'a AtomicUsize,
    base: usize,
    n: usize,
}

impl Iterator for Items<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        if self.n == usize::MAX {
            return None;
        }
        let i = self.next.fetch_add(1, Ordering::Relaxed) - self.base;
        if i < self.n {
            Some(i)
        } else {
            self.n = usize::MAX; // this worker's one claim past the end
            None
        }
    }
}

/// With env `KOKORO_CPU_AC_QOS=1`, spawned workers ask for user-interactive QoS (measured: no
/// effect standalone or in the CLI, round 4c log; off by default so the text side keeps its
/// share of the cores).
fn worker_qos() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("KOKORO_CPU_AC_QOS").is_ok_and(|v| v == "1"))
}

/// P cores the team leases from the text side's budget while it runs (env
/// `KOKORO_CPU_LANE_LEASE`, default 0).
fn lane_lease() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("KOKORO_CPU_LANE_LEASE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// A pooled worker thread for the CPU acoustic team: spins briefly after finishing a job so
/// back-to-back utterances and hybrid calls pay no OS thread-spawn or wake-up cost, then parks.
struct PoolWorker {
    /// Set (Release) by `run` after writing `job`; cleared by the worker once it takes `job`.
    posted: AtomicBool,
    /// Written only while the caller owns this worker (popped from `POOL`, `posted` false);
    /// read only by the worker after it observes `posted == true` (Acquire).
    job: UnsafeCell<Option<PoolJob>>,
    thread: OnceLock<std::thread::Thread>,
}

// SAFETY: `job` is handed over through `posted` (Release / Acquire): the poster writes it only
// while it exclusively owns the worker (popped from `POOL`), and the worker reads it only after
// seeing `posted`. No other mutable state is shared.
unsafe impl Sync for PoolWorker {}

/// One worker's task inside a `run` call. The pointers refer to `run`'s stack frame, which stays
/// alive until `remaining` reaches 0 (`WaitPool`).
struct PoolJob {
    work: *const (dyn Fn(usize) + Sync),
    id: usize,
    remaining: *const AtomicUsize,
    panicked: *const AtomicBool,
}

// SAFETY: the pointees are `Sync` and strictly outlive the job (enforced by `WaitPool`).
unsafe impl Send for PoolJob {}

static POOL: Mutex<Vec<Arc<PoolWorker>>> = Mutex::new(Vec::new());

/// Idle spin before parking a pooled worker (back-to-back calls find them awake).
const IDLE_SPIN: Duration = Duration::from_micros(200);

fn pool_worker_main(w: Arc<PoolWorker>) {
    if worker_qos() {
        crate::cpu_team::set_interactive_qos();
    }
    loop {
        let mut t0: Option<Instant> = None;
        let mut spins = 0u32;
        while !w.posted.load(Ordering::Acquire) {
            spins += 1;
            if spins % 64 == 0 && t0.get_or_insert_with(Instant::now).elapsed() > IDLE_SPIN {
                std::thread::park();
            } else {
                std::hint::spin_loop();
            }
        }
        // SAFETY: `posted` was set with Release after `job` was written, and the poster does not
        // touch `job` again until this worker returns itself to `POOL`.
        let job = unsafe { (*w.job.get()).take() }.expect("cpu acoustic worker posted without a job");
        w.posted.store(false, Ordering::Relaxed);
        // SAFETY: `work` points into `run`'s stack frame, kept alive by `WaitPool` until
        // `remaining` is decremented below.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.work)(job.id) }));
        if r.is_err() {
            // SAFETY: `panicked` lives in `run`'s frame, still alive until `remaining` drops to 0.
            unsafe { (*job.panicked).store(true, Ordering::SeqCst) };
        }
        let remaining = job.remaining;
        drop(job);
        POOL.lock().unwrap_or_else(|e| e.into_inner()).push(w.clone());
        // SAFETY: `remaining` lives in `run`'s frame, kept alive until this Release decrement.
        unsafe { (*remaining).fetch_sub(1, Ordering::Release) };
    }
}

/// Keeps `run`'s stack frame alive (even on unwind) until every pooled worker has finished.
struct WaitPool<'a>(&'a AtomicUsize);

impl Drop for WaitPool<'_> {
    fn drop(&mut self) {
        let mut spins = 0u32;
        while self.0.load(Ordering::Acquire) != 0 {
            spins += 1;
            if spins < 4096 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Run `f` on `nw >= 1` workers (the calling thread is worker 0; workers `1..nw` are reused from
/// a persistent pool). A panic in any worker poisons the barrier (the others stop at their next
/// barrier) and is re-raised here after all workers have stopped.
pub(crate) fn run<F: Fn(&Ctx) + Sync>(nw: usize, f: F) {
    let nw = nw.max(1);
    // round 5: hold `KOKORO_CPU_LANE_LEASE` (default 0 = none) P cores of the text side's
    // budget while the team runs (`cpu_team::lease`), so the two teams do not oversubscribe the
    // P cores; scheduling only
    let _lease = match lane_lease() {
        0 => None,
        n => Some(crate::cpu_team::lease(n)),
    };
    let bar = SpinBarrier::new(nw);
    let next = AtomicUsize::new(0);
    let body = |w: usize| {
        let ctx = Ctx { w, nw, bar: &bar, next: &next, base: Cell::new(0) };
        let mut dg = super::diag::start();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&ctx)));
        super::diag::lap(super::diag::Cat::Team, &mut dg);
        if let Err(p) = r {
            bar.poison();
            std::panic::resume_unwind(p);
        }
    };
    if nw == 1 {
        body(0);
        return;
    }
    let work: &(dyn Fn(usize) + Sync) = &body;
    // SAFETY: only the lifetime is erased; `WaitPool` guarantees this stack frame (and thus
    // `body`, `bar`, `next`, `f`) outlives every pooled worker's access to `work`.
    let work: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(work) };
    let remaining = AtomicUsize::new(nw - 1);
    let panicked = AtomicBool::new(false);
    let wait = WaitPool(&remaining);
    let mut workers = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let k = pool.len().saturating_sub(nw - 1);
        pool.split_off(k)
    };
    while workers.len() < nw - 1 {
        let w = Arc::new(PoolWorker { posted: AtomicBool::new(false), job: UnsafeCell::new(None), thread: OnceLock::new() });
        let w2 = w.clone();
        let h = std::thread::Builder::new().name("kokoro-cpu-ac".into()).spawn(move || pool_worker_main(w2)).expect("spawning a cpu acoustic worker");
        let _ = w.thread.set(h.thread().clone());
        workers.push(w);
    }
    for (i, w) in workers.iter().enumerate() {
        // SAFETY: this `run` exclusively owns `w` (just popped from `POOL` or newly created,
        // `posted` is false), so the worker is not reading `job`. Release store publishes it.
        unsafe { *w.job.get() = Some(PoolJob { work, id: i + 1, remaining: &remaining, panicked: &panicked }) };
        w.posted.store(true, Ordering::Release);
        if let Some(t) = w.thread.get() {
            t.unpark();
        }
    }
    drop(workers);
    let r0 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(0)));
    drop(wait);
    if let Err(p) = r0 {
        std::panic::resume_unwind(p);
    }
    if panicked.load(Ordering::SeqCst) {
        panic!("cpu acoustic team: a worker panicked");
    }
}

/// A view of a `Vec<f32>` that the team's workers share (pointer + length; the vector outlives
/// the `run` call). All access is `unsafe`: the caller states which rows it owns in the current
/// phase (module documentation).
#[derive(Clone, Copy)]
pub(crate) struct Buf {
    p: *mut f32,
    len: usize,
}

// SAFETY: `Buf` is a pointer + length into a vector that outlives every worker of the `run` call
// it is used in; the team protocol (module docs) makes concurrent accesses disjoint or read-only.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub(crate) fn of(v: &mut [f32]) -> Self {
        Buf { p: v.as_mut_ptr(), len: v.len() }
    }
    /// Read-only view of an immutable slice. Callers must only use `.read()` / `.part_ref()`,
    /// never `.part()` or mutable writes through `.as_ptr()`.
    pub(crate) fn of_ref(v: &[f32]) -> Self {
        Buf { p: v.as_ptr() as *mut f32, len: v.len() }
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    /// The raw base pointer (valid for `len()` floats while the vector lives); every access
    /// through it follows the team protocol (module docs), stated at the use site.
    pub(crate) fn as_ptr(&self) -> *mut f32 {
        self.p
    }
    /// The whole buffer, read-only.
    ///
    /// # Safety
    /// No worker writes any part of the buffer while the returned slice is alive.
    pub(crate) unsafe fn read(&self) -> &[f32] {
        std::slice::from_raw_parts(self.p, self.len)
    }
    /// Elements `[a, b)`, writable.
    ///
    /// # Safety
    /// No other worker reads or writes `[a, b)` while the returned slice is alive, and the caller
    /// holds no other reference into `[a, b)`.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn part(&self, a: usize, b: usize) -> &mut [f32] {
        assert!(a <= b && b <= self.len, "Buf::part {a}..{b} of {}", self.len);
        std::slice::from_raw_parts_mut(self.p.add(a), b - a)
    }
    /// Elements `[a, b)`, read-only.
    ///
    /// # Safety
    /// No worker writes `[a, b)` while the returned slice is alive.
    pub(crate) unsafe fn part_ref(&self, a: usize, b: usize) -> &[f32] {
        assert!(a <= b && b <= self.len, "Buf::part_ref {a}..{b} of {}", self.len);
        std::slice::from_raw_parts(self.p.add(a), b - a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrier_orders_phases() {
        let mut v = vec![0f32; 64];
        let b = Buf::of(&mut v);
        run(4, |ctx| {
            for round in 0..50 {
                let (a, e) = ctx.share(64);
                // SAFETY: each worker writes only its own share in this phase.
                let p = unsafe { b.part(a, e) };
                p.iter_mut().for_each(|x| *x = round as f32);
                ctx.barrier();
                // SAFETY: read-only phase.
                let all = unsafe { b.read() };
                assert!(all.iter().all(|&x| x == round as f32));
                ctx.barrier();
            }
        });
    }

    #[test]
    fn dynamic_items_cover_every_item_once() {
        let mut v = vec![0f32; 1000];
        let b = Buf::of(&mut v);
        run(5, |ctx| {
            for round in 1..=20usize {
                let n = (round * 37) % 101 + round % 3; // includes small and odd counts
                for i in ctx.items(n) {
                    // SAFETY: item i is claimed by exactly one worker.
                    let p = unsafe { b.part(i, i + 1) };
                    p[0] += 1.0;
                }
                ctx.barrier();
                if ctx.w == 0 {
                    // SAFETY: read-only phase (the others wait at the next barrier).
                    let all = unsafe { b.part(0, 1000) };
                    assert!(all[..n].iter().all(|&x| x == 1.0) && all[n..].iter().all(|&x| x == 0.0), "round {round}");
                    all.fill(0.0);
                }
                ctx.barrier();
            }
        });
    }

    #[test]
    fn worker_panic_propagates() {
        let r = std::panic::catch_unwind(|| {
            run(3, |ctx| {
                if ctx.w == 2 {
                    panic!("boom");
                }
                ctx.barrier();
            })
        });
        assert!(r.is_err());
    }
}

//! A small fork/join "team" for the CPU text side: N threads run the same program, meet at spin
//! barriers, and share work through dynamically claimed task ranges.
//!
//! Why not rayon: the text side's steps are 5-500 us long and there are hundreds of them per
//! utterance; a rayon join costs tens of us when workers have gone to sleep (log, experiment 3).
//! Team members spin between steps instead. Their threads are pooled: between calls they spin
//! briefly, then park (`run`).
//!
//! Cluster affinity: an M4 Pro has two P clusters, each with its own SME unit and 16 MB L2.
//! `par_for(.., affine = true)` splits the task range in two halves; a member running on P
//! cluster 1 claims from the second half first, everyone else from the first half, and both
//! steal from the other half when theirs is empty. When the two members of a team sit on
//! different clusters, each cluster keeps "its" half of every weight matrix in its L2 across
//! ALBERT's 12 layers; when they share a cluster nothing is lost compared with a plain split.
//! macOS has no thread affinity API on Apple Silicon, so this adapts to wherever the scheduler
//! put the threads (`pthread_cpu_number_np`) instead of pinning.

#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

extern "C" {
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
    fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
}

/// `QOS_CLASS_USER_INTERACTIVE`.
const QOS_USER_INTERACTIVE: u32 = 0x21;

/// The CPU the calling thread runs on right now.
pub fn cpu_now() -> usize {
    let mut c = 0usize;
    // SAFETY: writes one usize through a valid, exclusive pointer.
    unsafe { pthread_cpu_number_np(&mut c) };
    c
}

/// 0 / 1: P clusters, 2: E cluster. M4 Pro numbering (`hw.perflevel1` = 4 E cores first): CPUs
/// 0-3 E, 4-7 P0, 8-11 P1. On other layouts this only affects which half is claimed first.
pub fn cluster_of(cpu: usize) -> usize {
    match cpu {
        0..=3 => 2,
        4..=7 => 0,
        _ => 1,
    }
}

/// Turns on the diagnostic counters (`CLAIMS`); off by default.
pub static DIAG: AtomicBool = AtomicBool::new(false);

/// Tasks claimed by affine `par_for`s per cluster (P0, P1, E), for diagnostics (counted only
/// while `DIAG` is on).
pub static CLAIMS: [AtomicUsize; 3] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];

/// Ask the scheduler for a P core for the calling thread (best effort).
pub fn set_interactive_qos() {
    // SAFETY: plain C call affecting only the calling thread.
    unsafe { pthread_set_qos_class_self_np(QOS_USER_INTERACTIVE, 0) };
}

/// Barrier for `n` threads. Members spin (then spin with `yield`, so a descheduled member gets
/// its core back under oversubscription) and only sleep on a condition variable after `SLEEP`:
/// waking a sleeper took 50-600 us here, which cost more than spinning through the 1-3 ms LSTM
/// steps that idle most members (log, round 4).
struct Barrier {
    n: usize,
    count: AtomicUsize,
    gen: AtomicUsize,
    /// Set when a member unwinds, so the others stop waiting for it (and panic too).
    poisoned: AtomicBool,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

/// Pure spinning, then spinning with `yield_now`, then sleeping.
const SPIN: Duration = Duration::from_micros(50);
const SLEEP: Duration = Duration::from_millis(50);

/// Poisons the barrier if the member's program unwinds.
struct PoisonOnUnwind<'a>(&'a Barrier);

impl Drop for PoisonOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.poisoned.store(true, Ordering::SeqCst);
            let _l = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.0.cv.notify_all();
        }
    }
}

impl Barrier {
    fn new(n: usize) -> Self {
        Self {
            n,
            count: AtomicUsize::new(0),
            gen: AtomicUsize::new(0),
            poisoned: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn check_poison(&self) {
        if self.poisoned.load(Ordering::SeqCst) {
            panic!("a text-side team member panicked");
        }
    }

    fn wait(&self) {
        if self.n == 1 {
            return;
        }
        let g = self.gen.load(Ordering::SeqCst);
        if self.count.fetch_add(1, Ordering::SeqCst) + 1 == self.n {
            self.count.store(0, Ordering::SeqCst);
            self.gen.store(g.wrapping_add(1), Ordering::SeqCst);
            // A sleeper either registered before this load (and is woken here: it waits under
            // the lock, so the notification cannot fall between its check and its wait) or it
            // registers later and then sees the new generation before waiting.
            if self.sleepers.load(Ordering::SeqCst) > 0 {
                let _l = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.cv.notify_all();
            }
            return;
        }
        // The clock starts at the 64th spin: most waits end before that and read no clock.
        let mut t0: Option<Instant> = None;
        let mut spins = 0u32;
        let mut waited = Duration::ZERO;
        while self.gen.load(Ordering::SeqCst) == g {
            self.check_poison();
            spins += 1;
            if spins % 64 == 0 {
                waited = t0.get_or_insert_with(Instant::now).elapsed();
            }
            if waited < SPIN {
                std::hint::spin_loop();
            } else if waited < SLEEP {
                std::thread::yield_now();
            } else {
                self.sleepers.fetch_add(1, Ordering::SeqCst);
                let mut l = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.gen.load(Ordering::SeqCst) == g && !self.poisoned.load(Ordering::SeqCst) {
                    l = self.cv.wait_timeout(l, Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner()).0;
                }
                drop(l);
                self.sleepers.fetch_sub(1, Ordering::SeqCst);
                self.check_poison();
            }
        }
    }
}

/// Two claim counters (one per half of the task range).
struct Slot {
    q: [AtomicUsize; 2],
}

impl Slot {
    fn reset(&self) {
        self.q[0].store(0, Ordering::Relaxed);
        self.q[1].store(0, Ordering::Relaxed);
    }
}

/// One member's lane for `Member::sync` (own 128-byte line: Apple's cache line size).
#[repr(align(128))]
struct Lane {
    /// Number of `sync` calls this member has entered.
    step: AtomicUsize,
    /// Published by `Member::epoch`: the member's cluster, in slot `epoch % 2`.
    cluster: [AtomicUsize; 2],
    /// `Member::epoch` calls so far (read and written by the owner only).
    epochs: AtomicUsize,
    /// `Member::post`: the step count + 1 of the member's last post.
    post: AtomicUsize,
}

pub struct Team {
    n: usize,
    bar: Barrier,
    /// `par_for` call `s` uses `slots[s % 2]`; see `Member::par_for` for why two suffice.
    slots: [Slot; 2],
    lanes: Box<[Lane]>,
}

impl Team {
    fn new(n: usize) -> Self {
        Team {
            n,
            bar: Barrier::new(n),
            slots: [Slot { q: [AtomicUsize::new(0), AtomicUsize::new(0)] }, Slot { q: [AtomicUsize::new(0), AtomicUsize::new(0)] }],
            lanes: (0..n).map(|_| Lane { step: AtomicUsize::new(0), cluster: [AtomicUsize::new(0), AtomicUsize::new(0)], epochs: AtomicUsize::new(0), post: AtomicUsize::new(0) }).collect(),
        }
    }
}

/// One thread's handle on its team. Every member must make the same sequence of `barrier` /
/// `par_for` calls (the team program is SPMD).
pub struct Member<'t> {
    team: &'t Team,
    pub id: usize,
    seq: std::cell::Cell<usize>,
}

impl Member<'_> {
    pub fn size(&self) -> usize {
        self.team.n
    }

    pub fn barrier(&self) {
        self.team.bar.wait();
    }

    /// Runs `f(task)` for every task in `0..n`, each exactly once, spread over the members
    /// (claimed one at a time), then waits for the whole team. With `affine`, members on P
    /// cluster 1 start with the upper half of the range (see the module documentation).
    pub fn par_for(&self, n: usize, affine: bool, f: impl FnMut(usize)) {
        self.par_for_e(n, affine, usize::MAX, f);
    }

    /// `par_for` in which members on the E cluster also claim tasks, but only while more than
    /// `e_min` tasks are left in the half they claim from: a task takes several times longer
    /// there, so they help at the start of a phase and stop well before its end. (Plain
    /// `par_for` keeps them out entirely: for GEMM panels and FFN tasks their share did not
    /// pay, for attention tasks it did; log, round 4b.)
    pub fn par_for_e(&self, n: usize, affine: bool, e_min: usize, mut f: impl FnMut(usize)) {
        let s = self.seq.get();
        self.seq.set(s + 1);
        let slot = &self.team.slots[s % 2];
        if self.id == 0 {
            // The other slot was last used by call s - 1, which every member finished claiming
            // from before the barrier that ended it; the next user (call s + 1) starts after the
            // barrier that ends this call, i.e. after this store.
            self.team.slots[(s + 1) % 2].reset();
        }
        let half = n.div_ceil(2);
        let ranges = [(0, half), (half, n)];
        let cl = if self.team.n > 1 { cluster_of(cpu_now()) } else { 0 };
        let first = if affine && cl == 1 { 1 } else { 0 };
        let mut claimed = 0;
        // A member on an E core would hold up the whole team (its SME unit and cores are several
        // times slower: a GEMM panel or attention head claimed there finishes last), so it
        // leaves the work to the others, or the last `e_min` tasks of each half. Member 0
        // always takes part, so the work gets done wherever the threads run.
        let slow = cl == 2 && self.id != 0;
        for q in [first, 1 - first] {
            let (lo, hi) = ranges[q];
            loop {
                if slow && lo.saturating_add(slot.q[q].load(Ordering::Relaxed)).saturating_add(e_min) >= hi {
                    break;
                }
                let j = slot.q[q].fetch_add(1, Ordering::Relaxed);
                if lo + j >= hi {
                    break;
                }
                f(lo + j);
                claimed += 1;
            }
        }
        if affine && DIAG.load(Ordering::Relaxed) {
            CLAIMS[cl].fetch_add(claimed, Ordering::Relaxed);
        }
        self.barrier();
    }

    /// Runs `f(0)` and `f(1)` once each (the two directions of a BiLSTM), preferably on members
    /// on different P clusters: a member on P cluster `c` takes task `c` at once, and either task
    /// only once it has stayed unclaimed for `GRACE` (then two tasks may share a cluster, or one
    /// member may run both). Two GEMV streams on one cluster share its SME unit and L2, which
    /// made LSTM steps ~2x slower (log, round 4). Then waits for the whole team.
    pub fn par_two(&self, mut f: impl FnMut(usize)) {
        const GRACE: Duration = Duration::from_micros(30);
        let s = self.seq.get();
        self.seq.set(s + 1);
        let slot = &self.team.slots[s % 2];
        if self.id == 0 {
            // As in `par_for`.
            self.team.slots[(s + 1) % 2].reset();
        }
        let t0 = Instant::now();
        let claim = |d: usize| slot.q[d].load(Ordering::Relaxed) == 0 && slot.q[d].fetch_add(1, Ordering::Relaxed) == 0;
        loop {
            let c = cluster_of(cpu_now());
            let late = self.team.n == 1 || t0.elapsed() > GRACE;
            for d in [c.min(1), 1 - c.min(1)] {
                let own = c < 2 && d == c;
                if (own || late) && claim(d) {
                    f(d);
                }
            }
            if slot.q[0].load(Ordering::Relaxed) > 0 && slot.q[1].load(Ordering::Relaxed) > 0 {
                break;
            }
            std::hint::spin_loop();
        }
        self.barrier();
    }

    /// The members' share of `0..n` for statically split work: `[n*id/size, n*(id+1)/size)`.
    pub fn share(&self, n: usize) -> std::ops::Range<usize> {
        n * self.id / self.team.n..n * (self.id + 1) / self.team.n
    }

    /// A light barrier for lockstep loops (one per LSTM time step): every member bumps its own
    /// counter (own cache line) and waits until all counters have reached its own. No shared
    /// read-modify-write, so the cost is about one cache-line round trip (~0.3 us across both
    /// clusters, `examples/text_r4b_probe.rs lstmsplit`). Writes made before `sync` are visible
    /// to every member after it (release / acquire on the counters). May be mixed with `barrier`
    /// / `par_for` as long as every member makes the same sequence of calls.
    pub fn sync(&self) {
        self.sync_with(u64::MAX);
    }

    /// `sync` with the members in `set` only (bit i = member i; members >= 64 are always
    /// waited for). Every member must still make the same number of `sync` / `sync_with` calls;
    /// a member may pass `0` to just count the step. Members that only exchange data among
    /// themselves (e.g. the cores of one cluster working on one LSTM direction) then do not wait
    /// for the others. Visibility as for `sync`, between the members of the set.
    pub fn sync_with(&self, set: u64) {
        let lanes = &self.team.lanes;
        let me = lanes[self.id].step.load(Ordering::Relaxed) + 1;
        lanes[self.id].step.store(me, Ordering::Release);
        if self.team.n == 1 {
            return;
        }
        for (i, l) in lanes.iter().enumerate() {
            if i < 64 && set >> i & 1 == 0 {
                continue;
            }
            self.spin_until(|| l.step.load(Ordering::Acquire) >= me);
        }
    }

    /// Point-to-point signal inside a lockstep step: publishes "my data of this step is ready"
    /// (release). Pair with `wait_post` by members that have made the same number of `sync`
    /// calls as this one.
    pub fn post(&self) {
        let l = &self.team.lanes[self.id];
        l.post.store(l.step.load(Ordering::Relaxed) + 1, Ordering::Release);
    }

    /// Waits until member `from` has `post`ed in the current step (acquire): its writes before
    /// the `post` are visible afterwards. `from` must have made as many `sync` calls as this
    /// member (e.g. both are in the same `sync_with` set).
    pub fn wait_post(&self, from: usize) {
        let want = self.team.lanes[self.id].step.load(Ordering::Relaxed) + 1;
        let l = &self.team.lanes[from];
        self.spin_until(|| l.post.load(Ordering::Acquire) >= want);
    }

    /// Spins until `done()`, checking for a panicked member; yields after `SPIN` (under
    /// oversubscription the member we wait for may need this core).
    fn spin_until(&self, done: impl Fn() -> bool) {
        let mut t0: Option<Instant> = None;
        let mut spins = 0u32;
        while !done() {
            spins += 1;
            if spins % 256 == 0 {
                self.team.bar.check_poison();
                let t = *t0.get_or_insert_with(Instant::now);
                if t.elapsed() > SPIN {
                    std::thread::yield_now();
                    continue;
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Starts an epoch of a lockstep loop: publishes the cluster this member runs on right now
    /// (0 / 1: P clusters, 2: E cluster, see `cluster_of`), `sync`s, and returns every member's
    /// (index = member id, 2 past the team size; at most 64 members are reported). All members
    /// get the same answer, so they can derive the same work split from it, e.g. leave members
    /// on E cores out of a lockstep loop (they would make every step wait for them).
    pub fn epoch(&self) -> [u8; 64] {
        let c = if self.team.n > 1 { cluster_of(cpu_now()) } else { 0 };
        let me = &self.team.lanes[self.id];
        let e = me.epochs.load(Ordering::Relaxed);
        me.epochs.store(e + 1, Ordering::Relaxed);
        me.cluster[e % 2].store(c, Ordering::Relaxed);
        // The store above happens before this member's counter bump (release); every member
        // reads the values after its wait (acquire). A member may run ahead into the next epoch
        // (the `sync_with` calls in between need not wait for everyone) and publish again before
        // a slower one has read this epoch's values, hence two slots; it cannot get two epochs
        // ahead, since this epoch's `sync` waits for everyone.
        self.sync();
        let mut out = [2u8; 64];
        for (o, l) in out.iter_mut().zip(self.team.lanes.iter()) {
            *o = l.cluster[e % 2].load(Ordering::Relaxed) as u8;
        }
        out
    }
}

/// P cores of the machine (`hw.perflevel0.physicalcpu`, 8 if unknown): the budget of team
/// members over all concurrent `run`s.
fn budget() -> usize {
    static B: OnceLock<usize> = OnceLock::new();
    *B.get_or_init(|| {
        extern "C" {
            fn sysctlbyname(name: *const std::os::raw::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize, newp: *mut std::ffi::c_void, newlen: usize) -> i32;
        }
        let mut v: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: NUL-terminated name; `oldp` points to an i32 and `oldlenp` holds its size.
        let r = unsafe { sysctlbyname(c"hw.perflevel0.physicalcpu".as_ptr(), (&mut v as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
        if r == 0 && v > 0 {
            v as usize
        } else {
            8
        }
    })
}

/// Team members currently running, over all teams of the process.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Releases a team's reservation.
struct Reservation(usize);

impl Drop for Reservation {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(self.0, Ordering::SeqCst);
    }
}

/// Concurrent `run` callers right now.
static CALLERS: AtomicUsize = AtomicUsize::new(0);
/// The most concurrent callers seen recently: `(milliseconds since START) << 8 | callers`.
static RECENT: AtomicU64 = AtomicU64::new(0);
/// How long a burst of concurrent callers keeps shaping the shares.
const RECENT_MS: u64 = 250;

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Reserves up to `want` members (at least 1) within the process-wide budget, so concurrent
/// text-side calls (several worker threads) share the P cores instead of oversubscribing them
/// (spinning barriers degrade badly when a member is descheduled). While several callers have
/// been running within the last `RECENT_MS`, each is held to an equal share of the budget, so
/// the first of two workers does not take most of the cores and leave the other a sliver.
fn reserve(want: usize) -> Reservation {
    let callers = CALLERS.load(Ordering::SeqCst).max(1) as u64;
    let t = now_ms();
    let _ = RECENT.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |r| {
        let (rt, rc) = (r >> 8, r & 0xff);
        if callers >= rc || t.saturating_sub(rt) > RECENT_MS {
            Some(t << 8 | callers.min(0xff))
        } else {
            None
        }
    });
    let peak = (RECENT.load(Ordering::SeqCst) & 0xff).max(1) as usize;
    let fair = (budget() / peak).max(1);
    let mut got = 1;
    let _ = ACTIVE.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |a| {
        got = want.min(fair).min(budget().saturating_sub(a)).max(1);
        Some(a + got)
    });
    Reservation(got)
}

/// Part of the process-wide P-core budget held by a team outside this module (round 5: the CPU
/// acoustic lane), so that text-side `run`s size their teams to what is left instead of
/// oversubscribing the P cores. Released on drop. A lease never blocks and never fails: it may
/// push the active count past the budget, which only makes later `run`s smaller (at least 1).
pub struct Lease(usize);

/// Takes a lease of `n` members (see `Lease`).
pub fn lease(n: usize) -> Lease {
    ACTIVE.fetch_add(n, Ordering::SeqCst);
    Lease(n)
}

impl Drop for Lease {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(self.0, Ordering::SeqCst);
    }
}

/// P cores of the machine (`hw.perflevel0.physicalcpu`, 8 if unknown).
pub fn p_cores() -> usize {
    budget()
}

/// Counts a `run` caller while alive.
struct Caller;

impl Caller {
    fn enter() -> Self {
        CALLERS.fetch_add(1, Ordering::SeqCst);
        Caller
    }
}

impl Drop for Caller {
    fn drop(&mut self) {
        CALLERS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A pooled team thread: parked between `run` calls, handed one member's program at a time.
struct Worker {
    /// Set (release) by `run` after writing `job`; cleared by the worker when it takes the job.
    posted: AtomicBool,
    /// The posted job. Written only by the `run` that popped this worker from `POOL` (while the
    /// worker is not reading it), read only by the worker after it sees `posted`.
    job: std::cell::UnsafeCell<Option<Job>>,
    thread: OnceLock<std::thread::Thread>,
}

// SAFETY: `job` is handed over through `posted` (release / acquire): the poster writes it only
// while it owns the worker (popped from `POOL`, `posted` false), the worker reads it only after
// seeing `posted`; nothing else is shared mutably.
unsafe impl Sync for Worker {}

/// One member's program for a pooled worker. The pointers refer to `run`'s stack frame, which
/// stays alive until `remaining` reaches 0 (`WaitWorkers`).
struct Job {
    work: *const (dyn Fn(usize) + Sync),
    id: usize,
    remaining: *const AtomicUsize,
    panicked: *const AtomicBool,
}

// SAFETY: the pointees are `Sync` and outlive the job (see `Job`).
unsafe impl Send for Job {}

/// Idle pooled workers.
static POOL: Mutex<Vec<std::sync::Arc<Worker>>> = Mutex::new(Vec::new());

/// How long an idle worker spins for the next job before parking: back-to-back calls (batches
/// of a corpus) find their workers awake, an idle process does not keep cores busy.
const IDLE_SPIN: Duration = Duration::from_micros(200);

fn worker_main(w: std::sync::Arc<Worker>) {
    set_interactive_qos();
    loop {
        let mut t0: Option<Instant> = None;
        let mut spins = 0u32;
        while !w.posted.load(Ordering::Acquire) {
            spins += 1;
            if spins % 64 == 0 && t0.get_or_insert_with(Instant::now).elapsed() > IDLE_SPIN {
                // `unpark` after `posted` is set wakes this (or makes it return at once).
                std::thread::park();
            } else {
                std::hint::spin_loop();
            }
        }
        // SAFETY: `posted` was set with release after `job` was written, and the poster does
        // not touch `job` again until this worker is back in `POOL`.
        let job = unsafe { (*w.job.get()).take() }.expect("posted worker without a job");
        w.posted.store(false, Ordering::Relaxed);
        // SAFETY: `work` points into the `run` frame that posted the job, alive until this
        // worker decrements `remaining` below.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.work)(job.id) }));
        // SAFETY: as above, the frame is still alive.
        unsafe {
            if r.is_err() {
                (*job.panicked).store(true, Ordering::SeqCst);
            }
        }
        let remaining = job.remaining;
        drop(job);
        // Back into the pool before signalling, so the next `run` finds this worker idle.
        POOL.lock().unwrap_or_else(|e| e.into_inner()).push(w.clone());
        // SAFETY: the frame is alive until this decrement; nothing of it is used afterwards.
        unsafe { (*remaining).fetch_sub(1, Ordering::Release) };
    }
}

/// Waits (on drop, also while unwinding) until every pooled member of a `run` has finished,
/// so `run`'s frame outlives their use of it.
struct WaitWorkers<'a>(&'a AtomicUsize);

impl Drop for WaitWorkers<'_> {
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

/// Runs `f` on up to `n` threads (fewer when other teams already use the P cores; the caller is
/// member 0, the others are pooled threads with user-interactive QoS, created on first use and
/// parked between calls) and returns member 0's result. The program's results must not depend
/// on the team size. A panic in any member panics the caller after all members have stopped.
pub fn run<R: Send>(n: usize, f: impl Fn(&Member) -> R + Sync) -> R {
    let _caller = Caller::enter();
    let res = reserve(n.max(1));
    let n = res.0;
    let team = Team::new(n);
    let team = &team;
    let f = &f;
    let work = move |id: usize| {
        let _guard = PoisonOnUnwind(&team.bar);
        drop(f(&Member { team, id, seq: std::cell::Cell::new(0) }));
    };
    let work: &(dyn Fn(usize) + Sync) = &work;
    // SAFETY: only the lifetime is erased; `WaitWorkers` below keeps this frame (and so `work`,
    // `team`, `f`) alive until every worker has finished with the pointer.
    let work: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(work) };
    let remaining = AtomicUsize::new(n - 1);
    let panicked = AtomicBool::new(false);
    let wait = WaitWorkers(&remaining);
    let mut workers = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let k = pool.len().saturating_sub(n - 1);
        pool.split_off(k)
    };
    while workers.len() < n - 1 {
        let w = std::sync::Arc::new(Worker { posted: AtomicBool::new(false), job: std::cell::UnsafeCell::new(None), thread: OnceLock::new() });
        let w2 = w.clone();
        let h = std::thread::Builder::new().name("kokoro-text-team".into()).spawn(move || worker_main(w2)).expect("spawn text-side team member");
        let _ = w.thread.set(h.thread().clone());
        workers.push(w);
    }
    for (i, w) in workers.iter().enumerate() {
        // SAFETY: this `run` owns `w` (popped from the pool or new, `posted` false), so the
        // worker is not reading `job`; the release store below publishes it.
        unsafe { *w.job.get() = Some(Job { work, id: i + 1, remaining: &remaining, panicked: &panicked }) };
        w.posted.store(true, Ordering::Release);
        if let Some(t) = w.thread.get() {
            t.unpark();
        }
    }
    drop(workers);
    let r = {
        let _guard = PoisonOnUnwind(&team.bar);
        f(&Member { team, id: 0, seq: std::cell::Cell::new(0) })
    };
    drop(wait);
    if panicked.load(Ordering::SeqCst) {
        panic!("a text-side team member panicked");
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every member runs once per call, `par_for` covers every task once, the caller gets
    /// member 0's result; repeatedly (pooled workers are reused) and from concurrent callers.
    #[test]
    fn run_reuses_workers_and_covers_tasks() {
        std::thread::scope(|sc| {
            for caller in 0..3usize {
                sc.spawn(move || {
                    for rep in 0..50usize {
                        let n = 1 + (rep + caller) % 6;
                        let seen = AtomicUsize::new(0);
                        let hits: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
                        let r = run(n, |m| {
                            seen.fetch_add(1 << (4 * m.id), Ordering::SeqCst);
                            m.par_for(hits.len(), rep % 2 == 0, |t| {
                                hits[t].fetch_add(1, Ordering::SeqCst);
                            });
                            m.sync();
                            m.id * 10 + 7
                        });
                        assert_eq!(r, 7);
                        let s = seen.load(Ordering::SeqCst);
                        // each member that ran did so exactly once (nibble == 1), member 0 always
                        let mut k = 0;
                        while (s >> (4 * k)) & 0xf == 1 {
                            k += 1;
                        }
                        assert!(k >= 1 && s >> (4 * k) == 0, "members {s:#x}");
                        assert!(hits.iter().all(|h| h.load(Ordering::SeqCst) == 1));
                    }
                });
            }
        });
    }

    /// A panicking worker member panics the caller (after every member stopped), and the
    /// pool still works afterwards.
    #[test]
    fn worker_panic_reaches_caller() {
        for _ in 0..20 {
            let size = AtomicUsize::new(0);
            let r = std::panic::catch_unwind(|| {
                run(4, |m| {
                    size.store(m.size(), Ordering::SeqCst);
                    if m.id == m.size() - 1 && m.size() > 1 {
                        panic!("member panics on purpose");
                    }
                    m.barrier();
                })
            });
            // A team of 1 (budget taken by concurrent tests) has nobody to panic.
            assert_eq!(r.is_err(), size.load(Ordering::SeqCst) > 1);
            // The pool still works.
            let hits = AtomicUsize::new(0);
            run(4, |m| {
                m.par_for(10, false, |_| {
                    hits.fetch_add(1, Ordering::SeqCst);
                })
            });
            assert_eq!(hits.load(Ordering::SeqCst), 10);
        }
    }
}

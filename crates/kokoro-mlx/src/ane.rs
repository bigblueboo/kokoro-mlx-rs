//! Neural Engine + Metal folded hybrid generator lane (opt-in `--ane-dir`).
//!
//! Wraps `src/ane_bridge.mm`, which runs the iSTFTNet generator's convolutions on the Apple
//! Neural Engine (Core ML multi-function packages `hybrid_generator_r{rows}.mlmodelc`) and
//! masked AdaIN + Snake + joins on Metal over shared IOSurface fp16 buffers.
//!
//! Design and Metal kernels adapted from `mattmireles/kokoro-coreml` (Apache License 2.0).
//! Bucket functions load sequentially (~0.72 s per bucket vs ~2.7 s with concurrent loading)
//! on a background thread while the GPU lane is already decoding, so ANE throughput comes online
//! within ~0.7 s even in a fresh process.

use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Apple's Neural Engine driver caps simultaneously resident `MLModel` instances per process at 128.
/// Each hybrid generator bucket loads 53 Core ML functions, so at most 2 buckets (106 models) can
/// be resident at once without hitting `GetANEFModel` failures.
pub const MAX_RESIDENT_BUCKETS: usize = 2;

#[repr(C)]
struct AneBucketRaw {
    _opaque: [u8; 0],
}

#[repr(C)]
struct AneFftBucketRaw {
    _opaque: [u8; 0],
}

#[repr(C)]
struct AneFrontRaw {
    _opaque: [u8; 0],
}

#[repr(C)]
struct AnePackedItemRaw {
    xpre_nlc: *const f32,
    valid_xpre: c_int,
    har_nlc: *const f32,
    har_frames: c_int,
    style128: *const f32,
    out_audio: *mut f32,
    row_start: c_int,
    row_count: c_int,
}

#[repr(C)]
struct AneFftItemRaw {
    xpre_nlc: *const f32,
    valid_xpre: c_int,
    har_nlc: *const f32,
    har_frames: c_int,
    style128: *const f32,
    out_audio: *mut f32,
}

#[repr(C)]
struct AneFftItemExRaw {
    xpre_nlc: *const f32,
    xpre_f16: *const u16,
    valid_xpre: c_int,
    har_nlc: *const f32,
    har_f16: *const u16,
    har_frames: c_int,
    style128: *const f32,
    out_audio: *mut f32,
    is_f16: c_int,
    f0_arr: *const f32,
    lin_w9: *const f32,
    lin_b: f32,
    seed: u64,
}

/// One utterance slice packed into a shared ANE row bucket via [`AneEngine::synthesize_packed`].
pub struct PackedAneInput<'a> {
    pub xpre_nlc: &'a [f32],
    pub frames: usize,
    pub har_nlc: &'a [f32],
    pub style128: &'a [f32],
}

/// Typed payload for [`AneEngine::synthesize_packed_ex`]: raw FP32 (`xpre`, `har`),
/// pre-activated FP16 (`half(leaky_relu_0.1(xpre_f32))`, `half(har_f32)`), or mixed
/// FP16 pre-activated `xpre` (from ANE `AneFront`) + FP32 `har` (from CPU `prepare_f0n_har_st`).
pub enum PackedAnePayload<'a> {
    F32 { xpre_nlc: &'a [f32], har_nlc: &'a [f32] },
    F16Activated { xpre_f16: &'a [u16], har_f16: &'a [u16] },
    F16XpreF32Har { xpre_f16: &'a [u16], har_nlc: &'a [f32] },
    F16XpreF0GpuHar { xpre_f16: &'a [u16], f0: &'a [f32], lin_w9: &'a [f32], lin_b: f32, seed: u64 },
}

pub struct PackedAneInputEx<'a> {
    pub payload: PackedAnePayload<'a>,
    pub frames: usize,
    pub style128: &'a [f32],
}

extern "C" {
    fn ane_bucket_load(dir: *const c_char, cache_dir: *const c_char, rows: c_int, err_out: *mut *mut c_char) -> *mut AneBucketRaw;
    fn ane_bucket_free(b: *mut AneBucketRaw);
    fn ane_bucket_synthesize(
        b: *mut AneBucketRaw,
        xpre_nlc: *const f32,
        valid_xpre: c_int,
        har_nlc: *const f32,
        har_frames: c_int,
        style128: *const f32,
        out_audio: *mut f32,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn ane_bucket_synthesize_packed(
        b: *mut AneBucketRaw,
        items: *const AnePackedItemRaw,
        n_items: c_int,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn ane_fft_bucket_load(dir: *const c_char, cache_dir: *const c_char, t0_max: c_int, err_out: *mut *mut c_char) -> *mut AneFftBucketRaw;
    fn ane_fft_bucket_free(b: *mut AneFftBucketRaw);
    fn ane_fft_bucket_synthesize_packed(
        b: *mut AneFftBucketRaw,
        items: *const AneFftItemRaw,
        n_items: c_int,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn ane_fft_bucket_synthesize_packed_ex(
        b: *mut AneFftBucketRaw,
        items: *const AneFftItemExRaw,
        n_items: c_int,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn ane_front_load(dir: *const c_char, cache_dir: *const c_char, err_out: *mut *mut c_char) -> *mut AneFrontRaw;
    fn ane_front_free(f: *mut AneFrontRaw);
    fn ane_front_max_frames(f: *const AneFrontRaw) -> c_int;
    fn ane_front_has_f0n(f: *const AneFrontRaw) -> c_int;
    fn ane_front_run(
        f: *mut AneFrontRaw,
        asr_ncl: *const f32,
        f0: *const f32,
        n: *const f32,
        style128: *const f32,
        frames: c_int,
        out_xpre_f16_nlc: *mut u16,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn ane_front_run_f0n(
        f: *mut AneFrontRaw,
        asr_ncl: *const f32,
        shared_nlc: *const f32,
        ref_s256: *const f32,
        frames: c_int,
        out_xpre_f16_nlc: *mut u16,
        out_f0: *mut f32,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn ane_front_run_n_only(
        f: *mut AneFrontRaw,
        asr_ncl: *const f32,
        shared_nlc: *const f32,
        f0: *const f32,
        ref_s256: *const f32,
        frames: c_int,
        out_xpre_f16_nlc: *mut u16,
        err_out: *mut *mut c_char,
    ) -> c_int;
    fn free(p: *mut std::ffi::c_void);
}

fn take_c_err(p: *mut c_char) -> String {
    if p.is_null() {
        return "unknown ANE error".into();
    }
    // SAFETY: `p` was allocated by `dupErr` via `malloc` and is NUL-terminated.
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    // SAFETY: `p` was allocated by `malloc` in `ane_bridge.mm`.
    unsafe { free(p as *mut std::ffi::c_void) };
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AneBackend {
    Folded,
    Fft,
}

enum BucketHandle {
    Folded(*mut AneBucketRaw),
    Fft(*mut AneFftBucketRaw),
}

// SAFETY: `AneBucket` / `AneFftBucket` serialize synthesis via their internal `callMutex` and
// hold only thread-safe Core ML / Metal / IOSurface handles.
unsafe impl Send for BucketHandle {}
unsafe impl Sync for BucketHandle {}

impl Drop for BucketHandle {
    fn drop(&mut self) {
        match *self {
            BucketHandle::Folded(p) if !p.is_null() => {
                // SAFETY: `p` was returned by `ane_bucket_load` and is freed once here.
                unsafe { ane_bucket_free(p) };
            }
            BucketHandle::Fft(p) if !p.is_null() => {
                // SAFETY: `p` was returned by `ane_fft_bucket_load` and is freed once here.
                unsafe { ane_fft_bucket_free(p) };
            }
            _ => {}
        }
    }
}

struct FrontHandle(*mut AneFrontRaw);

// SAFETY: `AneFront` synchronizes per-bucket access via internal `std::mutex`es and holds only
// thread-safe Core ML / Metal / IOSurface handles.
unsafe impl Send for FrontHandle {}
unsafe impl Sync for FrontHandle {}

impl Drop for FrontHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned by `ane_front_load` and is freed once here.
            unsafe { ane_front_free(self.0) };
        }
    }
}

enum FrontSlot {
    Unloaded,
    Loading,
    Ready(Arc<FrontHandle>),
    Failed(String),
}

enum Slot {
    Loading,
    Ready(Vec<Arc<BucketHandle>>),
    Failed(String),
}

struct SlotsState {
    slots: BTreeMap<usize, Slot>,
    /// Most-recently-used order of `Ready` buckets (back = most recent, front = evict first).
    lru: VecDeque<usize>,
    /// In-flight `synthesize` calls per bucket so eviction never runs `ane_bucket_load` while a
    /// third bucket's `BucketHandle` is still alive.
    in_use: BTreeMap<usize, usize>,
}

impl SlotsState {
    fn resident_count(&self) -> usize {
        self.slots
            .values()
            .map(|s| match s {
                Slot::Ready(v) => v.len(),
                _ => 0,
            })
            .sum()
    }
}

struct Inner {
    dir: PathBuf,
    cache_dir: PathBuf,
    backend: AneBackend,
    core: usize,
    rows: Vec<usize>,
    max_utts: BTreeMap<usize, usize>,
    has_front: bool,
    front_has_f0n: bool,
    front_has_n_only: bool,
    front_max_frames: usize,
    front: Mutex<FrontSlot>,
    front_cv: Condvar,
    state: Mutex<SlotsState>,
    /// Serializes Core ML model loads (also prevents hitting Core ML's internal loader lock).
    load_lock: Mutex<()>,
    rr: AtomicUsize,
    cv: Condvar,
}

/// Multi-bucket Neural Engine hybrid generator engine.
///
/// Up to `MAX_RESIDENT_BUCKETS` (2) buckets stay resident at once (106 Core ML functions <= Apple's
/// 128-model per-process ANE driver limit). Requesting a 3rd bucket evicts the least-recently-used
/// bucket before loading. Passing `preload_rows` of length <= 2 (e.g. `[10, 6]`) preloads both
/// sequentially on a background thread so the first comes online in ~0.7 s while the GPU is already
/// decoding and both stay resident with zero evictions.
pub struct AneEngine {
    inner: Arc<Inner>,
}

impl AneEngine {
    /// Open the hybrid generator directory (must contain `plan.json`, `adain.bin`, and
    /// `hybrid_generator_r{rows}.mlpackage` or `.mlmodelc`).
    ///
    /// `preload_rows` lists up to `MAX_RESIDENT_BUCKETS` buckets to load sequentially on a
    /// background thread in order (e.g. `[10, 6]`). Passing an empty slice loads buckets lazily.
    pub fn open(dir: impl AsRef<Path>, cache_dir: Option<&Path>, preload_rows: &[usize]) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let fft_plan_path = dir.join("ane_fft_plan.json");
        let (backend, core, mut rows, max_utts) = if fft_plan_path.exists() {
            let txt = std::fs::read_to_string(&fft_plan_path).with_context(|| format!("reading {}", fft_plan_path.display()))?;
            let plan: serde_json::Value = serde_json::from_str(&txt).with_context(|| format!("parsing {}", fft_plan_path.display()))?;
            let arr = plan["buckets"].as_array().context("ane_fft_plan.json: missing buckets")?;
            let mut bs = Vec::with_capacity(arr.len());
            let mut mu = BTreeMap::new();
            for v in arr {
                if let Some(t0) = v["t0_max"].as_u64() {
                    let t0 = t0 as usize;
                    bs.push(t0);
                    let m = v["max_utts"].as_u64().map(|x| (x as usize).clamp(1, 32)).unwrap_or(16);
                    mu.insert(t0, m);
                }
            }
            ensure!(!bs.is_empty(), "ane_fft_plan.json: empty buckets");
            ensure!(dir.join("ane_fft_meta.bin").exists(), "ANE FFT dir missing ane_fft_meta.bin: {}", dir.display());
            (AneBackend::Fft, 1usize, bs, mu)
        } else {
            let plan_path = dir.join("plan.json");
            let plan_txt = std::fs::read_to_string(&plan_path).with_context(|| format!("reading {}", plan_path.display()))?;
            let plan: serde_json::Value = serde_json::from_str(&plan_txt).with_context(|| format!("parsing {}", plan_path.display()))?;
            let core = plan["core"].as_u64().context("plan.json: missing core")? as usize;
            let rows: Vec<usize> = plan["rows"]
                .as_array()
                .context("plan.json: missing rows")?
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            ensure!(!rows.is_empty() && core > 0, "plan.json: empty rows or zero core");
            ensure!(dir.join("adain.bin").exists(), "ANE directory missing adain.bin: {}", dir.display());
            let mu: BTreeMap<usize, usize> = rows.iter().map(|&r| (r, r.min(16))).collect();
            (AneBackend::Folded, core, rows, mu)
        };
        rows.sort_unstable();

        let cache_dir = match cache_dir {
            Some(p) => p.to_path_buf(),
            None => default_cache_dir(),
        };

        let front_disabled = std::env::var("KOKORO_ANE_FRONT").is_ok_and(|v| v == "0");
        let front_plan_path = dir.join("ane_front_plan.json");
        let (has_front, front_has_f0n, front_has_n_only, front_max_frames) = if !front_disabled && backend == AneBackend::Fft && front_plan_path.exists() {
            let parsed = std::fs::read_to_string(&front_plan_path)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
            let max_t = parsed
                .as_ref()
                .and_then(|v| {
                    v["buckets"]
                        .as_array()
                        .and_then(|a| a.iter().filter_map(|x| x.as_u64()).max())
                })
                .unwrap_or(0) as usize;
            let hf0n = parsed.as_ref().and_then(|v| v["has_f0n"].as_bool()).unwrap_or(false);
            let hno = !hf0n && parsed.as_ref().and_then(|v| v["has_n_only"].as_bool()).unwrap_or(false);
            (max_t > 0, max_t > 0 && hf0n, max_t > 0 && hno, max_t)
        } else {
            (false, false, false, 0)
        };

        let inner = Arc::new(Inner {
            dir,
            cache_dir,
            backend,
            core,
            rows: rows.clone(),
            max_utts,
            has_front,
            front_has_f0n,
            front_has_n_only,
            front_max_frames,
            front: Mutex::new(FrontSlot::Unloaded),
            front_cv: Condvar::new(),
            state: Mutex::new(SlotsState {
                slots: BTreeMap::new(),
                lru: VecDeque::new(),
                in_use: BTreeMap::new(),
            }),
            load_lock: Mutex::new(()),
            rr: AtomicUsize::new(0),
            cv: Condvar::new(),
        });

        let mut to_preload: Vec<usize> = preload_rows
            .iter()
            .copied()
            .filter(|r| rows.contains(r))
            .take(MAX_RESIDENT_BUCKETS)
            .collect();
        if to_preload.is_empty() && backend == AneBackend::Fft && !preload_rows.is_empty() {
            if let Some(&largest) = rows.last() {
                to_preload.push(largest);
            }
        }
        let want_dual_replica = backend == AneBackend::Fft
            && to_preload.len() == 1
            && std::env::var("KOKORO_ANE_EXEC_WORKERS").is_ok_and(|v| v == "2");
        if !to_preload.is_empty() || has_front {
            if has_front {
                *inner.front.lock().unwrap_or_else(|e| e.into_inner()) = FrontSlot::Loading;
            }
            if !to_preload.is_empty() {
                let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                for &r in &to_preload {
                    st.slots.insert(r, Slot::Loading);
                }
            }
            let bg = inner.clone();
            std::thread::Builder::new()
                .name("kokoro-ane-loader".into())
                .spawn(move || {
                    if bg.has_front {
                        // Load tiny 4-bucket AneFront first (~0.12 s) so prep workers start running
                        // on ANE before the first text batch finishes while the vocoder loads!
                        load_front_into(&bg);
                    }
                    if want_dual_replica {
                        // Load both replicas cleanly before any worker runs `evaluateWithQoS` on replica #1,
                        // avoiding _ANEInMemoryModel load/eval races on fresh cold-start runs!
                        load_into_pair(&bg, to_preload[0]);
                    } else {
                        for &r in &to_preload {
                            load_into(&bg, r);
                        }
                    }
                })
                .context("spawning ANE bucket loader")?;
        }
        Ok(Self { inner })
    }

    /// Whether this engine has a fused M4 ANE 5-block Decoder Frontend (`ane_front.mlpackage`).
    pub fn has_frontend(&self) -> bool {
        self.inner.has_front
    }

    /// Whether the ANE frontend also fuses all 6 `F0[0..2] + N[0..2]` blocks + projections (11 blocks in 1 dispatch!).
    pub fn frontend_has_f0n(&self) -> bool {
        self.inner.front_has_f0n
    }

    /// Whether the ANE frontend fuses `N[0..2] + N_proj` into the 5-block decoder frontend while
    /// keeping `F0[0..2] + F0_proj` exact FP32 (8 blocks in 1 dispatch, 0 pitch/phase drift!).
    pub fn frontend_has_n_only(&self) -> bool {
        self.inner.front_has_n_only
    }

    /// Run `N[0..2] + N_proj + F0_conv + N_conv + asr_res + encode + decode[0..3] + LeakyReLU(0.1)`
    /// on the M4 ANE in ONE zero-copy dispatch given exact FP32 `f0`. Returns pre-activated FP16 `x_pre` `[2F, 512]`.
    pub fn run_frontend_n_only(
        &self,
        asr_ncl: &[f32],
        shared_nlc: &[f32],
        f0: &[f32],
        ref_s: &[f32],
        frames: usize,
    ) -> Result<Vec<u16>> {
        ensure!(self.inner.front_has_n_only, "ANE N-only frontend not available in {}", self.inner.dir.display());
        ensure!(
            frames >= 1 && frames <= self.inner.front_max_frames,
            "ane run_frontend_n_only: frames {frames} outside 1..={}",
            self.inner.front_max_frames
        );
        ensure!(asr_ncl.len() == 512 * frames, "ane run_frontend_n_only: asr len mismatch");
        ensure!(shared_nlc.len() == 512 * frames, "ane run_frontend_n_only: shared len mismatch");
        ensure!(f0.len() == 2 * frames, "ane run_frontend_n_only: f0 len mismatch");
        ensure!(ref_s.len() == 256, "ane run_frontend_n_only: ref_s len != 256");

        let front = self.acquire_front()?;
        let mut out_xpre = vec![0u16; 2 * frames * 512];
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: all input/output slice lengths were validated above, `front.0` is a valid
        // `AneFront` synchronized per-bucket internally, and `err_ptr` is freed via `take_c_err`.
        let rc = unsafe {
            ane_front_run_n_only(
                front.0,
                asr_ncl.as_ptr(),
                shared_nlc.as_ptr(),
                f0.as_ptr(),
                ref_s.as_ptr(),
                frames as c_int,
                out_xpre.as_mut_ptr(),
                &mut err_ptr,
            )
        };
        if rc != 0 {
            bail!("ANE frontend_n_only (F={frames}): {}", take_c_err(err_ptr));
        }
        Ok(out_xpre)
    }

    /// Maximum decoder frame count `F` supported by the ANE frontend (0 if unavailable).
    pub fn frontend_max_frames(&self) -> usize {
        self.inner.front_max_frames
    }

    /// Run all 11 `AdainResBlk1d` blocks (`F0[0..2] + F0_proj + N[0..2] + N_proj + F0_conv +
    /// N_conv + asr_res + encode + decode[0..3] + LeakyReLU(0.1)`) on the M4 ANE in ONE zero-copy
    /// dispatch. Returns `(x_pre_f16_nlc [2F*512], f0_f32 [2F])` with 0% GPU and 0% CPU SME usage!
    pub fn run_frontend_f0n(
        &self,
        asr_ncl: &[f32],
        shared_nlc: &[f32],
        ref_s: &[f32],
        frames: usize,
    ) -> Result<(Vec<u16>, Vec<f32>)> {
        ensure!(self.inner.front_has_f0n, "ANE fused F0N+frontend not available in {}", self.inner.dir.display());
        ensure!(
            frames >= 1 && frames <= self.inner.front_max_frames,
            "ane run_frontend_f0n: frames {frames} outside 1..={}",
            self.inner.front_max_frames
        );
        ensure!(asr_ncl.len() == 512 * frames, "ane run_frontend_f0n: asr len mismatch");
        ensure!(shared_nlc.len() == 512 * frames, "ane run_frontend_f0n: shared len mismatch");
        ensure!(ref_s.len() == 256, "ane run_frontend_f0n: ref_s len != 256");

        let front = self.acquire_front()?;
        let mut out_xpre = vec![0u16; 2 * frames * 512];
        let mut out_f0 = vec![0f32; 2 * frames];
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: all input/output slice lengths were validated above, `front.0` is a valid
        // `AneFront` synchronized per-bucket internally, and `err_ptr` is freed via `take_c_err`.
        let rc = unsafe {
            let _ = ane_front_has_f0n(front.0);
            ane_front_run_f0n(
                front.0,
                asr_ncl.as_ptr(),
                shared_nlc.as_ptr(),
                ref_s.as_ptr(),
                frames as c_int,
                out_xpre.as_mut_ptr(),
                out_f0.as_mut_ptr(),
                &mut err_ptr,
            )
        };
        if rc != 0 {
            bail!("ANE frontend_f0n (F={frames}): {}", take_c_err(err_ptr));
        }
        Ok((out_xpre, out_f0))
    }

    /// Run Kokoro's 5-block Decoder Frontend (`F0_conv + N_conv + asr_res + encode + decode[0..3]
    /// + LeakyReLU(0.1)`) on the Apple Neural Engine in one zero-copy dispatch.
    /// Returns pre-activated FP16 `x_pre` in NLC `[2F, 512]` layout as raw IEEE-754 `u16` bits.
    pub fn run_frontend(
        &self,
        asr_ncl: &[f32],
        f0: &[f32],
        n: &[f32],
        style128: &[f32],
        frames: usize,
    ) -> Result<Vec<u16>> {
        ensure!(self.inner.has_front, "ANE frontend not available in {}", self.inner.dir.display());
        ensure!(
            frames >= 1 && frames <= self.inner.front_max_frames,
            "ane run_frontend: frames {frames} outside 1..={}",
            self.inner.front_max_frames
        );
        ensure!(asr_ncl.len() == 512 * frames, "ane run_frontend: asr len {} != {}", asr_ncl.len(), 512 * frames);
        ensure!(f0.len() == 2 * frames, "ane run_frontend: f0 len {} != {}", f0.len(), 2 * frames);
        ensure!(n.len() == 2 * frames, "ane run_frontend: n len {} != {}", n.len(), 2 * frames);
        ensure!(style128.len() == 128, "ane run_frontend: style len {} != 128", style128.len());

        let front = self.acquire_front()?;
        let mut out = vec![0u16; 2 * frames * 512];
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: all input/output slice lengths were validated above, `front.0` is a valid
        // `AneFront` synchronized per-bucket internally, and `err_ptr` is freed via `take_c_err`.
        let rc = unsafe {
            ane_front_run(
                front.0,
                asr_ncl.as_ptr(),
                f0.as_ptr(),
                n.as_ptr(),
                style128.as_ptr(),
                frames as c_int,
                out.as_mut_ptr(),
                &mut err_ptr,
            )
        };
        if rc != 0 {
            bail!("ANE frontend (F={frames}): {}", take_c_err(err_ptr));
        }
        Ok(out)
    }

    fn acquire_front(&self) -> Result<Arc<FrontHandle>> {
        loop {
            let mut st = self.inner.front.lock().unwrap_or_else(|e| e.into_inner());
            match &*st {
                FrontSlot::Ready(h) => return Ok(h.clone()),
                FrontSlot::Failed(e) => bail!("ANE frontend failed to load: {e}"),
                FrontSlot::Loading => {
                    let _g = self.inner.front_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                FrontSlot::Unloaded => {
                    *st = FrontSlot::Loading;
                    drop(st);
                    load_front_into(&self.inner);
                }
            }
        }
    }

    /// Whether this engine uses the Spectral-ANE FFT-64 backend (`ane_fft_plan.json`).
    pub fn is_fft(&self) -> bool {
        self.inner.backend == AneBackend::Fft
    }

    /// Maximum number of packed utterances allowed in `bucket_rows` (enforced by both Rust packer and native C++).
    pub fn max_utts(&self, bucket_rows: usize) -> usize {
        self.inner.max_utts.get(&bucket_rows).copied().unwrap_or(1)
    }

    /// Available row counts (or `t0_max` frame capacities in FFT mode) in ascending order.
    pub fn rows(&self) -> &[usize] {
        &self.inner.rows
    }

    /// Frames per row (`core` from `plan.json`, 224 for Kokoro).
    pub fn core(&self) -> usize {
        self.inner.core
    }

    /// Number of folded ANE rows needed for an utterance with `frames` decoder frames (`2 * frames` `x_pre` frames).
    pub fn rows_needed(&self, frames: usize) -> usize {
        (2 * frames).div_ceil(self.inner.core).max(1)
    }

    /// Maximum `x_pre` frames (`2 * decoder_frames`) the largest bucket can hold.
    pub fn max_xpre_frames(&self) -> usize {
        self.inner.rows.last().copied().unwrap_or(0) * self.inner.core
    }

    /// Smallest row bucket that holds `valid_xpre` frames (`2 * decoder_frames`), or `None` if it
    /// exceeds the largest bucket.
    pub fn bucket_for(&self, valid_xpre: usize) -> Option<usize> {
        self.inner.rows.iter().copied().find(|&r| r * self.inner.core >= valid_xpre)
    }

    /// Smallest bucket from `allowed` that holds `valid_xpre` frames and exists in `plan.json`.
    pub fn bucket_for_in(&self, valid_xpre: usize, allowed: &[usize]) -> Option<usize> {
        allowed
            .iter()
            .copied()
            .filter(|r| self.inner.rows.contains(r) && *r * self.inner.core >= valid_xpre)
            .min()
    }

    /// Start loading `rows` on a background thread if it is not already loaded or loading.
    pub fn preload_async(&self, rows: usize) {
        if !self.inner.rows.contains(&rows) {
            return;
        }
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(st.slots.get(&rows), Some(Slot::Ready(_) | Slot::Loading)) {
                return;
            }
            st.slots.insert(rows, Slot::Loading);
        }
        let bg = self.inner.clone();
        let _ = std::thread::Builder::new()
            .name(format!("kokoro-ane-load-r{rows}"))
            .spawn(move || load_into(&bg, rows));
    }

    /// Synthesize audio from `CpuAcoustic::prepare_ane` outputs using the smallest bucket that fits.
    pub fn synthesize(&self, xpre_nlc: &[f32], frames: usize, har_nlc: &[f32], style128: &[f32]) -> Result<Vec<f32>> {
        let valid_xpre = 2 * frames;
        let rows = self
            .bucket_for(valid_xpre)
            .ok_or_else(|| anyhow!("ane synthesize: {valid_xpre} x_pre frames exceed max bucket {}", self.max_xpre_frames()))?;
        self.synthesize_in_bucket(rows, xpre_nlc, frames, har_nlc, style128)
    }

    /// Synthesize audio from `CpuAcoustic::prepare_ane` outputs inside a specific row bucket `rows`
    /// (`rows * core >= 2 * frames`).
    /// `xpre_nlc` (`[2F, 512]`), `har_nlc` (`[120F + 1, 22]`), `style128` (`[128]`).
    /// Returns `600 * F = 300 * valid_xpre` audio samples at 24 kHz.
    pub fn synthesize_in_bucket(
        &self,
        rows: usize,
        xpre_nlc: &[f32],
        frames: usize,
        har_nlc: &[f32],
        style128: &[f32],
    ) -> Result<Vec<f32>> {
        let valid_xpre = 2 * frames;
        let har_frames = valid_xpre * 60 + 1;
        ensure!(frames >= 1, "ane synthesize: frames must be >= 1");
        ensure!(self.inner.rows.contains(&rows), "ane synthesize: unknown bucket r={rows}");
        ensure!(
            valid_xpre <= rows * self.inner.core,
            "ane synthesize: {valid_xpre} x_pre frames exceed bucket r={rows} capacity {}",
            rows * self.inner.core
        );
        ensure!(xpre_nlc.len() == valid_xpre * 512, "ane synthesize: xpre len {} != {} * 512", xpre_nlc.len(), valid_xpre);
        ensure!(har_nlc.len() == har_frames * 22, "ane synthesize: har len {} != {} * 22", har_nlc.len(), har_frames);
        ensure!(style128.len() == 128, "ane synthesize: style len {} != 128", style128.len());

        let bucket = self.acquire_bucket(rows)?;
        struct InUseGuard<'a> {
            inner: &'a Inner,
            rows: usize,
        }
        impl Drop for InUseGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(cnt) = st.in_use.get_mut(&self.rows) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        st.in_use.remove(&self.rows);
                    }
                }
                self.inner.cv.notify_all();
            }
        }
        let _guard = InUseGuard { inner: &self.inner, rows };

        let mut out = vec![0f32; valid_xpre * 300];
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let rc = match *bucket {
            BucketHandle::Folded(ptr) => {
                // SAFETY: all input/output slice lengths were validated above (`xpre_nlc` = valid_xpre*512,
                // `har_nlc` = har_frames*22, `style128` = 128, `out` = valid_xpre*300), and `ptr` is
                // a valid `AneBucket` whose `callMutex` serializes concurrent calls.
                unsafe {
                    ane_bucket_synthesize(
                        ptr,
                        xpre_nlc.as_ptr(),
                        valid_xpre as c_int,
                        har_nlc.as_ptr(),
                        har_frames as c_int,
                        style128.as_ptr(),
                        out.as_mut_ptr(),
                        &mut err_ptr,
                    )
                }
            }
            BucketHandle::Fft(ptr) => {
                let item = AneFftItemRaw {
                    xpre_nlc: xpre_nlc.as_ptr(),
                    valid_xpre: valid_xpre as c_int,
                    har_nlc: har_nlc.as_ptr(),
                    har_frames: har_frames as c_int,
                    style128: style128.as_ptr(),
                    out_audio: out.as_mut_ptr(),
                };
                // SAFETY: all slice lengths were validated above and `ptr` serializes via `callMutex`.
                unsafe { ane_fft_bucket_synthesize_packed(ptr, &item, 1, &mut err_ptr) }
            }
        };
        drop(bucket);
        if rc != 0 {
            bail!("ANE synthesize (r={rows}): {}", take_c_err(err_ptr));
        }
        crate::model::check_finite(&out)?;
        Ok(out)
    }

    /// Synthesize 1..=bucket_rows independent utterances packed into disjoint row slices of a
    /// single `bucket_rows` ANE call. Every utterance's audio is mathematically identical to
    /// running it solo, while amortizing the 53 Core ML + 52 Metal dispatches across the batch.
    pub fn synthesize_packed(&self, bucket_rows: usize, items: &[PackedAneInput<'_>]) -> Result<Vec<Vec<f32>>> {
        ensure!(!items.is_empty(), "ane synthesize_packed: empty batch");
        ensure!(self.inner.rows.contains(&bucket_rows), "ane synthesize_packed: unknown bucket r={bucket_rows}");
        if self.inner.backend == AneBackend::Folded {
            ensure!(bucket_rows <= 16, "ane synthesize_packed: bucket r={bucket_rows} exceeds max 16");
        } else {
            let max_u = self.max_utts(bucket_rows);
            ensure!(
                items.len() <= max_u,
                "ane synthesize_packed (fft): {} items exceed bucket t{bucket_rows} max_utts={max_u}",
                items.len()
            );
        }

        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(items.len());
        let mut row_cursor = 0usize;
        let mut row_slices: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        for (idx, it) in items.iter().enumerate() {
            ensure!(it.frames >= 1, "ane synthesize_packed[{idx}]: frames must be >= 1");
            let valid_xpre = 2 * it.frames;
            let har_frames = valid_xpre * 60 + 1;
            let rc = self.rows_needed(it.frames);
            ensure!(
                row_cursor + rc <= bucket_rows,
                "ane synthesize_packed[{idx}]: total rows {} exceeds bucket r={bucket_rows}",
                row_cursor + rc
            );
            ensure!(it.xpre_nlc.len() == valid_xpre * 512, "ane synthesize_packed[{idx}]: xpre len mismatch");
            ensure!(it.har_nlc.len() == har_frames * 22, "ane synthesize_packed[{idx}]: har len mismatch");
            ensure!(it.style128.len() == 128, "ane synthesize_packed[{idx}]: style len != 128");
            row_slices.push((row_cursor, rc));
            row_cursor += rc;
            outs.push(vec![0f32; valid_xpre * 300]);
        }

        let bucket = self.acquire_bucket(bucket_rows)?;
        struct InUseGuard<'a> {
            inner: &'a Inner,
            rows: usize,
        }
        impl Drop for InUseGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(cnt) = st.in_use.get_mut(&self.rows) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        st.in_use.remove(&self.rows);
                    }
                }
                self.inner.cv.notify_all();
            }
        }
        let _guard = InUseGuard { inner: &self.inner, rows: bucket_rows };

        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let rc = match *bucket {
            BucketHandle::Folded(ptr) => {
                let raw_items: Vec<AnePackedItemRaw> = items
                    .iter()
                    .zip(outs.iter_mut())
                    .zip(row_slices.iter())
                    .map(|((it, out), &(row_start, row_count))| {
                        let valid_xpre = 2 * it.frames;
                        let har_frames = valid_xpre * 60 + 1;
                        AnePackedItemRaw {
                            xpre_nlc: it.xpre_nlc.as_ptr(),
                            valid_xpre: valid_xpre as c_int,
                            har_nlc: it.har_nlc.as_ptr(),
                            har_frames: har_frames as c_int,
                            style128: it.style128.as_ptr(),
                            out_audio: out.as_mut_ptr(),
                            row_start: row_start as c_int,
                            row_count: row_count as c_int,
                        }
                    })
                    .collect();
                // SAFETY: every input/output pointer in `raw_items` points to a validated slice alive across
                // this call, row ranges are disjoint within `0..bucket_rows`, and `ptr` serializes
                // concurrent access via its internal `callMutex`.
                unsafe { ane_bucket_synthesize_packed(ptr, raw_items.as_ptr(), raw_items.len() as c_int, &mut err_ptr) }
            }
            BucketHandle::Fft(ptr) => {
                let raw_items: Vec<AneFftItemRaw> = items
                    .iter()
                    .zip(outs.iter_mut())
                    .map(|(it, out)| {
                        let valid_xpre = 2 * it.frames;
                        let har_frames = valid_xpre * 60 + 1;
                        AneFftItemRaw {
                            xpre_nlc: it.xpre_nlc.as_ptr(),
                            valid_xpre: valid_xpre as c_int,
                            har_nlc: it.har_nlc.as_ptr(),
                            har_frames: har_frames as c_int,
                            style128: it.style128.as_ptr(),
                            out_audio: out.as_mut_ptr(),
                        }
                    })
                    .collect();
                // SAFETY: every input/output pointer in `raw_items` points to a validated slice alive across
                // this call, total frames <= `bucket_rows`, and `ptr` serializes via its `callMutex`.
                unsafe { ane_fft_bucket_synthesize_packed(ptr, raw_items.as_ptr(), raw_items.len() as c_int, &mut err_ptr) }
            }
        };
        drop(bucket);
        if rc != 0 {
            bail!("ANE synthesize_packed (r={bucket_rows}, n={}): {}", items.len(), take_c_err(err_ptr));
        }
        for out in &outs {
            crate::model::check_finite(out)?;
        }
        Ok(outs)
    }

    /// Mixed FP32 / pre-activated FP16 packed synthesis for Spectral-ANE (falls back to F32 on folded backend).
    pub fn synthesize_packed_ex(&self, bucket_rows: usize, items: &[PackedAneInputEx<'_>]) -> Result<Vec<Vec<f32>>> {
        ensure!(!items.is_empty(), "ane synthesize_packed_ex: empty batch");
        ensure!(self.inner.rows.contains(&bucket_rows), "ane synthesize_packed_ex: unknown bucket r={bucket_rows}");
        if self.inner.backend == AneBackend::Folded {
            let f32_items: Vec<PackedAneInput<'_>> = items
                .iter()
                .map(|it| match it.payload {
                    PackedAnePayload::F32 { xpre_nlc, har_nlc } => Ok(PackedAneInput {
                        xpre_nlc,
                        frames: it.frames,
                        har_nlc,
                        style128: it.style128,
                    }),
                    PackedAnePayload::F16Activated { .. }
                    | PackedAnePayload::F16XpreF32Har { .. }
                    | PackedAnePayload::F16XpreF0GpuHar { .. } => {
                        bail!("folded ANE backend does not support F16 payloads")
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            return self.synthesize_packed(bucket_rows, &f32_items);
        }
        let max_u = self.max_utts(bucket_rows);
        ensure!(
            items.len() <= max_u,
            "ane synthesize_packed_ex (fft): {} items exceed bucket t{bucket_rows} max_utts={max_u}",
            items.len()
        );
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(items.len());
        let mut row_cursor = 0usize;
        for (idx, it) in items.iter().enumerate() {
            ensure!(it.frames >= 1, "ane synthesize_packed_ex[{idx}]: frames must be >= 1");
            let valid_xpre = 2 * it.frames;
            let har_frames = valid_xpre * 60 + 1;
            let rc = self.rows_needed(it.frames);
            ensure!(row_cursor + rc <= bucket_rows, "ane synthesize_packed_ex[{idx}]: total rows {} exceeds {bucket_rows}", row_cursor + rc);
            match it.payload {
                PackedAnePayload::F32 { xpre_nlc, har_nlc } => {
                    ensure!(xpre_nlc.len() == valid_xpre * 512, "ane synthesize_packed_ex[{idx}]: f32 xpre len mismatch");
                    ensure!(har_nlc.len() == har_frames * 22, "ane synthesize_packed_ex[{idx}]: f32 har len mismatch");
                }
                PackedAnePayload::F16Activated { xpre_f16, har_f16 } => {
                    ensure!(xpre_f16.len() == valid_xpre * 512, "ane synthesize_packed_ex[{idx}]: f16 xpre len mismatch");
                    ensure!(har_f16.len() == har_frames * 22, "ane synthesize_packed_ex[{idx}]: f16 har len mismatch");
                }
                PackedAnePayload::F16XpreF32Har { xpre_f16, har_nlc } => {
                    ensure!(xpre_f16.len() == valid_xpre * 512, "ane synthesize_packed_ex[{idx}]: f16 xpre len mismatch");
                    ensure!(har_nlc.len() == har_frames * 22, "ane synthesize_packed_ex[{idx}]: f32 har len mismatch");
                }
                PackedAnePayload::F16XpreF0GpuHar { xpre_f16, f0, lin_w9, .. } => {
                    ensure!(xpre_f16.len() == valid_xpre * 512, "ane synthesize_packed_ex[{idx}]: f16 xpre len mismatch");
                    ensure!(f0.len() == valid_xpre, "ane synthesize_packed_ex[{idx}]: f0 len mismatch");
                    ensure!(lin_w9.len() == 9, "ane synthesize_packed_ex[{idx}]: lin_w9 len != 9");
                }
            }
            ensure!(it.style128.len() == 128, "ane synthesize_packed_ex[{idx}]: style len != 128");
            row_cursor += rc;
            outs.push(vec![0f32; valid_xpre * 300]);
        }

        let bucket = self.acquire_bucket(bucket_rows)?;
        struct InUseGuard<'a> {
            inner: &'a Inner,
            rows: usize,
        }
        impl Drop for InUseGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(cnt) = st.in_use.get_mut(&self.rows) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        st.in_use.remove(&self.rows);
                    }
                }
                self.inner.cv.notify_all();
            }
        }
        let _guard = InUseGuard { inner: &self.inner, rows: bucket_rows };

        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let rc = match *bucket {
            BucketHandle::Fft(ptr) => {
                let raw_items: Vec<AneFftItemExRaw> = items
                    .iter()
                    .zip(outs.iter_mut())
                    .map(|(it, out)| {
                        let valid_xpre = 2 * it.frames;
                        let har_frames = valid_xpre * 60 + 1;
                        match it.payload {
                            PackedAnePayload::F32 { xpre_nlc, har_nlc } => AneFftItemExRaw {
                                xpre_nlc: xpre_nlc.as_ptr(),
                                xpre_f16: std::ptr::null(),
                                valid_xpre: valid_xpre as c_int,
                                har_nlc: har_nlc.as_ptr(),
                                har_f16: std::ptr::null(),
                                har_frames: har_frames as c_int,
                                style128: it.style128.as_ptr(),
                                out_audio: out.as_mut_ptr(),
                                is_f16: 0,
                                f0_arr: std::ptr::null(),
                                lin_w9: std::ptr::null(),
                                lin_b: 0.0,
                                seed: 0,
                            },
                            PackedAnePayload::F16Activated { xpre_f16, har_f16 } => AneFftItemExRaw {
                                xpre_nlc: std::ptr::null(),
                                xpre_f16: xpre_f16.as_ptr(),
                                valid_xpre: valid_xpre as c_int,
                                har_nlc: std::ptr::null(),
                                har_f16: har_f16.as_ptr(),
                                har_frames: har_frames as c_int,
                                style128: it.style128.as_ptr(),
                                out_audio: out.as_mut_ptr(),
                                is_f16: 1,
                                f0_arr: std::ptr::null(),
                                lin_w9: std::ptr::null(),
                                lin_b: 0.0,
                                seed: 0,
                            },
                            PackedAnePayload::F16XpreF32Har { xpre_f16, har_nlc } => AneFftItemExRaw {
                                xpre_nlc: std::ptr::null(),
                                xpre_f16: xpre_f16.as_ptr(),
                                valid_xpre: valid_xpre as c_int,
                                har_nlc: har_nlc.as_ptr(),
                                har_f16: std::ptr::null(),
                                har_frames: har_frames as c_int,
                                style128: it.style128.as_ptr(),
                                out_audio: out.as_mut_ptr(),
                                is_f16: 2,
                                f0_arr: std::ptr::null(),
                                lin_w9: std::ptr::null(),
                                lin_b: 0.0,
                                seed: 0,
                            },
                            PackedAnePayload::F16XpreF0GpuHar { xpre_f16, f0, lin_w9, lin_b, seed } => AneFftItemExRaw {
                                xpre_nlc: std::ptr::null(),
                                xpre_f16: xpre_f16.as_ptr(),
                                valid_xpre: valid_xpre as c_int,
                                har_nlc: std::ptr::null(),
                                har_f16: std::ptr::null(),
                                har_frames: har_frames as c_int,
                                style128: it.style128.as_ptr(),
                                out_audio: out.as_mut_ptr(),
                                is_f16: 3,
                                f0_arr: f0.as_ptr(),
                                lin_w9: lin_w9.as_ptr(),
                                lin_b,
                                seed,
                            },
                        }
                    })
                    .collect();
                // SAFETY: all input/output pointers were validated against exact lengths above and
                // remain alive across the FFI call; `ptr` serializes via its `callMutex`.
                unsafe { ane_fft_bucket_synthesize_packed_ex(ptr, raw_items.as_ptr(), raw_items.len() as c_int, &mut err_ptr) }
            }
            BucketHandle::Folded(_) => unreachable!(),
        };
        drop(bucket);
        if rc != 0 {
            bail!("ANE synthesize_packed_ex (r={bucket_rows}, n={}): {}", items.len(), take_c_err(err_ptr));
        }
        for out in &outs {
            crate::model::check_finite(out)?;
        }
        Ok(outs)
    }

    fn acquire_bucket(&self, rows: usize) -> Result<Arc<BucketHandle>> {
        loop {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.slots.get(&rows) {
                Some(Slot::Ready(v)) if !v.is_empty() => {
                    // Prefer an idle replica (strong_count == 1) so 2 concurrent ANE workers
                    // run lock-free on separate AneFftBucket instances with zero callMutex waits.
                    let b = v
                        .iter()
                        .find(|h| Arc::strong_count(h) == 1)
                        .unwrap_or_else(|| {
                            let idx = self.inner.rr.fetch_add(1, Ordering::Relaxed) % v.len();
                            &v[idx]
                        })
                        .clone();
                    touch_lru(&mut st.lru, rows);
                    *st.in_use.entry(rows).or_insert(0) += 1;
                    return Ok(b);
                }
                Some(Slot::Ready(_)) => bail!("ANE bucket r={rows} has no ready handles"),
                Some(Slot::Failed(e)) => bail!("ANE bucket r={rows} failed to load: {e}"),
                Some(Slot::Loading) => {
                    let _g = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                None => {
                    st.slots.insert(rows, Slot::Loading);
                    drop(st);
                    load_into(&self.inner, rows);
                }
            }
        }
    }
}

fn touch_lru(lru: &mut VecDeque<usize>, rows: usize) {
    if let Some(pos) = lru.iter().position(|&r| r == rows) {
        lru.remove(pos);
    }
    lru.push_back(rows);
}

fn load_front_into(inner: &Inner) {
    let _load_guard = inner.load_lock.lock().unwrap_or_else(|e| e.into_inner());
    let res: Result<Arc<FrontHandle>> = (|| {
        let dir_c = CString::new(inner.dir.to_string_lossy().as_bytes()).context("dir NUL")?;
        let cache_c = CString::new(inner.cache_dir.to_string_lossy().as_bytes()).context("cache_dir NUL")?;
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: `dir_c` and `cache_c` are valid NUL-terminated C strings; `err_ptr` is freed via `take_c_err`.
        let ptr = unsafe { ane_front_load(dir_c.as_ptr(), cache_c.as_ptr(), &mut err_ptr) };
        if ptr.is_null() {
            bail!("{}", take_c_err(err_ptr));
        }
        // SAFETY: `ptr` is non-null and valid.
        let _max_f = unsafe { ane_front_max_frames(ptr) };
        Ok(Arc::new(FrontHandle(ptr)))
    })();
    let mut st = inner.front.lock().unwrap_or_else(|e| e.into_inner());
    *st = match res {
        Ok(h) => FrontSlot::Ready(h),
        Err(e) => FrontSlot::Failed(format!("{e:#}")),
    };
    inner.front_cv.notify_all();
}

fn load_one_handle(inner: &Inner, rows: usize) -> Result<Arc<BucketHandle>> {
    let dir_c = CString::new(inner.dir.to_string_lossy().as_bytes()).context("dir NUL")?;
    let cache_c = CString::new(inner.cache_dir.to_string_lossy().as_bytes()).context("cache_dir NUL")?;
    let mut err_ptr: *mut c_char = std::ptr::null_mut();
    // SAFETY: `dir_c` and `cache_c` are valid NUL-terminated C strings; `err_ptr` receives an
    // optional malloc'd error string freed via `take_c_err`.
    match inner.backend {
        AneBackend::Folded => {
            let ptr = unsafe { ane_bucket_load(dir_c.as_ptr(), cache_c.as_ptr(), rows as c_int, &mut err_ptr) };
            if ptr.is_null() {
                bail!("{}", take_c_err(err_ptr));
            }
            Ok(Arc::new(BucketHandle::Folded(ptr)))
        }
        AneBackend::Fft => {
            let ptr = unsafe { ane_fft_bucket_load(dir_c.as_ptr(), cache_c.as_ptr(), rows as c_int, &mut err_ptr) };
            if ptr.is_null() {
                bail!("{}", take_c_err(err_ptr));
            }
            Ok(Arc::new(BucketHandle::Fft(ptr)))
        }
    }
}

fn load_into(inner: &Inner, rows: usize) {
    let _load_guard = inner.load_lock.lock().unwrap_or_else(|e| e.into_inner());

    // Evict oldest Ready bucket(s) before calling `ane_bucket_load` so we never exceed
    // `MAX_RESIDENT_BUCKETS` (106 MLModels <= Apple's 128-model per-process ANE limit).
    let mut evicted = Vec::new();
    {
        let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.resident_count() >= MAX_RESIDENT_BUCKETS {
            if let Some(pos) = st.lru.iter().position(|r| !st.in_use.contains_key(r)) {
                let victim = st.lru.remove(pos).unwrap();
                if let Some(Slot::Ready(v)) = st.slots.remove(&victim) {
                    evicted.extend(v);
                }
            } else {
                st = inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
    // Drop evicted `BucketHandle`s outside the state mutex so `ane_bucket_free` releases all
    // Core ML `MLModel` instances BEFORE `ane_bucket_load` opens the new bucket.
    drop(evicted);

    let res = load_one_handle(inner, rows);
    let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    match res {
        Ok(h) => {
            st.slots.insert(rows, Slot::Ready(vec![h]));
            touch_lru(&mut st.lru, rows);
        }
        Err(e) => {
            st.slots.insert(rows, Slot::Failed(format!("{e:#}")));
        }
    }
    inner.cv.notify_all();
}

/// Load both replicas of `rows` before publishing `Slot::Ready`, preventing `_ANEInMemoryModel`
/// load/eval races on fresh cold-start 2W runs. Falls back to 1 replica with a warning if #2 fails.
fn load_into_pair(inner: &Inner, rows: usize) {
    let _load_guard = inner.load_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut evicted = Vec::new();
    {
        let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.resident_count() >= MAX_RESIDENT_BUCKETS {
            if let Some(pos) = st.lru.iter().position(|r| !st.in_use.contains_key(r)) {
                let victim = st.lru.remove(pos).unwrap();
                if let Some(Slot::Ready(v)) = st.slots.remove(&victim) {
                    evicted.extend(v);
                }
            } else {
                st = inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
    drop(evicted);

    let r1 = load_one_handle(inner, rows);
    let handles = match r1 {
        Ok(h1) => {
            let mut v = vec![h1];
            match load_one_handle(inner, rows) {
                Ok(h2) => v.push(h2),
                Err(e) => eprintln!("[ane] warning: 2nd replica load failed for t{rows}: {e:#}"),
            }
            Ok(v)
        }
        Err(e) => Err(e),
    };
    let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    match handles {
        Ok(v) => {
            st.slots.insert(rows, Slot::Ready(v));
            touch_lru(&mut st.lru, rows);
        }
        Err(e) => {
            st.slots.insert(rows, Slot::Failed(format!("{e:#}")));
        }
    }
    inner.cv.notify_all();
}

fn default_cache_dir() -> PathBuf {
    if let Ok(d) = std::env::var("KOKORO_ANE_CACHE") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home).join("Library/Caches/kokoro-mlx-ane")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_missing_dir_returns_error() {
        let err = AneEngine::open("/nonexistent/kokoro-ane-dir-does-not-exist", None, &[])
            .err()
            .expect("missing dir should fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("plan.json"), "unexpected error: {msg}");
    }

    #[test]
    fn touch_lru_moves_to_back() {
        let mut q = VecDeque::from([10, 6]);
        touch_lru(&mut q, 10);
        assert_eq!(q.into_iter().collect::<Vec<_>>(), vec![6, 10]);
    }

    #[test]
    fn fft_plan_parses_max_utts_and_enforces_limit() {
        let dir = std::env::temp_dir().join(format!("kokoro-ane-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ane_fft_meta.bin"), [0u8; 64]).unwrap();
        std::fs::write(
            dir.join("ane_fft_plan.json"),
            r#"{"buckets":[{"t0_max":256,"max_utts":1},{"t0_max":2400,"max_utts":16}]}"#,
        )
        .unwrap();
        let eng = AneEngine::open(&dir, Some(&dir), &[]).unwrap();
        assert!(eng.is_fft());
        assert_eq!(eng.max_utts(256), 1);
        assert_eq!(eng.max_utts(2400), 16);
        let dummy = PackedAneInput { xpre_nlc: &[0.0; 1024], frames: 1, har_nlc: &[0.0; 121 * 22], style128: &[0.0; 128] };
        let err = eng.synthesize_packed(256, &[dummy, PackedAneInput { xpre_nlc: &[0.0; 1024], frames: 1, har_nlc: &[0.0; 121 * 22], style128: &[0.0; 128] }]).err().unwrap();
        assert!(format!("{err:#}").contains("max_utts=1"), "unexpected err: {err:#}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

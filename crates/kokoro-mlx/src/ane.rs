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
use std::sync::{Arc, Condvar, Mutex};

/// Apple's Neural Engine driver caps simultaneously resident `MLModel` instances per process at 128.
/// Each hybrid generator bucket loads 53 Core ML functions, so at most 2 buckets (106 models) can
/// be resident at once without hitting `GetANEFModel` failures.
pub const MAX_RESIDENT_BUCKETS: usize = 2;

#[repr(C)]
struct AneBucketRaw {
    _opaque: [u8; 0],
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

struct BucketHandle(*mut AneBucketRaw);

// SAFETY: `AneBucket` in `ane_bridge.mm` serializes synthesis via its internal `callMutex` and
// holds only thread-safe Core ML / Metal / IOSurface handles.
unsafe impl Send for BucketHandle {}
unsafe impl Sync for BucketHandle {}

impl Drop for BucketHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned by `ane_bucket_load` and is freed once here.
            unsafe { ane_bucket_free(self.0) };
        }
    }
}

enum Slot {
    Loading,
    Ready(Arc<BucketHandle>),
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

struct Inner {
    dir: PathBuf,
    cache_dir: PathBuf,
    core: usize,
    rows: Vec<usize>,
    state: Mutex<SlotsState>,
    /// Serializes Core ML model loads (also prevents hitting Core ML's internal loader lock).
    load_lock: Mutex<()>,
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
        let plan_path = dir.join("plan.json");
        let plan_txt = std::fs::read_to_string(&plan_path).with_context(|| format!("reading {}", plan_path.display()))?;
        let plan: serde_json::Value = serde_json::from_str(&plan_txt).with_context(|| format!("parsing {}", plan_path.display()))?;
        let core = plan["core"].as_u64().context("plan.json: missing core")? as usize;
        let mut rows: Vec<usize> = plan["rows"]
            .as_array()
            .context("plan.json: missing rows")?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
        ensure!(!rows.is_empty() && core > 0, "plan.json: empty rows or zero core");
        rows.sort_unstable();
        ensure!(dir.join("adain.bin").exists(), "ANE directory missing adain.bin: {}", dir.display());

        let cache_dir = match cache_dir {
            Some(p) => p.to_path_buf(),
            None => default_cache_dir(),
        };

        let inner = Arc::new(Inner {
            dir,
            cache_dir,
            core,
            rows: rows.clone(),
            state: Mutex::new(SlotsState {
                slots: BTreeMap::new(),
                lru: VecDeque::new(),
                in_use: BTreeMap::new(),
            }),
            load_lock: Mutex::new(()),
            cv: Condvar::new(),
        });

        let to_preload: Vec<usize> = preload_rows
            .iter()
            .copied()
            .filter(|r| rows.contains(r))
            .take(MAX_RESIDENT_BUCKETS)
            .collect();
        if !to_preload.is_empty() {
            {
                let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                for &r in &to_preload {
                    st.slots.insert(r, Slot::Loading);
                }
            }
            let bg = inner.clone();
            std::thread::Builder::new()
                .name("kokoro-ane-loader".into())
                .spawn(move || {
                    for r in to_preload {
                        load_into(&bg, r);
                    }
                })
                .context("spawning ANE bucket loader")?;
        }
        Ok(Self { inner })
    }

    /// Available row counts in ascending order.
    pub fn rows(&self) -> &[usize] {
        &self.inner.rows
    }

    /// Frames per row (`core` from `plan.json`, 224 for Kokoro).
    pub fn core(&self) -> usize {
        self.inner.core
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
        // SAFETY: all input/output slice lengths were validated above (`xpre_nlc` = valid_xpre*512,
        // `har_nlc` = har_frames*22, `style128` = 128, `out` = valid_xpre*300), and `bucket.0` is
        // a valid `AneBucket` whose `callMutex` serializes concurrent calls.
        let rc = unsafe {
            ane_bucket_synthesize(
                bucket.0,
                xpre_nlc.as_ptr(),
                valid_xpre as c_int,
                har_nlc.as_ptr(),
                har_frames as c_int,
                style128.as_ptr(),
                out.as_mut_ptr(),
                &mut err_ptr,
            )
        };
        drop(bucket);
        if rc != 0 {
            bail!("ANE synthesize (r={rows}): {}", take_c_err(err_ptr));
        }
        crate::model::check_finite(&out)?;
        Ok(out)
    }

    fn acquire_bucket(&self, rows: usize) -> Result<Arc<BucketHandle>> {
        loop {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.slots.get(&rows) {
                Some(Slot::Ready(b)) => {
                    let b = b.clone();
                    touch_lru(&mut st.lru, rows);
                    *st.in_use.entry(rows).or_insert(0) += 1;
                    return Ok(b);
                }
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

fn load_into(inner: &Inner, rows: usize) {
    let _load_guard = inner.load_lock.lock().unwrap_or_else(|e| e.into_inner());

    // Evict oldest Ready bucket(s) before calling `ane_bucket_load` so we never exceed
    // `MAX_RESIDENT_BUCKETS` (106 MLModels <= Apple's 128-model per-process ANE limit).
    let mut evicted = Vec::new();
    {
        let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.lru.len() >= MAX_RESIDENT_BUCKETS {
            if let Some(pos) = st.lru.iter().position(|r| !st.in_use.contains_key(r)) {
                let victim = st.lru.remove(pos).unwrap();
                if let Some(Slot::Ready(h)) = st.slots.remove(&victim) {
                    evicted.push(h);
                }
            } else {
                st = inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
    // Drop evicted `BucketHandle`s outside the state mutex so `ane_bucket_free` releases all 53
    // Core ML `MLModel` instances BEFORE `ane_bucket_load` opens the new bucket.
    drop(evicted);

    let res = (|| -> Result<Arc<BucketHandle>> {
        let dir_c = CString::new(inner.dir.to_string_lossy().as_bytes()).context("dir NUL")?;
        let cache_c = CString::new(inner.cache_dir.to_string_lossy().as_bytes()).context("cache_dir NUL")?;
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: `dir_c` and `cache_c` are valid NUL-terminated C strings; `err_ptr` receives an
        // optional malloc'd error string freed via `take_c_err`.
        let ptr = unsafe { ane_bucket_load(dir_c.as_ptr(), cache_c.as_ptr(), rows as c_int, &mut err_ptr) };
        if ptr.is_null() {
            bail!("{}", take_c_err(err_ptr));
        }
        Ok(Arc::new(BucketHandle(ptr)))
    })();
    let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    match res {
        Ok(h) => {
            st.slots.insert(rows, Slot::Ready(h));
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
}

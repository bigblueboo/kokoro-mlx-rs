//! Host buffers that an MLX array reads in place (round 4c, the hybrid decoder's handoff).
//!
//! A `PageBuf` is page-aligned host memory. `PagePool::bind` wraps one as an MLX `f32` array
//! without copying (`mlx_array_new_data_managed_payload`: MLX's Metal allocator makes a
//! `newBufferWithBytesNoCopy` buffer over it), so the GPU graph that consumes the array can be
//! built *before* the CPU has written the data; the CPU writes it through `PageBuf::slice_mut`
//! and the array is evaluated only after the writer signals completion.
//!
//! The contract (the caller's, stated where it writes):
//! * nothing that depends on the bound array is evaluated before the writer is done, and the
//!   writer is done before the call that built the graph returns;
//! * a buffer is handed to a writer only while nobody else holds it (`PagePool` reuses a buffer
//!   once MLX has released its array, i.e. after the GPU finished reading it).

use anyhow::{ensure, Result};
use mlx_rs::Array;
use std::alloc::Layout;
use std::sync::{Arc, Mutex};

/// Apple silicon page size: `newBufferWithBytesNoCopy` needs page-aligned memory.
const PAGE: usize = 16384;

/// Page-aligned, zero-initialised host memory of `bytes` bytes (a multiple of the page size).
pub struct PageBuf {
    ptr: *mut f32,
    bytes: usize,
}

// SAFETY: a plain heap allocation; who may read or write it when is the contract in the module
// documentation (one writer while no array reads it, then read-only).
unsafe impl Send for PageBuf {}
unsafe impl Sync for PageBuf {}

impl PageBuf {
    fn new(bytes: usize) -> Self {
        let bytes = bytes.max(1).div_ceil(PAGE) * PAGE;
        let layout = Layout::from_size_align(bytes, PAGE).expect("page layout");
        // SAFETY: non-zero size; zeroed, so every f32 view of it is initialised.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) } as *mut f32;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, bytes }
    }

    /// The first `n` floats, writable.
    ///
    /// # Safety
    /// No MLX array over this buffer is evaluated (or being read by the GPU), and nobody else
    /// reads or writes these floats, while the returned slice is alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut(&self, n: usize) -> &mut [f32] {
        assert!(n * 4 <= self.bytes, "PageBuf: {n} floats exceed {} bytes", self.bytes);
        std::slice::from_raw_parts_mut(self.ptr, n)
    }
}

impl Drop for PageBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr as *mut u8, Layout::from_size_align(self.bytes, PAGE).expect("page layout")) }
    }
}

/// The deleter MLX calls when it releases a bound array: drops the array's `Arc` reference.
unsafe extern "C" fn release_payload(p: *mut std::ffi::c_void) {
    // SAFETY: `p` came from `Arc::into_raw` in `PagePool::bind`, and MLX calls the deleter once.
    drop(unsafe { Arc::from_raw(p as *const PageBuf) });
}

/// A small pool of `PageBuf`s, reused once MLX has released them.
#[derive(Default)]
pub struct PagePool {
    bufs: Mutex<Vec<Arc<PageBuf>>>,
}

/// Most buffers the pool keeps.
const POOL_MAX: usize = 4;

impl PagePool {
    /// A buffer of at least `bytes` that nobody else holds (from the pool, or new and zeroed).
    pub fn take(&self, bytes: usize) -> Arc<PageBuf> {
        let mut v = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        // a count of 1 cannot rise again: only the pool can hand the buffer out
        if let Some(b) = v.iter().filter(|b| Arc::strong_count(b) == 1 && b.bytes >= bytes).min_by_key(|b| b.bytes) {
            return b.clone();
        }
        let b = Arc::new(PageBuf::new(bytes));
        if v.len() >= POOL_MAX {
            if let Some(i) = v.iter().position(|b| Arc::strong_count(b) == 1) {
                v.swap_remove(i);
            }
        }
        if v.len() < POOL_MAX {
            v.push(b.clone());
        }
        b
    }

    /// A buffer for a `[1, t, c]` f32 array and that array, bound to it without a copy (`None`
    /// if MLX would not bind it in place: then it has copied the buffer, and the caller must
    /// fall back to building the array after the data is written). The array is a prefix view of
    /// `[1, t_pad, c]` with `t_pad * c * 4` a whole number of pages.
    pub fn bind(&self, t: usize, c: usize) -> Result<(Arc<PageBuf>, Option<Array>)> {
        ensure!(t >= 1 && c >= 1 && (c * 4) <= PAGE && PAGE % (c * 4) == 0, "PagePool::bind: unsupported shape [{t}, {c}]");
        let rows_per_page = PAGE / (c * 4);
        let t_pad = t.div_ceil(rows_per_page) * rows_per_page;
        ensure!(t_pad * c < i32::MAX as usize, "PagePool::bind: too large");
        let buf = self.take(t_pad * c * 4);
        let shape = [1i32, t_pad as i32, c as i32];
        let payload = Arc::into_raw(buf.clone()) as *mut std::ffi::c_void;
        // SAFETY: `buf.ptr` holds `t_pad * c` f32 (at least `bytes`); the deleter receives the
        // `Arc` reference created above and drops it exactly once (also when MLX copies instead
        // of binding, it calls the deleter right away, so the reference cannot leak).
        let raw = unsafe {
            mlx_sys::mlx_array_new_data_managed_payload(buf.ptr as *mut std::ffi::c_void, shape.as_ptr(), 3, mlx_sys::mlx_dtype__MLX_FLOAT32, payload, Some(release_payload))
        };
        ensure!(!raw.ctx.is_null(), "PagePool::bind: MLX could not create the array");
        // SAFETY: a fresh, owned mlx_array handle.
        let full = unsafe { Array::from_ptr(raw) };
        // in place only if MLX's buffer is our memory
        // SAFETY: `full` is a data array (no graph), so its data pointer is defined.
        let data = unsafe { mlx_sys::mlx_array_data_float32(full.as_ptr()) };
        if data != buf.ptr as *const f32 {
            return Ok((buf, None));
        }
        use mlx_rs::ops::indexing::IndexOp;
        let view = if t_pad == t { full } else { full.index((.., 0..t as i32, ..)) };
        Ok((buf, Some(view)))
    }
}

/// Create an MLX `Float16` array from raw IEEE-754 half-precision bits (`u16`).
pub fn array_from_f16_bits(bits: &[u16], shape: &[i32]) -> Result<Array> {
    let nelem: usize = shape.iter().try_fold(1usize, |acc, &d| {
        if d < 0 { None } else { acc.checked_mul(d as usize) }
    }).ok_or_else(|| anyhow::anyhow!("array_from_f16_bits: invalid shape {shape:?}"))?;
    ensure!(bits.len() == nelem, "array_from_f16_bits: len {} != shape {:?} ({nelem})", bits.len(), shape);
    // SAFETY: `bits` holds `nelem` contiguous IEEE-754 fp16 values (2 bytes each);
    // `mlx_array_new_data` copies the buffer before returning, and `shape` has `shape.len()` dims.
    let raw = unsafe {
        mlx_sys::mlx_array_new_data(
            bits.as_ptr() as *const std::ffi::c_void,
            shape.as_ptr(),
            shape.len() as i32,
            mlx_sys::mlx_dtype__MLX_FLOAT16,
        )
    };
    ensure!(!raw.ctx.is_null(), "array_from_f16_bits: MLX could not create array");
    // SAFETY: `raw` is a newly created, owned `mlx_array` handle.
    Ok(unsafe { Array::from_ptr(raw) })
}

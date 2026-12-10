//! 24 kHz mono 16-bit PCM WAV output, with the sample conversion upstream's benchmark writer gets
//! from `soundfile.write(path, float32_audio, 24000, subtype="PCM_16")` (soundfile 0.13 with its
//! bundled libsndfile 1.2.2, as in oracle/.venv): float -> int32 as `lrint(x * 2^31)` with
//! clipping, then `>> 16` (an arithmetic shift, i.e. floor). Determined empirically: this formula
//! reproduces soundfile's output on 2.6 M test values with zero mismatches, while the textbook
//! `lrintf(x * 32767)` differs on half of them (and turns upstream's -1/0 dither-like pattern in
//! near-silence into zeros). Samples outside [-1, 1) saturate (counted as clipped), as with
//! libsndfile's clipping.
//!
//! Header layout follows kokoro-rust's `src/wav.rs` (Misha Denil, Apache-2.0; see NOTICE).

use anyhow::{ensure, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const HEADER_LEN: usize = 44;

/// Canonical 44-byte header for `data_bytes` bytes of mono PCM_16 audio.
pub fn header(sample_rate: u32, data_bytes: u64) -> Result<[u8; HEADER_LEN]> {
    ensure!(data_bytes <= MAX_DATA_BYTES, "audio ({data_bytes} bytes) exceeds the 4 GiB WAV limit");
    let mut b = [0u8; HEADER_LEN];
    let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
    put(0, b"RIFF");
    put(4, &((36 + data_bytes) as u32).to_le_bytes());
    put(8, b"WAVEfmt ");
    put(16, &16u32.to_le_bytes());
    put(20, &1u16.to_le_bytes()); // PCM
    put(22, &1u16.to_le_bytes()); // mono
    put(24, &sample_rate.to_le_bytes());
    put(28, &(sample_rate * 2).to_le_bytes());
    put(32, &2u16.to_le_bytes());
    put(34, &16u16.to_le_bytes());
    put(36, b"data");
    put(40, &(data_bytes as u32).to_le_bytes());
    Ok(b)
}

/// Largest PCM_16 payload a RIFF/WAV header can describe (the RIFF size field is a u32 that
/// also counts 36 header bytes): 4 GiB - 37 bytes, ~24.8 h of 24 kHz mono audio.
pub const MAX_DATA_BYTES: u64 = u32::MAX as u64 - 36;

/// Error unless `samples` 16-bit samples fit one WAV file (checked before synthesis spends time
/// on audio that could not be written).
pub fn check_size(samples: u64) -> Result<()> {
    let bytes = samples.checked_mul(2).unwrap_or(u64::MAX);
    ensure!(bytes <= MAX_DATA_BYTES, "audio of {samples} samples ({bytes} bytes) exceeds the 4 GiB WAV limit; split the input");
    Ok(())
}

/// Append `audio` as little-endian i16 to `out`; returns the number of clamped samples. A NaN or
/// infinite sample is an error (nothing is appended then): converted, it would silently become
/// a 0 or a full-scale sample.
pub fn encode_pcm16(audio: &[f32], out: &mut Vec<u8>) -> Result<usize> {
    if let Some(i) = audio.iter().position(|v| !v.is_finite()) {
        anyhow::bail!("non-finite audio sample {} at {i} of {}", audio[i], audio.len());
    }
    out.reserve(audio.len() * 2);
    let mut clipped = 0;
    for &s in audio {
        // x * 2^31 is exact in f64; rint (half to even), saturate to i32, then floor-shift by 16.
        let v = (s as f64 * 2_147_483_648.0).round_ties_even();
        if !(-2_147_483_648.0..=2_147_483_647.0).contains(&v) {
            clipped += 1;
        }
        let i = v.clamp(-2_147_483_648.0, 2_147_483_647.0) as i64 >> 16;
        out.extend_from_slice(&(i as i16).to_le_bytes());
    }
    Ok(clipped)
}

/// A temporary file next to the destination, removed on drop unless `persist` renamed it.
struct TempFile {
    path: Option<PathBuf>,
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Create a new, uniquely named file in `dir` (`.<name>.<pid>.<n>.partial`, `create_new`, so two
/// writers never share one).
fn temp_beside(path: &Path) -> Result<(std::fs::File, TempFile)> {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "out.wav".into());
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
    for _ in 0..16 {
        let n = N.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{name}.{}.{n}.{nanos:x}.partial", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((f, TempFile { path: Some(tmp) })),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating {}", tmp.display())),
        }
    }
    anyhow::bail!("could not create a temporary file next to {}", path.display())
}

/// Write header + already encoded PCM_16 bytes, given as consecutive parts, atomically: into a
/// unique temporary file in the destination directory, renamed over `path` once complete (no
/// partial WAV is ever visible at `path`; the temporary file is removed on any error).
pub fn write_pcm16(path: &Path, sample_rate: u32, parts: &[Vec<u8>]) -> Result<()> {
    let bytes: u64 = parts.iter().map(|p| p.len() as u64).sum();
    let head = header(sample_rate, bytes)?;
    let (file, mut tmp) = temp_beside(path)?;
    {
        let mut f = std::io::BufWriter::with_capacity(1 << 20, file);
        f.write_all(&head)?;
        for p in parts {
            f.write_all(p)?;
        }
        f.flush()?;
    }
    let tp = tmp.path.as_ref().expect("temp path");
    std::fs::rename(tp, path).with_context(|| format!("writing {}", path.display()))?;
    tmp.path = None;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libsndfile_rounding() {
        let mut b = vec![];
        let l = 32767.0f32;
        // values from soundfile 1.2.2 (sf.write PCM_16, read back as int16)
        let x = [0.0, -0.03 / l, 0.03 / l, -0.5 / l, 0.5 / l, 0.99 / l, -0.99 / l, 1.5 / l, -1.5 / l, -2.5 / l, 100.7 / l,
            -100.5 / l, 32766.6 / l, 32768.0 / l, 40000.0 / l, -32768.0 / l, -40000.0 / l, 0.5, -0.5];
        let clipped = encode_pcm16(&x, &mut b).unwrap();
        let v: Vec<i16> = b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(v, vec![0, -1, 0, -1, 0, 0, -1, 1, -2, -3, 100, -101, 32767, 32767, 32767, -32768, -32768, 16384, -16384]);
        assert_eq!(clipped, 4);
    }

    #[test]
    fn non_finite_samples_are_errors() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut b = vec![];
            let e = encode_pcm16(&[0.0, 0.5, bad], &mut b).unwrap_err();
            assert!(e.to_string().contains("non-finite"), "{e}");
            assert!(b.is_empty());
        }
    }

    #[test]
    fn size_limit_is_checked_up_front() {
        assert!(check_size(MAX_DATA_BYTES / 2).is_ok());
        assert!(check_size(MAX_DATA_BYTES / 2 + 1).is_err());
        assert!(check_size(u64::MAX).is_err());
        assert!(header(24000, MAX_DATA_BYTES + 1).is_err());
    }

    #[test]
    fn writes_are_atomic_and_leave_no_temporaries() {
        let dir = std::env::temp_dir().join(format!("kokoro-wav-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.wav");
        // concurrent writers to the same path: each uses its own temporary; the result is one
        // complete file from one of them
        std::thread::scope(|s| {
            for k in 0..8u8 {
                let p = &p;
                s.spawn(move || write_pcm16(p, 24000, &[vec![k; 2000], vec![k; 2000]]).unwrap());
            }
        });
        let b = std::fs::read(&p).unwrap();
        assert_eq!(b.len(), 44 + 4000);
        assert!(b[44..].iter().all(|&x| x == b[44]));
        // a failing write (directory as destination) cleans up its temporary
        let e = write_pcm16(&dir, 24000, &[vec![0; 10]]);
        assert!(e.is_err());
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("a.wav")], "temporaries left: {left:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

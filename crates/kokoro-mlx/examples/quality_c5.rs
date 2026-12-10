//! Round 5, experiment 2: quality of the CPU lane's integer mixing modes
//! (`CpuPrecision::Int8` / `Int16x8`) against the f32 CPU path, on every acoustic-side fixture
//! (upstream F0 / N, provided noise, so only the decoder's arithmetic differs). Reports rel L2,
//! max abs error, SNR and the log-mel distance (the `half_precision_option` metric of
//! `tests/acoustic_side.rs`, median / p95 / max over frames, dB). Also the f32 SME conv path
//! against the f32 default, as the floor.
//!
//! `heavy cargo run --release -p kokoro-mlx --example quality_c5`

use kokoro_mlx::cpu_vocoder::{CpuAcoustic, CpuPrecision, HostWeights};
use kokoro_mlx::decoder::Noise;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        let d = *a as f64 - *b as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
        mx = mx.max(d.abs());
    }
    ((num / den).sqrt(), mx, 10.0 * (den / num).log10())
}

fn fft_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

fn log_mel_db(x: &[f32]) -> Vec<[f64; 80]> {
    const N: usize = 1024;
    const HOP: usize = 256;
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let (m0, m1) = (hz_to_mel(0.0), hz_to_mel(12000.0));
    let pts: Vec<f64> = (0..82).map(|i| mel_to_hz(m0 + (m1 - m0) * i as f64 / 81.0)).collect();
    let mut out = vec![];
    if x.len() < N {
        return out;
    }
    for f in 0..1 + (x.len() - N) / HOP {
        let mut re: Vec<f64> = (0..N).map(|i| x[f * HOP + i] as f64 * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos())).collect();
        let mut im = vec![0f64; N];
        fft_inplace(&mut re, &mut im);
        let mut row = [0f64; 80];
        for (m, r) in row.iter_mut().enumerate() {
            let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
            let mut p = 0.0;
            for k in 0..=N / 2 {
                let fr = k as f64 * 24000.0 / N as f64;
                let w = ((fr - lo) / (c - lo)).min((hi - fr) / (hi - c)).max(0.0);
                if w > 0.0 {
                    p += w * (re[k] * re[k] + im[k] * im[k]);
                }
            }
            *r = 10.0 * p.max(1e-10).log10();
        }
        out.push(row);
    }
    out
}

/// (median, p95, max) per-frame log-mel RMSE of `b` against reference `a`, in dB.
fn mel_distance(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let (la, lb) = (log_mel_db(a), log_mel_db(b));
    let floor = la.iter().flat_map(|r| r.iter()).cloned().fold(f64::NEG_INFINITY, f64::max) - 80.0;
    let mut d: Vec<f64> = la
        .iter()
        .zip(lb.iter())
        .map(|(x, y)| (x.iter().zip(y.iter()).map(|(p, q)| (p.max(floor) - q.max(floor)).powi(2)).sum::<f64>() / 80.0).sqrt())
        .collect();
    d.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let pct = |q: f64| d[((d.len() - 1) as f64 * q).round() as usize];
    (pct(0.5), pct(0.95), d[d.len() - 1])
}


fn main() {
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    let hw = HostWeights::extract(&w).unwrap();
    let base = CpuAcoustic::from_host(&hw, 8).unwrap();
    std::env::set_var("KOKORO_CPU_SME_CONV", "1");
    let sme = CpuAcoustic::from_host(&hw, 8).unwrap();
    std::env::remove_var("KOKORO_CPU_SME_CONV");
    let modes = [("f32 sme", None), ("int16x8", Some(CpuPrecision::Int16x8)), ("int8", Some(CpuPrecision::Int8))];
    let engines: Vec<(&str, &CpuAcoustic, Option<CpuAcoustic>)> = modes.iter().map(|(n, p)| (*n, &base, p.map(|p| CpuAcoustic::from_host_with(&hw, 8, p).unwrap()))).collect();
    let dir = fixtures_dir().join("acoustic_side");
    let mut cases: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    cases.sort();
    let mut worst: std::collections::BTreeMap<&str, (f64, f64, f64, f64)> = Default::default();
    for path in cases {
        let case = path.file_stem().unwrap().to_string_lossy().to_string();
        let fx = Array::load_safetensors(&path).unwrap();
        let asr = host(&fx["asr"]);
        let (f0, n, s) = (host(&fx["F0_pred"]), host(&fx["N_pred"]), host(&fx["s_dec"]));
        let noise = Noise::Provided { rand_ini: fx["rand_ini"].clone(), sine_noise: fx["sine_noise"].clone(), uv_noise: fx["uv_noise"].clone() };
        let a32 = base.forward(&asr, &f0, &n, &s, &noise).unwrap();
        for (name, _, eng) in &engines {
            let e = eng.as_ref().unwrap_or(&sme);
            let a = e.forward(&asr, &f0, &n, &s, &noise).unwrap();
            let (rel, mx, snr) = compare(&a, &a32);
            let m = mel_distance(&a32, &a);
            println!("{case:16} {name:8} vs f32: rel_l2 {rel:9.3e} max_abs {mx:9.3e} snr {snr:6.1} dB  mel dB median/p95/max {:.4}/{:.4}/{:.4}", m.0, m.1, m.2);
            let wv = worst.entry(name).or_insert((0.0, 0.0, 0.0, f64::INFINITY));
            *wv = (wv.0.max(m.0), wv.1.max(rel), wv.2.max(mx), wv.3.min(snr));
        }
    }
    for (name, (m, rel, mx, snr)) in worst {
        println!("worst {name:8}: mel median {m:.4} dB, rel_l2 {rel:.3e}, max_abs {mx:.3e}, snr {snr:.1} dB");
    }
}

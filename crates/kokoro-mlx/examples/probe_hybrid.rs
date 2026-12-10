//! Round 4c probe: prices the hybrid decoder (`Decoder::forward_hybrid`: the generator's noise
//! branches on a CPU team while the GPU runs the main path).
//!
//! Per case (median of `--reps`, every measurement interleaved per rep):
//!   * GPU: whole decoder; time to `har` on the host; time to stage 0's join (front end + tap
//!     GEMM, no noise work); time to stage 1's join given a ready stage-0 noise branch; the noise
//!     branches alone; one MRF resblock alone (k = 3 / 7 / 11, both stages);
//!   * CPU: each noise branch (team sizes `--workers`), one MRF resblock (k = 11) per stage;
//!   * handoff: `Array::from_slice` of each branch output;
//!   * hybrid: `forward_hybrid` with the CPU computing stage 0+1 / stage 1 only / stage 0 only,
//!     with the times at which each CPU branch finished and was joined.
//!
//! Run (timing, under the lock): `bench/excl.sh heavy target/release/examples/probe_hybrid
//! [--cases c0_hi,c1_fox,c4_10s] [--reps 9] [--workers 6,7,8]`

use anyhow::Result;
use kokoro_mlx::cpu_vocoder::hybrid::SideScratch;
use kokoro_mlx::cpu_vocoder::CpuAcoustic;
use kokoro_mlx::decoder::{Decoder, Hybrid, HybridTimes, Noise};
use kokoro_mlx::f0n::F0NPredictor;
use kokoro_mlx::istftnet::Trace;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::{transforms::async_eval, Array};
use std::sync::Arc;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn med(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

fn put(rec: &mut std::collections::BTreeMap<String, Vec<f64>>, k: &str, v: f64) {
    rec.entry(k.to_string()).or_default().push(v);
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += ((x - y) as f64).powi(2);
        d += (*y as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str, d: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone()).unwrap_or_else(|| d.to_string());
    let cases = arg("--cases", "c0_hi,c1_fox,c4_10s");
    let reps: usize = arg("--reps", "9").parse()?;
    let team: Vec<usize> = arg("--workers", "6,7,8").split(',').map(|x| x.parse().unwrap()).collect();
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    mlx_rs::memory::set_memory_limit(3072 << 20)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let f0n = F0NPredictor::new(&w)?;
    let dec = Decoder::new(&w)?;
    let cpu = Arc::new(CpuAcoustic::new(&w, 8)?);
    let gen = &dec.generator;
    let k = gen.fft.as_ref().unwrap();
    let wmax = *team.iter().max().unwrap();
    let hyb = [[true, true], [false, true], [true, false]].map(|st| Hybrid::new(cpu.clone(), wmax, st));
    let noise = Noise::Seeded(3);
    for case in cases.split(',') {
        // `f<N>`: the first N frames of c4_10s
        let mut fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(match case.strip_prefix('f') {
            Some(_) => "c4_10s.safetensors".to_string(),
            None => format!("{case}.safetensors"),
        }))?;
        if let Some(nf) = case.strip_prefix('f') {
            use mlx_rs::ops::indexing::IndexOp;
            let nf: i32 = nf.parse()?;
            let a = fx["asr"].index((.., .., 0..nf));
            let sh = fx["shared_out"].index((.., 0..nf, ..));
            fx.insert("asr".into(), a);
            fx.insert("shared_out".into(), sh);
        }
        let (asr, shared, s_pred, s) = (&fx["asr"], &fx["shared_out"], &fx["s_pred"], &fx["s_dec"]);
        for a in [asr, shared, s_pred, s] {
            a.eval()?;
        }
        let frames = asr.shape()[2] as usize;
        let (t0, th) = cpu.stage_lengths(frames);
        let s_host = host(s);
        let asr_t = asr.transpose_axes(&[0, 2, 1])?;
        // fixed GPU intermediates for the partial measurements
        let (f0, n) = f0n.forward_shared(shared, s_pred)?;
        let har = gen.harmonic_spec(&f0, &noise, &mut Trace::off())?;
        let xs_gpu = [gen.hybrid_noise_gpu(k, 0, &har, s, None)?, gen.hybrid_noise_gpu(k, 1, &har, s, None)?];
        mlx_rs::transforms::eval([&f0, &n, &har, &xs_gpu[0], &xs_gpu[1]])?;
        let har_host = host(&har);
        let gpu_ref = {
            let a = dec.forward(asr, &f0, &n, s, &noise)?;
            host(&a)
        };
        let mut rec: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        let mut sc = SideScratch::default();
        let mut outs = [vec![0f32; t0 * 256], vec![0f32; th * 128]];
        let mut tms: Vec<Vec<HybridTimes>> = vec![vec![]; 3];
        let mut hyb_err = [0f64; 3];
        for rep in 0..reps + 1 {
            // --- GPU whole decoder (F0N blocks included, as the bench / CLI run them)
            let t = Instant::now();
            let (f0x, nx) = f0n.forward_shared(shared, s_pred)?;
            dec.forward(asr, &f0x, &nx, s, &noise)?.eval()?;
            put(&mut rec, "gpu_full", ms(t));
            // --- GPU time to har on host
            let t = Instant::now();
            let (f0x, _) = f0n.forward_shared(shared, s_pred)?;
            gen.harmonic_spec(&f0x, &noise, &mut Trace::off())?.eval()?;
            put(&mut rec, "gpu_to_har", ms(t));
            // --- GPU time to join 0 (har first, then front end + taps; no noise work)
            let t = Instant::now();
            let (f0x, nx) = f0n.forward_shared(shared, s_pred)?;
            let h = gen.harmonic_spec(&f0x, &noise, &mut Trace::off())?;
            async_eval([&h])?;
            let x = dec.frontend(&asr_t, &f0x, &nx, s, &mut Trace::off())?;
            let ym0 = gen.hybrid_taps(0, &x, false)?;
            ym0.eval()?;
            put(&mut rec, "gpu_to_join0", ms(t));
            // --- ... and to join 1 given a ready stage-0 branch
            let t = Instant::now();
            let (f0x, nx) = f0n.forward_shared(shared, s_pred)?;
            let h = gen.harmonic_spec(&f0x, &noise, &mut Trace::off())?;
            async_eval([&h])?;
            let x = dec.frontend(&asr_t, &f0x, &nx, s, &mut Trace::off())?;
            let ym0 = gen.hybrid_taps(0, &x, false)?;
            let y0 = gen.hybrid_join(k, 0, &ym0, &xs_gpu[0], s, None)?;
            let ym1 = gen.hybrid_taps(1, &y0, true)?;
            ym1.eval()?;
            put(&mut rec, "gpu_to_join1", ms(t));
            // --- the remaining GPU work after join 1 (ym1 / xs1 ready)
            let t = Instant::now();
            let y1 = gen.hybrid_join(k, 1, &ym1, &xs_gpu[1], s, None)?;
            gen.hybrid_post(&y1)?.eval()?;
            put(&mut rec, "gpu_after_join1", ms(t));
            // --- GPU noise branches alone (har ready)
            for i in 0..2 {
                let t = Instant::now();
                gen.hybrid_noise_gpu(k, i, &har, s, None)?.eval()?;
                put(&mut rec, &format!("gpu_noise{i}"), ms(t));
            }
            // --- GPU MRF resblocks alone (input = the noise branch, same shape as the stage input)
            for i in 0..2 {
                for j in 0..3 {
                    let x = &xs_gpu[i];
                    let t = Instant::now();
                    let part = k.partials(x)?;
                    gen.resblocks[3 * i + j].forward_fft_out(k, x, s, None, Some(part), None)?.eval()?;
                    put(&mut rec, &format!("gpu_mrf{i}_k{}", [3, 7, 11][j]), ms(t));
                }
            }
            // --- CPU noise branches, per team size (GPU idle)
            for &nw in &team {
                for i in 0..2 {
                    let t = Instant::now();
                    cpu.noise_branch(i, &har_host, frames, &s_host, nw, &mut outs[i], &mut sc)?;
                    put(&mut rec, &format!("cpu_noise{i}_w{nw}"), ms(t));
                }
            }
            // --- CPU MRF k = 11 per stage (input: the noise branch output)
            for i in 0..2 {
                let x = outs[i].clone();
                let mut o = vec![0f32; x.len()];
                let t = Instant::now();
                cpu.mrf_resblock(i, 2, &x, [t0, th][i], &s_host, wmax, &mut o, &mut sc)?;
                put(&mut rec, &format!("cpu_mrf{i}_k11_w{wmax}"), ms(t));
            }
            // --- handoff: host vector -> MLX array, then a GPU op that reads it
            for i in 0..2 {
                let (tt, c) = [(t0, 256), (th, 128)][i];
                let t = Instant::now();
                let a = Array::from_slice(&outs[i], &[1, tt as i32, c as i32]);
                put(&mut rec, &format!("from_slice{i}"), ms(t));
                let t = Instant::now();
                k.partials(&a)?.eval()?;
                put(&mut rec, &format!("from_slice{i}_then_partials"), ms(t));
                let t = Instant::now();
                k.partials(&xs_gpu[i])?.eval()?;
                put(&mut rec, &format!("gpu_array{i}_partials"), ms(t));
            }
            // --- hybrid
            for (m, hy) in hyb.iter().enumerate() {
                let mut tm = HybridTimes::default();
                let t = Instant::now();
                let (f0x, nx) = f0n.forward_shared(shared, s_pred)?;
                let a = dec.forward_hybrid_timed(asr, &f0x, &nx, s, &noise, hy, Some(&mut tm))?;
                a.eval()?;
                put(&mut rec, &format!("hybrid_{}", ["cpu01", "cpu1", "cpu0"][m]), ms(t));
                if rep > 0 {
                    tms[m].push(tm);
                }
                if rep == reps {
                    hyb_err[m] = rel_l2(a.as_slice::<f32>(), &gpu_ref);
                }
            }
            if rep == 0 {
                rec.clear(); // warm-up
            }
        }
        println!("== {case}: F = {frames}, t0 = {t0}, th = {th} (median of {reps}, ms)");
        for (k, v) in &rec {
            println!("  {k:28} {:8.2}", med(v));
        }
        for (m, v) in tms.iter().enumerate() {
            let f = |g: fn(&HybridTimes) -> f64| med(&v.iter().map(g).collect::<Vec<_>>());
            println!(
                "  hybrid {:5}: har {:.2}, cpu0 done {:.2} (wait from {:.2}, handoff {:.2}), cpu1 done {:.2} (wait from {:.2}, handoff {:.2}), built {:.2}; audio rel L2 vs GPU {:.1e}; in place {:?}",
                ["cpu01", "cpu1", "cpu0"][m],
                f(|t| t.har.as_secs_f64() * 1e3),
                f(|t| t.cpu_done[0].as_secs_f64() * 1e3),
                f(|t| t.wait_from[0].as_secs_f64() * 1e3),
                f(|t| t.handoff[0].as_secs_f64() * 1e3),
                f(|t| t.cpu_done[1].as_secs_f64() * 1e3),
                f(|t| t.wait_from[1].as_secs_f64() * 1e3),
                f(|t| t.handoff[1].as_secs_f64() * 1e3),
                f(|t| t.built.as_secs_f64() * 1e3),
                hyb_err[m],
                v.last().map(|t| t.in_place)
            );
        }
    }
    Ok(())
}

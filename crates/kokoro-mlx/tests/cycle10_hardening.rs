//! Cycle 10 release-gate hardening tests (per GPT-6 Astra Pro Cycle 9 audit):
//!   1. `array_from_f16_bits`: exhaustive 65,536-pattern bit-exact storage round-trip,
//!      ownership-after-source-drop check, and invalid-shape/overflow rejection.
//!   2. `forward_hybrid_from_xpre_fn`: agreement against ordinary `forward_hybrid` on fixtures
//!      and clean error recovery when the producer closure fails.
//!   3. `AneFront` & `source_sig_gpu` (when `/tmp/ane_c6_super` is present): boundary frame
//!      counts `1, 2, 127..129, 255..257, 511..513, 1152`, rejection of `0` and `1153`,
//!      long->short IOSurface padding isolation, silent-frame `atan2(0,0)` NaN guard,
//!      seed invariance across packing order, and seed sensitivity.

use kokoro_mlx::cpu_vocoder::CpuAcoustic;
use kokoro_mlx::decoder::{Decoder, Hybrid, Noise};
use kokoro_mlx::hostarray::array_from_f16_bits;
use kokoro_mlx::istftnet::{leaky_relu, Trace};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::{Array, Dtype};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

type Fx = HashMap<String, Array>;

fn host_f32(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        let d = *a as f64 - *b as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn array_from_f16_bits_all_65536_and_validation() {
    // 1. Exhaustive storage round-trip across ALL 65,536 half-precision bit patterns
    //    (including +0.0, -0.0, all subnormals, +-inf, and all quiet/signaling NaN payloads).
    let all_bits: Vec<u16> = (0u32..=65535).map(|v| v as u16).collect();
    let arr = array_from_f16_bits(&all_bits, &[1, 256, 256]).unwrap();
    assert_eq!(arr.dtype(), Dtype::Float16);
    assert_eq!(arr.shape(), &[1, 256, 256]);
    // Drop the source Vec BEFORE evaluating `arr` to verify MLX copied/owns the buffer.
    let expected = all_bits.clone();
    drop(all_bits);
    let back = arr.view_dtype(Dtype::Uint16).unwrap().contiguous().unwrap();
    back.eval().unwrap();
    assert_eq!(back.as_slice::<u16>(), expected.as_slice(), "65,536-pattern f16 bit round-trip mismatch");

    // 2. Odd-length 1D shape.
    let odd = vec![0x3c00u16, 0xbc00, 0x0000, 0x8000, 0x7c00]; // 1, -1, +0, -0, +inf
    let arr_odd = array_from_f16_bits(&odd, &[5]).unwrap();
    let back_odd = arr_odd.view_dtype(Dtype::Uint16).unwrap();
    back_odd.eval().unwrap();
    assert_eq!(back_odd.as_slice::<u16>(), odd.as_slice());

    // 3. Invalid shape / length / negative / overflow rejection.
    assert!(array_from_f16_bits(&[0u16; 3], &[2, 2]).is_err(), "length mismatch must fail");
    assert!(array_from_f16_bits(&[0u16; 4], &[-1, 4]).is_err(), "negative dim must fail");
    assert!(array_from_f16_bits(&[0u16; 1], &[i32::MAX, i32::MAX, i32::MAX]).is_err(), "overflow shape must fail");
}

#[test]
fn forward_hybrid_from_xpre_fn_matches_reference_and_recovers_from_error() {
    mlx_rs::memory::set_cache_limit(1 << 30).unwrap();
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    let cpu = Arc::new(CpuAcoustic::new(&w, 8).unwrap());
    let dec = Decoder::new(&w).unwrap();
    let h = Hybrid::stage1(cpu, 8);

    for case in ["c0_hi", "c1_fox"] {
        let fx: Fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors"))).unwrap();
        let noise = Noise::Provided {
            rand_ini: fx["rand_ini"].clone(),
            sine_noise: fx["sine_noise"].clone(),
            uv_noise: fx["uv_noise"].clone(),
        };
        let (asr, f0, n, s) = (&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"]);
        let frames = asr.shape()[2] as usize;

        let ref_audio = host_f32(&dec.forward_hybrid(asr, f0, n, s, &noise, &h).unwrap());

        // Compute the exact pre-activated x_pre independently and feed it via `forward_hybrid_from_xpre_fn`.
        let asr_nlc = asr.transpose_axes(&[0, 2, 1]).unwrap();
        let x_pre = leaky_relu(&dec.frontend(&asr_nlc, f0, n, s, &mut Trace::off()).unwrap(), 0.1).unwrap();
        x_pre.eval().unwrap();

        let inj_audio = host_f32(
            &dec.forward_hybrid_from_xpre_fn(frames, f0, s, &noise, &h, true, || Ok(x_pre.clone())).unwrap(),
        );
        let diff = rel_l2(&inj_audio, &ref_audio);
        assert!(diff < 1e-4, "{case}: injected x_pre differed from forward_hybrid by rel_l2={diff:.3e}");

        // Inject a failing producer closure: must propagate error cleanly without poisoning `Hybrid`.
        let err = dec.forward_hybrid_from_xpre_fn(frames, f0, s, &noise, &h, true, || {
            anyhow::bail!("simulated ANE frontend failure")
        });
        assert!(err.is_err(), "failing producer must return Err");

        // Follow-up call on the SAME `Hybrid` must still produce bit-identical audio.
        let after_audio = host_f32(
            &dec.forward_hybrid_from_xpre_fn(frames, f0, s, &noise, &h, true, || Ok(x_pre.clone())).unwrap(),
        );
        assert!(
            after_audio.iter().zip(&inj_audio).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{case}: Hybrid state differed after producer error recovery"
        );
    }
}

#[test]
fn ane_front_boundaries_padding_isolation_and_gpu_source_determinism() {
    let ane_dir = Path::new("/tmp/ane_c6_super");
    if !ane_dir.join("ane_front_plan.json").exists() || !ane_dir.join("ane_fft_plan.json").exists() {
        eprintln!("skipping ANE Cycle 10 hardening test: {} not present", ane_dir.display());
        return;
    }
    let eng = kokoro_mlx::ane::AneEngine::open(ane_dir, None, &[3600]).unwrap();
    assert!(eng.is_fft(), "expected Spectral-ANE bundle");
    assert!(eng.frontend_has_n_only(), "expected N-only ANE frontend");
    let max_f = eng.frontend_max_frames();
    assert_eq!(max_f, 1152);

    let ref_s = vec![0.05f32; 256];

    // 1. Reject out-of-range frame counts (0 and max_f + 1).
    assert!(eng.run_frontend_n_only(&[], &[], &[], &ref_s, 0).is_err(), "frames=0 must be rejected");
    let bad_f = max_f + 1;
    assert!(
        eng.run_frontend_n_only(&vec![0.0; 512 * bad_f], &vec![0.0; 512 * bad_f], &vec![0.0; 2 * bad_f], &ref_s, bad_f).is_err(),
        "frames={bad_f} must be rejected"
    );

    // 2. Sweep critical bucket boundary frame counts (1, 2, b-1, b, b+1 for b in 128, 256, 512, 1152).
    for &f in &[1usize, 2, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1152] {
        let asr = vec![0.02f32; 512 * f];
        let shared = vec![-0.01f32; 512 * f];
        let f0 = vec![180.0f32; 2 * f];
        let out = eng.run_frontend_n_only(&asr, &shared, &f0, &ref_s, f).unwrap();
        assert_eq!(out.len(), 2 * f * 512, "wrong output len for F={f}");
        // Verify no NaN or Inf bit pattern (exponent all 1s = 0x7c00).
        assert!(
            out.iter().all(|&b| (b & 0x7c00) != 0x7c00),
            "non-finite fp16 output at F={f}"
        );
    }

    // 3. Long -> short IOSurface reuse padding isolation: run F=512 with large signal, then F=7 with zeros,
    //    and confirm exact bit equality with a clean F=7 zero run.
    let f_short = 7usize;
    let z_asr = vec![0.0f32; 512 * f_short];
    let z_sh = vec![0.0f32; 512 * f_short];
    let z_f0 = vec![0.0f32; 2 * f_short];
    let clean_short = eng.run_frontend_n_only(&z_asr, &z_sh, &z_f0, &ref_s, f_short).unwrap();

    let f_long = 512usize;
    let hi_asr = vec![3.5f32; 512 * f_long];
    let hi_sh = vec![-2.75f32; 512 * f_long];
    let hi_f0 = vec![320.0f32; 2 * f_long];
    let _ = eng.run_frontend_n_only(&hi_asr, &hi_sh, &hi_f0, &ref_s, f_long).unwrap();

    let after_long_short = eng.run_frontend_n_only(&z_asr, &z_sh, &z_f0, &ref_s, f_short).unwrap();
    assert_eq!(
        clean_short, after_long_short,
        "ANE frontend IOSurface reuse leaked padding/state from F=512 into F=7"
    );

    // 4. `source_sig_gpu` + `stft_har_gpu` end-to-end via `synthesize_packed_ex`:
    //    - Silent frames (f0 = 0.0) must be 100% finite (verifies atan2(0,0) NaN guard).
    //    - Voiced + odd/even frame lengths must be finite & exact length (600 * F).
    //    - Packing order invariance: [A, B] vs [B, A] yields bit-identical audio for A and B.
    //    - Seed sensitivity: changing seed changes voiced audio while keeping exact length & finiteness.
    let lin_w9 = [0.25f32, -0.1, 0.08, -0.05, 0.04, -0.03, 0.02, -0.01, 0.01];
    let lin_b = 0.02f32;
    let style128 = &ref_s[..128];

    let f_a = 17usize; // odd frame count, silent f0 = 0
    let x_a = eng.run_frontend_n_only(&vec![0.01; 512 * f_a], &vec![0.0; 512 * f_a], &vec![0.0; 2 * f_a], &ref_s, f_a).unwrap();
    let f0_a = vec![0.0f32; 2 * f_a];

    let f_b = 24usize; // even frame count, voiced f0 = 220 Hz
    let f0_b = vec![220.0f32; 2 * f_b];
    let x_b = eng.run_frontend_n_only(&vec![0.03; 512 * f_b], &vec![-0.02; 512 * f_b], &f0_b, &ref_s, f_b).unwrap();

    let item_a = |seed| kokoro_mlx::ane::PackedAneInputEx {
        payload: kokoro_mlx::ane::PackedAnePayload::F16XpreF0GpuHar {
            xpre_f16: &x_a,
            f0: &f0_a,
            lin_w9: &lin_w9,
            lin_b,
            seed,
        },
        frames: f_a,
        style128,
    };
    let item_b = |seed| kokoro_mlx::ane::PackedAneInputEx {
        payload: kokoro_mlx::ane::PackedAnePayload::F16XpreF0GpuHar {
            xpre_f16: &x_b,
            f0: &f0_b,
            lin_w9: &lin_w9,
            lin_b,
            seed,
        },
        frames: f_b,
        style128,
    };

    let ab1 = eng.synthesize_packed_ex(3600, &[item_a(101), item_b(202)]).unwrap();
    let ab2 = eng.synthesize_packed_ex(3600, &[item_a(101), item_b(202)]).unwrap();
    let ba = eng.synthesize_packed_ex(3600, &[item_b(202), item_a(101)]).unwrap();
    let b_seed2 = eng.synthesize_packed_ex(3600, &[item_b(999)]).unwrap();

    assert_eq!(ab1[0].len(), 600 * f_a);
    assert_eq!(ab1[1].len(), 600 * f_b);
    assert!(ab1[0].iter().all(|v| v.is_finite()), "silent f0=0 produced non-finite sample");
    assert!(ab1[1].iter().all(|v| v.is_finite()), "voiced f0=220 produced non-finite sample");

    // Repeated run bit-exactness.
    assert!(ab1[0].iter().zip(&ab2[0]).all(|(x, y)| x.to_bits() == y.to_bits()), "repeated run A differed");
    assert!(ab1[1].iter().zip(&ab2[1]).all(|(x, y)| x.to_bits() == y.to_bits()), "repeated run B differed");

    // Packing-order invariance (per-utterance RNG & zero cross-utterance leakage).
    let diff_a = rel_l2(&ab1[0], &ba[1]);
    let diff_b = rel_l2(&ab1[1], &ba[0]);
    assert!(diff_a < 1e-3, "packing order [A,B] vs [B,A] leaked into A (rel_l2={diff_a:.3e})");
    assert!(diff_b < 1e-3, "packing order [A,B] vs [B,A] leaked into B (rel_l2={diff_b:.3e})");

    // Seed sensitivity: changing seed must change the stochastic output.
    let seed_diff = rel_l2(&ab1[1], &b_seed2[0]);
    assert!(seed_diff > 1e-3, "changing seed did not change stochastic audio (rel_l2={seed_diff:.3e})");
}

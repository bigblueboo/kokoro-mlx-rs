# Equivalence: Rust/MLX engine vs upstream Kokoro (torch-cpu)

Measured 2026-12-09 on the M4 Pro, with the engine as of the end of the integration session (the
other engineers' vocoder/LSTM work in progress included; numbers below are from the last run). Upstream = kokoro 0.9.4 / misaki 0.9.4 / torch 2.15 on CPU,
float32 (`bench/BASELINE.md` explains why torch-cpu, not MPS, is the reference). The Rust engine
loads `kokoro-v1_0.pth`, `config.json` and `voices/*.pt` natively from the HF snapshot.

## The numerical contract

What is claimed, and what is not. "Upstream" means kokoro 0.9.4 on PyTorch 2.15, CPU, float32.
Everything below was measured on one machine (M4 Pro, macOS 26) with mlx-rs 0.34.0 / MLX v0.32.2.
Nothing here is claimed for other hardware, other MLX versions or other OS versions.

1. **Weights.** The native `.pth` reader yields the same tensors as torch, bit for bit (§1).
2. **Stages.** Given upstream's inputs, each stage agrees with upstream within the per-stage
   test tolerances: relative L2 ≤ 1e-4 for the text side, F0/N, the decoder and the generator
   (`text_side.rs`, `acoustic_side.rs`). This does not extend to the composed waveform. Each
   stage's error feeds the next.
3. **Durations and sample counts.**
   - *Observed:* identical to upstream on every tested chunk and speed. That covers
     - all 256 corpus chunks at speed 1;
     - the 16 fixture chunks at their speeds;
     - 200 additional lines from three corpora over 5 voices, each at speed 1 and at a random
       speed in 0.70–1.40 (§5).

     In all: 685 of 685 chunk/speed cases, 66,190 tokens, for both the CPU text side (the
     CLI's default) and the MLX text side.
   - *Not guaranteed:*
     - Our pre-rounding durations differ from upstream's by up to 5.2e-4 frames (CPU) and
       4.1e-4 (MLX).
     - A token whose upstream duration is within that distance of a rounding boundary
       (k + 0.5) can round differently. The natural inputs above have 9 tokens within 1e-4 of a
       boundary, out of 66,190.
     - A sweep that puts durations *on* the boundaries changes at least one token in 31 % (CPU)
       and 34 % (MLX) of its chunk/speed cases (§5).
     - Every observed change is one frame on one token whose upstream distance to the boundary
       was ≤ 2.9e-6.
     - Speed handling itself matches: upstream's `u / speed` is a correctly rounded f32
       division, and ours gives the identical result whenever `u` is identical (§5).
4. **Waveform with upstream's own random draws** (`tests/e2e.rs`, 16 chunks).
   - SNR 33.33 dB overall on the CPU-text path and 32.88 dB on the MLX-text path, which is about
     2.2 % relative L2. The worst chunk is 29.84 dB / 29.55 dB (≈ 3.3 %).
   - Asserted: every chunk ≥ 25 dB and the total ≥ 30 dB.
   - Not bit-exact, and not 1e-4 relative L2 end to end (that would need 80 dB). §2 explains
     why (F0 → harmonic phase accumulation).
5. **Waveform with independent noise** (the normal use, §3 and §6).
   - Per-line log-mel distances to upstream are the same size as upstream's distances between
     its own seeds.
   - Two-sided multi-seed check (§6), 30 lines × 4 seeds each side:
     - our seed-to-seed spread equals upstream's: mean difference −0.0006 dB, 95 % CI
       ±0.003 dB, Wilcoxon p = 0.82;
     - our distance to upstream equals upstream's distance to itself: +0.0002 dB, CI ±0.002 dB,
       p = 0.92.
   - These are statements about these metrics at this resolution. They are not a proof of
     distributional equality.
6. **Intelligibility.** Whisper transcripts are identical on 20 lines (§3). That is evidence of
   intelligibility, not an audio-equivalence certificate. No listening test has been done.
7. **Determinism.** For a given seed, the CLI's output is byte-identical across thread counts,
   batch sizes and job order (`tests/cli.rs`), on the tested build and hardware.

## 0a. Re-run after acoustic round 2 (2026-12-09, late evening)

Changes since 0b: the F0/N predictor's shared BiLSTM runs on the CPU in the CLI (and in
`synthesize_cpu`), Winograd F(4, 3) for the AdainResBlk1d k = 3 convs, DC/Nyquist slot packing
and 128-point tiles in the FFT convolutions, and an MLX memory limit (no numerical effect).
`docs/perf/ACOUSTIC_LOG.md` round 2. Everything was re-run on the session-e binary:
* Per-stage tests at the unchanged TOL 1e-4 (`acoustic_side.rs`, incl. the new
  `f0n_cpu_lstm_matches_upstream`: shared_out 1.4–2.7e-7, F0 1.5–3.3e-7; Winograd blocks
  ≤ 1.7e-6), `text_side.rs`, `torchpt.rs`, and the whole workspace suite pass.
* `tests/e2e.rs` (section 2): `pred_dur` identical on all 16 chunks; overall SNR 32.88 dB (MLX
  text side, was 32.07) / 33.33 dB (CPU text side, was 32.23); worst chunk 29.55 / 29.84 dB (was
  28.14 / 28.64).
* `tests/cli.rs`: the CLI's output is still byte-identical across thread / batch / order settings
  (the CPU F0/N LSTM is batch-invariant).
* Whole corpus f32 (section 3): chunking, phonemes, `pred_dur` and all sample counts identical
  (44,808,600); per-line mel median **0.544 dB** vs the 0.544 dB floor (ratio 1.0005, worst line
  1.030x the floor's worst); Whisper WER 0.67 % for both, 0.0 between them. Pass.
* Whole corpus f16 (section 4): mel ratio 0.999 / 1.039; 0.021 dB median from our f32. Pass.

## 0b. Re-run after the pipelined scheduler (2026-12-09, evening)

The CLI now runs the text side on the CPU (`CpuTextSide`, packed batches, worker threads) and the
acoustic side on two MLX threads that share one engine, issuing chunks longest first and putting
them back in line order (`crates/kokoro-cli/src/engine.rs`). Everything below was re-run on that
binary; sections 2 and 3 show the new numbers.

* **Scheduling does not change the output.** Each chunk's noise stream is keyed by its position in
  input order, the CPU text side is bit-identical batched or not, and two MLX threads sharing the
  engine give bit-identical audio. Whole corpus: `--acoustic-threads 1`, `2`, `3` and
  `--order input` / `longest` all wrote the same WAV (sha256 `93360498…`). `tests/cli.rs` now
  checks this byte for byte on 12 lines with several thread / batch / order settings.
* **CPU text side vs MLX text side** (`tests/e2e.rs`, now run for both paths, upstream's exact
  noise): `pred_dur` identical on all 16 chunks for both; overall SNR 32.23 dB (CPU) vs 32.07 dB
  (MLX), worst chunk 28.64 vs 28.14 dB. Per-stage tests (`text_side.rs`, `acoustic_side.rs`,
  `torchpt.rs`) all pass unchanged.
* **Whole corpus, f32 (default):** chunking, phonemes, `pred_dur` and every line's sample count
  identical to upstream (44,808,600 samples). Per-line mel median 0.545 dB against a seed-to-seed
  floor of 0.544 dB (ratio 1.003; worst line 1.044x the floor's worst). Whisper WER 0.67 % for
  both engines, 0.0 between them. `bench/results/equivalence.json`.
* **Whole corpus, `--precision f16`** (opt-in): see section 4.

## 1. Weights and voices (`crates/kokoro-mlx/tests/torchpt.rs`)

The native `.pth` reader gives the same 548 tensors (81,763,410 parameters) as the safetensors
export `oracle/export_weights.py` makes with torch, **bit for bit**; the 5 voice packs
(`[510, 1, 256]`) too. Reading the 327 MB checkpoint into MLX arrays takes 36–123 ms (one `read`, one copy per
tensor; warm disk cache). Building the layers took 48–114 ms with the initial layer code; with the
optimisers' in-progress code it has ranged 0.15–3.7 s (weight preprocessing in their `new`s).
`config.json`'s vocabulary equals the frontend's built-in `VOCAB`.

## 2. Same phonemes, upstream's exact random draws (`crates/kokoro-mlx/tests/e2e.rs`)

`oracle/dump_e2e.py` runs upstream `KPipeline(lang_code='a')` + `KModel` (CPU, one thread) on 13
lines — 3 to 583 characters, including one 2-chunk and one 3-chunk line, all 5 voices, speeds
0.8–1.25 — and records each chunk's phonemes, token ids, voice row, `pred_dur`, audio and the
three random tensors the vocoder draws. The test runs `Kokoro::synthesize(Input::Phonemes(ps),
voice, speed, Noise::Provided{..})` on each of the 16 chunks.

* token ids and the voice row `pack[len(ps)-1]`: identical on every chunk;
* **`pred_dur`: identical on all 16 chunks** (so identical sample counts);
* waveform against upstream's:

| case | voice | speed | phonemes | frames | audio s | SNR dB, MLX text side | max abs Δ | rel L2 | SNR dB, CPU text side (CLI) |
|---|---|---|---|---|---|---|---|---|---|
| e00_ch_heading_c0 | af_heart | 1.00 | 8 | 56 | 1.40 | 45.45 | 4.53e-03 | 5.34e-03 | 44.20 |
| e01_short_q_c0 | af_bella | 1.00 | 23 | 87 | 2.17 | 43.30 | 8.22e-03 | 6.84e-03 | 42.48 |
| e02_numbers_c0 | am_michael | 1.00 | 67 | 200 | 5.00 | 37.32 | 1.34e-02 | 1.36e-02 | 44.14 |
| e03_alice34_c0 | bf_emma | 1.25 | 33 | 80 | 2.00 | 41.10 | 1.87e-02 | 8.81e-03 | 43.81 |
| e04_alice60_c0 | bm_george | 0.80 | 59 | 204 | 5.10 | 47.03 | 7.85e-03 | 4.45e-03 | 42.12 |
| e05_alice87_c0 | af_heart | 1.00 | 81 | 199 | 4.97 | 39.89 | 1.40e-02 | 1.01e-02 | 37.72 |
| e06_alice127_c0 | af_bella | 1.10 | 117 | 276 | 6.90 | 39.72 | 1.96e-02 | 1.03e-02 | 42.63 |
| e07_alice160_c0 | am_michael | 0.90 | 151 | 434 | 10.85 | 37.75 | 2.06e-02 | 1.30e-02 | 38.99 |
| e08_alice237_c0 | af_heart | 1.00 | 223 | 518 | 12.95 | 34.60 | 2.52e-02 | 1.86e-02 | 29.84 |
| e09_alice362_c0 | bf_emma | 1.00 | 364 | 812 | 20.30 | 29.55 | 6.24e-02 | 3.33e-02 | 29.96 |
| e10_alice520_2chunks_c0 | bm_george | 1.00 | 408 | 922 | 23.05 | 31.42 | 6.37e-02 | 2.69e-02 | 34.06 |
| e10_alice520_2chunks_c1 | bm_george | 1.00 | 106 | 294 | 7.35 | 37.81 | 2.04e-02 | 1.29e-02 | 42.45 |
| e11_alice583_3chunks_c0 | af_heart | 1.20 | 17 | 59 | 1.48 | 47.21 | 4.32e-03 | 4.36e-03 | 48.32 |
| e11_alice583_3chunks_c1 | af_heart | 1.20 | 134 | 272 | 6.80 | 38.81 | 1.42e-02 | 1.15e-02 | 37.37 |
| e11_alice583_3chunks_c2 | af_heart | 1.20 | 417 | 832 | 20.80 | 32.49 | 4.20e-02 | 2.37e-02 | 31.76 |
| e12_alice0_c0 | af_heart | 1.00 | 303 | 701 | 17.52 | 32.99 | 3.46e-02 | 2.24e-02 | 36.81 |
| **all chunks (energy-weighted)** | | | | | | **32.88** | | | **33.33** |

**Why not bit-exact, and the thresholds.** The SNR falls with utterance length (45–48 dB at 1.4 s,
28–33 dB at 17–23 s). That is the signature the acoustic-side work identified: SineGen turns F0
into a phase by a cumulative sum over the whole utterance, so a ~1e-6 relative difference in the
*predicted* F0 (GPU vs PyTorch-CPU float summation order in the LSTMs and convolutions upstream of
it) becomes a phase offset of the harmonics that grows with time. Fed upstream's own F0, the
decoder matches near bit-exactly; fed our predicted F0 it gives 31–43 dB; and upstream perturbed
by 1e-7 diverges from itself the same way. So this test does not claim waveform identity. It
asserts what is measured, with headroom: durations exactly equal, **every chunk ≥ 25 dB** (worst
measured 29.55, MLX text side / 29.84, CPU) and **≥ 30 dB over all chunks** (measured 32.88 / 33.33). For scale, two upstream runs that
differ only in their random seed are 19.5 dB apart (min 18.7). These thresholds are about the
current numerics; a numerics change elsewhere (e.g. FFT convolutions, different reductions) that
moves F0 by more could push the long cases under 25 dB without being audible — check the
corpus-level mel comparison below before loosening.

## 3. Whole pipeline from text, Alice ch. 1–3 (`bench/equivalence.sh`)

`kokoro synth bench/corpus_alice_ch1-3.txt` (frontend, model, WAV writer; seed 0) against two
upstream torch-cpu runs of `bench/baseline_torch.py --device cpu --seed 1|2` (the second gives
upstream's own seed-to-seed floor on exactly these lines). Results:
`bench/results/equivalence.json` (per-line numbers included).

* **Chunking and phonemes: identical** on all 251 lines / 256 chunks.
* **`pred_dur`: identical on every chunk; every line has the same number of samples; total
  44,808,600 samples on both sides.**
* Audio, per line (250 non-empty lines + the empty ones skipped), metric distributions over lines:

| per-line metric | Rust (f32) vs upstream: median (p05–p95) / worst | upstream seed 2 vs seed 1 (floor): median (p05–p95) / worst |
|---|---|---|
| mel dB, frame median | **0.544** (0.479–0.581) / 0.613 | **0.544** (0.477–0.580) / 0.596 |
| mel dB, frame p95 | 1.091 (0.958–1.186) / 1.345 | 1.087 (0.958–1.186) / 1.356 |
| mel dB, frame max | 2.29 (1.45–3.54) / 4.47 | 2.43 (1.46–3.49) / 4.25 |
| G-SPEC dB | 1.689 (1.579–1.948) / 2.210 | 1.684 (1.579–1.923) / 2.176 |
| SNR dB | 19.53 (18.20–21.17) / 14.33 | 19.52 (18.37–21.00) / 16.44 |
| correlation | 0.9944 (0.9924–0.9962) / 0.9816 | 0.9944 (0.9927–0.9960) / 0.9887 |

(Re-run after acoustic round 2. The pipelined-scheduler run before it gave 0.545 / 0.622 dB mel
median / worst, G-SPEC 1.689 dB; the sequential run before that 0.544 / 0.628: the same within
noise.)

Paired per line, (Rust-vs-upstream mel median) − (floor mel median): median +0.0005 dB, p05–p95
−0.028…+0.028 dB, max +0.055 dB. Pass criteria (in `bench/equivalence.py`): median and worst
line within 1.10× the floor; measured 1.0005× and 1.030×. This criterion is one-sided and uses a single pair of
upstream seeds. It would not catch an engine that is *too close* to the reference (for example
one that suppresses noise). §6 adds the two-sided, multi-seed check. In short, the Rust engine differs from
upstream exactly as much as upstream differs from itself with another seed. Four lines have a
per-line mel median above the floor's worst line (max 0.613 vs 0.596 dB). The worst-SNR line is a
1.5 s line (line 77); with unfrozen noise SNR is
dominated by the random harmonic noise and is not a meaningful metric (bench/BASELINE.md) — the
mel, G-SPEC and correlation distributions are the ones to read.

* **ASR (Whisper small.en via mlx-audio, 20 lines spread over the corpus):** WER against the text
  0.67 % for upstream and 0.67 % for Rust (the same 3 words on both: "tail"→"tale",
  "Lory"→"lorry", "pattering"→"patterning"), WER between the two engines' transcripts 0.0 on
  every line.

**WAV sample conversion.** The first full-corpus run showed G-SPEC 3.6 dB against a 1.7 dB floor
while the mel metric was at the floor: near-silence differed. Upstream's writer
(`soundfile.write(..., subtype="PCM_16")`, libsndfile 1.2.2) does not round `x * 32767`; it
computes `lrint(x * 2^31) >> 16` (floor to 16 bits, scale 32768, saturating), which turns
upstream's ±0.03-LSB silence into a −1/0 pattern. Verified on 2.6 M test values with zero
mismatches; `crates/kokoro-cli/src/wav.rs` now does the same and G-SPEC dropped to the floor.

## 4. `--precision f16` (opt-in), whole corpus

f16 changes only the iSTFTNet generator's frequency-domain operands (tile spectra and weight
blocks; f32 accumulation). Durations and frame counts are decided before the generator, so lengths
cannot change. Same seed as the f32 run, so "vs our f32" isolates the precision change.
`bench/results/equivalence_f16.json` and `bench/results/equivalence_f16_vs_f32.json` (`bench/compare_f16_f32.py`).

* Chunking, phonemes, `pred_dur`: identical to upstream and to our f32 on every chunk; every line
  has the same sample count; total 44,808,600.

| per-line metric | f16 vs upstream: median (p05–p95) / worst | f16 vs our f32 (same seed): median (p05–p95) / worst | floor (upstream seed 2 vs 1) |
|---|---|---|---|
| mel dB, frame median | 0.543 (0.482–0.581) / 0.619 | **0.021** (0.015–0.025) / 0.029 | 0.544 / 0.596 |
| mel dB, frame p95 | 1.095 (0.960–1.185) / 1.342 | 0.101 (0.081–0.127) / 0.189 | 1.087 / 1.356 |
| mel dB, frame max | 2.29 (1.45–3.54) / 4.47 | 0.20 (0.15–0.28) / 0.34 | 2.43 / 4.25 |
| G-SPEC dB | 1.691 (1.579–1.948) / 2.211 | 0.230 (0.199–0.254) / 0.289 | 1.684 / 2.176 |
| SNR dB | 19.54 (18.19–21.16) / 14.33 | 56.2 (55.3–57.2) / 54.5 | 19.52 / 16.44 |
| correlation | 0.9944 / 0.9817 | 1.0000 / 1.0000 | 0.9944 / 0.9887 |

* Against upstream, f16 passes the same criteria as f32: mel ratio to the floor 0.999 (median) and
  1.039 (worst line). Whisper WER 0.67 % for both engines, 0.0 between them.
* Against our f32, the per-line mel distance is 0.021 dB median, about 25x below upstream's own
  seed-to-seed floor. (The fixture test `half_precision_option` measures 0.004–0.012 dB on short
  fixtures with upstream's F0/noise; the corpus lines are longer and include PCM_16 rounding.)

## 5. Duration boundaries, speed sweep and broader coverage (review 1.5 / 2.7)

Tools:
- `oracle/duration_probe.py`: upstream's text side, a verbatim copy of `forward_with_tokens` up
  to `sigmoid(...).sum(-1)`. It checks itself against the real `forward_with_tokens` on a
  sample of cases and records `u` (the pre-division sum) and `u / speed` for every speed.
- `crates/kokoro-mlx/examples/duration_probe.rs`: the same quantities from our CPU text side
  (`CpuTextSide::forward`) and our MLX text side (`TextSide::forward_debug`). It runs on
  upstream's own chunks, so chunking is held fixed.
- `bench/dur_check.py`: compares the two.

Case files: `bench/dur_cases.py` → `bench/results/dur/*_cases.jsonl`. Results: `*_up.jsonl`,
`*_rust.jsonl` and `*_check.json` in the same directory.

| set | cases | chunk/speed | tokens | `pred_dur` equal, CPU | `pred_dur` equal, MLX | sample counts equal (CPU / MLX) | `u` bitwise equal (CPU / MLX) | max \|Δu\| (CPU / MLX) |
|---|---|---|---|---|---|---|---|---|
| Alice corpus chunks, af_heart, speed 1 | 256 | 256 | 31,153 | **256 of 256** | **256 of 256** | 256 / 256 of 256 | 16.4 % / 12.4 % | 2.7e-4 / 1.8e-4 |
| e2e fixtures, 5 voices, speed 1 and fixture speed | 16 | 23 | 3,485 | **23 of 23** | **23 of 23** | 23 / 23 of 23 | 16.9 % / 11.6 % | 6.7e-5 / 1.3e-4 |
| 200 new lines (modern.txt, edge_cases.txt, link_features.txt; seed 20261209), 5 voices round-robin, speed 1 and U(0.70, 1.40) | 200 (204 chunks) | 406 | 31,552 | **406 of 406** | **406 of 406** | 406 / 406 of 406 | 17.3 % / 11.8 % | 5.2e-4 / 4.1e-4 |
| **boundary sweep**: 24 chunks, ≤ 8 tokens each, speeds `u_i / (k + 0.5)` ± 0–3 ulps, in 0.5–2.0 | 24 | 2,324 | 343,007 | 1,603 of 2,324 | 1,533 of 2,324 | 1,603 / 1,533 of 2,324 | 16.9 % / 12.1 % | 6.7e-5 / 1.3e-4 |

**Rounding margins of upstream's durations.** This is the distance from each pre-rounding
duration to the nearest k + 0.5.

| set | tokens | min | < 1e-2 | < 1e-3 | < 1e-4 | < 1e-5 |
|---|---|---|---|---|---|---|
| corpus | 31,153 | 5.7e-5 | 320 | 26 | 1 | 0 |
| fixtures | 3,485 | 1.5e-4 | 39 | 5 | 0 | 0 |
| 200 new lines | 31,552 | 6.3e-6 | 489 | 41 | 8 | 2 |
| sweep (constructed) | 343,007 | 0 | 18,228 | 4,424 | 2,499 | 2,331 |

Findings:
- **Natural inputs.** No duration differs: 685 of 685 chunk/speed cases and all 66,190 tokens,
  on both text sides.
  - Some natural tokens lie closer to a boundary than our worst-case `u` error: 9 tokens under
    1e-4 and 2 under 1e-5.
  - They rounded the same way because the actual per-token error is usually far below the
    maximum. Only 11–17 % of `u` values are bitwise identical, but the typical difference is a
    few ulps.
  - So a duration flip on some future input is possible. Expect it at roughly the rate of tokens
    within ~1e-5 of a boundary: about 2 in 66,000 here.
- **Boundary sweep.** 721 (CPU) and 791 (MLX) chunk/speed cases differ, one token by one frame
  each.
  - In every differing token, upstream's duration was within 2.9e-6 of k + 0.5 (149 CPU and
    159 MLX cases exactly on it).
  - Our duration differed from upstream's by at most 2.7e-5 frames.
- **Speed handling.** Upstream's `u / speed` equals the correctly rounded f32 quotient on all
  343,007 sweep tokens. Wherever our `u` is bitwise equal to upstream's (57,778 CPU and 41,363
  MLX token/speed pairs), our duration is bitwise equal too. So every difference comes from `u`;
  none comes from the division or the rounding rule (`round_ties_even`, then `max(1)`).
- Determinism is qualified to this backend, version and hardware.

## 6. Multi-seed distributional check (review 1.6)

`bench/multiseed.sh` → `bench/multiseed.py`, results `bench/results/multiseed.json`.

Setup:
- 30 non-empty Alice lines, spread evenly over the corpus, voice af_heart.
- Upstream torch-cpu with seeds 11–14, and our CLI with seeds 11–14.
- Our runs read upstream's phoneme dump, so chunks and phonemes are identical.
- Durations are equal in 8 of 8 runs, and sample counts on 30 of 30 lines.

Metric: per line, the mean over pairs of the per-line log-mel distance (median over frames of
the 80-bin RMSE). There are 6 upstream–upstream pairs, 6 ours–ours pairs and 16 cross pairs.

| group | median over lines, dB | mean | min | max |
|---|---|---|---|---|
| within upstream | 0.5457 | 0.5352 | 0.3756 | 0.5903 |
| within ours | 0.5449 | 0.5347 | 0.3982 | 0.5881 |
| across (upstream vs ours) | 0.5460 | 0.5354 | 0.3867 | 0.5881 |

| paired comparison over 30 lines | mean difference, dB (95 % CI) | lines where first > second | Wilcoxon signed-rank, two-sided |
|---|---|---|---|
| across − within upstream | +0.0002 (−0.0016, +0.0019) | 15 of 30 | p = 0.92 |
| within ours − within upstream | −0.0006 (−0.0037, +0.0026) | 17 of 30 | p = 0.82 |
| across − within ours | +0.0007 | 14 of 30 | p = 0.81 |

Reading:
- Neither direction differs. Our outputs are as far from upstream's as upstream's are from each
  other, and our seed-to-seed spread matches upstream's.
- An engine that suppressed part of the noise (review 1.6's failure mode) would show *smaller*
  within-ours distances. The CI rules out a change larger than about 0.6 % of the
  within-upstream distance.
- Limits of this check:
  - 30 lines and one metric;
  - a median over frames per line, which can hide localised defects (frame tails are in §3's
    p95 / max columns);
  - no listening test.

## How to rerun

```sh
heavy cargo test --release -p kokoro-mlx --test torchpt --test e2e -- --nocapture --test-threads 1
heavy cargo test --release -p kokoro-cli -- --nocapture          # CLI vs upstream chunks/durations (12 lines)
HF_HUB_OFFLINE=1 heavy oracle/.venv/bin/python oracle/dump_e2e.py   # regenerate fixtures/e2e
ASR=20 bench/equivalence.sh                                       # whole corpus (+ Whisper on 20 lines)
ASR=20 RUST_ARGS="--precision f16" NAME=rust_corpus_f16 bench/equivalence.sh   # f16 (results/equivalence_f16.json)
# §5 durations: cases, upstream, ours, comparison
oracle/.venv/bin/python bench/dur_cases.py && oracle/.venv/bin/python bench/dur_cases.py --sweep
for n in corpus fixture broad sweep; do
  heavy oracle/.venv/bin/python oracle/duration_probe.py --cases bench/results/dur/${n}_cases.jsonl --out bench/results/dur/${n}_up.jsonl --verify 8
  heavy cargo run --release -p kokoro-mlx --example duration_probe -- bench/results/dur/${n}_up.jsonl bench/results/dur/${n}_rust.jsonl
  oracle/.venv/bin/python bench/dur_check.py bench/results/dur/${n}_up.jsonl bench/results/dur/${n}_rust.jsonl bench/results/dur/${n}_check.json
done
bench/multiseed.sh                                                # §6
```

`bench/equivalence.sh` generates the two upstream reference runs into `bench/out/` once (~4.5 min)
and reuses them; then it runs the CLI and `bench/equivalence.py` (exit 1 on any failure).

# Rival Kokoro-82M engines on Apple Silicon

Measured 2026-12-10, 12:20–13:00, on the shared M4 Pro Mac mini (8P+4E, 16-core GPU, 48 GB,
macOS 26.5.1). Every timing run went through `bench/excl.sh heavy …`. Our binary was
`target/release/kokoro` (sha256 `057e9320…`, built 12:32 by another session, default f32 + hybrid
CPU lane). Rival code and models were built in a local temporary scratch directory (`$S`).
That directory is temporary: the commands below say how to rebuild it.

## Verdict

- **Long-form throughput:** no known engine beats ours on these weights on Apple Silicon. On the Alice ch. 1–3
  corpus, ours ran at 177x real time. The best rival configuration ran at 108x, and it excludes G2P, model
  reloads and I/O. The shipped rival configurations ran at 39–80x.
- **One long utterance, model resident:** this is where we lose. mattmireles/kokoro-coreml's paper path
  (hybrid: Neural Engine convolutions plus GPU elementwise work) is 10–21 % faster than ours on single
  7–27 s utterances on this machine. Example: 27.4 s of audio in 161 ms versus our 203 ms.
  - Their figure starts from token IDs; ours starts from text and includes G2P, about 2 ms.
  - We win 2x on short (3 s) utterances.
  - Their shipped SDK cannot reach this path. It caps chunks at 128 tokens and keeps only one hybrid
    generator resident, so it is 3.7x slower than ours on the same 27 s passage.

## Results

x-RT = seconds of audio per second of wall time. "Same model?" refers to the same Kokoro-82M weights. All
Core ML ports run fp16 on fixed, padded shape buckets. kokoro-coreml reports 40.8–45.8 dB SNR against fp32
PyTorch, and its corpus durations match upstream exactly (1866.975 s). Measured runs are medians.

| engine | hardware | what was measured | time | x-RT | same model? | source |
|---|---|---|---|---|---|---|
| **ours (Rust/MLX, f32)** | M4 Pro | corpus, whole command, fresh process | **10.56 s** (r3–r5: 10.48, 10.56, 10.90; contended r1–r2: 12.35, 13.40) | **177x** | reference | here |
| kokoro-coreml, paper path (`kokoro-bench --batch`) | M4 Pro | corpus chunks (upstream phonemes → token IDs), longest first, resident; sum of engine `wall_time_s` | 17.22 s (pass 2; pass 1 17.35 s) | 108x | yes, fp16 | here |
| same, wall time at the driver | M4 Pro | includes the harness's per-call probe and model evictions/reloads | 32.56 s | 57x | | here |
| kokoro-coreml SDK `KokoroTTS.synthesize`, 1 instance | M4 Pro | corpus, per line, fresh process, text in, WAV out | 50.63 s (49.69, 50.63, 57.09) for 1960.7 s* | 39x | yes, fp16, ≤128-token chunks | here |
| same, 2 / 3 / 4 / 6 / 8 instances in one process | M4 Pro | same | 34.4 / 32.0 / 28.1 / 26.9 / 24.6 s (one run each) | 57 / 61 / 70 / 73 / **80x** | | here |
| same, whole text in one call (pipelined chunks) | M4 Pro | same | 50.30 s | 39x | | here |
| FluidAudio v0.18.6 KokoroAne v3 | M4 Pro | corpus, resident pass after a warm-up pass | 44.6 s for 1898 s* (one pass) | 43x | yes, fp16 buckets (fp32 vocoder fallback) | here |
| mlx-audio 0.6.10 (newest release) fp32 | M4 Pro | corpus, whole command | 60.5 s | 31x | yes | BASELINE.md |
| kokoro-coreml | M2 Ultra | 27.4 s input, tokens → audio, warm median | 159 ms | 172x | yes | README (M4 Pro here: 161 ms) |
| FluidAudio v3 | M5 Pro | 3.35 s, tokens → PCM | 49 ms | 68x | yes | docs (M4 Pro here: 54.7 ms for 2.9 s) |
| FluidAudio (older) | M4 Pro | 404 s over 11 strings, resident | 17.4 s | 23x | yes | HF card |
| toddkrabach Kokoro-82M-CoreML | M4 Pro | 3 s, warm | 47 ms | 63x | yes, fp16 | HF card |
| jonschneider / runanywhere / kamilobad Core ML | unspecified | | | 14–31x | int8 palettised or ≤5 s caps | HF cards |
| Kokoros (Rust, ONNX on CPU) | M2 | unstated text | 19 s total, 1.4 s to first audio | n/a | yes | README |
| Paradee (distilled, 7.9M params) | M4 Pro, 1 CPU thread | | | 62x | **no** (different weights) | README |

\* The kokoro-coreml SDK uses its own G2P (MisakiSwift) plus pauses between chunks, and FluidAudio uses
its own frontend. Their outputs are therefore 1960.7 s and 1898 s long, against upstream's 1867.0 s.
x-RT uses each engine's own output length.

### Single utterances, model resident (the kokoro-coreml paper texts, `ios-bench/Resources/bench_inputs/*.json`)

Medians in ms (10 runs after 3 warm-ups for kokoro-bench; 10 runs for ours and FluidAudio). Ours goes
from text in to all audio on the host and includes G2P. kokoro-bench goes from token IDs to audio.

| audio | ours (`bench --mode latency`) | kokoro-coreml paper path | kokoro-coreml SDK, text → audio | FluidAudio v3 / legacy |
|---|---|---|---|---|
| 2.8 s | **27.6** | 55.8 (folded, ANE only) | 57.1 | 54.7 / 87.3 |
| 6.75 s | 53.5 | **47.2** (hybrid) | 48.2 | 148 / 168 |
| 9.6 s | 73.4 | **65.9** | 120.3 (3 chunks) | 222 / 218 |
| 13.9 s | 100.3 | **89.0** | 90.6 (2 chunks) | 251 / 298 |
| 27.4 s | 203.2 | **160.9** (t512 duration, 30 s bucket) | 744.5 (7 chunks; hybrid reloads of ~250 ms) | 530 / 960 |

### Short-sentence latency (`bench/corpus_short.txt`, 30 sentences × 5, resident)

| engine | median | p95 | max |
|---|---|---|---|
| ours (this session) | **36.9 ms** | **52.9 ms** | 61.1 ms |
| kokoro-coreml SDK | 41.9 ms | 261.6 ms | 275.6 ms |
| FluidAudio v3 (median of the per-sentence medians) | 69.8 ms | | 135 ms |

RESULTS.md has 30.7 ms for ours. This session's 36.9 ms comes from a newer binary, built by another
session. kokoro-coreml's p95 comes from swapping its single resident hybrid generator, about 250 ms each
time.

### Memory (peak physical footprint, whole corpus)

| engine | peak footprint |
|---|---|
| ours | 5.2 GB |
| kokoro-coreml SDK, 1 instance | 1.1 GB |
| kokoro-coreml SDK, 8 instances | 2.9 GB |
| FluidAudio v3 | 3.8 GB |

## Where a rival can plausibly win

1. **Long single utterances, resident:** kokoro-coreml's hybrid generator is 10–21 % faster at 7–27 s. It
   keeps the Neural Engine running convolutions while the GPU does normalisation and activations.
   - It also already led on an M2 Ultra.
   - A kokoro-coreml engine built for throughput might come close to ours on the corpus, though no
     shipped configuration does this. That engine would need every hybrid row-count model resident,
     ≥256-token buckets and 2-way overlap. Estimate: 17.2 s of sequential engine time ÷ 1.5–2 from
     overlap ≈ 9–11 s, but this is an extrapolation, not a measurement.
2. **Memory and devices:** 1.1 GB against our 5.2 GB. It also runs on iPhones (A14: 27 s of audio in
   480 ms), where MLX runs out of memory.
3. **Power:** not measured. powermetrics needs sudo. The Neural Engine carrying most of the
   multiply-accumulate work is likely to cost fewer joules per second of audio.
4. **Time to first audio:** their SDK streams chunk by chunk. Ours writes the WAV at the end, and its first
   audio arrives about 0.25 s into a pass.

## What to copy

- **A Neural Engine lane for the generator's convolutions.** This is the third compute unit, next to our
  GPU and CPU lanes.
  - Their reshaping trick gets the vocoder past the ANE's 16,384-length axis limit: fold time into rows
    with 8-frame overlaps, and keep normalisation stats global.
  - The ANE and GPU share IOSurface buffers.
  - It is the only known approach faster than ours on long single utterances.
- **Lower memory for small devices.** Their 1.1 GB footprint shows what is possible.
- **Don't copy:**
  - ≤128-token chunking: it adds fixed costs.
  - A single resident specialised model: it causes reload spikes on mixed-length text.

## Commands

```sh
# kokoro-coreml (commit 6b3bbac; models: HF mattmireles/kokoro-coreml, full SDK bundle at rev 0c1d78b4, sha256-checked)
git clone --depth 1 https://github.com/mattmireles/kokoro-coreml $S/kokoro-coreml
python3 -I $S/tools/fetch_bundle.py $S/dl/full_manifest.json $S/bundle-full     # sdk/full/KokoroRuntimeManifest.json
# models-paper = symlinks to bundle-full/coreml/* + coreml-dur-ane/kokoro_duration_{ane_front,back}_t{256,512}.mlpackage
(cd $S/kokoro-coreml/swift && heavy swift build -c release --product kokoro-bench)
# kcbench: SwiftPM package depending on ../kokoro-coreml (KokoroTTS); MLX metallib from one xcodebuild, copied as .build/release/mlx.metallib
(cd $S/harness && heavy swift build -c release)

# paper path, single utterances (3 warm-ups + 10 timed; env KOKORO_FOLDED_GENERATOR=1 KOKORO_HYBRID_GENERATOR=1, --compute-units staged)
bench/excl.sh heavy python3 -I $S/tools/drive_kbench.py $S/kokoro-coreml/swift/.build/release/kokoro-bench \
  $S/models-paper $S/kokoro-coreml/ios-bench/Resources/bench_inputs $S/out/kbench_paper 3s,7s,10s,15s,30s 3 10
# paper path, corpus: inputs from bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl (ids = [0]+vocab(ps)+[0], padded to 128/256/512; ref_s = af_heart[len(ps)-1])
oracle/.venv/bin/python -I $S/tools/make_corpus_inputs.py bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl <hexgrad snapshot> $S/corpus_inputs
KEYS=keys_longest.txt bench/excl.sh heavy python3 -I $S/tools/drive_kbench_corpus.py $S/kokoro-coreml/swift/.build/release/kokoro-bench \
  $S/models-paper $S/corpus_inputs $S/out/kbc_sorted 2
# SDK: corpus (fresh process), instances, latency, passages
bench/excl.sh heavy /usr/bin/time -l $S/harness/.build/release/kcbench corpus $S/bundle-full bench/corpus_alice_ch1-3.txt out.wav [--instances N] [--whole]
bench/excl.sh heavy $S/harness/.build/release/kcbench latency $S/bundle-full bench/corpus_short.txt --passes 5
bench/excl.sh heavy $S/harness/.build/release/kcbench fixed $S/bundle-full $S/texts/p30s.txt --runs 10
# ours, same session
bench/excl.sh heavy /usr/bin/time -l target/release/kokoro synth bench/corpus_alice_ch1-3.txt -o out.wav
bench/excl.sh heavy target/release/kokoro bench $S/texts/passages.txt --mode latency --passes 10
bench/excl.sh heavy target/release/kokoro bench bench/corpus_short.txt --mode latency --passes 5
# FluidAudio v0.18.6 (models auto-downloaded from HF FluidInference/kokoro-82m-coreml); fabench = SwiftPM package on ../FluidAudio
bench/excl.sh heavy $S/faharness/.build/release/fabench v3 $S/texts/passages.txt lines 10
bench/excl.sh heavy /usr/bin/time -l $S/faharness/.build/release/fabench v3 bench/corpus_alice_ch1-3.txt corpus 1
```

## Caveats

- Our r1–r2 and the first kokoro-bench single-utterance run overlapped other agents' jobs. One of those
  was a `cargo build`, during the paper-path run.
- The paper-path engine time (`wall_time_s`) excludes the probe duration prediction and the model warm-up
  that kokoro-bench runs before its timer. It is the steady-state cost with the bucket's models resident.
- The FluidAudio corpus number and the SDK instance sweep are single runs. Each would take more than
  3 minutes to repeat inside one lock.
- The survey (published claims) is summarised in the table. All rival figures are self-reported unless
  marked "here".

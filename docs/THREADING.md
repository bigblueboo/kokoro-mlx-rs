# Sharing the acoustic side between threads

`kokoro-mlx::model::SharedAcoustic` is `Send + Sync` by an `unsafe impl`. The pipelined
scheduler (`crates/kokoro-cli/src/engine.rs`) gives a copy to each of its acoustic worker
threads (default: 2), and they run F0/N and the decoder concurrently using the same weight
arrays. `mlx_rs::Array` is `!Send`/`!Sync` because it wraps a raw pointer, so the compiler
cannot check this. This document is the argument that it is sound. It also lists the
conditions under which the argument stops holding.

## Scope: the exact build audited

| component | version | where |
|---|---|---|
| mlx-rs | 0.34.0 (pinned `=0.34.0`, workspace `Cargo.toml`) | `~/.cargo/registry/src/*/mlx-rs-0.34.0` |
| mlx-sys | 0.7.0 (pinned `=0.7.0`) | `~/.cargo/registry/src/*/mlx-sys-0.7.0`, vendors mlx-c |
| MLX | v0.32.2, commit `1f8e74e3f12f31365464a6867c6579f0e9b29d85` (mlx-c's `FetchContent` `GIT_TAG v0.32.2`) | `target/release/build/mlx-sys-*/out/build/_deps/mlx-src` |

`model::tests::mlx_is_the_audited_version` asserts that the linked MLX reports `0.32.2`, using
`mlx_version()` through mlx-sys. If you bump any of these three components, redo this audit and
update `AUDITED_MLX_VERSION`.

In the references below, MLX paths are relative to `mlx-src`, mlx-c paths are relative to
mlx-sys's `src/mlx-c`, and mlx-rs paths are relative to the crate root.

## What MLX itself supports

MLX supports building and evaluating graphs from several threads at once, with each thread on
its own stream:

- **Default streams are per thread.** `mlx/stream.cpp:18–28` keeps the default stream in a
  `thread_local` map, with the comment "Each device has its own default stream in each thread".
  `new_stream` takes a mutex.
- **Metal command encoders are per thread.** `mlx/backend/metal/device.cpp:917–940` and
  `mlx/backend/metal/eval.cpp:15–20` keep one command encoder per stream per thread. Using
  another thread's stream raises an error instead of corrupting state.
- **Shared caches are locked.**
  - Library and kernel caches use `std::shared_mutex` (`device.h:237–238`,
    `device.cpp:635–883`).
  - The buffer allocator serialises on `mutex_` (`backend/metal/allocator.cpp`).
  - The scheduler uses atomics and a mutex (`scheduler.h`).
- **Upstream tests threading.** `python/tests/test_threads.py::test_concurrent_transforms` builds
  and evaluates graphs on 9 threads that share one input array. `tests/scheduler_tests.cpp:39`
  tests default streams across threads.

mlx-rs adds two pieces of global state, both safe here:

- **Error handler.** It is installed once through `std::sync::Once`, and error messages travel
  in thread-local storage (`error.rs`). mlx-c holds the handler in a static pointer
  (`mlx/c/error.cpp`) that is written only during that one-time installation.
- **Custom Metal kernels.** `fast/metal_kernel.rs:149–243` builds a per-call `KernelConfig` and
  resolves the stream with `Stream::thread_local_or_gpu()`. In MLX, `fast/metal_kernel.cpp:273`
  stores the kernel as a by-value-capturing, non-`mutable` lambda, so calling it is a `const`
  operation. Its `eval_gpu` (`backend/metal/custom_kernel.cpp`) goes through the locked library
  cache.

Randomness: the acoustic side draws noise only with explicit keys (`Noise::Seeded`,
`istftnet.rs`). It never touches MLX's global PRNG state, which is unlocked.

## What sharing an `array` means

An `array` is a handle holding `std::shared_ptr<ArrayDesc>` (`mlx/array.h:486–498`).

- mlx-c's `mlx_array_set_` allocates `new array(s)`, and `mlx_array_free_` deletes it
  (`mlx/c/private/array.h:16–53`).
- mlx-rs's `Clone` calls `mlx_array_set` (`array/mod.rs:535`), and `Drop` calls
  `mlx_array_free` (`array/mod.rs:65`).

So copying or dropping a handle from several threads only changes an atomic reference count.
Graph construction stores such copies as the inputs of new nodes.

The parts of `ArrayDesc` that change after construction are the status, the event, the
primitive and siblings (graph links), and the data pointer:

1. **`eval_impl`** (`mlx/transforms.cpp:80–347`).
   - The depth-first search over inputs reads `status()`, `siblings()` and
     `event().valid()`.
   - It calls `detach()` only for inputs that are evaluated but still have a primitive (175).
   - It writes status and calls `detach()` only for arrays on the tape it is evaluating
     (298–307).
   - It calls `detach_event()` on an input only when that input's event is valid (257).
   - For an input that is already materialised (status `evaluated` or `available`, no
     primitive, no event), every one of these is a read.
2. **`array::is_available()` / `wait()`** (`mlx/array.cpp:132–153`). When the status is
   `evaluated`, these *write* it: they call `detach_event()` and `set_status(available)`.
   - `array::eval()` (array.cpp:155) calls `wait()` on any array that is not `unscheduled`.
   - `mlx::core::eval(outputs)` with no unscheduled outputs calls `x.wait()` on each one
     (`transforms.cpp:364–379`).
   - The first synchronous evaluation leaves an array at `evaluated`. It becomes `available`
     only on the next `wait`, `eval` or data access.
   - Conclusion: two threads that each call `eval()`, `item()` or `as_slice()` on the *same
     stored array* race on its status.
3. **Destruction** (`array.cpp:211–245`, `ArrayDesc::~ArrayDesc` from 277). The recursive
   input-release path reads `use_count()`. A weight that the model holds always has a count of
   at least 1, so no worker thread can run its destructor while the model exists.
4. **Donation** (`array.h:294`, `is_donatable`: `use_count() == 1`). A weight that the model
   holds can never be donated as an output buffer and overwritten.

## Conclusion

On this build, sharing the acoustic side is sound if these invariants hold:

1. **Materialised.** Every array that F0/N and the decoder store has been evaluated and
   detached (no primitive, no inputs, no pending event) before the first handle is shared. All
   of the layer constructors evaluate what they store (`m(..)` in `f0n.rs`, `materialize` in
   `istftnet.rs`, the `eval()` calls in `stft.rs`, `fftconv.rs` and `adain.rs`).
2. **No status writes during inference.** Nothing calls `eval` / `wait` / `item` / `as_slice` on
   a stored array while handles are live. Forward passes only build new graphs on top of the
   stored arrays and evaluate *their own* outputs. One hazard: an op that returns its input
   unchanged (`astype` to the same dtype, for example) passes a stored array through. If a
   forward pass then evaluated that result, it would write the stored array's status. No current
   forward pass returns a stored array.
3. **Sealed.** Only the crate can reach the layers:
   - `Kokoro`'s MLX fields (`text`, `f0n`, `decoder`, `precision`) are private (this review);
   - `SharedAcoustic`'s fields are private, and `Kokoro::shared_acoustic` is its only
     constructor;
   - `SharedAcoustic`'s methods (`acoustic_host`, `warm_up`, `f0n_shared`, `decode`) never
     return a stored array;
   - `set_precision`, the only method that replaces arrays after construction, takes
     `&mut Kokoro`, and the `&'a` borrow inside every live handle excludes that.
4. **Per-thread streams.** Each call builds every input and intermediate on the calling thread,
   on that thread's default stream (`Stream::thread_local_or_gpu`).

Invariant 2 is the weakest: it is a code-review rule, not a type-level guarantee. It can be
removed by sealing after construction. Call `eval()` a second time on every stored array (or
`wait()`, which mlx-rs does not expose). That promotes each array from `evaluated` to
`available` (`array.cpp:132–153`). From then on, `is_available()` and `wait()` only read, and
even a stray `eval()` on a stored array is race-free. Doing this needs a visitor over the stored
arrays in the acoustic files (see below).

The regression test `crates/kokoro-cli/tests/cli.rs` checks that `--acoustic-threads 1` and
`--acoustic-threads 3` give byte-identical output. It is evidence that the implementation
behaves, not part of the argument.

## Changes still needed in files this review did not touch

Status reported by the acoustic-side engineer (2026-12-09):
- **Done:**
  - item 2: the visitor exists on `F0NPredictor` and `Decoder`, but `Kokoro` does not call it
    yet;
  - item 3, except `fftconv::range_probe`, a diagnostic that is off by default and evaluates
    weights;
  - items 4–6;
  - `bench_acoustic.rs` seals its arrays (it evaluates each twice) before spawning threads.
- **Deferred:** item 1 (field privacy). The per-stage tests and examples use those fields.
  Invariant 3 rests on `Kokoro`'s private fields.
- **Done in `model.rs`:** `Kokoro::seal_acoustic` walks `for_each_array` from
  `from_weights_with` (every constructor) and `set_precision`, and evaluates every stored array
  twice. The first evaluation materialises (invariant 1); the second promotes the status to
  `available`, so invariant 2 no longer depends on code review. mlx-rs exposes no status getter,
  so materialisation is enforced by evaluating, not asserted by inspection.

These files belong to the acoustic-side work: `decoder.rs`, `f0n.rs`, `istftnet.rs`, `adain.rs`,
`fftconv.rs` and `stft.rs`.

1. **Make fields `pub(crate)` or private.**
   - `Decoder`: `encode`, `decode`, `f0_conv`, `n_conv`, `asr_res`, `generator`, `adain`.
   - `F0NPredictor`: `shared`, `f0`, `n`, `f0_proj`, `n_proj`, `adain`.
   - `Generator`, `AdainResBlk1d` / `AdaINResBlock1`, `Conv1d`, `ConvTranspose1d`, `Linear`
     (in `nn.rs`; owned here, but used through those files), and `FftConv1d`.

   `Kokoro`'s fields are private, so invariant 3 already holds without this. Narrowing the
   fields keeps code inside the crate honest too.
2. **Add a `for_each_array(&self, f: &mut dyn FnMut(&Array))` visitor** on `F0NPredictor` and
   `Decoder` (recursing into `Generator`, the AdaIN blocks and the FFT-conv / Winograd / STFT
   kernels). `Kokoro::from_weights_with` and `set_precision` would then call it to:
   - assert invariant 1: every array is materialised;
   - seal: run a second `eval()` so every status becomes `available`, which removes
     invariant 2.
3. **Never `eval` a stored array in a forward path.** The profiling `Stages::stage` in
   `istftnet.rs` evaluates intermediates, which is fine. Keep it that way.
4. **Validate kernel inputs at their boundary** (review 1.2): shapes, dtypes, frame counts and
   the `from_conv` parameters (`k`, `d`, `n`). `SharedAcoustic::decode` / `f0n_shared` and
   `HostTextOut::check` already check what enters through `model.rs`, but the kernels are
   `pub`.
5. **`set_fast(false)` should drop the FFT weights** (`self.fft = None`) rather than keep them
   resident.
6. **`examples/bench_acoustic.rs`** shares arrays across threads on its own. Check that it
   follows invariants 1–2, or route it through `SharedAcoustic`.

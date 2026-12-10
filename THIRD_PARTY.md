# Third-party code, data and assets

This file lists everything in this repository that is derived from someone else's work, and
everything it uses at run time without shipping it. Each crate's `NOTICE` file carries the
per-crate attribution. The project's own code is under the Apache License 2.0 (`LICENSE`).

## Code adapted into this repository

| what | origin | licence | where |
|---|---|---|---|
| English text frontend (G2P, lexicon, spaCy tokenizer/tagger port, num2words, chunking, eSpeak binding) and its tests | kokoro-rust by Misha Denil, <https://github.com/mdenil/kokoro-rust>, commit `f6f6dbc903fb46752ee661d0877d783a91209d38` | Apache-2.0 | `crates/kokoro-frontend/src/*`, `crates/kokoro-frontend/tests/*`, `oracle/frontend/*`, `scripts/frontend/*`. Each file header names its origin. See `crates/kokoro-frontend/NOTICE` |
| PyTorch checkpoint (zip + pickle) reader | kokoro-rust `src/torchpt.rs` | Apache-2.0 | `crates/kokoro-mlx/src/torchpt.rs`. Since adapted: MLX output, resource limits, checked arithmetic |
| CLI design (ordered parallel frontend, one WAV per text file) and the WAV header writer | kokoro-rust `src/cli.rs`, `src/ordered.rs`, `src/wav.rs` | Apache-2.0 | `crates/kokoro-cli/src/{engine,wav}.rs`, see `crates/kokoro-cli/NOTICE` |
| `sinf_u35`, `tanhf_u10` (purecfma variants) and the `Sleef_rempitabsp` Payne–Hanek table, ported operation by operation | SLEEF 3.9 (as vendored by PyTorch) | Boost Software License 1.0 | `crates/kokoro-mlx/src/istftnet.rs` (the "Port of SLEEF" section and `SLEEF_REMPITABSP`) |
| Real FFT of length 20 (`radf5` then `radf4`), replayed in a Metal kernel with the same operation order | pocketfft (C++ header-only version, as vendored by PyTorch; the same code family as NumPy's pocketfft), Max-Planck-Society | BSD-3-Clause | `crates/kokoro-mlx/src/stft.rs` |
| Single-precision `exp` / `tanh` polynomial approximations (range reduction and coefficients) | Cephes Mathematical Library, Stephen L. Moshier | Cephes terms: "may be used freely"; redistributed elsewhere (e.g. SciPy) under BSD-3-Clause with the author's permission | `crates/kokoro-mlx/src/cpu_math.rs` |
| MurmurHash3_x86_128 arithmetic (as in thinc's `numpy_ops.pyx`) | Austin Appleby (public domain), via thinc (MIT) | public domain / MIT | `crates/kokoro-frontend/src/spacy_tag.rs` |
| Python `str` predicate tables (`isalpha` etc.) | generated from CPython 3.12.13's Unicode 15.0.0 database by `oracle/frontend/gen_pyunicode.py` | Unicode License v3 (data) | `crates/kokoro-frontend/src/pyunicode.rs` |
| Folded Neural Engine + Metal hybrid generator architecture and Metal AdaIN/Snake/unshuffle/join kernels | kokoro-coreml by Matt Mireles, <https://github.com/mattmireles/kokoro-coreml> | Apache-2.0 | `crates/kokoro-mlx/src/ane_bridge.mm`, `crates/kokoro-mlx/src/ane.rs` (ported from Swift to Objective-C++ with sequential multi-function loading, 2-bucket LRU respecting Apple's 128-model ANE limit, per-branch command queues, and an opt-in ARM64 NEON CPU AdaIN/Snake path) |

Algorithms re-implemented from behaviour, with no code copied:
- kokoro 0.9.4 (Apache-2.0): the model's forward pass, `KPipeline` chunking.
- misaki 0.9.4 (Apache-2.0).
- spaCy 3.8 / thinc 8 (MIT).
- phonemizer (GPL-3.0): behaviour only.
- num2words (LGPL): behaviour only.
- StyleTTS 2 (MIT) and iSTFTNet: model architecture.

## Linked libraries

The kokoro-mlx and kokoro-cli binaries statically link:
- MLX v0.32.2 (MIT, © 2023 Apple Inc.);
- mlx-c (MIT), through mlx-sys 0.7.0;
- mlx-rs 0.34.0 (MIT OR Apache-2.0);
- the Rust crates listed in `Cargo.lock`. Each crate carries its own licence: mostly MIT or
  Apache-2.0, and rayon is MIT/Apache-2.0.

They also link Apple's Accelerate, CoreML, CoreVideo, Foundation, IOSurface and Metal frameworks dynamically; these ship with macOS.

## Run-time data and programs not included

- **Model and voices:** Kokoro-82M weights `kokoro-v1_0.pth`, `config.json` and `voices/*.pt`
  (hexgrad/Kokoro-82M, Apache-2.0). They are read from the user's Hugging Face cache or from
  `--model-dir`. `fixtures/` holds converted copies for the tests and is git-ignored, so it is
  not distributed.
- **Frontend data:**
  - misaki 0.9.4 lexicons (`us_gold.json`, `us_silver.json`; Apache-2.0);
  - en_core_web_sm 3.8.0 weights and tokenizer data, exported by
    `scripts/frontend/export_spacy_assets.py` (MIT).

  Both live in `fixtures/frontend` (git-ignored) or `--frontend-dir`.
- **eSpeak NG:** GPL-3.0-or-later. Used only for out-of-vocabulary words. It is loaded at run
  time with `dlopen` from a separate installation (for example Homebrew's `espeak-ng`). It is
  not linked at build time, compiled in, bundled or redistributed. A binary built from this
  repository contains no eSpeak NG code. If you distribute the program *together with* eSpeak
  NG, the GPL applies to that distribution.

## Licence obligations: status

Checked by reading the files under `crates/` and the notices above.

| obligation | status |
|---|---|
| Apache-2.0 §4(a): give recipients a copy of the licence | **Was unmet**: there was no licence text in the repository. `LICENSE` (Apache-2.0, copied from kokoro-rust's `LICENSE`) was added in this review. |
| Apache-2.0 §4(b): modified files carry prominent notices | Met. Every adapted file's header names its origin and says what changed. |
| Apache-2.0 §4(d): keep the origin's NOTICE | kokoro-rust has no NOTICE file. The attribution is in each crate's `NOTICE`. |
| Boost-1.0 (SLEEF): the copyright notices and the licence statement must be included in all source copies and derivative works (object code is exempt) | Met. `istftnet.rs` includes SLEEF's copyright notice and Boost-1.0 pointer, and the full licence text is reproduced below. Binaries are exempt. |
| BSD-3-Clause (pocketfft): keep the copyright notice, conditions and disclaimer in source; reproduce them in documentation for binaries | Met for source. `stft.rs` includes Max-Planck-Society's copyright and pointer, and the full notice is reproduced below. |
| Cephes | No licence text is required by Cephes's terms. Attribution is in `cpu_math.rs` and here. |
| MIT (MLX, mlx-c, mlx-rs, Rust crates): include the notice with copies, including binaries | Met for source, because the crates carry their own licences. A binary distribution must ship their notices, e.g. generated with `cargo about`; nothing in the repository does that yet. |
| Unicode License v3 (`pyunicode.rs` tables derived from Unicode data) | Met. `pyunicode.rs` carries the Unicode copyright and licence pointer, and the Unicode License v3 text is reproduced below. |
| GPL-3.0 (eSpeak NG) | Not triggered by this repository (dlopen, not distributed). |

## Licence texts

### SLEEF: Boost Software License 1.0

```
Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization
obtaining a copy of the software and accompanying documentation covered by
this license (the "Software") to use, reproduce, display, distribute,
execute, and transmit the Software, and to prepare derivative works of the
Software, and to permit third-parties to whom the Software is furnished to
do so, all subject to the following:

The copyright notices in the Software and this entire statement, including
the above license grant, this restriction and the following disclaimer,
must be included in all copies of the Software, in whole or in part, and
all derivative works of the Software, unless such copies or derivative
works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

### pocketfft: BSD-3-Clause

(The text below is from PyTorch 2.15's `third_party/pocketfft/LICENSE.md`.)

```
Copyright (C) 2010-2018 Max-Planck-Society
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Unicode Character Database: Unicode License v3

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

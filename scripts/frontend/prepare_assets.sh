#!/usr/bin/env bash
# Produce the native English frontend's data under fixtures/frontend/ (git-ignored) and verify
# every file against a pinned SHA-256:
#
#   fixtures/frontend/misaki-0.9.4/{us,gb}_{gold,silver}.json       copied from the installed misaki 0.9.4
#                                                                   (gb_* only for a test negative control)
#   fixtures/frontend/spacy-en_core_web_sm-3.8.0/*                  exported by export_spacy_assets.py
#
#   scripts/frontend/prepare_assets.sh [ASSETS_DIR]     (default: fixtures/frontend)
#
# Uses the reference venv (oracle/.venv, or $PYTHON). The pinned hashes are the ones Misha Denil's
# kokoro-rust pins (scripts/fetch_assets.sh, scripts/prepare_spacy_assets.sh); the export from
# spaCy 3.8.18 / thinc 8.3.14 here is byte-identical to his spaCy 3.8.14 / thinc 8.3.13 export.
# eSpeak NG is NOT copied: it is GPL-3.0-or-later and is only ever dlopen'ed at runtime from a
# separate installation (Homebrew, or the espeakng-loader copy inside the reference venv).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${1:-$ROOT/fixtures/frontend}
PY=${PYTHON:-$ROOT/oracle/.venv/bin/python}
[[ -x "$PY" ]] || { echo "$0: $PY not found (set PYTHON=/path/to/reference/venv/python)" >&2; exit 2; }

LEX="$OUT/misaki-0.9.4"
SPACY="$OUT/spacy-en_core_web_sm-3.8.0"
LEX_SHA="dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f  us_gold.json
de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475  us_silver.json
29e62f4b60261c88f7f3c2c7811ca3825978948090b72d2b27d565b729282f71  gb_gold.json
48131e2d92ccc41655f4543e87e0f938e71463eb5a54be7f0693bb712ebb6bce  gb_silver.json"
SPACY_SHA="b44b0bc0ddd7f742271bb37b4e494953499081cae3e19f14844aab544f9173b9  tokenizer.json
a9162bebd730179e56b6e85a39c5c71b1e925022ffe7e084e6958da8ce893169  lookups.json
3f7694e00ac35ef85e883ff54e52894f6cba6787e1d0499bd349a3e593bc18fb  symbols.json
dfddb78e16608d07741b0a9ee0d000337bbeda3c1732c02e72afe793609dcabb  base_norms.json
f80547c28eb8178bb4f4ab1928b90ebe7f1ca192d8a23877430c357ac55c07f6  model_structure.json
66a133a471e669bedc905373801464665971a562cbea20db347bec56e5e1e43c  tagger_weights.safetensors"

check() { (cd "$1" && echo "$2" | shasum -a 256 --check --quiet --status) 2>/dev/null; }

mkdir -p "$LEX" "$SPACY"
if check "$LEX" "$LEX_SHA"; then
  echo "ok (present)  $LEX"
else
  MDATA=$("$PY" -c 'import misaki, os; print(os.path.join(os.path.dirname(misaki.__file__), "data"))')
  cp "$MDATA/us_gold.json" "$MDATA/us_silver.json" "$MDATA/gb_gold.json" "$MDATA/gb_silver.json" "$LEX/"
  check "$LEX" "$LEX_SHA" || { echo "$0: misaki lexicons differ from the pinned 0.9.4 hashes" >&2; exit 1; }
  echo "ok (copied)   $LEX"
fi

if check "$SPACY" "$SPACY_SHA"; then
  echo "ok (present)  $SPACY"
else
  "$PY" "$ROOT/scripts/frontend/export_spacy_assets.py" "$SPACY"
  check "$SPACY" "$SPACY_SHA" || { echo "$0: exported spaCy files differ from the pinned hashes" >&2; (cd "$SPACY" && shasum -a 256 *) >&2; exit 1; }
  echo "ok (verified) $SPACY"
fi

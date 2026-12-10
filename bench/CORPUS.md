# Benchmark corpora

| file | lines | sha256 | source |
|---|---|---|---|
| `corpus_alice_ch1-3.txt` | 251 | `8108bc77fafd71a7ce0bd66c59c75bd591da205eb6855003971134866f9a8ece` | copied unchanged from kokoro-rust `bench/` |
| `corpus_alice_ch1.txt` | 65 | `0056b9459d75254713904f16e016b387ac27d30c3ed1441286ebbbfbdca92ddc` | copied unchanged from kokoro-rust `bench/` |
| `corpus_short.txt` | 30 | `9fec3f6c7f02013f15fabba2246e4fb0b9bd4c2cb0f2f4173bf1e7cb836275ef` | written for this project |

## Alice (from kokoro-rust)
Both Alice files were copied byte-for-byte from Misha Denil's kokoro-rust repository
(`reference/repos/kokoro-rust/bench/`, commit `f6f6dbc903fb46752ee661d0877d783a91209d38`). The
ch1–3 hash matches the one his `bench/CORPUS.md` and `docs/VALIDATION.md` publish, so speed
numbers on it are directly comparable with his.

His provenance notes, summarized: Lewis Carroll, *Alice's Adventures in Wonderland* (public
domain), Project Gutenberg eBook #11 (`https://www.gutenberg.org/cache/epub/11/pg11.txt`, sha256
`01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e`, fetched 2026-09-26). Chapter
bodies, paragraphs whitespace-normalized, split into sentences at terminal punctuation followed by an
uppercase letter / opening quote, one utterance per line, Gutenberg `_emphasis_` underscores removed;
otherwise exact (curly quotes, em-dashes, parentheses kept). Built with his
`bench/make_alice_full.py --chapters 3 pg11.txt corpus_alice_ch1-3.txt`; the first 65 lines of
ch1–3 are `corpus_alice_ch1.txt` exactly. Lines are 8–590 characters; long lines exceed 510 phonemes
and exercise upstream's chunking (KPipeline splits them into several model calls).

About 31.1 minutes of audio (ch1–3) and 10.9 minutes (ch1) with `af_heart` at speed 1.0.

## Short sentences (`corpus_short.txt`)
30 single sentences, 5–19 words each, for the interactive latency benchmark (time from text in
to the whole utterance's audio). Written for this project, no external source. Mixed content on
purpose: questions, exclamations, quotes, an em-dash, a semicolon, numbers / times / percentages /
ordinals / abbreviations (`72 degrees`, `3:45 PM`, `12%`, `Dr.`, `March 4th`, `250 grams`), a
tongue-twister, and plain narrative sentences. Each line is one KPipeline chunk.

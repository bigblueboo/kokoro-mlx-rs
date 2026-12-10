#!/usr/bin/env python3
"""Compare upstream durations (oracle/duration_probe.py -> *_up.jsonl) with ours
(examples/duration_probe.rs -> *_rust.jsonl). Prints a JSON summary; see bench/EQUIVALENCE.md.

    python3 bench/dur_check.py bench/results/dur/corpus_up.jsonl bench/results/dur/corpus_rust.jsonl

Reported per side (cpu = CpuTextSide, the default scheduler's text side; mlx = TextSide on the GPU):
  u            pre-division sums at speed 1: bitwise-equal tokens, max |diff|, max ulps
  pred_dur     chunk-speeds whose whole duration vector equals upstream's ("N equal of M"),
               and tokens that differ
  samples      chunk-speeds whose sample count (600 * sum(pred_dur)) equals upstream's
  margin       upstream's distance from each pre-rounding duration to the nearest rounding
               boundary (k + 0.5): the minimum, and how many tokens lie within 1e-3 / 1e-5
  mismatches   every differing token (chunk, speed, index, upstream value, our value)
"""
import json
import struct
import sys

import numpy as np


def f32(s):
    return np.float32(float(s))


def key(x):
    return struct.pack("<f", np.float32(x))


def ulps(a, b):
    ia = np.array([a], dtype=np.float32).view(np.int32)[0]
    ib = np.array([b], dtype=np.float32).view(np.int32)[0]
    return abs(int(ia) - int(ib))


def main(up_path, rust_path):
    up = {r["id"]: r for r in map(json.loads, open(up_path)) if r}
    ours = {r["id"]: r for r in map(json.loads, open(rust_path)) if r}
    missing = sorted(set(up) - set(ours))
    res = {"up": up_path, "ours": rust_path, "cases": len(up), "missing_cases": missing}
    margins = []
    side = {s: {"u_tokens": 0, "u_bitwise_equal": 0, "u_max_abs": 0.0, "u_max_ulps": 0,
                "chunk_speeds": 0, "pred_equal": 0, "samples_equal": 0, "tokens": 0,
                "tokens_differ": 0, "dur_bitwise_equal_tokens": 0, "mismatches": []}
            for s in ("cpu", "mlx")}
    n_chunks = 0
    for cid, u in up.items():
        o = ours.get(cid)
        if o is None:
            continue
        assert len(u["chunks"]) == len(o["chunks"]), cid
        for ci, (cu, co) in enumerate(zip(u["chunks"], o["chunks"])):
            assert cu["phonemes"] == co["phonemes"], (cid, ci)
            n_chunks += 1
            uu = [f32(x) for x in cu["u"]]
            for s in ("cpu", "mlx"):
                st = side[s]
                us = [f32(x) for x in co[f"u_{s}"]]
                assert len(us) == len(uu)
                st["u_tokens"] += len(uu)
                st["u_bitwise_equal"] += sum(key(a) == key(b) for a, b in zip(uu, us))
                st["u_max_abs"] = max(st["u_max_abs"], max(float(abs(a - b)) for a, b in zip(uu, us)))
                st["u_max_ulps"] = max(st["u_max_ulps"], max(ulps(a, b) for a, b in zip(uu, us)))
            ours_by_speed = {key(f32(x["speed"])): x for x in co["speeds"]}
            for sp_s, ru in cu["speeds"].items():
                sp = f32(sp_s)
                x = ours_by_speed[key(sp)]
                dur_u = [f32(d) for d in ru["dur"]]
                pred_u = ru["pred_dur"]
                for d in dur_u:
                    margins.append(abs(float(d) - (np.floor(float(d)) + 0.5)))
                for s in ("cpu", "mlx"):
                    st = side[s]
                    pred_o = x[f"{s}_pred"]
                    dur_o = [f32(d) for d in x[f"{s}_dur"]]
                    st["chunk_speeds"] += 1
                    st["tokens"] += len(pred_u)
                    st["pred_equal"] += pred_o == pred_u
                    st["samples_equal"] += sum(pred_o) == sum(pred_u)
                    st["dur_bitwise_equal_tokens"] += sum(key(a) == key(b) for a, b in zip(dur_u, dur_o))
                    for i, (a, b) in enumerate(zip(pred_u, pred_o)):
                        if a != b:
                            st["tokens_differ"] += 1
                            st["mismatches"].append({"case": cid, "chunk": ci, "speed": float(sp), "token": i,
                                                     "up_dur": float(dur_u[i]), "our_dur": float(dur_o[i]),
                                                     "up_pred": a, "our_pred": b,
                                                     "up_margin": margins[-len(dur_u) + i]})
    m = np.array(margins) if margins else np.array([np.inf])
    res["chunks"] = n_chunks
    res["upstream_margin"] = {"tokens": len(margins), "min": float(m.min()),
                              "below_1e-2": int((m < 1e-2).sum()), "below_1e-3": int((m < 1e-3).sum()),
                              "below_1e-4": int((m < 1e-4).sum()), "below_1e-5": int((m < 1e-5).sum())}
    for s in ("cpu", "mlx"):
        st = side[s]
        st["pred_dur"] = f"{st['pred_equal']} equal of {st['chunk_speeds']}"
        st["samples"] = f"{st['samples_equal']} equal of {st['chunk_speeds']}"
        st["u"] = f"{st['u_bitwise_equal']} bitwise equal of {st['u_tokens']} tokens"
        res[s] = st
    return res


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else None
    if out:
        json.dump(r, open(out, "w"), indent=1)
    short = {k: ({kk: vv for kk, vv in v.items() if kk != "mismatches"} | {"mismatches_shown": v["mismatches"][:5]}
                 if isinstance(v, dict) and "mismatches" in v else v) for k, v in r.items()}
    print(json.dumps(short, indent=1))

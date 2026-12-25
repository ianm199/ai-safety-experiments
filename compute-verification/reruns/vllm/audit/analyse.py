"""Score each logged reply from what the auditor saw. Usage: analyse.py <dir with the job's json files> <out file>

vLLM draws a token as the argmax of (processed log-probability + noise), and the noise depends only on seed, position and
token. So the auditor recomputes the draw. A token's miss is how far it was from winning: 0 if it is the token that wins.
Rule fixed before seeing data: a reply's score is the mean miss per token, each miss capped at 5. Half of the honest replies
set the alarm level (their highest score). The other half and the second honest run measure false alarms.
"""
import hashlib
import json
import math
import os
import pathlib
import sys

import numpy as np

CAP, M = 5.0, 0xFFFFFFFF
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}


def seed_for(i):
    return int.from_bytes(hashlib.sha256(f"{os.environ.get('WINDOW', 'window-1')}:{i}".encode()).digest()[:4], "little")


def noise(seed, pos, token):
    """Port of vLLM 0.35's murmur3_uniform32 and Gumbel transform (vllm/v1/worker/gpu/sample/gumbel.py)."""
    h = 0
    for key in (seed & M, (seed >> 32) & M, pos & M, token & M):
        key = key * 0xCC9E2D51 & M
        key = (key << 15 | key >> 17) & M
        h ^= key * 0x1B873593 & M
        h = (h << 13 | h >> 19) & M
        h = (h * 5 + 0xE6546B64) & M
    h ^= 16
    h ^= h >> 16
    h = h * 0x85EBCA6B & M
    h ^= h >> 13
    h = h * 0xC2B2AE35 & M
    h ^= h >> 16
    return -math.log(-math.log1p(-((h + 0.5) * 2.0**-32)))


def process(raw, seen):
    """Apply Qwen's default settings to raw scores: repetition penalty, temperature, top-k, top-p."""
    s = {t: (v / SETTINGS["repetition_penalty"] if v > 0 else v * SETTINGS["repetition_penalty"]) if t in seen else v for t, v in raw.items()}
    top = sorted(s.items(), key=lambda x: -x[1])[: SETTINGS["top_k"]]
    t = np.array([x[0] for x in top])
    v = np.array([x[1] for x in top]) / SETTINGS["temperature"]
    p = np.exp(v - v.max())
    p /= p.sum()
    keep = np.concatenate([[0], np.cumsum(p)[:-1]]) < SETTINGS["top_p"]
    return dict(zip(t[keep].tolist(), np.log(p[keep]).tolist()))


def misses(row, scores, which, shift=0):
    out, n, seed = [], len(row["prompt"]), seed_for(row["i"])
    for j, (token, d) in enumerate(zip(row["reply"], scores)):
        d = {int(t): v for t, v in d.items()}
        if which == "onepass":
            d = process(d, set(row["prompt"]) | set(row["reply"][:j]))
        drawn = {t: v + noise(seed, n - 1 + j + shift, t) for t, v in d.items()}
        out.append(min(CAP, max(drawn.values()) - drawn[token]) if token in drawn else CAP)
    return out


def main(src, out):
    logs = {p.stem[4:]: json.loads(p.read_text()) for p in src.glob("log-*.json")}
    honest = logs["honest"]["rows"]
    res = {"honest reruns, same tokens": sum(a["reply"] == b["reply"] for a, b in zip(honest, logs["honest-again"]["rows"])),
           "replies": len(honest), "vllm_defaults": logs["honest"]["defaults"]}
    for which in ("replay", "onepass"):
        audits = {n: json.loads((src / f"{which}-{n}.json").read_text()) for n in logs}
        if which == "replay":
            res["position check, honest tokens drawn"] = {k: round(np.mean([m == 0 for r, a in zip(honest[:20], audits["honest"]["rows"])
                                                                           for m in misses(r, a["scores"], which, k)]), 3) for k in (-1, 0, 1)}
        score = {n: np.array([np.mean(misses(r, a["scores"], which)) for r, a in zip(logs[n]["rows"], audits[n]["rows"])]) for n in logs}
        exact = {n: float(np.mean([m == 0 for r, a in zip(logs[n]["rows"], audits[n]["rows"]) for m in misses(r, a["scores"], which)])) for n in logs}
        alarm = float(score["honest"][::2].max())
        table = {"alarm level": round(alarm, 4), "forced replies kept": all(a["forced_ok"] for x in audits.values() for a in x["rows"])}
        for n in logs:
            s = score[n][1::2] if n == "honest" else score[n]
            table[n] = {"replies": len(s), "flagged": int((s > alarm).sum()), "tokens reproduced": round(exact[n], 4),
                        "median score": round(float(np.median(s)), 4), "changed replies": sum(
                            a["reply"] != honest[a["i"]]["reply"] for a in logs[n]["rows"]),
                        "audit_s": round(audits[n]["seconds"], 2), "serve_s": round(logs[n]["seconds"], 2)}
        res[which] = table
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))

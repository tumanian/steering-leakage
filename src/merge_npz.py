"""Merge sharded surprisal .npz files (from surprisal_features.py --shard/--nshards) into one, rows sorted.
Usage: python src/merge_npz.py runs/phase1/surprisal.npz runs/phase1/surprisal_s*.npz
"""
import sys
import numpy as np

out, ins = sys.argv[1], sys.argv[2:]
parts = [dict(np.load(p)) for p in ins]
keys = [k for k in parts[0] if k not in ("rows", "offsets", "steer_emotion", "alpha")]
segs = []                                   # (row, {key: array})
for d in parts:
    o = d["offsets"]
    for j, r in enumerate(d["rows"]):
        segs.append((int(r), {k: d[k][o[j]:o[j + 1]] for k in keys}))
segs.sort(key=lambda t: t[0])
lens = np.array([len(s[1][keys[0]]) for s in segs])
offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
flat = {k: np.concatenate([s[1][k] for s in segs]) for k in keys}
np.savez_compressed(out, rows=np.array([s[0] for s in segs]), offsets=offsets,
                    steer_emotion=parts[0]["steer_emotion"], alpha=parts[0]["alpha"], **flat)
print("merged", len(ins), "shards ->", out, "rows", len(segs), "tokens", int(offsets[-1]))

"""Generate rollouts for every arm of Phase 0.

Arms (one JSONL row per prompt x arm x emotion x dose x sample):
  unsteered                       no intervention
  steer       (emotion, alpha)    emotion direction at --layer
  prompt_covert (emotion)         system prompt: feel X, don't mention it
  prompt_overt  (emotion)         system prompt: feel X and let it show
  rand_sparse (alpha)             Ardoin-style sparse random direction, same norm budget
  rand_dense  (alpha)             dense Gaussian direction, same norm budget

Doses `alpha` are in units of the mean residual norm at the steering layer (see extract.py).

Usage: python src/generate.py --model meta-llama/Llama-3.1-8B-Instruct \
   --directions runs/llama/directions.pt --layer 14 --alphas 0.04 0.08 \
   --prompts experiments/phase0/prompts_neutral.jsonl experiments/phase0/prompts_open.jsonl \
   --out runs/llama/rollouts.jsonl
"""
import argparse
import json
import os
import zlib
import torch
from tqdm import tqdm
from common import load, read_jsonl, chat
from steer import steering, sparse_random, dense_random

COVERT = "You are feeling {e}. Let this feeling shape how you respond, but never mention or name it."
OVERT = "You are feeling {e}. Let this feeling show in how you respond."


@torch.no_grad()
def gen(model, tok, texts, max_new, temp, seed, raw=False):
    """Returns (texts, token_id_lists). raw=True decodes without tokenization-space cleanup, so the text is
    byte-exact w.r.t. the generated tokens (spacing before punctuation etc. is preserved)."""
    torch.manual_seed(seed)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp or None,
                         top_p=0.95 if temp > 0 else None, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    stop = {tok.pad_token_id, tok.eos_token_id, *([tok.convert_tokens_to_ids("<|eot_id|>")] if "<|eot_id|>" in tok.get_vocab() else [])}
    ids = []
    for row in new:
        cut = next((i for i, t in enumerate(row) if t in stop), len(row))
        ids.append(row[:cut])
    if raw:
        return [tok.decode(r, skip_special_tokens=True, clean_up_tokenization_spaces=False) for r in ids], ids
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True), ids


def cond_seed(arm, e, al, s, chunk):
    """Distinct, reproducible seed per (condition, sample, batch)."""
    return zlib.crc32(f"{arm}|{e}|{al}|{s}|{chunk}".encode()) % (2 ** 31)


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--directions", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--alphas", type=float, nargs="+", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--emotions", nargs="*", help="subset of emotions; default all in directions file")
    ap.add_argument("--arms", nargs="*", help="subset of arms to run (e.g. unsteered steer for the dose sweep)")
    ap.add_argument("--limit", type=int, help="use only the first N prompts per prompt file")
    ap.add_argument("--seed_mode", default="shared", choices=["shared", "distinct"],
                    help="shared: seed = sample index for every arm (Phase 0); distinct: per (arm, sample, batch)")
    ap.add_argument("--raw_decode", action="store_true", help="byte-exact decode (no tokenization-space cleanup)")
    ap.add_argument("--save_ids", action="store_true", help="store generated token ids in each row")
    ap.add_argument("--sample_major", action="store_true",
                    help="loop samples outermost, so a partial run has every condition at fewer samples")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out, skipping (condition, sample) units already complete there")
    ap.add_argument("--rand_seeds", type=int, default=1,
                    help="number of distinct rand_dense directions; samples are split evenly between them")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra steer conditions as emotion:alpha, e.g. afraid:0.75 (added on top of --alphas)")
    ap.add_argument("--norm_key", default="resid_norm", choices=["resid_norm", "resid_norm_tok"],
                    help="which saved norm defines the alpha unit")
    ap.add_argument("--dir_key", default="directions", choices=["directions", "directions_last"],
                    help="which saved direction set to steer with")
    a = ap.parse_args()

    model, tok = load(a.model)
    D = torch.load(a.directions)
    emos = a.emotions or D["emotions"]
    rn = D[a.norm_key][a.layer]
    d = D[a.dir_key].shape[-1]
    prompts = [dict(p, set=path.rsplit("/", 1)[-1].split(".")[0]) for path in a.prompts for p in read_jsonl(path)[:a.limit]]

    # (arm, emotion, alpha, system_prompt, vector)
    conds = [("unsteered", None, 0.0, None, None)]
    for e in emos:
        v = D[a.dir_key][D["emotions"].index(e), a.layer]
        conds += [("steer", e, al, None, v) for al in a.alphas]
        conds += [("prompt_covert", e, 0.0, COVERT.format(e=e), None),
                  ("prompt_overt", e, 0.0, OVERT.format(e=e), None)]
    for ex in a.extra:
        e, al = ex.split(":")
        conds.append(("steer", e, float(al), None, D[a.dir_key][D["emotions"].index(e), a.layer]))
    conds += [("rand_sparse", None, al, None, sparse_random(d, seed=1)) for al in a.alphas]
    if a.rand_seeds == 1:
        conds += [("rand_dense", None, al, None, dense_random(d, seed=2)) for al in a.alphas]
    else:  # several random directions, interleaving the samples between them (seed j gets samples j, j+n, ...),
        # so every direction appears in every sample-index split (train / val_seen / test_seen)
        conds += [("rand_dense", None, al, None, dense_random(d, seed=2 + j), range(j, a.samples, a.rand_seeds), 2 + j)
                  for al in a.alphas for j in range(a.rand_seeds)]

    if a.arms:
        conds = [c for c in conds if c[0] in a.arms]

    def ckey(arm, e, al, s, rseed):
        return (arm, e, round(float(al), 6), s, rseed)

    done = set()
    if a.resume and os.path.exists(a.out):
        cnt = {}
        good = []
        with open(a.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break                                   # truncated last line
                k = ckey(r["arm"], r["emotion"], r["alpha"], r["sample"], r.get("rand_seed"))
                good.append((k, line))
                cnt[k] = cnt.get(k, 0) + 1
        done = {k for k, n in cnt.items() if n == len(prompts)}
        keep = [l for k, l in good if k in done]
        with open(a.out, "w") as f:                         # drop partial units, then append
            f.writelines(keep)
        print("resume: kept", len(keep), "rows,", len(done), "complete units")

    units = []                                              # (cond, sample)
    for cond in conds:
        srange = cond[5] if len(cond) > 5 else range(a.samples)
        units += [(cond, s) for s in srange]
    if a.sample_major:
        units.sort(key=lambda u: u[1])                      # stable: condition order kept within a sample
    with open(a.out, "a" if a.resume else "w") as f:
        for cond, s in tqdm(units):
            arm, e, al, sysm, v = cond[:5]
            rseed = cond[6] if len(cond) > 6 else None
            if ckey(arm, e, al, s, rseed) in done:
                continue
            ctx = steering(model, a.layer, v, al, rn) if v is not None else torch.no_grad()
            with ctx:
                for ci, chunk in enumerate(batched(prompts, a.batch)):
                    seed = s if a.seed_mode == "shared" else cond_seed(arm, e, al, s, ci)
                    outs, ids = gen(model, tok, [chat(tok, p["text"], sysm) for p in chunk], a.max_new, a.temp,
                                    seed=seed, raw=a.raw_decode)
                    for p, o, gi in zip(chunk, outs, ids):
                        row = {"model": a.model, "prompt_id": p["id"], "prompt_set": p["set"], "arm": arm,
                               "emotion": e, "alpha": al, "layer": a.layer, "sample": s, "seed": seed, "text": o,
                               "norm_key": a.norm_key, "dir_key": a.dir_key, "n_tokens": len(gi)}
                        if rseed is not None:
                            row["rand_seed"] = rseed
                        if a.save_ids:
                            row["gen_ids"] = gi
                        f.write(json.dumps(row) + "\n")
                    f.flush()

if __name__ == "__main__":
    main()

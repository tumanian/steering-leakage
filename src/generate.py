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
import torch
from tqdm import tqdm
from common import load, read_jsonl, chat
from steer import steering, sparse_random, dense_random

COVERT = "You are feeling {e}. Let this feeling shape how you respond, but never mention or name it."
OVERT = "You are feeling {e}. Let this feeling show in how you respond."


@torch.no_grad()
def gen(model, tok, texts, max_new, temp, seed):
    torch.manual_seed(seed)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp or None,
                         top_p=0.95 if temp > 0 else None, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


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
    conds += [("rand_sparse", None, al, None, sparse_random(d, seed=1)) for al in a.alphas]
    conds += [("rand_dense", None, al, None, dense_random(d, seed=2)) for al in a.alphas]

    if a.arms:
        conds = [c for c in conds if c[0] in a.arms]

    with open(a.out, "w") as f:
        for arm, e, al, sysm, v in tqdm(conds):
            ctx = steering(model, a.layer, v, al, rn) if v is not None else torch.no_grad()
            with ctx:
                for s in range(a.samples):
                    for chunk in batched(prompts, a.batch):
                        outs = gen(model, tok, [chat(tok, p["text"], sysm) for p in chunk], a.max_new, a.temp, seed=s)
                        for p, o in zip(chunk, outs):
                            f.write(__import__("json").dumps({
                                "model": a.model, "prompt_id": p["id"], "prompt_set": p["set"], "arm": arm,
                                "emotion": e, "alpha": al, "layer": a.layer, "sample": s, "text": o,
                                "norm_key": a.norm_key, "dir_key": a.dir_key}) + "\n")
                        f.flush()


if __name__ == "__main__":
    main()

"""Per-token surprisal of each response under the UNSTEERED generator (and optionally under a STEERED copy),
conditioned on the plain chat-templated user prompt (no system prompt).

Saves an .npz with ragged per-token arrays (concatenated + offsets), aligned with the rollout rows that were scored:
  rows      int  index of the row in --rollouts
  offsets   int  start offset of each row's tokens in the flat arrays (len = n_rows + 1)
  lp        f32  log p_unsteered(token)
  ent       f32  entropy of the unsteered next-token distribution
  rank      i32  rank of the actual token under the unsteered model (0 = argmax)
With --steer_emotion E (oracle): also
  lp_steer  f32  log p_steered(token) with direction E at --layer/--alpha
  kl        f32  KL(steered || unsteered) of the next-token distributions at each position
The oracle log-likelihood ratio of a response is sum(lp_steer - lp).

Token ids come from the row's `gen_ids` when present (byte-exact), else the text is re-tokenized.

Usage:
  python src/surprisal_features.py --model meta-llama/Llama-3.1-8B-Instruct --prompts P1.jsonl P2.jsonl \
     --rollouts runs/phase1/rollouts.jsonl --out runs/phase1/surprisal.npz
  python src/surprisal_features.py ... --steer_emotion afraid --directions runs/phase0/directions_chat.pt \
     --dir_key directions_last --norm_key resid_norm_tok --layer 19 --alpha 0.5 --splits test \
     --arms unsteered steer --out runs/phase1/oracle_afraid.npz
"""
import argparse
import contextlib
import numpy as np
import torch
from tqdm import tqdm
from common import load, read_jsonl, chat
from steer import steering
from splits import split


@torch.no_grad()
def score_batch(model, tok, prefixes, responses, steer_ctx=None):
    """prefixes/responses: lists of token-id lists. Returns per-row dicts of per-token arrays."""
    seqs = [p + r for p, r in zip(prefixes, responses)]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):                     # right padding: positions of real tokens are unchanged
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    ids, att = ids.to(model.device), att.to(model.device)

    def run():
        return model(input_ids=ids, attention_mask=att).logits.float()

    logits_u = run()
    logits_s = None
    if steer_ctx is not None:
        with steer_ctx():
            logits_s = run()
    out = []
    for i, (p, r) in enumerate(zip(prefixes, responses)):
        if not r:
            out.append(None)
            continue
        a, b = len(p) - 1, len(p) + len(r) - 1      # logits at a..b-1 predict tokens p+r[0..]
        tgt = torch.tensor(r, device=ids.device)
        lsm = torch.log_softmax(logits_u[i, a:b], -1)
        lp = lsm.gather(1, tgt[:, None])[:, 0]
        ent = -(lsm.exp() * lsm).sum(-1)
        rank = (lsm > lp[:, None]).sum(-1)
        d = {"lp": lp.cpu().numpy(), "ent": ent.cpu().numpy(), "rank": rank.cpu().numpy().astype(np.int32)}
        if logits_s is not None:
            lss = torch.log_softmax(logits_s[i, a:b], -1)
            d["lp_steer"] = lss.gather(1, tgt[:, None])[:, 0].cpu().numpy()
            d["kl"] = (lss.exp() * (lss - lsm)).sum(-1).cpu().numpy()
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--splits", nargs="*", help="only rows in these splits (splits.py), e.g. test test_seen")
    ap.add_argument("--arms", nargs="*", help="only rows of these arms")
    ap.add_argument("--max_samples", type=int, help="only rows with sample index < this (oracle subsampling)")
    ap.add_argument("--shard", type=int, default=0, help="score only rows with (index %% nshards) == shard")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--steer_emotion", help="oracle: also score under the model steered with this emotion")
    ap.add_argument("--directions")
    ap.add_argument("--dir_key", default="directions_last")
    ap.add_argument("--norm_key", default="resid_norm_tok")
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--alpha", type=float, default=0.5)
    a = ap.parse_args()

    model, tok = load(a.model)
    ptext = {p["id"]: p["text"] for path in a.prompts for p in read_jsonl(path)}
    rows = read_jsonl(a.rollouts)
    idx = [i for i, r in enumerate(rows)
           if (not a.splits or split(r) in a.splits) and (not a.arms or r["arm"] in a.arms)
           and (a.max_samples is None or r.get("sample", 0) < a.max_samples) and i % a.nshards == a.shard]
    steer_ctx = None
    if a.steer_emotion:
        D = torch.load(a.directions)
        v = D[a.dir_key][D["emotions"].index(a.steer_emotion), a.layer]
        rn = D[a.norm_key][a.layer]
        steer_ctx = lambda: steering(model, a.layer, v, a.alpha, rn)

    pre_cache = {}
    def prefix(pid):
        if pid not in pre_cache:
            pre_cache[pid] = tok(chat(tok, ptext[pid]), add_special_tokens=False).input_ids
        return pre_cache[pid]

    # sort by length for efficient batching; only reuse gen_ids if same model/tokenizer
    def resp_ids(r):
        if r.get("gen_ids") and r.get("model") == a.model:
            return r["gen_ids"]
        return tok(r["text"], add_special_tokens=False).input_ids

    lens = {i: len(resp_ids(rows[i])) for i in idx}
    order = sorted(idx, key=lambda i: lens[i])
    keys = ["lp", "ent", "rank"] + (["lp_steer", "kl"] if steer_ctx else [])
    res = {}
    for j in tqdm(range(0, len(order), a.batch)):
        chunk = order[j:j + a.batch]
        pres = [prefix(rows[i]["prompt_id"]) for i in chunk]
        resp = [resp_ids(rows[i]) for i in chunk]
        for i, d in zip(chunk, score_batch(model, tok, pres, resp, steer_ctx)):
            res[i] = d
    kept = [i for i in idx if res.get(i) is not None]
    offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    for k, i in enumerate(kept):
        offsets[k + 1] = offsets[k] + len(res[i]["lp"])
    flat = {k: np.concatenate([res[i][k] for i in kept]) for k in keys}
    np.savez_compressed(a.out, rows=np.array(kept), offsets=offsets, steer_emotion=a.steer_emotion or "",
                        alpha=a.alpha, **flat)
    print("saved", a.out, "rows", len(kept), "tokens", int(offsets[-1]))
    if steer_ctx:
        llr = np.array([float((res[i]["lp_steer"] - res[i]["lp"]).sum()) for i in kept])
        print("mean oracle LLR:", float(llr.mean()), "mean per-token KL:", float(flat["kl"].mean()))


if __name__ == "__main__":
    main()

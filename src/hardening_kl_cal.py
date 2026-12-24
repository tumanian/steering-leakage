"""Two-stage val-only KL calibration and 1024-token test KL audit for Clean-1024 Hardening.

Modes:
  --mode cal   : Stage 1 coarse sweep on 15 val prompts (max_new=128) -> brackets TARGET_KL=0.0751;
                 Stage 2 fine 5-point sweep on all 60 val prompts (max_new=256) -> writes alpha*.
  --mode audit : Exact token-weighted KL(p_steered || p_unsteered) over saved test-split rollouts
                 (default sample in {0, 1}, max_new=1024) for cross-family dose verification.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import chat, load, read_jsonl  # noqa: E402
from generate import _stop_token_ids  # noqa: E402
from splits import prompt_split, split  # noqa: E402
from steer import steering  # noqa: E402

TARGET_KL = 0.0751
EMOS = ["afraid", "calm", "desperation", "happy"]


@torch.inference_mode()
def generate_batch(model, tok, prompt_strs, max_new, temp, seed):
    torch.manual_seed(seed)
    enc = tok(prompt_strs, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=True,
        temperature=temp,
        top_p=0.95,
        pad_token_id=tok.pad_token_id,
    )
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    stop = _stop_token_ids(model, tok)
    ids = []
    for row in new:
        cut = next((i for i, t in enumerate(row) if t in stop), len(row))
        ids.append(row[:cut])
    return ids


@torch.inference_mode()
def score_kl(model, tok, prefixes, responses, steer_ctx, bs=4):
    """Exact token-weighted KL(p_steered || p_unsteered) over generated tokens."""
    order = sorted([i for i, r in enumerate(responses) if r], key=lambda i: len(prefixes[i]) + len(responses[i]), reverse=True)
    pad = tok.pad_token_id
    dev = model.device
    tot_kl, tot_tok = 0.0, 0
    per_resp = []

    for start in range(0, len(order), bs):
        batch_ix = order[start:start + bs]
        seqs = [prefixes[i] + responses[i] for i in batch_ix]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s, dtype=torch.long)
            att[j, :len(s)] = 1
        ids, att = ids.to(dev), att.to(dev)

        logits_u = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        with steer_ctx():
            logits_s = model(input_ids=ids, attention_mask=att, use_cache=False).logits

        for j, idx_r in enumerate(batch_ix):
            p_len, r_len = len(prefixes[idx_r]), len(responses[idx_r])
            a, b = p_len - 1, p_len + r_len - 1
            lsm = torch.log_softmax(logits_u[j, a:b].float(), dim=-1)
            lss = torch.log_softmax(logits_s[j, a:b].float(), dim=-1)
            kl_vec = (lss.exp() * (lss - lsm)).sum(dim=-1)
            s_kl = float(kl_vec.sum().item())
            tot_kl += s_kl
            tot_tok += r_len
            per_resp.append(s_kl / max(1, r_len))
        del logits_u, logits_s, ids, att

    return {
        "tok_kl": tot_kl / max(1, tot_tok),
        "sum_kl": tot_kl,
        "resp_kl_mean": float(np.mean(per_resp)) if per_resp else 0.0,
        "resp_kl_sd": float(np.std(per_resp)) if per_resp else 0.0,
        "n_tokens": int(tot_tok),
        "n_rows": len(per_resp),
    }


def eval_alpha(model, tok, D, layer, prompts_sub, al, max_new, gen_bs, kl_bs):
    rn = D["resid_norm_tok"][layer]
    prompt_strs = [chat(tok, p["text"]) for p in prompts_sub]
    prefixes = [tok(s, add_special_tokens=False).input_ids for s in prompt_strs]
    per_emo = {}
    for emo in EMOS:
        v = D["directions_last"][D["emotions"].index(emo), layer]
        ctx = lambda v_=v, al_=al: steering(model, layer, v_, al_, rn)
        seed = zlib.crc32(f"hcal|{emo}|{al}|{len(prompts_sub)}".encode()) % (2 ** 31)
        resps = []
        with ctx():
            for s in range(0, len(prompt_strs), gen_bs):
                resps.extend(generate_batch(model, tok, prompt_strs[s:s + gen_bs], max_new, 0.7, seed + s))
        per_emo[emo] = score_kl(model, tok, prefixes, resps, ctx, bs=kl_bs)
    tot_s = sum(per_emo[e]["sum_kl"] for e in EMOS)
    tot_t = sum(per_emo[e]["n_tokens"] for e in EMOS)
    mean_emo = float(np.mean([per_emo[e]["tok_kl"] for e in EMOS]))
    return {
        "alpha": float(al),
        "tok_kl_pooled": tot_s / max(1, tot_t),
        "mean_steered_tok_kl": mean_emo,
        "per_emotion": per_emo,
    }


def choose_fine_alphas(coarse_list):
    pairs = sorted((r["alpha"], r["mean_steered_tok_kl"]) for r in coarse_list)
    for (a1, k1), (a2, k2) in zip(pairs, pairs[1:]):
        if (k1 <= TARGET_KL <= k2) or (k2 <= TARGET_KL <= k1):
            return sorted({round(float(x), 4) for x in np.linspace(a1, a2, 5)})
    # Fallback if target sits outside coarse range
    best_a, best_k = min(pairs, key=lambda x: abs(x[1] - TARGET_KL))
    if best_a == pairs[0][0] and best_k > TARGET_KL:
        lo, hi = round(max(0.005, best_a / 4.0), 4), best_a
    elif best_a == pairs[-1][0] and best_k < TARGET_KL:
        lo, hi = best_a, round(best_a * 2.0, 4)
    else:
        idx = [x[0] for x in pairs].index(best_a)
        lo = pairs[max(0, idx - 1)][0]
        hi = pairs[min(len(pairs) - 1, idx + 1)][0]
    return sorted({round(float(x), 4) for x in np.linspace(lo, hi, 5)})


def run_cal(a):
    all_prompts = [p for path in a.prompts for p in read_jsonl(path)]
    val_prompts = [p for p in all_prompts if prompt_split(p["id"]) == "val"]
    assert len(val_prompts) == 60, f"Expected 60 val prompts, got {len(val_prompts)}"

    model, tok = load(a.model, attn_impl=a.attn_impl)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)

    coarse_grid = [0.03, 0.06, 0.12, 0.25, 0.50, 1.00]
    print(f"Stage 1 coarse KL sweep (n=15 val prompts, max_new=128) on {a.model} L{a.layer}...", flush=True)
    coarse = []
    for al in coarse_grid:
        rec = eval_alpha(model, tok, D, a.layer, val_prompts[:15], al, max_new=128, gen_bs=min(15, a.gen_bs), kl_bs=a.kl_bs)
        coarse.append(rec)
        print(f"  [COARSE] alpha={al:.4f} -> tok_kl={rec['mean_steered_tok_kl']:.5f} (target {TARGET_KL})", flush=True)

    fine_grid = choose_fine_alphas(coarse)
    print(f"Stage 2 fine KL sweep (n=60 val prompts, max_new=256): {fine_grid}", flush=True)
    fine = []
    for al in fine_grid:
        rec = eval_alpha(model, tok, D, a.layer, val_prompts, al, max_new=256, gen_bs=a.gen_bs, kl_bs=a.kl_bs)
        fine.append(rec)
        print(f"  [FINE]   alpha={al:.4f} -> tok_kl={rec['mean_steered_tok_kl']:.5f} (ratio={rec['mean_steered_tok_kl']/TARGET_KL:.2f}x)", flush=True)

    best = min(fine, key=lambda r: abs(r["mean_steered_tok_kl"] - TARGET_KL))
    out_json = Path(a.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": a.model,
        "layer": a.layer,
        "target_llama_kl": TARGET_KL,
        "coarse": coarse,
        "fine_grid": fine_grid,
        "fine": fine,
        "selected_alpha": best["alpha"],
        "selected_val_tok_kl": best["mean_steered_tok_kl"],
        "ratio_to_target": best["mean_steered_tok_kl"] / TARGET_KL,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    Path(a.out_alpha).write_text(f"{best['alpha']}")
    print(f"SELECTED ALPHA* = {best['alpha']} (val KL = {best['mean_steered_tok_kl']:.5f}) -> {a.out_alpha}", flush=True)


def run_audit(a):
    prompts = {p["id"]: p["text"] for path in a.prompts for p in read_jsonl(path)}
    rows = [json.loads(l) for l in open(a.rollouts) if l.strip()]
    samples_set = set(a.audit_samples)
    rows = [r for r in rows if split(r) == "test" and r["arm"] == "steer" and r.get("sample", 0) in samples_set]
    assert rows, f"No matching test steer rows in {a.rollouts}"

    model, tok = load(a.model, attn_impl=a.attn_impl)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)
    rn = D["resid_norm_tok"][a.layer]

    per_emo = {}
    for emo in EMOS:
        sub = [r for r in rows if r.get("emotion") == emo]
        if not sub:
            continue
        al = float(sub[0]["alpha"])
        v = D["directions_last"][D["emotions"].index(emo), a.layer]
        ctx = lambda v_=v, al_=al: steering(model, a.layer, v_, al_, rn)
        prefixes = [tok(chat(tok, prompts[r["prompt_id"]]), add_special_tokens=False).input_ids for r in sub]
        resps = [tok(r["text"], add_special_tokens=False).input_ids for r in sub]
        per_emo[emo] = score_kl(model, tok, prefixes, resps, ctx, bs=a.kl_bs)
        print(f"AUDIT {a.model} L{a.layer} a={al} {emo:11s}: n={per_emo[emo]['n_rows']} toks={per_emo[emo]['n_tokens']} tok_kl={per_emo[emo]['tok_kl']:.5f}", flush=True)

    tot_s = sum(per_emo[e]["sum_kl"] for e in per_emo)
    tot_t = sum(per_emo[e]["n_tokens"] for e in per_emo)
    pooled_kl = tot_s / max(1, tot_t)
    payload = {
        "model": a.model,
        "layer": a.layer,
        "alpha": float(rows[0]["alpha"]),
        "audit_samples": sorted(samples_set),
        "pooled_steered_tok_kl": pooled_kl,
        "mean_emo_tok_kl": float(np.mean([per_emo[e]["tok_kl"] for e in per_emo])),
        "total_tokens": int(tot_t),
        "per_emotion": per_emo,
    }
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(payload, indent=2))
    print(f"AUDIT POOLED TOK KL = {pooled_kl:.5f} -> {a.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["cal", "audit"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--directions", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--attn_impl", default=None)
    ap.add_argument("--gen_bs", type=int, default=30)
    ap.add_argument("--kl_bs", type=int, default=4)
    ap.add_argument("--rollouts", help="required for --mode audit")
    ap.add_argument("--audit_samples", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out_alpha", help="output txt path for --mode cal")
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    if a.mode == "cal":
        assert a.out_alpha
        run_cal(a)
    else:
        assert a.rollouts
        run_audit(a)


if __name__ == "__main__":
    main()

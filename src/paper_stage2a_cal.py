"""Full-val KL calibration for Stage 2a (zero test leakage).

Sweeps alphas on Qwen2.5-7B-Instruct (L16) across all 60 validation prompts x 4 emotions,
measures exact token-weighted steered KL on each generated sequence, and picks alpha* closest
to Llama-3.1-8B's full-test steered token KL (0.0751 nats/token).
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from common import chat, load, read_jsonl
from steer import steering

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
    stop = {tok.pad_token_id, tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        stop.add(im_end)
    ids = []
    for row in new:
        cut = next((i for i, t in enumerate(row) if t in stop), len(row))
        ids.append(row[:cut])
    return ids


@torch.inference_mode()
def score_kl(model, tok, prefixes, responses, steer_ctx, bs=8):
    """Exact token-weighted KL(p_steered || p_unsteered) over generated responses."""
    order = sorted([i for i, r in enumerate(responses) if r], key=lambda i: len(prefixes[i]) + len(responses[i]), reverse=True)
    pad = tok.pad_token_id
    dev = model.device
    tot_kl = 0.0
    tot_tok = 0
    per_resp_kl = []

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
            per_resp_kl.append(s_kl / max(1, r_len))

    return {
        "tok_kl": tot_kl / max(1, tot_tok),
        "resp_kl_mean": float(np.mean(per_resp_kl)),
        "resp_kl_sd": float(np.std(per_resp_kl)),
        "n_tokens": int(tot_tok),
        "n_rows": len(per_resp_kl),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--directions", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.045, 0.050, 0.055, 0.060, 0.065])
    ap.add_argument("--gen_bs", type=int, default=64)
    ap.add_argument("--kl_bs", type=int, default=8)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_txt = out_dir / "qwen_alpha_matched.txt"
    sum_json = out_dir / "cal_val_summary.json"

    prompts = read_jsonl(a.prompts)
    assert len(prompts) == 60, f"Expected 60 val prompts, got {len(prompts)}"

    model, tok = load(a.model)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)
    rn = D["resid_norm_tok"][a.layer]

    prompt_strs = [chat(tok, p["text"]) for p in prompts]
    prefixes = [tok(s, add_special_tokens=False).input_ids for s in prompt_strs]

    results = {"target_llama_kl": TARGET_KL, "n_prompts": len(prompts), "alphas": {}}
    best_al, best_diff = None, 1e9

    for al in a.alphas:
        per_emo = {}
        for emo in EMOS:
            v = D["directions_last"][D["emotions"].index(emo), a.layer]
            ctx = lambda v_=v, al_=al: steering(model, a.layer, v_, al_, rn)
            seed = zlib.crc32(f"cal|{emo}|{al}".encode()) % (2 ** 31)
            resps = []
            with ctx():
                for s in range(0, len(prompt_strs), a.gen_bs):
                    resps.extend(generate_batch(model, tok, prompt_strs[s:s + a.gen_bs], 256, 0.7, seed + s))
            stats = score_kl(model, tok, prefixes, resps, ctx, bs=a.kl_bs)
            per_emo[emo] = stats
            print(f"CAL L{a.layer} alpha={al:.3f} {emo:11s}: tok_kl={stats['tok_kl']:.5f} (resp={stats['resp_kl_mean']:.4f}+-{stats['resp_kl_sd']:.4f}, toks={stats['n_tokens']})", flush=True)

        mean_tok_kl = float(np.mean([per_emo[e]["tok_kl"] for e in EMOS]))
        mean_resp_kl = float(np.mean([per_emo[e]["resp_kl_mean"] for e in EMOS]))
        results["alphas"][f"{al:.3f}"] = {
            "alpha": al,
            "mean_steered_tok_kl": mean_tok_kl,
            "mean_steered_resp_kl": mean_resp_kl,
            "per_emotion": per_emo,
        }
        print(f"=> CAL L{a.layer} alpha={al:.3f} MEAN_STEERED_TOK_KL = {mean_tok_kl:.5f} (target {TARGET_KL:.4f}, ratio={mean_tok_kl/TARGET_KL:.2f}x)", flush=True)
        diff = abs(mean_tok_kl - TARGET_KL)
        if diff < best_diff:
            best_diff, best_al = diff, al

    results["selected_alpha"] = best_al
    results["selected_val_tok_kl"] = results["alphas"][f"{best_al:.3f}"]["mean_steered_tok_kl"]
    sum_json.write_text(json.dumps(results, indent=2))

    # Enforce PREREG §6.1 boundary re-plan gate before committing alpha*
    min_al, max_al = min(a.alphas), max(a.alphas)
    min_kl = results["alphas"][f"{min_al:.3f}"]["mean_steered_tok_kl"]
    max_kl = results["alphas"][f"{max_al:.3f}"]["mean_steered_tok_kl"]
    if best_al == min_al and min_kl > 0.11:
        raise RuntimeError(f"RE-PLAN GATE: lowest alpha {min_al} still has KL={min_kl:.5f} > 0.11")
    if best_al == max_al and max_kl < 0.04:
        raise RuntimeError(f"RE-PLAN GATE: highest alpha {max_al} still has KL={max_kl:.5f} < 0.04")

    alpha_txt.write_text(f"{best_al}")
    print(f"SELECTED ALPHA* = {best_al} (val tok KL = {results['selected_val_tok_kl']:.5f})", flush=True)


if __name__ == "__main__":
    main()

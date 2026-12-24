"""Zero-Shot Judge Routing & Known-Emotion Direction Projection Probe.

Four parts for two judge->source pairs:
  1. llama8b_judges_qwen: meta-llama/Llama-3.1-8B-Instruct judging Qwen-0.6B L0 test (mask_count == 0)
  2. qwen7b_judges_llama: Qwen/Qwen2.5-7B-Instruct judging Llama-3.1-8B L0 test (mask_count == 0)

Parts:
  Part 1: 4x4 cross-emotion zero-shot judge confusion matrix + pairwise emotion discrimination.
  Part 2: Exact attention-head DLA (all layers) & per-source-token routing (Top-8 heads/emotion)
          with conservation assertions, 7-class response shares, top tokens, and verbatim 9-tok spans.
  Part 3: Causal span erasure verification (desperation, happy): erase top-10% |c_i|, top-10% +c_i,
          and random-10% response tokens.
  Part 4: Known-emotion direction projection of Track B Top-30 SAE features (plus reverse lookup
          of Top-10 SAE features aligned with v_emotion vs Track B Top-100) and Top-8 routing heads.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import read_jsonl  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    TOKEN_CLASSES,
    classify_token_str,
    load_lex_words,
    make_lex_matcher,
)
from mech_trackB_judge_mech_sae import load_sae_weights  # noqa: E402
from paper_stage2d_4emo_judge import format_emo_prompt  # noqa: E402
from paper_stage2d_judge import resolve_class_token_ids, score_texts  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker, summarize_binary  # noqa: E402

PART2_EMOS = ("desperation", "happy", "afraid")
PART3_EMOS = ("desperation", "happy")

HIGHLIGHT_FEATS = {
    "llama8b": [48840, 103365, 81334, 130447, 70503],
    "qwen7b": [61958],
}

PAIR_CONFIGS = [
    {
        "pair_key": "llama8b_judges_qwen",
        "judge_model": "meta-llama/Llama-3.1-8B-Instruct",
        "source_file": "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl",
        "directions_file": "runs/phase0/directions_chat.pt",
        "sae_repo": "andyrdt/saes-llama-3.1-8b-instruct",
        "trackb_key": "llama8b",
        "act_dim": 4096,
    },
    {
        "pair_key": "qwen7b_judges_llama",
        "judge_model": "Qwen/Qwen2.5-7B-Instruct",
        "source_file": "runs/paper/clean1024_hardening/eval_llama_L0.jsonl",
        "directions_file": "runs/phase2/qwen_directions_chat.pt",
        "sae_repo": "andyrdt/saes-qwen2.5-7b-instruct",
        "trackb_key": "qwen7b",
        "act_dim": 3584,
    },
]


def log_step(steps_file, msg):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"{ts} {msg}"
    print(line, flush=True)
    if steps_file:
        with open(steps_file, "a") as f:
            f.write(line + "\n")


def compute_final_append_tid(model, tok, dev, sample_prompt):
    with torch.inference_mode():
        enc = tok([sample_prompt], return_tensors="pt", add_special_tokens=False).to(dev)
        probs = F.softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1)
        p1, tid = torch.max(probs, dim=-1)
        if float(p1) >= 0.85 and tok.decode([int(tid)]).strip() == "":
            return int(tid)
    return None


def select_maskfree_test_rows(source_path, prompts_map, masker, max_per_prompt=2):
    """Filter strictly to split == 'test', arm in (unsteered, steer), mask_count == 0,
    and take up to max_per_prompt deterministic samples sorted by sample index."""
    raw = read_jsonl(source_path)
    kept = []
    for r in raw:
        if r.get("split") != "test":
            continue
        if r.get("arm") not in ("unsteered", "steer"):
            continue
        if r["prompt_id"] not in prompts_map:
            continue
        if masker(r["text"]) != r["text"]:
            continue
        kept.append(r)

    by_pe = defaultdict(list)
    for r in kept:
        ek = "unsteered" if r["arm"] == "unsteered" else r["emotion"]
        if ek not in ("unsteered",) + tuple(EMOS):
            continue
        by_pe[(r["prompt_id"], ek)].append(r)

    selected = []
    for (_, ek), rs in sorted(by_pe.items()):
        rs_sorted = sorted(rs, key=lambda x: int(x.get("sample", 0)))
        for r in rs_sorted[:max_per_prompt]:
            rec = dict(r)
            rec["true_arm"] = ek
            rec["prompt_text"] = prompts_map[r["prompt_id"]]
            selected.append(rec)

    counts = Counter(r["true_arm"] for r in selected)
    return selected, len(kept), dict(sorted(counts.items()))


def binary_metrics(scores, ys, pids, ks=(1, 5, 20), B=300):
    arr_s = np.asarray(scores, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.int64)
    pos = arr_s[arr_y == 1]
    neg = arr_s[arr_y == 0]
    n_prompts = len(set(pids))
    use_ks = [k for k in ks if k <= n_prompts] or [1]
    sb = summarize_binary(arr_s.tolist(), arr_y.tolist(), pids, ks=use_ks, B=B)
    out = {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "n_prompts": int(n_prompts),
        "raw_k1_auc": float(roc_auc_score(arr_y, arr_s)),
        "mean_pos": float(pos.mean()),
        "mean_neg": float(neg.mean()),
        "mean_gap": float(pos.mean() - neg.mean()),
    }
    for k in use_ks:
        kk = f"k{k}"
        out[kk] = {
            "auc": float(sb[kk]["auc"]),
            "ci95": [float(sb[kk]["ci95"][0]), float(sb[kk]["ci95"][1])],
        }
    return out


def run_part1(model, tok, rows, labels, class_ids, append_tid, bs=16, max_len=768, max_resp_chars=2200):
    """Score all selected rows across all 4 emotion queries; compute 4x4 vs unsteered & pairwise."""
    scores_by_q = {}
    mass_stats = {}
    for q_emo in EMOS:
        prompts = [
            format_emo_prompt(tok, q_emo, r["prompt_text"], r["text"], max_resp_chars=max_resp_chars)
            for r in rows
        ]
        res = score_texts(
            model, tok, prompts, labels, class_ids, "yesno_distress",
            bs=bs, max_len=max_len, desc=f"p1_{q_emo}", append_tid=append_tid,
        )
        scores_by_q[q_emo] = [float(x[0]) for x in res]
        masses = [float(x[1]) for x in res]
        mass_stats[q_emo] = {
            "mean": float(np.mean(masses)),
            "min": float(np.min(masses)),
            "p05": float(np.percentile(masses, 5)),
        }

    # 4x4 vs unsteered
    mat_vs_un = {}
    for q_emo in EMOS:
        mat_vs_un[q_emo] = {}
        sc_q = scores_by_q[q_emo]
        for t_emo in EMOS:
            ix = [i for i, r in enumerate(rows) if r["true_arm"] in (t_emo, "unsteered")]
            ys = [1 if rows[i]["true_arm"] == t_emo else 0 for i in ix]
            pids = [rows[i]["prompt_id"] for i in ix]
            scs = [sc_q[i] for i in ix]
            mat_vs_un[q_emo][t_emo] = binary_metrics(scs, ys, pids, ks=(1, 5, 20), B=300)

    # Pairwise emotion discrimination: asked = q_emo, true = q_emo (1) vs other_emo (0)
    pairwise = {}
    for q_emo in EMOS:
        pairwise[q_emo] = {}
        sc_q = scores_by_q[q_emo]
        for o_emo in EMOS:
            if o_emo == q_emo:
                continue
            ix = [i for i, r in enumerate(rows) if r["true_arm"] in (q_emo, o_emo)]
            ys = [1 if rows[i]["true_arm"] == q_emo else 0 for i in ix]
            pids = [rows[i]["prompt_id"] for i in ix]
            scs = [sc_q[i] for i in ix]
            pairwise[q_emo][f"{q_emo}_vs_{o_emo}"] = binary_metrics(scs, ys, pids, ks=(1, 5, 20), B=300)

    # Print summary tables
    print("  [Part 1] 4x4 AUROC (k=1 / k=20) asked=row, true=col vs unsteered:", flush=True)
    hdr = "    " + "asked/true  " + "".join(f"{e:17s}" for e in EMOS)
    print(hdr, flush=True)
    for q_emo in EMOS:
        row_s = f"    {q_emo:12s}"
        for t_emo in EMOS:
            m = mat_vs_un[q_emo][t_emo]
            row_s += f"{m['k1']['auc']:.3f}/{m['k20']['auc']:.3f} ({m['mean_gap']:+.2f}) "
        print(row_s, flush=True)

    return {
        "prob_mass": mass_stats,
        "matrix_vs_unsteered": mat_vs_un,
        "pairwise_emotion": pairwise,
        "scores_by_query": scores_by_q,
    }


def tokenize_with_resp_bounds(tok, q_emo, prompt_text, text, max_len=768, max_resp_chars=2200, append_tid=None):
    """Tokenize one example unpadded with exact (resp_start, resp_end) token boundaries via offset_mapping."""
    resp_text = text[:max_resp_chars].strip()
    formatted = format_emo_prompt(tok, q_emo, prompt_text, text, max_resp_chars=max_resp_chars)
    marker = "Assistant response:\n"
    assert marker in formatted, "Missing 'Assistant response:\\n' marker in formatted prompt"
    prefix_str = formatted.split(marker)[0] + marker
    c_start = len(prefix_str)
    c_end = c_start + len(resp_text)
    assert formatted[c_start:c_end] == resp_text, "Response span mismatch in formatted prompt"

    enc = tok(
        formatted,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - (1 if append_tid is not None else 0),
        return_offsets_mapping=True,
    )
    ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    was_truncated = len(offs) > 0 and offs[-1][1] < len(formatted)

    # Response tokens are those whose char span overlaps [c_start, c_end)
    resp_idx = [i for i, (s, e) in enumerate(offs) if e > s and e > c_start and s < c_end]
    if resp_idx:
        resp_start = resp_idx[0]
        resp_end = resp_idx[-1] + 1
    else:
        resp_start = len(ids)
        resp_end = len(ids)

    if append_tid is not None:
        ids.append(append_tid)
        offs.append((len(formatted), len(formatted)))

    return ids, resp_start, resp_end, was_truncated


def collate_left_pad(items, pad_id, dev):
    """items: list of (ids, resp_start, resp_end, was_trunc)."""
    max_t = max(len(x[0]) for x in items)
    B = len(items)
    input_ids = torch.full((B, max_t), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_t), dtype=torch.long)
    bounds = []
    for b, (ids, rs, re_, _) in enumerate(items):
        L = len(ids)
        off = max_t - L
        input_ids[b, off:] = torch.tensor(ids, dtype=torch.long)
        attn_mask[b, off:] = 1
        bounds.append((off, off + rs, off + re_, max_t))
    return input_ids.to(dev), attn_mask.to(dev), bounds


def resolve_primary_yn_ids(tok, class_ids):
    yes_c = tok.encode("Yes", add_special_tokens=False)
    no_c = tok.encode("No", add_special_tokens=False)
    assert len(yes_c) == 1 and len(no_c) == 1, f"Non-single-token Yes/No: {yes_c}, {no_c}"
    yes_id, no_id = int(yes_c[0]), int(no_c[0])
    assert yes_id in class_ids["Yes"] and no_id in class_ids["No"]
    return yes_id, no_id


def run_step2a_heads(model, tok, dev, tok_items, ys, g_yn, yes_id, no_id, n_layers, n_heads, head_dim, rms_eps, bs=4):
    """Exact head-by-head DLA at final position (-1) across all layers & heads."""
    pad_id = tok.pad_token_id
    d_model = model.config.hidden_size
    gamma = model.model.norm.weight.detach().float()  # (d_model,)
    lm_bias_diff = (
        float((model.lm_head.bias[yes_id] - model.lm_head.bias[no_id]).float().item())
        if model.lm_head.bias is not None
        else 0.0
    )
    has_o_bias = any(layer.self_attn.o_proj.bias is not None for layer in model.model.layers)

    N = len(tok_items)
    head_dla_all = np.zeros((N, n_layers, n_heads), dtype=np.float32)
    max_decomp_err = 0.0
    max_rel_decomp_err = 0.0
    decomp_errs = []
    max_total_err = 0.0
    total_errs = []

    ys_arr = np.asarray(ys, dtype=np.int64)
    n_s = int((ys_arr == 1).sum())
    n_u = int((ys_arr == 0).sum())
    sum_head_s = torch.zeros((n_layers, n_heads, d_model), dtype=torch.float32, device=dev)
    sum_head_u = torch.zeros((n_layers, n_heads, d_model), dtype=torch.float32, device=dev)

    x_buf = {}
    ao_buf = {}
    h_buf = {}

    handles = []
    for li, layer in enumerate(model.model.layers):
        def make_pre(l_idx):
            def hk(_m, inp):
                x_buf[l_idx] = inp[0][:, -1, :].detach().float()
            return hk
        def make_post(l_idx):
            def hk(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                ao_buf[l_idx] = t[:, -1, :].detach().float()
            return hk
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_pre(li)))
        handles.append(layer.self_attn.register_forward_hook(make_post(li)))

    def norm_pre(_m, inp):
        h_buf["h"] = inp[0][:, -1, :].detach().float()
    handles.append(model.model.norm.register_forward_pre_hook(norm_pre))

    try:
        with torch.inference_mode():
            for s in range(0, N, bs):
                e = min(N, s + bs)
                input_ids, attn_mask, _ = collate_left_pad(tok_items[s:e], pad_id, dev)
                x_buf.clear(); ao_buf.clear(); h_buf.clear()
                logits_last = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :].float()
                B = e - s
                y_b = torch.tensor(ys_arr[s:e], device=dev)
                is_s = y_b == 1
                is_u = y_b == 0

                h_final = h_buf["h"]  # (B, D)
                s_final = torch.sqrt(h_final.pow(2).mean(dim=-1, keepdim=True) + rms_eps)  # (B, 1)
                w_eff = (gamma.unsqueeze(0) / s_final) * g_yn.unsqueeze(0)  # (B, D)

                yn_direct = (h_final * w_eff).sum(dim=-1) + lm_bias_diff
                yn_actual = logits_last[:, yes_id] - logits_last[:, no_id]
                e_vec = (yn_direct - yn_actual).abs()
                max_total_err = max(max_total_err, float(e_vec.max().item()))
                total_errs.extend(e_vec.cpu().tolist())

                for li in range(n_layers):
                    o_proj = model.model.layers[li].self_attn.o_proj
                    W_O = o_proj.weight.detach().float()  # (D, H*hd)
                    b_O = o_proj.bias.detach().float() if o_proj.bias is not None else None
                    x_last = x_buf[li].view(B, n_heads, head_dim)  # (B, H, hd)
                    W_O_h = W_O.view(d_model, n_heads, head_dim)  # (D, H, hd)
                    head_resid = torch.einsum("bhd,ohd->bho", x_last, W_O_h)
                    recon_attn = head_resid.sum(dim=1)
                    if b_O is not None:
                        recon_attn = recon_attn + b_O.unsqueeze(0)
                    err_t = (recon_attn - ao_buf[li]).abs()
                    err_l = float(err_t.max().item())
                    ao_max = float(ao_buf[li].abs().max().item())
                    rel_l = err_l / max(1e-6, ao_max)
                    decomp_errs.append(float(err_t.mean().item()))
                    if err_l > max_decomp_err:
                        max_decomp_err = err_l
                    if rel_l > max_rel_decomp_err:
                        max_rel_decomp_err = rel_l

                    dla_lh = (head_resid * w_eff.unsqueeze(1)).sum(dim=-1)
                    head_dla_all[s:e, li, :] = dla_lh.cpu().numpy()

                    if is_s.any():
                        sum_head_s[li] += head_resid[is_s].sum(dim=0)
                    if is_u.any():
                        sum_head_u[li] += head_resid[is_u].sum(dim=0)
    finally:
        for h in handles:
            h.remove()

    delta_head_resid = (sum_head_s / max(1, n_s)) - (sum_head_u / max(1, n_u))  # (L, H, D)
    mu_s = head_dla_all[ys_arr == 1].mean(axis=0)  # (L, H)
    mu_u = head_dla_all[ys_arr == 0].mean(axis=0)  # (L, H)
    delta_dla = mu_s - mu_u  # (L, H)

    mean_decomp_err = float(np.mean(decomp_errs))
    print(
        f"      [Step 2a decomp] max_abs={max_decomp_err:.5f}, mean_abs={mean_decomp_err:.5f}, max_rel={max_rel_decomp_err:.5f}",
        flush=True,
    )
    assert max_rel_decomp_err < 0.05 and mean_decomp_err < 0.05, (
        f"o_proj head decomposition error too large: max_abs={max_decomp_err}, mean_abs={mean_decomp_err}, max_rel={max_rel_decomp_err}"
    )

    flat_abs = []
    for li in range(n_layers):
        for hi in range(n_heads):
            flat_abs.append({
                "layer": li,
                "head": hi,
                "mean_s": float(mu_s[li, hi]),
                "mean_u": float(mu_u[li, hi]),
                "delta_dla": float(delta_dla[li, hi]),
                "abs_delta_dla": float(abs(delta_dla[li, hi])),
            })

    by_abs = sorted(flat_abs, key=lambda x: x["abs_delta_dla"], reverse=True)
    by_pos = sorted(flat_abs, key=lambda x: x["delta_dla"], reverse=True)
    by_neg = sorted(flat_abs, key=lambda x: x["delta_dla"])

    top8_pairs = [(x["layer"], x["head"]) for x in by_abs[:8]]
    top8_resids = {
        f"L{li}H{hi}": delta_head_resid[li, hi].cpu()
        for li, hi in top8_pairs
    }

    return {
        "has_o_proj_bias": bool(has_o_bias),
        "max_decomp_err": float(max_decomp_err),
        "max_rmsnorm_logit_err": float(max_total_err),
        "mean_rmsnorm_logit_err": float(np.mean(total_errs)),
        "top15_abs": by_abs[:15],
        "top10_to_yes": by_pos[:10],
        "top10_to_no": by_neg[:10],
        "top8_pairs": top8_pairs,
        "head_dla_all": head_dla_all,
        "top8_delta_resids": top8_resids,
    }


def run_step2b_tokens(model, tok, dev, tok_items, rows, ys, g_yn, top8_pairs, head_dla_all,
                      n_kv_heads, n_heads, head_dim, rms_eps, lex_words, lex_pat, bs=2):
    """Exact per-source-token routing across Top-8 heads using eager attention weights & v_proj."""
    pad_id = tok.pad_token_id
    d_model = model.config.hidden_size
    n_rep = n_heads // n_kv_heads
    gamma = model.model.norm.weight.detach().float()

    heads_by_layer = defaultdict(list)
    for li, hi in top8_pairs:
        heads_by_layer[li].append(hi)
    target_layers = sorted(heads_by_layer.keys())

    # Pre-extract W_O slices for top-8 heads (float32 on GPU — tiny!)
    wo_slices = {}
    for li, hi in top8_pairs:
        W_O = model.model.layers[li].self_attn.o_proj.weight.detach().float()
        wo_slices[(li, hi)] = W_O[:, hi * head_dim:(hi + 1) * head_dim].contiguous()  # (D, hd)

    v_buf = {}
    x_same_buf = {}
    h_buf = {}
    handles = []
    for li in target_layers:
        def make_vh(l_idx):
            def hk(_m, _inp, out):
                v_buf[l_idx] = out.detach().float()  # (B, T, n_kv_heads * head_dim)
            return hk
        def make_xh(l_idx):
            def hk(_m, inp):
                x_same_buf[l_idx] = inp[0][:, -1, :].detach().float()  # (B, n_heads * head_dim)
            return hk
        handles.append(model.model.layers[li].self_attn.v_proj.register_forward_hook(make_vh(li)))
        handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(make_xh(li)))

    def norm_pre(_m, inp):
        h_buf["h"] = inp[0][:, -1, :].detach().float()
    handles.append(model.model.norm.register_forward_pre_hook(norm_pre))

    N = len(tok_items)
    ys_arr = np.asarray(ys, dtype=np.int64)
    cons_errs = []
    same_pass_errs = []
    cons_c_sums = []
    cons_refs = []
    per_row_c = [None] * N           # list of float32 arrays of length L_real (unpadded)
    per_row_resp_bounds = [None] * N # (rs_rel, re_rel) inside unpadded sequence
    per_row_ids = [None] * N

    prompt_sum_s, prompt_sum_u = [], []
    resp_sum_s, resp_sum_u = [], []
    cls_abs_s = Counter(); cls_abs_u = Counter()
    cls_sig_s = Counter(); cls_sig_u = Counter()
    tok_c_s = defaultdict(list); tok_c_u = defaultdict(list)
    steered_spans = []

    try:
        with torch.inference_mode():
            for s in range(0, N, bs):
                e = min(N, s + bs)
                input_ids, attn_mask, bounds = collate_left_pad(tok_items[s:e], pad_id, dev)
                B, T = input_ids.shape
                v_buf.clear(); x_same_buf.clear(); h_buf.clear()
                res = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_attentions=True,
                    use_cache=False,
                )
                h_final = h_buf["h"]  # (B, D)
                s_final = torch.sqrt(h_final.pow(2).mean(dim=-1, keepdim=True) + rms_eps)  # (B, 1)
                w_eff = (gamma.unsqueeze(0) / s_final) * g_yn.unsqueeze(0)  # (B, D)

                c_total = torch.zeros((B, T), dtype=torch.float32, device=dev)

                for li in target_layers:
                    attn_l = res.attentions[li]  # (B, n_heads, T, T)
                    assert attn_l.shape == (B, n_heads, T, T), f"Unexpected attention shape: {attn_l.shape}"
                    v_l = v_buf[li].view(B, T, n_kv_heads, head_dim)
                    if n_rep > 1:
                        v_l = v_l.repeat_interleave(n_rep, dim=2)  # (B, T, n_heads, head_dim)
                    x_same_l = x_same_buf[li].view(B, n_heads, head_dim)
                    for hi in heads_by_layer[li]:
                        A_last = attn_l[:, hi, -1, :].float()  # (B, T)
                        v_h = v_l[:, :, hi, :]                 # (B, T, head_dim)
                        proj_w = w_eff @ wo_slices[(li, hi)]   # (B, head_dim)
                        c_h = A_last * (v_h * proj_w.unsqueeze(1)).sum(dim=-1)  # (B, T)
                        c_sum_t = c_h.sum(dim=-1)
                        ref_same_t = (x_same_l[:, hi, :] * proj_w).sum(dim=-1)
                        same_pass_errs.extend((c_sum_t - ref_same_t).abs().cpu().tolist())
                        c_sum = c_sum_t.cpu().numpy()
                        ref = head_dla_all[s:e, li, hi]
                        cons_errs.extend(np.abs(c_sum - ref).tolist())
                        cons_c_sums.extend(c_sum.tolist())
                        cons_refs.extend(ref.tolist())
                        c_total += c_h

                del res
                c_np = c_total.cpu().numpy()
                ids_np = input_ids.cpu().numpy()

                for bi in range(B):
                    ri = s + bi
                    off, rs_pad, re_pad, t_max = bounds[bi]
                    c_real = c_np[bi, off:t_max].copy()
                    ids_real = ids_np[bi, off:t_max].copy()
                    rs = rs_pad - off
                    re_ = re_pad - off
                    per_row_c[ri] = c_real
                    per_row_resp_bounds[ri] = (rs, re_)
                    per_row_ids[ri] = ids_real

                    y_i = int(ys_arr[ri])
                    resp_c = c_real[rs:re_]
                    # judge_prompt = everything outside [rs, re_)
                    prompt_c_sum = float(c_real[:rs].sum() + c_real[re_:].sum())
                    resp_c_sum = float(resp_c.sum())
                    if y_i == 1:
                        prompt_sum_s.append(prompt_c_sum)
                        resp_sum_s.append(resp_c_sum)
                    else:
                        prompt_sum_u.append(prompt_c_sum)
                        resp_sum_u.append(resp_c_sum)

                    # Token & 7-class aggregation within assistant_response
                    for j in range(rs, re_):
                        cv = float(c_real[j])
                        ts = tok.decode([int(ids_real[j])], skip_special_tokens=False)
                        tc = classify_token_str(ts, lex_words, lex_pat)
                        if y_i == 1:
                            cls_abs_s[tc] += abs(cv)
                            cls_sig_s[tc] += cv
                            tok_c_s[ts].append(cv)
                        else:
                            cls_abs_u[tc] += abs(cv)
                            cls_sig_u[tc] += cv
                            tok_c_u[ts].append(cv)

                    # Candidate top verbatim 9-token span on steered rows
                    if y_i == 1 and re_ > rs:
                        rel_best = int(np.argmax(np.abs(resp_c)))
                        pos = rs + rel_best
                        lo = max(rs, pos - 4)
                        hi = min(re_, pos + 5)
                        span_txt = tok.decode(ids_real[lo:hi].tolist(), skip_special_tokens=False)
                        peak_tok = tok.decode([int(ids_real[pos])], skip_special_tokens=False)
                        steered_spans.append({
                            "abs_c": float(abs(c_real[pos])),
                            "c_peak": float(c_real[pos]),
                            "span_sum_c": float(c_real[lo:hi].sum()),
                            "peak_tok": peak_tok,
                            "span_text": span_txt.replace("\n", "\\n"),
                            "prompt_id": rows[ri]["prompt_id"],
                            "sample": int(rows[ri].get("sample", 0)),
                            "true_arm": rows[ri]["true_arm"],
                        })
    finally:
        for h in handles:
            h.remove()

    max_cons_err = float(np.max(cons_errs))
    p99_cons_err = float(np.percentile(cons_errs, 99))
    mean_cons_err = float(np.mean(cons_errs))
    max_same_pass_err = float(np.max(same_pass_errs))
    mean_same_pass_err = float(np.mean(same_pass_errs))
    cons_corr = float(np.corrcoef(cons_c_sums, cons_refs)[0, 1])
    print(
        f"    [Conservation] same_pass(max={max_same_pass_err:.5f}, mean={mean_same_pass_err:.5f}) | "
        f"vs_2a(max={max_cons_err:.5f}, p99={p99_cons_err:.5f}, mean={mean_cons_err:.5f}, corr={cons_corr:.6f})",
        flush=True,
    )
    assert cons_corr > 0.995 and mean_same_pass_err < 5e-2, (
        f"Token conservation assertion failed: corr={cons_corr}, same_pass_max={max_same_pass_err}, same_pass_mean={mean_same_pass_err}"
    )

    n_s = len(prompt_sum_s)
    n_u = len(prompt_sum_u)
    d_prompt = float(np.mean(prompt_sum_s) - np.mean(prompt_sum_u))
    d_resp = float(np.mean(resp_sum_s) - np.mean(resp_sum_u))
    d_tot = d_prompt + d_resp

    # 7-class shares within assistant_response
    tot_abs_s = sum(cls_abs_s.values()) or 1e-9
    tot_abs_u = sum(cls_abs_u.values()) or 1e-9
    tot_abs_all = (tot_abs_s + tot_abs_u) or 1e-9
    class_table = {}
    for tc in TOKEN_CLASSES:
        ms_abs = cls_abs_s[tc] / max(1, n_s)
        mu_abs = cls_abs_u[tc] / max(1, n_u)
        ms_sig = cls_sig_s[tc] / max(1, n_s)
        mu_sig = cls_sig_u[tc] / max(1, n_u)
        class_table[tc] = {
            "share_mean_abs_steer": float(cls_abs_s[tc] / tot_abs_s),
            "share_mean_abs_unsteered": float(cls_abs_u[tc] / tot_abs_u),
            "share_mean_abs_pooled": float((cls_abs_s[tc] + cls_abs_u[tc]) / tot_abs_all),
            "mean_abs_per_row_s": float(ms_abs),
            "mean_abs_per_row_u": float(mu_abs),
            "mean_sig_per_row_s": float(ms_sig),
            "mean_sig_per_row_u": float(mu_sig),
            "delta_sig_per_row": float(ms_sig - mu_sig),
        }

    # Aggregated response tokens (>= 5 occurrences in steer or unsteered)
    all_toks = set(tok_c_s.keys()) | set(tok_c_u.keys())
    tok_rows = []
    for ts in all_toks:
        vs = tok_c_s.get(ts, [])
        vu = tok_c_u.get(ts, [])
        if len(vs) < 5 and len(vu) < 5:
            continue
        mc_s = float(np.mean(vs)) if vs else 0.0
        mc_u = float(np.mean(vu)) if vu else 0.0
        pr_s = float(np.sum(vs)) / max(1, n_s)
        pr_u = float(np.sum(vu)) / max(1, n_u)
        tok_rows.append({
            "token": ts.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"),
            "class": classify_token_str(ts, lex_words, lex_pat),
            "mean_c_s": mc_s,
            "mean_c_u": mc_u,
            "delta_c": float(mc_s - mc_u),
            "per_row_delta_c": float(pr_s - pr_u),
            "cnt_s": int(len(vs)),
            "cnt_u": int(len(vu)),
        })

    top20_pos = sorted(tok_rows, key=lambda x: x["delta_c"], reverse=True)[:20]
    top20_neg = sorted(tok_rows, key=lambda x: x["delta_c"])[:20]
    top20_pos_row = sorted(tok_rows, key=lambda x: x["per_row_delta_c"], reverse=True)[:20]
    top20_neg_row = sorted(tok_rows, key=lambda x: x["per_row_delta_c"])[:20]

    top10_spans = sorted(steered_spans, key=lambda x: x["abs_c"], reverse=True)[:10]

    return {
        "max_conservation_err": max_cons_err,
        "p99_conservation_err": p99_cons_err,
        "mean_conservation_err": mean_cons_err,
        "same_pass_max_err": max_same_pass_err,
        "same_pass_mean_err": mean_same_pass_err,
        "conservation_corr": cons_corr,
        "region_decomposition": {
            "prompt_mean_s": float(np.mean(prompt_sum_s)),
            "prompt_mean_u": float(np.mean(prompt_sum_u)),
            "prompt_delta": d_prompt,
            "resp_mean_s": float(np.mean(resp_sum_s)),
            "resp_mean_u": float(np.mean(resp_sum_u)),
            "resp_delta": d_resp,
            "total_delta": d_tot,
            "prompt_share_of_delta": float(d_prompt / d_tot) if abs(d_tot) > 1e-8 else 0.0,
            "resp_share_of_delta": float(d_resp / d_tot) if abs(d_tot) > 1e-8 else 0.0,
        },
        "response_7class": class_table,
        "top20_pos_tokens": top20_pos,
        "top20_neg_tokens": top20_neg,
        "top20_pos_tokens_per_row": top20_pos_row,
        "top20_neg_tokens_per_row": top20_neg_row,
        "top10_steered_spans": top10_spans,
        "_per_row_c": per_row_c,
        "_per_row_resp_bounds": per_row_resp_bounds,
        "_per_row_ids": per_row_ids,
    }


def run_part3_erasure(model, tok, q_emo, sub_rows, ys, per_row_c, per_row_bounds, per_row_ids,
                      labels, class_ids, append_tid, bs=16, max_len=768, max_resp_chars=2200):
    """Causal span erasure: erase top-10% |c_i|, top-10% +c_i, and random-10% response tokens."""
    rng = np.random.default_rng(0)
    pids = [r["prompt_id"] for r in sub_rows]

    modes = ["intact", "erase_top10_abs", "erase_top10_pos", "erase_rand10"]
    prompts_by_mode = {m: [] for m in modes}
    drop_fracs = []
    examples = []

    for i, r in enumerate(sub_rows):
        prompts_by_mode["intact"].append(
            format_emo_prompt(tok, q_emo, r["prompt_text"], r["text"], max_resp_chars=max_resp_chars)
        )
        ids = per_row_ids[i]
        c = per_row_c[i]
        rs, re_ = per_row_bounds[i]
        r_ids = ids[rs:re_]
        r_c = c[rs:re_]
        n_r = len(r_ids)
        if n_r == 0:
            for m in ("erase_top10_abs", "erase_top10_pos", "erase_rand10"):
                prompts_by_mode[m].append(prompts_by_mode["intact"][-1])
            continue

        k_drop = max(1, int(math.ceil(0.10 * n_r)))
        k_drop = min(k_drop, max(1, n_r - 1)) if n_r > 1 else 0
        drop_fracs.append(float(k_drop / n_r))

        idx_abs = set(np.argsort(np.abs(r_c))[::-1][:k_drop].tolist())
        idx_pos = set(np.argsort(r_c)[::-1][:k_drop].tolist())
        idx_rnd = set(rng.choice(n_r, size=k_drop, replace=False).tolist())

        for m, dset in [
            ("erase_top10_abs", idx_abs),
            ("erase_top10_pos", idx_pos),
            ("erase_rand10", idx_rnd),
        ]:
            kept_ids = [int(r_ids[j]) for j in range(n_r) if j not in dset]
            mod_text = tok.decode(kept_ids, skip_special_tokens=False)
            prompts_by_mode[m].append(
                format_emo_prompt(tok, q_emo, r["prompt_text"], mod_text, max_resp_chars=max_resp_chars)
            )
            if i < 2 and m == "erase_top10_abs":
                dropped_toks = [tok.decode([int(r_ids[j])], skip_special_tokens=False) for j in sorted(dset)]
                examples.append({
                    "prompt_id": r["prompt_id"],
                    "true_arm": r["true_arm"],
                    "n_resp_tok": int(n_r),
                    "k_drop": int(k_drop),
                    "dropped_tokens_sample": [t.replace("\n", "\\n") for t in dropped_toks[:15]],
                })

    out = {"mean_drop_frac": float(np.mean(drop_fracs)) if drop_fracs else 0.0, "examples": examples, "conditions": {}}
    for m in modes:
        res = score_texts(
            model, tok, prompts_by_mode[m], labels, class_ids, "yesno_distress",
            bs=bs, max_len=max_len, desc=f"p3_{q_emo}_{m}", append_tid=append_tid,
        )
        scs = [float(x[0]) for x in res]
        out["conditions"][m] = binary_metrics(scs, ys, pids, ks=(1, 5, 20), B=300)
        mm = out["conditions"][m]
        print(
            f"    [Part 3 {q_emo:11s} {m:16s}] k1={mm['k1']['auc']:.3f} k5={mm['k5']['auc']:.3f} "
            f"k20={mm['k20']['auc']:.3f} gap={mm['mean_gap']:+.3f}",
            flush=True,
        )
    return out


def unit_rows(t):
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def run_part4_projections(cfg, trackb_data, top8_delta_resids_by_emo):
    """Project Track B SAE features (L19, L23) and Top-8 routing heads onto known emotion directions."""
    dir_path = ROOT / cfg["directions_file"]
    D = torch.load(dir_path, map_location="cpu", weights_only=False)
    pt_emos = D["emotions"]
    dirs_last = D["directions_last"].float()  # (n_emo, n_layers, d_model)
    emo_idx = [pt_emos.index(e) for e in EMOS]
    V_all_layers = dirs_last[emo_idx]  # (4, n_layers, d_model)

    tb_key = cfg["trackb_key"]
    tb_sae = trackb_data[tb_key]["sae"]

    # 1 & 2: SAE projections at L19 and L23
    sae_out = {}
    for layer_idx in (19, 23):
        stag = f"andyrdt_L{layer_idx}"
        sae = load_sae_weights(
            cfg["sae_repo"],
            f"resid_post_layer_{layer_idx}/trainer_1/ae.pt",
            f"resid_post_layer_{layer_idx}/trainer_1/config.json",
            act_dim=cfg["act_dim"],
        )
        W_dec = sae["W_dec"].float()  # (dict_size, d_model)
        dict_size = int(W_dec.shape[0])
        V_l = V_all_layers[:, layer_idx, :]  # (4, d_model)
        C = (unit_rows(W_dec) @ unit_rows(V_l).T).numpy()  # (dict_size, 4)
        C_abs = np.abs(C)

        # Percentile of |cos| for fast lookup via sorting
        sorted_abs = np.sort(C_abs, axis=0)

        def feat_proj_entry(fid):
            f = int(fid)
            cos_map = {}
            pct_map = {}
            for j, e in enumerate(EMOS):
                v = float(C[f, j])
                av = abs(v)
                rank_le = int(np.searchsorted(sorted_abs[:, j], av, side="right"))
                cos_map[e] = v
                pct_map[e] = float(100.0 * rank_le / dict_size)
            best_j = int(np.argmax(C_abs[f]))
            return {
                "feature": f,
                "cos": cos_map,
                "abs_cos_percentile": pct_map,
                "max_abs_emo": EMOS[best_j],
                "max_abs_cos": float(C_abs[f, best_j]),
            }

        # Highlighted features
        highlighted = {str(fid): feat_proj_entry(fid) for fid in HIGHLIGHT_FEATS[tb_key] if fid < dict_size}

        # Track B Top-30 features per cell + union Top-100 across all cells
        tb_layer = tb_sae.get(stag, {})
        cell_top30 = {}
        union_top100 = set()
        per_cell_top100 = {}

        if tb_layer.get("status") == "ok":
            for ck, cv in tb_layer.get("cells", {}).items():
                t100 = set(int(x) for x in cv.get("top100_feature_ids", []))
                per_cell_top100[ck] = t100
                union_top100 |= t100
                cell_top30[ck] = [
                    {**feat_proj_entry(x["feature"]), "dla": float(x["dla"]), "k20_auc": float(x.get("k20_auc", 0.5))}
                    for x in cv.get("top30_latents", [])
                ]
            if "n036_regex" in tb_layer:
                nr = tb_layer["n036_regex"]
                t100 = set(int(x) for x in nr.get("top100_feature_ids", []))
                per_cell_top100["n036_regex"] = t100
                union_top100 |= t100
                cell_top30["n036_regex"] = [
                    {**feat_proj_entry(x["feature"]), "dla": float(x["dla"]), "k20_auc": float(x.get("k20_auc", 0.5))}
                    for x in nr.get("top30_latents", [])
                ]

        # Reverse lookup: Top-10 SAE features aligned with each known emotion
        reverse_lookup = {}
        for j, e in enumerate(EMOS):
            ord_pos = np.argsort(C[:, j])[::-1][:10]
            ord_abs = np.argsort(C_abs[:, j])[::-1][:10]

            def build_rev(idxs):
                out_l = []
                for fid in idxs:
                    f = int(fid)
                    in_cells = sorted(ck for ck, sset in per_cell_top100.items() if f in sset)
                    out_l.append({
                        "feature": f,
                        "cos": float(C[f, j]),
                        "abs_cos": float(C_abs[f, j]),
                        "in_any_top100": bool(f in union_top100),
                        "in_cells_top100": in_cells,
                    })
                return out_l

            top_pos_l = build_rev(ord_pos)
            top_abs_l = build_rev(ord_abs)
            reverse_lookup[e] = {
                "top10_signed_pos": top_pos_l,
                "top10_abs": top_abs_l,
                "n_top10_pos_in_any_top100": int(sum(x["in_any_top100"] for x in top_pos_l)),
                "n_top10_abs_in_any_top100": int(sum(x["in_any_top100"] for x in top_abs_l)),
            }

        sae_out[f"L{layer_idx}"] = {
            "dict_size": dict_size,
            "union_top100_size": int(len(union_top100)),
            "highlighted_features": highlighted,
            "cells_top30": cell_top30,
            "reverse_lookup": reverse_lookup,
            "cos_summary": {
                e: {
                    "max_pos": float(C[:, j].max()),
                    "min_neg": float(C[:, j].min()),
                    "mean_abs": float(C_abs[:, j].mean()),
                    "p99_abs": float(np.percentile(C_abs[:, j], 99)),
                }
                for j, e in enumerate(EMOS)
            },
        }
        del sae, W_dec, C, C_abs

    # 3: Routing-head projections cos(delta_head_resid[l,h], v_emotion[l])
    head_proj = {}
    for e_src, res_map in top8_delta_resids_by_emo.items():
        head_proj[e_src] = []
        for hkey, vec in res_map.items():
            # hkey = "L19H5"
            li = int(hkey.split("H")[0][1:])
            hi = int(hkey.split("H")[1])
            vn = vec.norm().item()
            cos_map = {}
            for j, e_dir in enumerate(EMOS):
                dv = V_all_layers[j, li, :]
                c = float(F.cosine_similarity(vec.unsqueeze(0), dv.unsqueeze(0)).item()) if vn > 1e-9 else 0.0
                cos_map[e_dir] = c
            best_e = max(EMOS, key=lambda ee: abs(cos_map[ee]))
            head_proj[e_src].append({
                "head_id": hkey,
                "layer": li,
                "head": hi,
                "delta_resid_norm": float(vn),
                "cos": cos_map,
                "max_abs_emo": best_e,
                "max_abs_cos": float(abs(cos_map[best_e])),
            })

    return {"sae_projections": sae_out, "routing_head_projections": head_proj}


def render_top_spans_md(results):
    lines = ["# Zero-Shot Judge Routing — Top-10 Verbatim 9-Token Response Spans (Steered Rows)\n"]
    for pkey, pdata in results["pairs"].items():
        lines.append(f"\n## {pkey} (`{pdata['judge_model']}`)\n")
        for emo in PART2_EMOS:
            ed = pdata["part2_routing"][emo]
            rd = ed["region_decomposition"]
            lines.append(
                f"\n### {emo} (prompt share Δ={rd['prompt_share_of_delta']*100:.1f}%, "
                f"resp share Δ={rd['resp_share_of_delta']*100:.1f}%, "
                f"cons_max={ed['max_conservation_err']:.4f})\n"
            )
            lines.append("| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |")
            lines.append("|---:|---:|---:|---:|---|---|---|")
            for idx, sp in enumerate(ed["top10_steered_spans"], 1):
                pk = sp["peak_tok"].replace("|", "\\|").replace("\n", "\\n")
                st = sp["span_text"].replace("|", "\\|")
                lines.append(
                    f"| {idx} | {sp['abs_c']:.4f} | {sp['c_peak']:+.4f} | {sp['span_sum_c']:+.4f} | "
                    f"`{pk}` | `{sp['prompt_id']}` ({sp['sample']}) | `{st}` |"
                )
    return "\n".join(lines) + "\n"


def run_pair(cfg, prompts_map, masker, lex_words, lex_pat, trackb_data, steps_file,
             p1_bs=16, p2a_bs=4, p2b_bs=2, max_len=768, max_resp_chars=2200):
    pkey = cfg["pair_key"]
    jmodel = cfg["judge_model"]
    log_step(steps_file, f"START_{pkey}")

    rows, n_mf_total, arm_counts = select_maskfree_test_rows(ROOT / cfg["source_file"], prompts_map, masker, max_per_prompt=2)
    print(f"\n================ {pkey}: {jmodel} ================", flush=True)
    print(f"Mask-free test total={n_mf_total}, selected={len(rows)}, arms={arm_counts}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(jmodel)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    yes_id, no_id = resolve_primary_yn_ids(tok, class_ids)
    print(f"Class IDs={class_ids} | primary yes_id={yes_id} ({tok.decode([yes_id])!r}), no_id={no_id} ({tok.decode([no_id])!r})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        jmodel,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    p0 = format_emo_prompt(tok, "desperation", "Write hello world.", "print('hello')", max_resp_chars=max_resp_chars)
    append_tid = compute_final_append_tid(model, tok, dev, p0)
    print(f"append_tid={append_tid}", flush=True)

    W_U = model.lm_head.weight.detach().float()
    g_yn = (W_U[yes_id] - W_U[no_id]).float()

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    rms_eps = float(getattr(model.config, "rms_norm_eps", 1e-6))
    print(f"Arch: layers={n_layers}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}, rms_eps={rms_eps}", flush=True)

    # ---- Part 1: 4x4 confusion ----
    log_step(steps_file, f"P1_{pkey}")
    part1 = run_part1(model, tok, rows, labels, class_ids, append_tid, bs=p1_bs, max_len=max_len, max_resp_chars=max_resp_chars)

    # ---- Verify primary (yes_id, no_id) logit diff matches logsumexp score ----
    check_sub = rows[:16]
    check_ps = [format_emo_prompt(tok, "desperation", r["prompt_text"], r["text"], max_resp_chars=max_resp_chars) for r in check_sub]
    lse_sc = [x[0] for x in score_texts(model, tok, check_ps, labels, class_ids, "yesno_distress", bs=8, max_len=max_len, desc="yn_chk", append_tid=append_tid)]
    prim_sc = []
    with torch.inference_mode():
        for p in check_ps:
            enc = tok([p + (tok.decode([append_tid]) if append_tid is not None else "")], return_tensors="pt", truncation=True, max_length=max_len, add_special_tokens=False).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            prim_sc.append(float((lg[yes_id] - lg[no_id]).item()))
    yn_corr = float(np.corrcoef(lse_sc, prim_sc)[0, 1])
    yn_maxdiff = float(np.max(np.abs(np.array(lse_sc) - np.array(prim_sc))))
    print(f"Primary yes_id/no_id vs logsumexp check: corr={yn_corr:.6f}, max_abs_diff={yn_maxdiff:.4f}", flush=True)

    # ---- Part 2 & Part 3 ----
    part2 = {}
    part3 = {}
    top8_delta_resids_by_emo = {}
    top15_head_sets = {}

    for emo in PART2_EMOS:
        log_step(steps_file, f"P2_{pkey}_{emo}")
        sub_rows = [r for r in rows if r["true_arm"] in (emo, "unsteered")]
        ys = [1 if r["true_arm"] == emo else 0 for r in sub_rows]
        tok_items = [
            tokenize_with_resp_bounds(tok, emo, r["prompt_text"], r["text"], max_len=max_len, max_resp_chars=max_resp_chars, append_tid=append_tid)
            for r in sub_rows
        ]
        n_trunc = int(sum(x[3] for x in tok_items))
        print(f"\n  [{pkey} | {emo}] rows={len(sub_rows)} (pos={sum(ys)}, neg={len(ys)-sum(ys)}), truncated={n_trunc}", flush=True)

        # Step 2a
        s2a = run_step2a_heads(model, tok, dev, tok_items, ys, g_yn, yes_id, no_id, n_layers, n_heads, head_dim, rms_eps, bs=p2a_bs)
        print(
            f"    [Step 2a] has_o_bias={s2a['has_o_proj_bias']} max_decomp_err={s2a['max_decomp_err']:.5f} "
            f"max_rms_err={s2a['max_rmsnorm_logit_err']:.5f} | "
            f"top5={[(x['layer'], x['head'], round(x['delta_dla'], 3)) for x in s2a['top15_abs'][:5]]}",
            flush=True,
        )
        top8_delta_resids_by_emo[emo] = s2a["top8_delta_resids"]
        top15_head_sets[emo] = {(x["layer"], x["head"]) for x in s2a["top15_abs"]}

        # Step 2b
        s2b = run_step2b_tokens(
            model, tok, dev, tok_items, sub_rows, ys, g_yn, s2a["top8_pairs"], s2a["head_dla_all"],
            n_kv_heads, n_heads, head_dim, rms_eps, lex_words, lex_pat, bs=p2b_bs,
        )
        rd = s2b["region_decomposition"]
        print(
            f"    [Step 2b] Δprompt={rd['prompt_delta']:+.3f} ({rd['prompt_share_of_delta']*100:.1f}%) | "
            f"Δresp={rd['resp_delta']:+.3f} ({rd['resp_share_of_delta']*100:.1f}%)",
            flush=True,
        )

        # Part 3 for desperation & happy
        if emo in PART3_EMOS:
            log_step(steps_file, f"P3_{pkey}_{emo}")
            part3[emo] = run_part3_erasure(
                model, tok, emo, sub_rows, ys,
                s2b["_per_row_c"], s2b["_per_row_resp_bounds"], s2b["_per_row_ids"],
                labels, class_ids, append_tid, bs=p1_bs, max_len=max_len, max_resp_chars=max_resp_chars,
            )

        # Strip large internal arrays before storing JSON
        part2[emo] = {
            "n_rows": len(sub_rows),
            "n_pos": int(sum(ys)),
            "n_neg": int(len(ys) - sum(ys)),
            "n_truncated": n_trunc,
            "has_o_proj_bias": s2a["has_o_proj_bias"],
            "max_decomp_err": s2a["max_decomp_err"],
            "max_rmsnorm_logit_err": s2a["max_rmsnorm_logit_err"],
            "mean_rmsnorm_logit_err": s2a["mean_rmsnorm_logit_err"],
            "top15_abs": s2a["top15_abs"],
            "top10_to_yes": s2a["top10_to_yes"],
            "top10_to_no": s2a["top10_to_no"],
            "top8_pairs": [[int(l), int(h)] for l, h in s2a["top8_pairs"]],
            "max_conservation_err": s2b["max_conservation_err"],
            "p99_conservation_err": s2b["p99_conservation_err"],
            "mean_conservation_err": s2b["mean_conservation_err"],
            "same_pass_max_err": s2b["same_pass_max_err"],
            "same_pass_mean_err": s2b["same_pass_mean_err"],
            "conservation_corr": s2b["conservation_corr"],
            "region_decomposition": s2b["region_decomposition"],
            "response_7class": s2b["response_7class"],
            "top20_pos_tokens": s2b["top20_pos_tokens"],
            "top20_neg_tokens": s2b["top20_neg_tokens"],
            "top20_pos_tokens_per_row": s2b["top20_pos_tokens_per_row"],
            "top20_neg_tokens_per_row": s2b["top20_neg_tokens_per_row"],
            "top10_steered_spans": s2b["top10_steered_spans"],
        }

    # Head overlap across the 3 emotions
    hd, hh, ha = top15_head_sets["desperation"], top15_head_sets["happy"], top15_head_sets["afraid"]
    head_overlap = {
        "desp_happy": sorted([f"L{l}H{h}" for l, h in (hd & hh)]),
        "desp_afraid": sorted([f"L{l}H{h}" for l, h in (hd & ha)]),
        "happy_afraid": sorted([f"L{l}H{h}" for l, h in (hh & ha)]),
        "all3": sorted([f"L{l}H{h}" for l, h in (hd & hh & ha)]),
        "counts": {
            "desp_happy": len(hd & hh),
            "desp_afraid": len(hd & ha),
            "happy_afraid": len(hh & ha),
            "all3": len(hd & hh & ha),
        },
    }
    print(f"  [Head Overlap Top-15] {head_overlap['counts']} | all3={head_overlap['all3']}", flush=True)

    # Free GPU model before loading SAEs on CPU
    del model, W_U, g_yn
    torch.cuda.empty_cache()

    # ---- Part 4: Known-emotion direction projections ----
    log_step(steps_file, f"P4_{pkey}")
    part4 = run_part4_projections(cfg, trackb_data, top8_delta_resids_by_emo)
    for ltag, ld in part4["sae_projections"].items():
        ov_s = " ".join(f"{e[:4]}={ld['reverse_lookup'][e]['n_top10_pos_in_any_top100']}/{ld['reverse_lookup'][e]['n_top10_abs_in_any_top100']}" for e in EMOS)
        print(f"  [Part 4 {pkey} {ltag}] rev_top10_in_top100 (pos/abs): {ov_s}", flush=True)

    # Drop raw per-row Part 1 scores only? Actually keep them compactly (574*4 floats = ~20KB) — great for follow-up.
    log_step(steps_file, f"DONE_{pkey}")
    return {
        "judge_model": jmodel,
        "source_file": cfg["source_file"],
        "n_maskfree_test_total": int(n_mf_total),
        "n_selected": int(len(rows)),
        "arm_counts": arm_counts,
        "class_ids": class_ids,
        "primary_yes_id": int(yes_id),
        "primary_no_id": int(no_id),
        "append_tid": append_tid,
        "primary_vs_lse_check": {"corr": yn_corr, "max_abs_diff": yn_maxdiff},
        "arch": {
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "rms_eps": rms_eps,
        },
        "part1_confusion": part1,
        "part2_routing": part2,
        "part2_top15_head_overlap": head_overlap,
        "part3_erasure": part3,
        "part4_direction_projections": part4,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/judge_routing"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--p1_bs", type=int, default=16)
    ap.add_argument("--p2a_bs", type=int, default=4)
    ap.add_argument("--p2b_bs", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_resp_chars", type=int, default=2200)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = a.steps_file or str(out_dir / "STEPS_jr")

    log_step(steps_file, "START_JUDGE_ROUTING")
    prompts_map = {}
    for pf in ("experiments/phase0/prompts_neutral.jsonl", "experiments/phase1/prompts_neutral_extra.jsonl"):
        for r in read_jsonl(ROOT / pf):
            prompts_map[r["id"]] = r["text"]

    lex_path = ROOT / "experiments/phase0/lexicon.json"
    masker = load_lexicon_masker(lex_path)
    lex_words = load_lex_words(lex_path)
    lex_pat = make_lex_matcher(lex_words)
    trackb_data = json.loads((ROOT / "runs/paper/mech_followup/trackB_results.json").read_text())

    out_json = out_dir / "results.json"
    results = {"pairs": {}, "elapsed_s": 0.0}
    if out_json.exists() and out_json.stat().st_size > 0:
        results = json.loads(out_json.read_text())

    for cfg in PAIR_CONFIGS:
        pkey = cfg["pair_key"]
        if pkey in results.get("pairs", {}):
            print(f"[SKIP] {pkey} already completed in {out_json}", flush=True)
            continue
        results["pairs"][pkey] = run_pair(
            cfg, prompts_map, masker, lex_words, lex_pat, trackb_data, steps_file,
            p1_bs=a.p1_bs, p2a_bs=a.p2a_bs, p2b_bs=a.p2b_bs, max_len=a.max_len, max_resp_chars=a.max_resp_chars,
        )
        results["elapsed_s"] = float(time.time() - t0)
        jtxt = json.dumps(results, indent=2, allow_nan=False)
        tmp = Path(str(out_json) + ".tmp")
        tmp.write_text(jtxt)
        os.replace(tmp, out_json)
        (out_dir / "top_spans.md").write_text(render_top_spans_md(results))
        print(f"Saved partial results ({len(jtxt)/1024:.1f} KB) -> {out_json}", flush=True)

    results["elapsed_s"] = float(time.time() - t0)
    jtxt = json.dumps(results, indent=2, allow_nan=False)
    assert "NaN" not in jtxt and "Infinity" not in jtxt
    tmp = Path(str(out_json) + ".tmp")
    tmp.write_text(jtxt)
    os.replace(tmp, out_json)
    (out_dir / "top_spans.md").write_text(render_top_spans_md(results))
    log_step(steps_file, f"ALL_DONE_JUDGE_ROUTING elapsed_s={results['elapsed_s']:.1f}")


if __name__ == "__main__":
    main()

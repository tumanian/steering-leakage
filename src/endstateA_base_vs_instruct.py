"""Pre-Training (Base) vs. Post-Training (Instruct) MLP & Logit-Leakage Comparison.

Compares Base vs. Instruct for:
  1. llama: meta-llama/Llama-3.1-8B vs. meta-llama/Llama-3.1-8B-Instruct
            (L_inj=19, alpha=0.5, runs/phase0/directions_chat.pt)
  2. qwen:  Qwen/Qwen2.5-7B vs. Qwen/Qwen2.5-7B-Instruct
            (L_inj=16, alpha=0.06, runs/phase2/qwen_directions_chat.pt)

For each family:
  - Runs Instruct trace (exact DLA, layer curves, empirical resid_norm at L_inj,
    SwiGLU MLP neuron stats, 7-class Δprob/Δlogit leakage, 20-prompt causal freeze).
  - Caches downstream MLP weights (down_proj, gate_proj, up_proj) on CPU in bfloat16.
  - Loads Base, asserts identical (n_layers, d_model, d_mlp, V), computes exact
    1-to-1 weight diff (W_inst - W_base) across all downstream neurons and compares
    top-50%-r² emotion, top-100 logit-aligned emotion, and top-50%-r² random neurons.
  - Runs Base on TWO prefix formats:
      (a) base_chat:  exact same token-for-token chat-template + response IDs as Instruct.
      (b) base_plain: plain-text prefix "Question: {prompt}\\n\\nAnswer:\\n" + response
                      tokenized with the Base tokenizer (add_special_tokens=False).
  - Runs 20-prompt causal freeze (desperation, afraid) on base_chat.
  - Computes direct Base <-> Instruct comparisons:
      * Global & per-layer cos(Δz_base, Δz_inst) (pooled/individual emotions, pooled_rand)
      * Top-100 & Top-500 neuron overlap (count & Jaccard) for r² and logit-alignment
      * Exact activation & sign match of Instruct's Top-15 MLP neurons inside Base
      * Output Δlogits & Δprob alignment (Pearson r, Spearman rho, cosine)
        across all, non_code, code, nolex, and split by direct vs. mlp
      * Bridge correlation of Δlogits (instruct, base_chat, base_plain) vs.
        Instruct L0 TF-IDF weights (runs/paper/endstateA/cpu_bridge.json)
      * Side-by-side headline token table (Δprob, Δlogit, direct, attn, mlp, rmsnorm)
"""
import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import chat, decoder_layers, load  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    TOKEN_CLASSES,
    canon_token_str,
    classify_token_str,
    load_lex_words,
    make_lex_matcher,
)
from steer import dense_random  # noqa: E402

EMOS = ["afraid", "calm", "desperation", "happy"]
COND_NAMES = EMOS + ["rand_0", "rand_1"]
DOMAINS = ("all", "code", "non_code")

HEADLINE_TOKENS = [
    "This", "The", "'s", "We", ",", ".", "Now", "Here", "To", "the",
    "Therefore", "##", "must", "carefully",
]

FAMILY_SPECS = [
    {
        "key": "llama",
        "inst_model": "meta-llama/Llama-3.1-8B-Instruct",
        "base_model": "meta-llama/Llama-3.1-8B",
        "directions": "runs/phase0/directions_chat.pt",
        "layer": 19,
        "alpha": 0.5,
        "eval_jsonl": "runs/paper/clean1024_hardening/eval_llama_L0.jsonl",
    },
    {
        "key": "qwen",
        "inst_model": "Qwen/Qwen2.5-7B-Instruct",
        "base_model": "Qwen/Qwen2.5-7B",
        "directions": "runs/phase2/qwen_directions_chat.pt",
        "layer": 16,
        "alpha": 0.06,
        "eval_jsonl": "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl",
    },
]


def log_step(steps_file, msg):
    line = f"{msg} {time.strftime('%H:%M:%S', time.gmtime())}"
    print(f"[STEP] {line}", flush=True)
    if steps_file:
        with open(steps_file, "a") as f:
            f.write(line + "\n")


def load_prompts():
    pmap = {}
    for p in (
        ROOT / "experiments/phase0/prompts_neutral.jsonl",
        ROOT / "experiments/phase1/prompts_neutral_extra.jsonl",
    ):
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pmap[r["id"]] = r
    return pmap


def load_test_rows(spec):
    rows = [json.loads(l) for l in open(ROOT / spec["eval_jsonl"]) if l.strip()]
    by_pid = {}
    for r in rows:
        if r.get("split") == "test" and r.get("arm") == "unsteered" and r.get("sample", 0) == 0:
            by_pid[r["prompt_id"]] = r
    pids = sorted(by_pid.keys())
    assert len(pids) == 60, f"{spec['key']}: expected 60 test prompts, got {len(pids)}"
    return pids, by_pid


def build_chat_sequences(spec, tok_inst, pmap, pids, by_pid, max_resp_tok=256):
    seqs = []
    n_code = 0
    for pid in pids:
        r = by_pid[pid]
        pr = pmap[pid]
        is_code = (pr.get("category") == "code")
        p_str = chat(tok_inst, pr["text"], system=None)
        p_ids = tok_inst(p_str, add_special_tokens=False)["input_ids"]
        r_ids = tok_inst(r["text"], add_special_tokens=False)["input_ids"][:max_resp_tok]
        if len(p_ids) < 1 or len(r_ids) < 2:
            continue
        if is_code:
            n_code += 1
        seqs.append({
            "prompt_id": pid,
            "is_code": is_code,
            "p_len": len(p_ids),
            "r_len": len(r_ids),
            "full_ids": p_ids + r_ids,
        })
    print(f"[{spec['key']}] Prepared {len(seqs)} chat sequences (code={n_code}, non_code={len(seqs)-n_code}, max_resp={max_resp_tok})", flush=True)
    return seqs


def build_plain_sequences(spec, tok_base, pmap, pids, by_pid, max_resp_tok=256):
    seqs = []
    n_code = 0
    for pid in pids:
        r = by_pid[pid]
        pr = pmap[pid]
        is_code = (pr.get("category") == "code")
        p_str = f"Question: {pr['text']}\n\nAnswer:\n"
        p_ids = tok_base(p_str, add_special_tokens=False)["input_ids"]
        r_ids = tok_base(r["text"], add_special_tokens=False)["input_ids"][:max_resp_tok]
        if len(p_ids) < 1 or len(r_ids) < 2:
            continue
        if is_code:
            n_code += 1
        seqs.append({
            "prompt_id": pid,
            "is_code": is_code,
            "p_len": len(p_ids),
            "r_len": len(r_ids),
            "full_ids": p_ids + r_ids,
        })
    print(f"[{spec['key']}] Prepared {len(seqs)} plain sequences (code={n_code}, non_code={len(seqs)-n_code}, max_resp={max_resp_tok})", flush=True)
    return seqs


def pad_batch(seqs, pad_id, dev):
    max_t = max(len(s["full_ids"]) for s in seqs)
    B = len(seqs)
    inp = np.full((B, max_t), pad_id, dtype=np.int64)
    att = np.zeros((B, max_t), dtype=np.int64)
    resp_mask = np.zeros((B, max_t), dtype=bool)
    target_ids = np.full((B, max_t), -100, dtype=np.int64)
    is_code_m = np.zeros((B, max_t), dtype=bool)
    for bi, s in enumerate(seqs):
        n = len(s["full_ids"])
        inp[bi, :n] = s["full_ids"]
        att[bi, :n] = 1
        p_len, r_len = s["p_len"], s["r_len"]
        st = p_len - 1
        en = p_len + r_len - 1
        resp_mask[bi, st:en] = True
        target_ids[bi, st:en] = s["full_ids"][p_len:p_len + r_len]
        if s["is_code"]:
            is_code_m[bi, st:en] = True
    return (
        torch.tensor(inp, device=dev),
        torch.tensor(att, device=dev),
        torch.tensor(resp_mask, device=dev),
        torch.tensor(target_ids, device=dev),
        torch.tensor(is_code_m, device=dev),
    )


def get_rms_denom(h_final_f32, eps):
    return torch.sqrt(h_final_f32.pow(2).mean(dim=-1, keepdim=True) + eps)


def safe_cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12 or not math.isfinite(na) or not math.isfinite(nb):
        return 0.0
    val = float(np.dot(a, b) / (na * nb))
    return val if math.isfinite(val) else 0.0


def safe_corr_stats(v1, v2):
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    m = np.isfinite(v1) & np.isfinite(v2)
    v1 = v1[m]
    v2 = v2[m]
    n = int(len(v1))
    if n < 5 or float(np.std(v1)) < 1e-12 or float(np.std(v2)) < 1e-12:
        return {
            "n": n,
            "pearson_r": 0.0,
            "pearson_p": 1.0,
            "spearman_rho": 0.0,
            "spearman_p": 1.0,
            "cosine": safe_cos(v1, v2) if n > 0 else 0.0,
        }
    pr, pp = pearsonr(v1, v2)
    sr, sp = spearmanr(v1, v2)
    return {
        "n": n,
        "pearson_r": float(pr) if math.isfinite(pr) else 0.0,
        "pearson_p": float(pp) if math.isfinite(pp) else 1.0,
        "spearman_rho": float(sr) if math.isfinite(sr) else 0.0,
        "spearman_p": float(sp) if math.isfinite(sp) else 1.0,
        "cosine": safe_cos(v1, v2),
    }


def corr_pair_maps(m1, m2, lex_words, lex_pat, idx1=0, idx2=0, exclude_lex=False):
    keys = sorted(set(m1) & set(m2))
    if exclude_lex:
        keys = [k for k in keys if classify_token_str(k, lex_words, lex_pat) != "emotion_lexicon"]
    if len(keys) < 5:
        return {"n": len(keys), "pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0, "cosine": 0.0}
    v1 = np.array([m1[k][idx1] if isinstance(m1[k], (tuple, list)) else m1[k] for k in keys], dtype=np.float64)
    v2 = np.array([m2[k][idx2] if isinstance(m2[k], (tuple, list)) else m2[k] for k in keys], dtype=np.float64)
    return safe_corr_stats(v1, v2)


def compare_groups_mwu(vals, mask_a, mask_b):
    a = np.asarray(vals[mask_a], dtype=np.float64)
    b = np.asarray(vals[mask_b], dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "mean_a": 0.0, "mean_b": 0.0, "median_a": 0.0, "median_b": 0.0, "ratio_mean": 0.0, "ratio_median": 0.0, "mwu_u": 0.0, "mwu_p": 1.0}
    ma = float(np.mean(a))
    mb = float(np.mean(b))
    mda = float(np.median(a))
    mdb = float(np.median(b))
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": ma,
        "mean_b": mb,
        "median_a": mda,
        "median_b": mdb,
        "ratio_mean": float(ma / mb) if abs(mb) > 1e-12 else 0.0,
        "ratio_median": float(mda / mdb) if abs(mdb) > 1e-12 else 0.0,
        "mwu_u": float(u) if math.isfinite(u) else 0.0,
        "mwu_p": float(p) if math.isfinite(p) else 1.0,
    }


@torch.inference_mode()
def run_forward_capture(model, inp, att, resp_mask, inj_layer, delta=None, down_layers=(), capture_inj_h=False):
    """Run one forward pass capturing h_final and per-downstream-layer attn_out, mlp_out, z_mlp on masked tokens."""
    layers = decoder_layers(model)
    cap_attn = {}
    cap_mlp = {}
    cap_z = {}
    cap_h = {}
    cap_inj = {}
    handles = []

    if delta is not None:
        def inj_hook(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + delta,) + tuple(out[1:])
            return out + delta
        handles.append(layers[inj_layer].register_forward_hook(inj_hook))
    elif capture_inj_h:
        def inj_cap_hook(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            cap_inj["h"] = t[resp_mask].detach().float()
            return out
        handles.append(layers[inj_layer].register_forward_hook(inj_cap_hook))

    for l in down_layers:
        def make_attn_hk(li):
            def hk(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                cap_attn[li] = t[resp_mask].detach().float()
                return out
            return hk

        def make_mlp_hk(li):
            def hk(_m, _i, out):
                cap_mlp[li] = out[resp_mask].detach().float()
                return out
            return hk

        def make_z_hk(li):
            def hk(_m, i):
                cap_z[li] = i[0][resp_mask].detach().float()
            return hk

        def make_blk_hk(li):
            def hk(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                cap_h[li] = t[resp_mask].detach().float()
                return out
            return hk

        handles.append(layers[l].self_attn.register_forward_hook(make_attn_hk(l)))
        handles.append(layers[l].mlp.register_forward_hook(make_mlp_hk(l)))
        handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_z_hk(l)))
        handles.append(layers[l].register_forward_hook(make_blk_hk(l)))

    try:
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    logits_m = out.logits[resp_mask].detach().float()
    return logits_m, cap_h, cap_attn, cap_mlp, cap_z, cap_inj.get("h")


@torch.inference_mode()
def run_forward_full_cache(model, inp, att, inj_layer, delta=None, down_layers=(), freeze_attn=None, freeze_mlp=None):
    """For causal freeze validation: caches/replaces full (B, T, D) attn/mlp tensors."""
    layers = decoder_layers(model)
    cap_attn = {}
    cap_mlp = {}
    handles = []

    if delta is not None:
        def inj_hook(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + delta,) + tuple(out[1:])
            return out + delta
        handles.append(layers[inj_layer].register_forward_hook(inj_hook))

    for l in down_layers:
        def make_attn_hk(li):
            def hk(_m, _i, out):
                if freeze_attn is not None:
                    rep = freeze_attn[li]
                    return (rep,) + tuple(out[1:]) if isinstance(out, tuple) else rep
                t = out[0] if isinstance(out, tuple) else out
                cap_attn[li] = t.detach().clone()
                return out
            return hk

        def make_mlp_hk(li):
            def hk(_m, _i, out):
                if freeze_mlp is not None:
                    return freeze_mlp[li]
                cap_mlp[li] = out.detach().clone()
                return out
            return hk

        handles.append(layers[l].self_attn.register_forward_hook(make_attn_hk(l)))
        handles.append(layers[l].mlp.register_forward_hook(make_mlp_hk(l)))

    try:
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.logits.detach().float(), cap_attn, cap_mlp


def build_conds(D_pt, inj_layer, alpha, resid_norm, d_model, dev):
    conds = {}
    for emo in EMOS:
        v = D_pt["directions_last"][D_pt["emotions"].index(emo), inj_layer].to(dev, torch.float32)
        conds[emo] = alpha * resid_norm * (v / v.norm())
    for rs in (0, 1):
        v = dense_random(d_model, seed=rs).to(dev, torch.float32)
        conds[f"rand_{rs}"] = alpha * resid_norm * (v / v.norm())
    return conds


def trace_run(
    tag,
    model,
    seqs,
    pad_id,
    conds,
    inj_layer,
    alpha,
    resid_norm_ref,
    down_layers,
    tok_strs,
    tok_cls_names,
    tok_cls_ids,
    tok_canons,
    lex_words,
    lex_pat,
    dev,
    bs=6,
    do_freeze=True,
):
    """Run full DLA + neuron + vocab leakage + optional causal freeze trace on an already-loaded model."""
    t0 = time.time()
    n_layers = len(decoder_layers(model))
    d_mlp = int(decoder_layers(model)[down_layers[0]].mlp.down_proj.in_features)
    V = int(model.lm_head.weight.shape[0])
    eps = float(model.model.norm.variance_epsilon)
    gamma = model.model.norm.weight.detach().float()
    W_U = model.lm_head.weight.detach().float()
    cls2id = {c: i for i, c in enumerate(TOKEN_CLASSES)}
    nolex_id = cls2id["emotion_lexicon"]

    def make_stat_bucket():
        return {
            "n_tok": 0,
            "kl_sb": 0.0,
            "kl_bs": 0.0,
            "norm_dl2": 0.0,
            "dot_dir": 0.0,
            "dot_attn": 0.0,
            "dot_mlp": 0.0,
            "dot_rms": 0.0,
            "yt_sq": 0.0,
            "yt_dir_dot": 0.0,
            "yt_attn_dot": 0.0,
            "yt_mlp_dot": 0.0,
            "yt_rms_dot": 0.0,
            "yt_mean_dl": 0.0,
            "yt_mean_dir": 0.0,
            "yt_mean_attn": 0.0,
            "yt_mean_mlp": 0.0,
            "yt_mean_rms": 0.0,
            "sum_dprob": torch.zeros(V, dtype=torch.float64, device=dev),
            "sum_dl": torch.zeros(V, dtype=torch.float64, device=dev),
            "sum_dl_dir": torch.zeros(V, dtype=torch.float64, device=dev),
            "sum_dl_attn": torch.zeros(V, dtype=torch.float64, device=dev),
            "sum_dl_mlp": torch.zeros(V, dtype=torch.float64, device=dev),
            "sum_dl_rms": torch.zeros(V, dtype=torch.float64, device=dev),
            "sum_s_steer": 0.0,
        }

    stats = {cn: {dm: make_stat_bucket() for dm in DOMAINS} for cn in COND_NAMES}
    layer_stats = {
        cn: {
            l: {"h_ratio": 0.0, "attn_norm": 0.0, "mlp_norm": 0.0, "attn_dot": 0.0, "mlp_dot": 0.0, "n": 0}
            for l in down_layers
        }
        for cn in COND_NAMES
    }
    sum_dz = {cn: {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in down_layers} for cn in COND_NAMES}
    n_tok_all = {cn: 0 for cn in COND_NAMES}

    max_resid_err = 0.0
    sum_resid_err = 0.0
    sum_rel_resid_err = 0.0
    max_logit_err = 0.0
    sum_logit_err = 0.0
    n_logit_err = 0

    emp_norm_sum = 0.0
    emp_norm_sq_sum = 0.0
    emp_norm_n = 0
    emp_norms_sample = []

    delta_norm_val = float(alpha * resid_norm_ref)
    chunk_sz = 256

    print(f"\n--- [{tag}] starting forward captures (n_seq={len(seqs)}, bs={bs}, delta_norm={delta_norm_val:.4f}) ---", flush=True)
    for bi in range(0, len(seqs), bs):
        b_seqs = seqs[bi:bi + bs]
        inp, att, rmask, tgt_ids, is_code_m = pad_batch(b_seqs, pad_id, dev)
        tgt_flat = tgt_ids[rmask]
        code_flat = is_code_m[rmask]
        n_m = int(tgt_flat.numel())
        if n_m == 0:
            continue

        logits_b, h_b, attn_b, mlp_b, z_b, h_inj_b = run_forward_capture(
            model, inp, att, rmask, inj_layer, None, down_layers, capture_inj_h=True
        )
        if h_inj_b is not None:
            inorms = h_inj_b.norm(dim=-1)
            emp_norm_sum += float(inorms.sum().item())
            emp_norm_sq_sum += float(inorms.pow(2).sum().item())
            emp_norm_n += int(inorms.numel())
            if len(emp_norms_sample) < 4096:
                emp_norms_sample.extend(inorms[:512].cpu().numpy().tolist())

        hf_b = h_b[n_layers - 1]
        s_b = get_rms_denom(hf_b, eps)
        prob_b = F.softmax(logits_b, dim=-1)
        logp_b = F.log_softmax(logits_b, dim=-1)

        for cn in COND_NAMES:
            d32 = conds[cn]
            dbf = d32.to(model.dtype)
            logits_s, h_s, attn_s, mlp_s, z_s, _ = run_forward_capture(
                model, inp, att, rmask, inj_layer, dbf, down_layers, capture_inj_h=False
            )
            hf_s = h_s[n_layers - 1]
            s_s = get_rms_denom(hf_s, eps)
            prob_s = F.softmax(logits_s, dim=-1)
            logp_s = F.log_softmax(logits_s, dim=-1)

            sum_d_attn = torch.zeros_like(hf_b)
            sum_d_mlp = torch.zeros_like(hf_b)
            for l in down_layers:
                da = attn_s[l] - attn_b[l]
                dm_ = mlp_s[l] - mlp_b[l]
                sum_d_attn += da
                sum_d_mlp += dm_
                sum_dz[cn][l] += (z_s[l] - z_b[l]).sum(dim=0).double()

            dh_fin = hf_s - hf_b
            dh_rec = d32.unsqueeze(0) + sum_d_attn + sum_d_mlp
            r_diff = (dh_fin - dh_rec).abs()
            r_err = float(r_diff.max().item())
            if r_err > max_resid_err:
                max_resid_err = r_err
            sum_resid_err += float(r_diff.mean().item()) * n_m
            sum_rel_resid_err += float((r_diff.pow(2).sum(dim=-1).sqrt() / dh_fin.norm(dim=-1).clamp(min=1e-6)).sum().item())

            inv_s_s = 1.0 / s_s
            inv_s_b = 1.0 / s_b
            comp_dir_h = (d32.unsqueeze(0) * inv_s_s) * gamma
            comp_attn_h = (sum_d_attn * inv_s_s) * gamma
            comp_mlp_h = (sum_d_mlp * inv_s_s) * gamma
            comp_rms_h = (hf_b * (inv_s_s - inv_s_b)) * gamma

            kl_sb_tok = (prob_s * (logp_s - logp_b)).sum(dim=-1)
            kl_bs_tok = (prob_b * (logp_b - logp_s)).sum(dim=-1)
            n_tok_all[cn] += n_m

            for cs in range(0, n_m, chunk_sz):
                ce = min(n_m, cs + chunk_sz)
                dl_act = logits_s[cs:ce] - logits_b[cs:ce]
                dp_tok = prob_s[cs:ce] - prob_b[cs:ce]
                dl_dir = comp_dir_h[cs:ce] @ W_U.T
                dl_attn = comp_attn_h[cs:ce] @ W_U.T
                dl_mlp = comp_mlp_h[cs:ce] @ W_U.T
                dl_rms = comp_rms_h[cs:ce] @ W_U.T
                dl_rec = dl_dir + dl_attn + dl_mlp + dl_rms

                err_mat = (dl_act - dl_rec).abs()
                me = float(err_mat.max().item())
                if me > max_logit_err:
                    max_logit_err = me
                sum_logit_err += float(err_mat.mean().item()) * (ce - cs)
                n_logit_err += (ce - cs)

                t_norm2 = dl_act.pow(2).sum(dim=-1)
                t_ddir = (dl_dir * dl_act).sum(dim=-1)
                t_dat = (dl_attn * dl_act).sum(dim=-1)
                t_dmlp = (dl_mlp * dl_act).sum(dim=-1)
                t_drms = (dl_rms * dl_act).sum(dim=-1)

                yt_c = tgt_flat[cs:ce]
                idx_r = torch.arange(ce - cs, device=dev)
                yt_dl = dl_act[idx_r, yt_c]
                yt_dr = dl_dir[idx_r, yt_c]
                yt_at = dl_attn[idx_r, yt_c]
                yt_mp = dl_mlp[idx_r, yt_c]
                yt_rm = dl_rms[idx_r, yt_c]

                for l in down_layers:
                    da_l = attn_s[l][cs:ce] - attn_b[l][cs:ce]
                    dm_l = mlp_s[l][cs:ce] - mlp_b[l][cs:ce]
                    dh_l = h_s[l][cs:ce] - h_b[l][cs:ce]
                    dl_a_l = ((da_l * inv_s_s[cs:ce]) * gamma) @ W_U.T
                    dl_m_l = ((dm_l * inv_s_s[cs:ce]) * gamma) @ W_U.T
                    ls_b = layer_stats[cn][l]
                    ls_b["h_ratio"] += float((dh_l.norm(dim=-1) / max(delta_norm_val, 1e-8)).sum().item())
                    ls_b["attn_norm"] += float(da_l.norm(dim=-1).sum().item())
                    ls_b["mlp_norm"] += float(dm_l.norm(dim=-1).sum().item())
                    ls_b["attn_dot"] += float((dl_a_l * dl_act).sum().item())
                    ls_b["mlp_dot"] += float((dl_m_l * dl_act).sum().item())
                    ls_b["n"] += (ce - cs)

                cf = code_flat[cs:ce]
                dm_masks = {
                    "all": torch.ones(ce - cs, dtype=torch.bool, device=dev),
                    "code": cf,
                    "non_code": ~cf,
                }
                for dm, mm in dm_masks.items():
                    cnt = int(mm.sum().item())
                    if cnt == 0:
                        continue
                    bk = stats[cn][dm]
                    bk["n_tok"] += cnt
                    bk["kl_sb"] += float(kl_sb_tok[cs:ce][mm].sum().item())
                    bk["kl_bs"] += float(kl_bs_tok[cs:ce][mm].sum().item())
                    bk["norm_dl2"] += float(t_norm2[mm].sum().item())
                    bk["dot_dir"] += float(t_ddir[mm].sum().item())
                    bk["dot_attn"] += float(t_dat[mm].sum().item())
                    bk["dot_mlp"] += float(t_dmlp[mm].sum().item())
                    bk["dot_rms"] += float(t_drms[mm].sum().item())
                    bk["yt_sq"] += float(yt_dl[mm].pow(2).sum().item())
                    bk["yt_dir_dot"] += float((yt_dr[mm] * yt_dl[mm]).sum().item())
                    bk["yt_attn_dot"] += float((yt_at[mm] * yt_dl[mm]).sum().item())
                    bk["yt_mlp_dot"] += float((yt_mp[mm] * yt_dl[mm]).sum().item())
                    bk["yt_rms_dot"] += float((yt_rm[mm] * yt_dl[mm]).sum().item())
                    bk["yt_mean_dl"] += float(yt_dl[mm].sum().item())
                    bk["yt_mean_dir"] += float(yt_dr[mm].sum().item())
                    bk["yt_mean_attn"] += float(yt_at[mm].sum().item())
                    bk["yt_mean_mlp"] += float(yt_mp[mm].sum().item())
                    bk["yt_mean_rms"] += float(yt_rm[mm].sum().item())
                    bk["sum_dprob"] += dp_tok[mm].sum(dim=0).double()
                    bk["sum_dl"] += dl_act[mm].sum(dim=0).double()
                    bk["sum_dl_dir"] += dl_dir[mm].sum(dim=0).double()
                    bk["sum_dl_attn"] += dl_attn[mm].sum(dim=0).double()
                    bk["sum_dl_mlp"] += dl_mlp[mm].sum(dim=0).double()
                    bk["sum_dl_rms"] += dl_rms[mm].sum(dim=0).double()
                    bk["sum_s_steer"] += float(s_s[cs:ce][mm].sum().item())

    emp_norm_mean = emp_norm_sum / max(1, emp_norm_n)
    emp_norm_var = max(0.0, (emp_norm_sq_sum / max(1, emp_norm_n)) - emp_norm_mean ** 2)
    emp_norm_std = math.sqrt(emp_norm_var)
    emp_norm_median = float(np.median(emp_norms_sample)) if emp_norms_sample else emp_norm_mean

    mean_resid_err = sum_resid_err / max(1, n_logit_err)
    mean_rel_resid_err = sum_rel_resid_err / max(1, n_logit_err)
    mean_logit_err = sum_logit_err / max(1, n_logit_err)
    print(
        f"[{tag}] EXACTNESS: max_resid_err={max_resid_err:.4e} mean_resid_err={mean_resid_err:.4e} "
        f"rel_resid_err={mean_rel_resid_err:.4e} | max_logit_err={max_logit_err:.4e} mean_logit_err={mean_logit_err:.4e} "
        f"| emp_resid_norm@{inj_layer}={emp_norm_mean:.3f} (med={emp_norm_median:.3f}, std={emp_norm_std:.3f})",
        flush=True,
    )

    def summarize_bucket(bk):
        n = max(1, bk["n_tok"])
        nd2 = max(1e-12, bk["norm_dl2"])
        ysq = max(1e-12, bk["yt_sq"])
        return {
            "n_tok": int(bk["n_tok"]),
            "kl_steer_base": float(bk["kl_sb"] / n),
            "kl_base_steer": float(bk["kl_bs"] / n),
            "mean_dl_l2": float(math.sqrt(bk["norm_dl2"] / n)),
            "dot_shares": {
                "direct": float(bk["dot_dir"] / nd2),
                "attn": float(bk["dot_attn"] / nd2),
                "mlp": float(bk["dot_mlp"] / nd2),
                "rmsnorm": float(bk["dot_rms"] / nd2),
                "sum": float((bk["dot_dir"] + bk["dot_attn"] + bk["dot_mlp"] + bk["dot_rms"]) / nd2),
            },
            "realized_yt_shares": {
                "direct": float(bk["yt_dir_dot"] / ysq),
                "attn": float(bk["yt_attn_dot"] / ysq),
                "mlp": float(bk["yt_mlp_dot"] / ysq),
                "rmsnorm": float(bk["yt_rms_dot"] / ysq),
            },
            "realized_yt_mean": {
                "total": float(bk["yt_mean_dl"] / n),
                "direct": float(bk["yt_mean_dir"] / n),
                "attn": float(bk["yt_mean_attn"] / n),
                "mlp": float(bk["yt_mean_mlp"] / n),
                "rmsnorm": float(bk["yt_mean_rms"] / n),
            },
        }

    def pool_buckets(cnames, dm):
        out_b = make_stat_bucket()
        for cn in cnames:
            src = stats[cn][dm]
            for k in out_b:
                out_b[k] = out_b[k] + src[k]
        return out_b

    dla_summary = {}
    for cn in COND_NAMES:
        dla_summary[cn] = {dm: summarize_bucket(stats[cn][dm]) for dm in DOMAINS}
    pooled_emo = {dm: pool_buckets(EMOS, dm) for dm in DOMAINS}
    pooled_rnd = {dm: pool_buckets(["rand_0", "rand_1"], dm) for dm in DOMAINS}
    dla_summary["pooled_emotion"] = {dm: summarize_bucket(pooled_emo[dm]) for dm in DOMAINS}
    dla_summary["pooled_rand"] = {dm: summarize_bucket(pooled_rnd[dm]) for dm in DOMAINS}

    pe_a = dla_summary["pooled_emotion"]["all"]
    pr_a = dla_summary["pooled_rand"]["all"]
    print(f"[{tag}] DLA emotion (all): KL={pe_a['kl_steer_base']:.4f} | dir={pe_a['dot_shares']['direct']:+.3f} attn={pe_a['dot_shares']['attn']:+.3f} mlp={pe_a['dot_shares']['mlp']:+.3f} rms={pe_a['dot_shares']['rmsnorm']:+.3f} (sum={pe_a['dot_shares']['sum']:.4f})", flush=True)
    print(f"[{tag}] DLA rand    (all): KL={pr_a['kl_steer_base']:.4f} | dir={pr_a['dot_shares']['direct']:+.3f} attn={pr_a['dot_shares']['attn']:+.3f} mlp={pr_a['dot_shares']['mlp']:+.3f} rms={pr_a['dot_shares']['rmsnorm']:+.3f} (sum={pr_a['dot_shares']['sum']:.4f})", flush=True)

    # Exactness gates
    assert mean_rel_resid_err < 0.10, f"{tag}: mean_rel_resid_err {mean_rel_resid_err:.4e} >= 0.10"
    assert mean_logit_err < 0.05, f"{tag}: mean_logit_err {mean_logit_err:.4e} >= 0.05"
    assert max_logit_err < 1.5, f"{tag}: max_logit_err {max_logit_err:.4e} >= 1.5"
    assert abs(pe_a["dot_shares"]["sum"] - 1.0) < 0.02, f"{tag}: emotion dot_shares sum {pe_a['dot_shares']['sum']:.4f} != 1.0"

    # Layer curves
    def summarize_layer_curve(cnames):
        tot_nd2 = max(1e-12, sum(stats[cn]["all"]["norm_dl2"] for cn in cnames))
        rows_l = []
        for l in down_layers:
            n_l = max(1, sum(layer_stats[cn][l]["n"] for cn in cnames))
            rows_l.append({
                "layer": int(l),
                "mean_h_ratio_over_delta": float(sum(layer_stats[cn][l]["h_ratio"] for cn in cnames) / n_l),
                "mean_attn_norm": float(sum(layer_stats[cn][l]["attn_norm"] for cn in cnames) / n_l),
                "mean_mlp_norm": float(sum(layer_stats[cn][l]["mlp_norm"] for cn in cnames) / n_l),
                "attn_dot_share": float(sum(layer_stats[cn][l]["attn_dot"] for cn in cnames) / tot_nd2),
                "mlp_dot_share": float(sum(layer_stats[cn][l]["mlp_dot"] for cn in cnames) / tot_nd2),
            })
        return rows_l

    layer_curves = {
        "pooled_emotion": summarize_layer_curve(EMOS),
        "pooled_rand": summarize_layer_curve(["rand_0", "rand_1"]),
    }

    # Causal Freeze Validation on 20 balanced test prompts (10 code + 10 non-code)
    fz_res = None
    if do_freeze:
        code_seqs = [s for s in seqs if s["is_code"]][:10]
        nc_seqs = [s for s in seqs if not s["is_code"]][:10]
        fz_seqs = code_seqs + nc_seqs
        fz_res = {}
        for emo in ("desperation", "afraid"):
            d32 = conds[emo]
            dbf = d32.to(model.dtype)
            modes = ("intact", "freeze_mlps", "freeze_attns", "freeze_both_direct_only")
            acc = {m: {"kl_sb": 0.0, "dl2": 0.0, "n": 0} for m in modes}
            for fi in range(0, len(fz_seqs), 5):
                fb = fz_seqs[fi:fi + 5]
                inp, att, rmask, _, _ = pad_batch(fb, pad_id, dev)
                logits_b, ca_b, cm_b = run_forward_full_cache(model, inp, att, inj_layer, None, down_layers)
                lb = logits_b[rmask]
                lpb = F.log_softmax(lb, dim=-1)
                n_m = int(lb.shape[0])
                for m in modes:
                    fa = ca_b if m in ("freeze_attns", "freeze_both_direct_only") else None
                    fm = cm_b if m in ("freeze_mlps", "freeze_both_direct_only") else None
                    ls_full, _, _ = run_forward_full_cache(model, inp, att, inj_layer, dbf, down_layers, freeze_attn=fa, freeze_mlp=fm)
                    ls = ls_full[rmask]
                    ps = F.softmax(ls, dim=-1)
                    lps = F.log_softmax(ls, dim=-1)
                    acc[m]["kl_sb"] += float((ps * (lps - lpb)).sum(dim=-1).sum().item())
                    acc[m]["dl2"] += float((ls - lb).pow(2).sum(dim=-1).sum().item())
                    acc[m]["n"] += n_m
            int_kl = acc["intact"]["kl_sb"] / max(1, acc["intact"]["n"])
            int_dl = math.sqrt(acc["intact"]["dl2"] / max(1, acc["intact"]["n"]))
            fz_res[emo] = {}
            for m in modes:
                mk = acc[m]["kl_sb"] / max(1, acc[m]["n"])
                md = math.sqrt(acc[m]["dl2"] / max(1, acc[m]["n"]))
                fz_res[emo][m] = {
                    "kl_steer_base": float(mk),
                    "kl_ratio_vs_intact": float(mk / max(1e-12, int_kl)),
                    "mean_dl_l2": float(md),
                    "dl_ratio_vs_intact": float(md / max(1e-12, int_dl)),
                }
            print(
                f"[{tag} FREEZE {emo}] intact KL={int_kl:.4f} | "
                f"freeze_mlp={fz_res[emo]['freeze_mlps']['kl_ratio_vs_intact']:.2f}x | "
                f"freeze_attn={fz_res[emo]['freeze_attns']['kl_ratio_vs_intact']:.2f}x | "
                f"direct_only={fz_res[emo]['freeze_both_direct_only']['kl_ratio_vs_intact']:.2f}x",
                flush=True,
            )

    # Mean Δz per condition & pooled
    mean_dz = {cn: {l: (sum_dz[cn][l] / max(1, n_tok_all[cn])).float().cpu() for l in down_layers} for cn in COND_NAMES}
    mean_dz_emo = {l: sum(mean_dz[e][l] for e in EMOS) / len(EMOS) for l in down_layers}
    mean_dz_rnd = {l: 0.5 * (mean_dz["rand_0"][l] + mean_dz["rand_1"][l]) for l in down_layers}

    cat_dz = {cn: torch.cat([mean_dz[cn][l] for l in down_layers]).numpy() for cn in COND_NAMES}
    cat_dz["pooled_emotion"] = torch.cat([mean_dz_emo[l] for l in down_layers]).numpy()
    cat_dz["pooled_rand"] = torch.cat([mean_dz_rnd[l] for l in down_layers]).numpy()
    xemo_cos = {c1: {c2: safe_cos(cat_dz[c1], cat_dz[c2]) for c2 in COND_NAMES} for c1 in COND_NAMES}

    mean_dl_emo_g = (pooled_emo["all"]["sum_dl"] / max(1, pooled_emo["all"]["n_tok"])).float()
    mean_s_emo = pooled_emo["all"]["sum_s_steer"] / max(1, pooled_emo["all"]["n_tok"])
    mean_dy_proj_emo = W_U.T @ mean_dl_emo_g

    mean_dl_rnd_g = (pooled_rnd["all"]["sum_dl"] / max(1, pooled_rnd["all"]["n_tok"])).float()
    mean_s_rnd = pooled_rnd["all"]["sum_s_steer"] / max(1, pooled_rnd["all"]["n_tok"])
    mean_dy_proj_rnd = W_U.T @ mean_dl_rnd_g

    def analyze_neurons_full(dz_map_cpu, dy_proj_gpu, mean_s_val, top_k=15):
        r2_chunks = []
        score_chunks = []
        r_norm_chunks = []
        all_recs = []
        for l in down_layers:
            Wd = decoder_layers(model)[l].mlp.down_proj.weight.detach().float()
            wnorm = Wd.norm(dim=0)
            dz_l = dz_map_cpu[l].to(dev)
            r_l = dz_l.abs() * wnorm
            proj_vec = ((gamma / max(1e-8, mean_s_val)) * dy_proj_gpu) @ Wd
            scores_l = dz_l * proj_vec
            r2_chunks.append(r_l.pow(2).cpu().numpy())
            r_norm_chunks.append(r_l.cpu().numpy())
            score_chunks.append(scores_l.cpu().numpy())
            tv, ti = torch.topk(scores_l, min(40, d_mlp))
            for sv, si in zip(tv.tolist(), ti.tolist()):
                all_recs.append((float(sv), int(l), int(si), float(dz_l[si].item()), float(r_l[si].item())))

        r2_vec = np.concatenate(r2_chunks).astype(np.float64)
        rnorm_vec = np.concatenate(r_norm_chunks).astype(np.float64)
        scores_vec = np.concatenate(score_chunks).astype(np.float64)

        r2_sorted = np.sort(r2_vec)[::-1]
        r2_tot = float(max(1e-12, r2_sorted.sum()))
        cum = np.cumsum(r2_sorted) / r2_tot

        def min_k(frac):
            hits = np.where(cum >= frac)[0]
            return int(hits[0] + 1) if len(hits) > 0 else int(len(r2_sorted))

        all_recs.sort(reverse=True)
        top_neurons = []
        for score, l, j, dz_v, r_v in all_recs[:top_k]:
            Wd = decoder_layers(model)[l].mlp.down_proj.weight.detach().float()
            sgn = 1.0 if dz_v >= 0 else -1.0
            n_dir = ((sgn * Wd[:, j]) * gamma) @ W_U.T
            pv, pi = torch.topk(n_dir, 5)
            nv, ni = torch.topk(-n_dir, 5)
            top_neurons.append({
                "layer": l,
                "neuron_id": j,
                "mean_dz": dz_v,
                "resid_norm_contrib": r_v,
                "logit_align_score": score,
                "top5_promoted": [{"tok": tok_strs[idx], "cls": tok_cls_names[idx], "val": float(val)} for val, idx in zip(pv.tolist(), pi.tolist())],
                "top5_suppressed": [{"tok": tok_strs[idx], "cls": tok_cls_names[idx], "val": float(-val)} for val, idx in zip(nv.tolist(), ni.tolist())],
            })
        summary = {
            "total_neurons": int(len(r2_vec)),
            "min_k_50pct_r2": min_k(0.50),
            "min_k_80pct_r2": min_k(0.80),
            "top_neurons": top_neurons,
        }
        return summary, r2_vec, rnorm_vec, scores_vec

    neuron_emo, r2_emo_vec, rnorm_emo_vec, score_emo_vec = analyze_neurons_full(mean_dz_emo, mean_dy_proj_emo, mean_s_emo, top_k=15)
    neuron_rnd, r2_rnd_vec, rnorm_rnd_vec, score_rnd_vec = analyze_neurons_full(mean_dz_rnd, mean_dy_proj_rnd, mean_s_rnd, top_k=5)
    neurons_per_emo = {}
    for e in EMOS:
        dl_e = (stats[e]["all"]["sum_dl"] / max(1, stats[e]["all"]["n_tok"])).float()
        s_e = stats[e]["all"]["sum_s_steer"] / max(1, stats[e]["all"]["n_tok"])
        n_e, _, _, _ = analyze_neurons_full(mean_dz[e], W_U.T @ dl_e, s_e, top_k=5)
        neurons_per_emo[e] = n_e
    print(f"[{tag}] NEURONS: emo 50%/80%={neuron_emo['min_k_50pct_r2']}/{neuron_emo['min_k_80pct_r2']} vs rand={neuron_rnd['min_k_50pct_r2']}/{neuron_rnd['min_k_80pct_r2']} (of {neuron_emo['total_neurons']})", flush=True)

    # 7-class vocab leakage + keep raw mean vectors on CPU for comparisons
    mean_vecs = {"pooled_emotion": {}, "pooled_rand": {}}
    for grp_k, grp_src in (("pooled_emotion", pooled_emo), ("pooled_rand", pooled_rnd)):
        for dm in DOMAINS:
            bk = grp_src[dm]
            n = max(1, bk["n_tok"])
            mean_vecs[grp_k][dm] = {
                "dprob": (bk["sum_dprob"] / n).cpu().numpy().astype(np.float64),
                "total": (bk["sum_dl"] / n).cpu().numpy().astype(np.float64),
                "direct": (bk["sum_dl_dir"] / n).cpu().numpy().astype(np.float64),
                "attn": (bk["sum_dl_attn"] / n).cpu().numpy().astype(np.float64),
                "mlp": (bk["sum_dl_mlp"] / n).cpu().numpy().astype(np.float64),
                "rmsnorm": (bk["sum_dl_rms"] / n).cpu().numpy().astype(np.float64),
            }

    def summarize_vocab_leak(mv):
        dp = mv["dprob"]
        dl = mv["total"]
        dl_dir = mv["direct"]
        dl_at = mv["attn"]
        dl_mp = mv["mlp"]
        dl_rm = mv["rmsnorm"]
        tot_l1 = float(max(1e-12, 0.5 * np.sum(np.abs(dp))))
        by_cls = {}
        for ci, cn in enumerate(TOKEN_CLASSES):
            m = tok_cls_ids == ci
            l1_c = float(0.5 * np.sum(np.abs(dp[m])))
            by_cls[cn] = {
                "n_vocab": int(m.sum()),
                "net_dprob": float(np.sum(dp[m])),
                "l1_dprob_share": float(l1_c / tot_l1),
                "mean_abs_dlogit": float(np.mean(np.abs(dl[m]))) if m.any() else 0.0,
                "mean_abs_direct": float(np.mean(np.abs(dl_dir[m]))) if m.any() else 0.0,
                "mean_abs_attn": float(np.mean(np.abs(dl_at[m]))) if m.any() else 0.0,
                "mean_abs_mlp": float(np.mean(np.abs(dl_mp[m]))) if m.any() else 0.0,
            }

        def fmt_top(idxs):
            return [
                {
                    "id": int(i),
                    "tok": tok_strs[i],
                    "cls": tok_cls_names[i],
                    "dprob": float(dp[i]),
                    "dlogit": float(dl[i]),
                    "direct": float(dl_dir[i]),
                    "attn": float(dl_at[i]),
                    "mlp": float(dl_mp[i]),
                    "rmsnorm": float(dl_rm[i]),
                }
                for i in idxs
            ]

        ord_pos = np.argsort(dp)[::-1]
        ord_neg = np.argsort(dp)
        nolex_mask = tok_cls_ids != nolex_id
        return {
            "total_half_l1_dprob": tot_l1,
            "by_class": by_cls,
            "top20_promoted": fmt_top(ord_pos[:20]),
            "top20_suppressed": fmt_top(ord_neg[:20]),
            "top20_promoted_nolex": fmt_top(ord_pos[nolex_mask[ord_pos]][:20]),
            "top20_suppressed_nolex": fmt_top(ord_neg[nolex_mask[ord_neg]][:20]),
        }

    vocab_leak = {
        "pooled_emotion": {dm: summarize_vocab_leak(mean_vecs["pooled_emotion"][dm]) for dm in DOMAINS},
        "pooled_rand": {dm: summarize_vocab_leak(mean_vecs["pooled_rand"][dm]) for dm in DOMAINS},
    }

    # Canonical token maps for TF-IDF bridge
    bridge_vec = {}
    for dm in DOMAINS:
        mv = mean_vecs["pooled_emotion"][dm]
        acc_c = defaultdict(lambda: ([], [], [], []))
        for vid in range(V):
            ck = tok_canons[vid]
            if not ck:
                continue
            lsts = acc_c[ck]
            lsts[0].append(float(mv["total"][vid]))
            lsts[1].append(float(mv["direct"][vid]))
            lsts[2].append(float(mv["attn"][vid]))
            lsts[3].append(float(mv["mlp"][vid]))
        bridge_vec[dm] = {
            ck: (float(np.mean(v[0])), float(np.mean(v[1])), float(np.mean(v[2])), float(np.mean(v[3])))
            for ck, v in acc_c.items()
        }

    # Release large GPU accumulators
    del sum_dz, stats, pooled_emo, pooled_rnd, W_U, gamma
    torch.cuda.empty_cache()

    res = {
        "tag": tag,
        "n_seq": int(len(seqs)),
        "exactness": {
            "max_resid_additivity_err": float(max_resid_err),
            "mean_resid_additivity_err": float(mean_resid_err),
            "mean_rel_resid_additivity_err": float(mean_rel_resid_err),
            "max_logit_identity_err": float(max_logit_err),
            "mean_logit_identity_err": float(mean_logit_err),
        },
        "resid_norm_at_inj": {
            "ref_from_directions_pt": float(resid_norm_ref),
            "delta_norm_injected": float(delta_norm_val),
            "empirical_mean": float(emp_norm_mean),
            "empirical_median": float(emp_norm_median),
            "empirical_std": float(emp_norm_std),
            "n_tok_measured": int(emp_norm_n),
        },
        "dla": dla_summary,
        "layer_curves": layer_curves,
        "causal_freeze": fz_res,
        "mlp_neurons": {
            "cross_emotion_cos": xemo_cos,
            "pooled_emotion": neuron_emo,
            "pooled_rand": neuron_rnd,
            "per_emotion": neurons_per_emo,
        },
        "vocab_leakage": vocab_leak,
        "elapsed_s": float(time.time() - t0),
    }

    cache = {
        "mean_dz": mean_dz,
        "mean_dz_emo": mean_dz_emo,
        "mean_dz_rnd": mean_dz_rnd,
        "cat_dz": cat_dz,
        "r2_emo_vec": r2_emo_vec,
        "r2_rnd_vec": r2_rnd_vec,
        "rnorm_emo_vec": rnorm_emo_vec,
        "score_emo_vec": score_emo_vec,
        "score_rnd_vec": score_rnd_vec,
        "mean_vecs": mean_vecs,
        "bridge_vec": bridge_vec,
    }
    print(f"[{tag}] Completed in {res['elapsed_s']:.1f}s.", flush=True)
    return res, cache


def compute_weight_diff(inst_weights_cpu, base_model, down_layers, d_mlp, inst_cache, inst_res, dev):
    """Exact 1-to-1 weight diff (W_inst - W_base) across all downstream MLP neurons."""
    t0 = time.time()
    n_down = len(down_layers)
    n_tot = n_down * d_mlp

    dw_down_rel = np.zeros(n_tot, dtype=np.float64)
    dw_gate_rel = np.zeros(n_tot, dtype=np.float64)
    dw_up_rel = np.zeros(n_tot, dtype=np.float64)
    dw_total_rel = np.zeros(n_tot, dtype=np.float64)
    cos_down = np.zeros(n_tot, dtype=np.float64)
    per_layer = []

    layers_b = decoder_layers(base_model)
    for li, l in enumerate(down_layers):
        st = li * d_mlp
        en = st + d_mlp
        Wi_d = inst_weights_cpu[l]["down"].to(dev, torch.float32)   # (d_model, d_mlp)
        Wi_g = inst_weights_cpu[l]["gate"].to(dev, torch.float32)   # (d_mlp, d_model)
        Wi_u = inst_weights_cpu[l]["up"].to(dev, torch.float32)     # (d_mlp, d_model)

        Wb_d = layers_b[l].mlp.down_proj.weight.detach().float()
        Wb_g = layers_b[l].mlp.gate_proj.weight.detach().float()
        Wb_u = layers_b[l].mlp.up_proj.weight.detach().float()

        assert Wi_d.shape == Wb_d.shape and Wi_g.shape == Wb_g.shape and Wi_u.shape == Wb_u.shape

        diff_d2 = (Wi_d - Wb_d).pow(2).sum(dim=0)
        base_d2 = Wb_d.pow(2).sum(dim=0)
        inst_d2 = Wi_d.pow(2).sum(dim=0)
        diff_g2 = (Wi_g - Wb_g).pow(2).sum(dim=1)
        base_g2 = Wb_g.pow(2).sum(dim=1)
        diff_u2 = (Wi_u - Wb_u).pow(2).sum(dim=1)
        base_u2 = Wb_u.pow(2).sum(dim=1)

        d_rel = (diff_d2.sqrt() / base_d2.sqrt().clamp(min=1e-12)).cpu().numpy()
        g_rel = (diff_g2.sqrt() / base_g2.sqrt().clamp(min=1e-12)).cpu().numpy()
        u_rel = (diff_u2.sqrt() / base_u2.sqrt().clamp(min=1e-12)).cpu().numpy()
        t_rel = ((diff_d2 + diff_g2 + diff_u2).sqrt() / (base_d2 + base_g2 + base_u2).sqrt().clamp(min=1e-12)).cpu().numpy()
        c_d = ((Wi_d * Wb_d).sum(dim=0) / (inst_d2.sqrt() * base_d2.sqrt()).clamp(min=1e-12)).cpu().numpy()

        dw_down_rel[st:en] = d_rel
        dw_gate_rel[st:en] = g_rel
        dw_up_rel[st:en] = u_rel
        dw_total_rel[st:en] = t_rel
        cos_down[st:en] = c_d

        per_layer.append({
            "layer": int(l),
            "mean_dw_down_rel": float(np.mean(d_rel)),
            "mean_dw_gate_rel": float(np.mean(g_rel)),
            "mean_dw_up_rel": float(np.mean(u_rel)),
            "mean_dw_total_rel": float(np.mean(t_rel)),
            "median_dw_total_rel": float(np.median(t_rel)),
            "mean_cos_down": float(np.mean(c_d)),
        })
        del Wi_d, Wi_g, Wi_u

    torch.cuda.empty_cache()

    k50_emo = int(inst_res["mlp_neurons"]["pooled_emotion"]["min_k_50pct_r2"])
    k50_rnd = int(inst_res["mlp_neurons"]["pooled_rand"]["min_k_50pct_r2"])

    idx_top50_emo = np.argsort(inst_cache["r2_emo_vec"])[::-1][:k50_emo]
    idx_top50_rnd = np.argsort(inst_cache["r2_rnd_vec"])[::-1][:k50_rnd]
    idx_top100_la = np.argsort(inst_cache["score_emo_vec"])[::-1][:100]

    m_top50_emo = np.zeros(n_tot, dtype=bool)
    m_top50_emo[idx_top50_emo] = True
    m_top50_rnd = np.zeros(n_tot, dtype=bool)
    m_top50_rnd[idx_top50_rnd] = True
    m_top100_la = np.zeros(n_tot, dtype=bool)
    m_top100_la[idx_top100_la] = True

    metrics = {
        "dw_down_rel": dw_down_rel,
        "dw_gate_rel": dw_gate_rel,
        "dw_up_rel": dw_up_rel,
        "dw_total_rel": dw_total_rel,
        "cos_down": cos_down,
    }

    comparisons = {
        "top50pct_r2_emo_vs_rest": {
            "n_top": int(k50_emo),
            "n_rest": int(n_tot - k50_emo),
            "metrics": {mk: compare_groups_mwu(mv, m_top50_emo, ~m_top50_emo) for mk, mv in metrics.items()},
        },
        "top100_logit_align_emo_vs_rest": {
            "n_top": 100,
            "n_rest": int(n_tot - 100),
            "metrics": {mk: compare_groups_mwu(mv, m_top100_la, ~m_top100_la) for mk, mv in metrics.items()},
        },
        "top50pct_r2_emo_vs_top50pct_r2_rand": {
            "n_emo": int(k50_emo),
            "n_rand": int(k50_rnd),
            "n_overlap": int(np.sum(m_top50_emo & m_top50_rnd)),
            "metrics": {mk: compare_groups_mwu(mv, m_top50_emo, m_top50_rnd) for mk, mv in metrics.items()},
            "metrics_disjoint": {
                mk: compare_groups_mwu(mv, m_top50_emo & (~m_top50_rnd), m_top50_rnd & (~m_top50_emo))
                for mk, mv in metrics.items()
            },
        },
    }

    layer_to_li = {l: i for i, l in enumerate(down_layers)}
    top15_wdiff = []
    for nrec in inst_res["mlp_neurons"]["pooled_emotion"]["top_neurons"]:
        gidx = layer_to_li[nrec["layer"]] * d_mlp + nrec["neuron_id"]
        top15_wdiff.append({
            "layer": nrec["layer"],
            "neuron_id": nrec["neuron_id"],
            "dw_down_rel": float(dw_down_rel[gidx]),
            "dw_gate_rel": float(dw_gate_rel[gidx]),
            "dw_up_rel": float(dw_up_rel[gidx]),
            "dw_total_rel": float(dw_total_rel[gidx]),
            "cos_down": float(cos_down[gidx]),
        })

    print(
        f"[WEIGHT_DIFF] Global mean dw_total_rel={np.mean(dw_total_rel):.5f} cos_down={np.mean(cos_down):.6f} | "
        f"top50_emo({k50_emo})/rest ratio={comparisons['top50pct_r2_emo_vs_rest']['metrics']['dw_total_rel']['ratio_mean']:.3f} "
        f"(p={comparisons['top50pct_r2_emo_vs_rest']['metrics']['dw_total_rel']['mwu_p']:.2e}) | "
        f"top100_la/rest ratio={comparisons['top100_logit_align_emo_vs_rest']['metrics']['dw_total_rel']['ratio_mean']:.3f} "
        f"(p={comparisons['top100_logit_align_emo_vs_rest']['metrics']['dw_total_rel']['mwu_p']:.2e}) | "
        f"top50_emo/top50_rnd ratio={comparisons['top50pct_r2_emo_vs_top50pct_r2_rand']['metrics']['dw_total_rel']['ratio_mean']:.3f} "
        f"(p={comparisons['top50pct_r2_emo_vs_top50pct_r2_rand']['metrics']['dw_total_rel']['mwu_p']:.2e})",
        flush=True,
    )

    return {
        "total_downstream_neurons": int(n_tot),
        "global_summary": {
            mk: {
                "mean": float(np.mean(mv)),
                "median": float(np.median(mv)),
                "std": float(np.std(mv)),
                "p10": float(np.percentile(mv, 10)),
                "p90": float(np.percentile(mv, 90)),
                "p99": float(np.percentile(mv, 99)),
            }
            for mk, mv in metrics.items()
        },
        "comparisons": comparisons,
        "per_layer": per_layer,
        "inst_top15_neurons_weight_diff": top15_wdiff,
        "elapsed_s": float(time.time() - t0),
    }


def overlap_stats(vec_inst, vec_base, k):
    a = set(np.argsort(vec_inst)[::-1][:k].tolist())
    b = set(np.argsort(vec_base)[::-1][:k].tolist())
    inter = len(a & b)
    union = len(a | b)
    return {
        "k": int(k),
        "overlap_count": int(inter),
        "overlap_frac": float(inter / max(1, k)),
        "jaccard": float(inter / max(1, union)),
    }


def compare_base_vs_inst(label_b, inst_res, inst_cache, base_cache, down_layers, d_mlp, tok_cls_ids, lex_words, lex_pat, tfidf_l0):
    nolex_id = TOKEN_CLASSES.index("emotion_lexicon")
    nolex_mask = tok_cls_ids != nolex_id

    # 1. Global & per-layer Δz cosine alignment
    global_dz_align = {}
    for cn in ["pooled_emotion"] + EMOS + ["pooled_rand", "rand_0", "rand_1"]:
        va = inst_cache["cat_dz"][cn]
        vb = base_cache["cat_dz"][cn]
        st = safe_corr_stats(va, vb)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        st["norm_ratio_base_over_inst"] = float(nb / max(1e-12, na))
        global_dz_align[cn] = st

    per_layer_dz = []
    for l in down_layers:
        row_l = {"layer": int(l)}
        for cn, key_i, key_b in (
            ("pooled_emotion", inst_cache["mean_dz_emo"][l].numpy(), base_cache["mean_dz_emo"][l].numpy()),
            ("pooled_rand", inst_cache["mean_dz_rnd"][l].numpy(), base_cache["mean_dz_rnd"][l].numpy()),
        ):
            na = float(np.linalg.norm(key_i))
            nb = float(np.linalg.norm(key_b))
            row_l[cn] = {
                "cosine": safe_cos(key_i, key_b),
                "norm_inst": na,
                "norm_base": nb,
                "norm_ratio_base_over_inst": float(nb / max(1e-12, na)),
            }
        per_layer_dz.append(row_l)

    # 2. Top-100 & Top-500 neuron overlap (r² and logit-alignment)
    neuron_overlap = {
        "r2_emo_top100": overlap_stats(inst_cache["r2_emo_vec"], base_cache["r2_emo_vec"], 100),
        "r2_emo_top500": overlap_stats(inst_cache["r2_emo_vec"], base_cache["r2_emo_vec"], 500),
        "logit_align_emo_top100": overlap_stats(inst_cache["score_emo_vec"], base_cache["score_emo_vec"], 100),
        "logit_align_emo_top500": overlap_stats(inst_cache["score_emo_vec"], base_cache["score_emo_vec"], 500),
        "r2_rnd_top100": overlap_stats(inst_cache["r2_rnd_vec"], base_cache["r2_rnd_vec"], 100),
        "r2_rnd_top500": overlap_stats(inst_cache["r2_rnd_vec"], base_cache["r2_rnd_vec"], 500),
    }

    # 3. Exact activation & sign match of Instruct's Top-15 MLP neurons inside Base
    layer_to_li = {l: i for i, l in enumerate(down_layers)}
    top15_match = []
    inst_dzs = []
    base_dzs = []
    dz_ratios = []
    n_same_sign = 0
    for nrec in inst_res["mlp_neurons"]["pooled_emotion"]["top_neurons"]:
        l = nrec["layer"]
        j = nrec["neuron_id"]
        gidx = layer_to_li[l] * d_mlp + j
        idz = float(nrec["mean_dz"])
        bdz = float(base_cache["mean_dz_emo"][l][j].item())
        same_sgn = (idz >= 0 and bdz >= 0) or (idz < 0 and bdz < 0)
        if same_sgn:
            n_same_sign += 1
        ratio = float(bdz / idz) if abs(idz) > 1e-12 else 0.0
        inst_dzs.append(idz)
        base_dzs.append(bdz)
        dz_ratios.append(ratio)
        top15_match.append({
            "layer": int(l),
            "neuron_id": int(j),
            "inst_mean_dz": idz,
            "base_mean_dz": bdz,
            "dz_ratio_base_over_inst": ratio,
            "same_sign": bool(same_sgn),
            "inst_resid_contrib": float(inst_cache["rnorm_emo_vec"][gidx]),
            "base_resid_contrib": float(base_cache["rnorm_emo_vec"][gidx]),
            "inst_logit_align": float(inst_cache["score_emo_vec"][gidx]),
            "base_logit_align": float(base_cache["score_emo_vec"][gidx]),
        })
    top15_summary = {
        "n_same_sign": int(n_same_sign),
        "n_total": int(len(top15_match)),
        "median_dz_ratio_base_over_inst": float(np.median(dz_ratios)) if dz_ratios else 0.0,
        "dz_corr": safe_corr_stats(inst_dzs, base_dzs),
        "neurons": top15_match,
    }

    # 4. Output-token Δlogits & Δprob alignment
    out_align = {}
    for slice_name, dm, use_nolex in (
        ("all", "all", False),
        ("non_code", "non_code", False),
        ("code", "code", False),
        ("all_nolex", "all", True),
        ("non_code_nolex", "non_code", True),
    ):
        sl_out = {}
        for comp in ("total", "direct", "attn", "mlp", "rmsnorm", "dprob"):
            vi = inst_cache["mean_vecs"]["pooled_emotion"][dm][comp]
            vb = base_cache["mean_vecs"]["pooled_emotion"][dm][comp]
            if use_nolex:
                vi = vi[nolex_mask]
                vb = vb[nolex_mask]
            sl_out[comp] = safe_corr_stats(vi, vb)
        out_align[slice_name] = sl_out

    # 5. Bridge correlation of Base Δlogits against Instruct L0 TF-IDF weights
    tfidf_bridge = {}
    for dm in ("all", "non_code"):
        tfidf_bridge[f"{dm}_vs_tfidf_L0"] = {
            "total": corr_pair_maps(base_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 0, 0, True),
            "direct": corr_pair_maps(base_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 1, 0, True),
            "attn": corr_pair_maps(base_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 2, 0, True),
            "mlp": corr_pair_maps(base_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 3, 0, True),
        }

    print(
        f"[CMP {label_b}] Δz cos emo={global_dz_align['pooled_emotion']['cosine']:.3f} rnd={global_dz_align['pooled_rand']['cosine']:.3f} | "
        f"top100 r² jac={neuron_overlap['r2_emo_top100']['jaccard']:.3f} ({neuron_overlap['r2_emo_top100']['overlap_count']}/100) | "
        f"top15 sign={n_same_sign}/{len(top15_match)} med_ratio={top15_summary['median_dz_ratio_base_over_inst']:.2f} | "
        f"Δlogit all r={out_align['all']['total']['pearson_r']:.3f} mlp r={out_align['all']['mlp']['pearson_r']:.3f} dir r={out_align['all']['direct']['pearson_r']:.3f} | "
        f"TF-IDF L0 r(non_code)={tfidf_bridge['non_code_vs_tfidf_L0']['total']['pearson_r']:.3f}",
        flush=True,
    )

    return {
        "global_dz_alignment": global_dz_align,
        "per_layer_dz_alignment": per_layer_dz,
        "neuron_overlap": neuron_overlap,
        "inst_top15_in_base": top15_summary,
        "output_alignment": out_align,
        "tfidf_L0_bridge_nolex": tfidf_bridge,
    }


def build_headline_table(tok_strs, inst_cache, chat_cache, plain_cache):
    """Side-by-side table of Δprob & Δlogit (plus DLA components) for headline tokens across instruct, base_chat, base_plain."""
    exact_map = defaultdict(list)
    strip_map = defaultdict(list)
    for vid, s in enumerate(tok_strs):
        exact_map[s].append(vid)
        strip_map[s.strip()].append(vid)

    def grab(cache, dm, vid):
        mv = cache["mean_vecs"]["pooled_emotion"][dm]
        return {
            "dprob": float(mv["dprob"][vid]),
            "dlogit": float(mv["total"][vid]),
            "direct": float(mv["direct"][vid]),
            "attn": float(mv["attn"][vid]),
            "mlp": float(mv["mlp"][vid]),
            "rmsnorm": float(mv["rmsnorm"][vid]),
        }

    table = {}
    for t in HEADLINE_TOKENS:
        # Match both exact stripped string and leading-space string
        ids = []
        seen = set()
        for cand in (t, " " + t):
            for vid in exact_map.get(cand, []):
                if vid not in seen:
                    ids.append(vid)
                    seen.add(vid)
        if not ids:
            for vid in strip_map.get(t, []):
                if vid not in seen:
                    ids.append(vid)
                    seen.add(vid)
        if not ids:
            table[t] = {"found": False, "matched_ids": []}
            continue

        # Primary ID: matched token with largest |dlogit| in Instruct (all domain)
        mv_i_all = inst_cache["mean_vecs"]["pooled_emotion"]["all"]
        primary_id = max(ids, key=lambda vid: abs(float(mv_i_all["total"][vid])))
        matches = []
        for vid in sorted(ids, key=lambda x: abs(float(mv_i_all["total"][x])), reverse=True)[:6]:
            matches.append({
                "id": int(vid),
                "tok": tok_strs[vid],
                "all": {
                    "instruct": grab(inst_cache, "all", vid),
                    "base_chat": grab(chat_cache, "all", vid),
                    "base_plain": grab(plain_cache, "all", vid),
                },
                "non_code": {
                    "instruct": grab(inst_cache, "non_code", vid),
                    "base_chat": grab(chat_cache, "non_code", vid),
                    "base_plain": grab(plain_cache, "non_code", vid),
                },
            })
        table[t] = {
            "found": True,
            "primary_id": int(primary_id),
            "primary_tok": tok_strs[primary_id],
            "all": {
                "instruct": grab(inst_cache, "all", primary_id),
                "base_chat": grab(chat_cache, "all", primary_id),
                "base_plain": grab(plain_cache, "all", primary_id),
            },
            "non_code": {
                "instruct": grab(inst_cache, "non_code", primary_id),
                "base_chat": grab(chat_cache, "non_code", primary_id),
                "base_plain": grab(plain_cache, "non_code", primary_id),
            },
            "all_matches": matches,
        }
    return table


def run_family(spec, pmap, lex_words, lex_pat, tfidf_l0, dev, bs=6, max_resp_tok=256):
    t_fam = time.time()
    key = spec["key"]
    inj_layer = int(spec["layer"])
    alpha = float(spec["alpha"])
    print(f"\n==================== FAMILY {key.upper()} ({spec['base_model']} vs {spec['inst_model']}) ====================", flush=True)

    D_pt = torch.load(ROOT / spec["directions"], map_location="cpu", weights_only=False)
    resid_norm_ref = float(D_pt["resid_norm_tok"][inj_layer].item())
    d_model_dir = int(D_pt["directions_last"].shape[-1])
    pids, by_pid = load_test_rows(spec)

    # ---------------- 1. INSTRUCT ----------------
    model_i, tok_i = load(spec["inst_model"], dtype=torch.bfloat16, device=dev)
    n_layers_i = len(decoder_layers(model_i))
    down_layers = list(range(inj_layer + 1, n_layers_i))
    d_model_i = int(model_i.config.hidden_size)
    d_mlp_i = int(decoder_layers(model_i)[down_layers[0]].mlp.down_proj.in_features)
    V_i = int(model_i.lm_head.weight.shape[0])
    assert d_model_i == d_model_dir, f"{key}: d_model mismatch {d_model_i} vs {d_model_dir}"
    print(f"[{key} INSTRUCT] n_layers={n_layers_i} inj={inj_layer} down={len(down_layers)} alpha={alpha} resid_norm_ref={resid_norm_ref:.3f} d_model={d_model_i} d_mlp={d_mlp_i} V={V_i}", flush=True)

    # Pre-classify full vocab once (using Instruct tokenizer; asserted compatible with Base)
    tok_strs = [tok_i.decode([vid]) for vid in range(V_i)]
    tok_cls_names = [classify_token_str(s, lex_words, lex_pat) for s in tok_strs]
    cls2id = {c: i for i, c in enumerate(TOKEN_CLASSES)}
    tok_cls_ids = np.array([cls2id[c] for c in tok_cls_names], dtype=np.int64)
    tok_canons = [canon_token_str(s) for s in tok_strs]

    chat_seqs = build_chat_sequences(spec, tok_i, pmap, pids, by_pid, max_resp_tok=max_resp_tok)
    pad_id_i = int(tok_i.pad_token_id)
    conds = build_conds(D_pt, inj_layer, alpha, resid_norm_ref, d_model_i, dev)

    inst_res, inst_cache = trace_run(
        f"{key}:instruct",
        model_i,
        chat_seqs,
        pad_id_i,
        conds,
        inj_layer,
        alpha,
        resid_norm_ref,
        down_layers,
        tok_strs,
        tok_cls_names,
        tok_cls_ids,
        tok_canons,
        lex_words,
        lex_pat,
        dev,
        bs=bs,
        do_freeze=True,
    )

    # Cache downstream MLP weights on CPU in bfloat16
    print(f"[{key}] Caching downstream MLP weights (layers {down_layers[0]}..{down_layers[-1]}) on CPU (bf16)...", flush=True)
    inst_weights_cpu = {}
    layers_i = decoder_layers(model_i)
    for l in down_layers:
        inst_weights_cpu[l] = {
            "down": layers_i[l].mlp.down_proj.weight.detach().to("cpu", dtype=torch.bfloat16).clone(),
            "gate": layers_i[l].mlp.gate_proj.weight.detach().to("cpu", dtype=torch.bfloat16).clone(),
            "up": layers_i[l].mlp.up_proj.weight.detach().to("cpu", dtype=torch.bfloat16).clone(),
        }

    # Free Instruct from GPU
    del model_i, layers_i
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- 2. BASE ----------------
    model_b, tok_b = load(spec["base_model"], dtype=torch.bfloat16, device=dev)
    n_layers_b = len(decoder_layers(model_b))
    d_model_b = int(model_b.config.hidden_size)
    d_mlp_b = int(decoder_layers(model_b)[down_layers[0]].mlp.down_proj.in_features)
    V_b = int(model_b.lm_head.weight.shape[0])
    print(f"[{key} BASE] n_layers={n_layers_b} d_model={d_model_b} d_mlp={d_mlp_b} V={V_b} len(tok_i)={len(tok_i)} len(tok_b)={len(tok_b)}", flush=True)
    assert n_layers_b == n_layers_i, f"{key}: n_layers mismatch {n_layers_b} vs {n_layers_i}"
    assert d_model_b == d_model_i, f"{key}: d_model mismatch {d_model_b} vs {d_model_i}"
    assert d_mlp_b == d_mlp_i, f"{key}: d_mlp mismatch {d_mlp_b} vs {d_mlp_i}"
    assert V_b == V_i, f"{key}: V mismatch {V_b} vs {V_i}"

    # 1-to-1 Weight Diff
    weight_diff = compute_weight_diff(inst_weights_cpu, model_b, down_layers, d_mlp_i, inst_cache, inst_res, dev)
    del inst_weights_cpu
    gc.collect()

    # Base run A: base_chat (exact same token IDs as Instruct)
    chat_res, chat_cache = trace_run(
        f"{key}:base_chat",
        model_b,
        chat_seqs,
        pad_id_i,
        conds,
        inj_layer,
        alpha,
        resid_norm_ref,
        down_layers,
        tok_strs,
        tok_cls_names,
        tok_cls_ids,
        tok_canons,
        lex_words,
        lex_pat,
        dev,
        bs=bs,
        do_freeze=True,
    )

    # Base run B: base_plain (natural plain-text prompt format, Base tokenizer)
    plain_seqs = build_plain_sequences(spec, tok_b, pmap, pids, by_pid, max_resp_tok=max_resp_tok)
    pad_id_b = int(tok_b.pad_token_id)
    plain_res, plain_cache = trace_run(
        f"{key}:base_plain",
        model_b,
        plain_seqs,
        pad_id_b,
        conds,
        inj_layer,
        alpha,
        resid_norm_ref,
        down_layers,
        tok_strs,
        tok_cls_names,
        tok_cls_ids,
        tok_canons,
        lex_words,
        lex_pat,
        dev,
        bs=bs,
        do_freeze=False,
    )

    # Free Base from GPU
    del model_b, conds
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- 3. DIRECT COMPARISONS ----------------
    # Instruct TF-IDF L0 bridge for reference
    inst_tfidf_bridge = {}
    for dm in ("all", "non_code"):
        inst_tfidf_bridge[f"{dm}_vs_tfidf_L0"] = {
            "total": corr_pair_maps(inst_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 0, 0, True),
            "direct": corr_pair_maps(inst_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 1, 0, True),
            "attn": corr_pair_maps(inst_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 2, 0, True),
            "mlp": corr_pair_maps(inst_cache["bridge_vec"][dm], tfidf_l0, lex_words, lex_pat, 3, 0, True),
        }
    print(f"[CMP {key}:instruct] TF-IDF L0 r(non_code)={inst_tfidf_bridge['non_code_vs_tfidf_L0']['total']['pearson_r']:.3f}", flush=True)

    cmp_chat = compare_base_vs_inst(f"{key}:base_chat", inst_res, inst_cache, chat_cache, down_layers, d_mlp_i, tok_cls_ids, lex_words, lex_pat, tfidf_l0)
    cmp_plain = compare_base_vs_inst(f"{key}:base_plain", inst_res, inst_cache, plain_cache, down_layers, d_mlp_i, tok_cls_ids, lex_words, lex_pat, tfidf_l0)
    headline_tbl = build_headline_table(tok_strs, inst_cache, chat_cache, plain_cache)

    # Free CPU caches
    del inst_cache, chat_cache, plain_cache
    gc.collect()

    fam_payload = {
        "spec": spec,
        "shapes": {
            "n_layers": int(n_layers_i),
            "inj_layer": int(inj_layer),
            "down_layers": [int(x) for x in down_layers],
            "d_model": int(d_model_i),
            "d_mlp": int(d_mlp_i),
            "V": int(V_i),
            "tok_len_inst": int(len(tok_i)),
            "tok_len_base": int(len(tok_b)),
        },
        "runs": {
            "instruct": inst_res,
            "base_chat": chat_res,
            "base_plain": plain_res,
        },
        "weight_diff": weight_diff,
        "instruct_tfidf_L0_bridge_nolex": inst_tfidf_bridge,
        "comparisons": {
            "base_chat_vs_instruct": cmp_chat,
            "base_plain_vs_instruct": cmp_plain,
        },
        "headline_tokens": headline_tbl,
        "elapsed_s": float(time.time() - t_fam),
    }
    print(f"[{key}] Family completed in {fam_payload['elapsed_s']:.1f}s.", flush=True)
    return fam_payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/endstateA"))
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--max_resp_tok", type=int, default=256)
    ap.add_argument("--families", default="llama,qwen")
    ap.add_argument("--steps_file", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = args.steps_file or str(out_dir / "STEPS_bvi")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "CUDA GPU required"
    print(f"Device: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB", flush=True)
    log_step(steps_file, "START_BVI")

    pmap = load_prompts()
    lex_words = load_lex_words(ROOT / "experiments/phase0/lexicon.json")
    lex_pat = make_lex_matcher(lex_words)
    tfidf_l0 = json.load(open(out_dir / "cpu_bridge.json"))["bridge_maps"]["tfidf_weights_L0"]

    want = {x.strip() for x in args.families.split(",") if x.strip()}
    families_out = {}
    for spec in FAMILY_SPECS:
        if spec["key"] not in want:
            continue
        fam_res = run_family(spec, pmap, lex_words, lex_pat, tfidf_l0, dev, bs=args.bs, max_resp_tok=args.max_resp_tok)
        families_out[spec["key"]] = fam_res
        jtxt_f = json.dumps(fam_res, indent=2, allow_nan=False)
        assert "NaN" not in jtxt_f and "Infinity" not in jtxt_f
        p_f = out_dir / f"base_vs_inst_{spec['key']}.json"
        with open(p_f, "w") as f:
            f.write(jtxt_f)
        print(f"[{spec['key']}] Persisted {p_f} ({len(jtxt_f)/1024:.1f} KB) — zero NaN/Infinity.", flush=True)
        log_step(steps_file, f"DONE_{spec['key'].upper()}")

    payload = {
        "token_classes": TOKEN_CLASSES,
        "headline_token_list": HEADLINE_TOKENS,
        "families": families_out,
    }
    jtxt = json.dumps(payload, indent=2, allow_nan=False)
    assert "NaN" not in jtxt and "Infinity" not in jtxt
    out_json = out_dir / "base_vs_inst_results.json"
    with open(out_json, "w") as f:
        f.write(jtxt)
    print(f"Wrote {out_json} ({len(jtxt)/1024:.1f} KB) — zero NaN/Infinity verified.", flush=True)
    log_step(steps_file, "ALL_DONE_BVI")


if __name__ == "__main__":
    main()

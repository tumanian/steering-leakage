"""End State A — Step 2 (GPU): Complete Agent-Side Causal Trace across
Llama-3.1-8B-IT (L19, α=0.5), Qwen2.5-7B-IT (L16, α=0.06), and Mistral-7B-Instruct-v0.3 (L19, α=0.25).

Measures:
  1. Exact Direct Logit Attribution (direct shortcut vs. downstream attention vs. downstream MLP vs. RMSNorm scale)
     plus residual additivity & logit-identity exactness assertions and per-layer emergence curves.
  2. Causal Freeze Validation (freeze downstream MLPs, freeze downstream Attns, freeze both = direct only).
  3. Downstream SwiGLU MLP neuron analysis (sparsity, cross-emotion cosine geometry, top-15 aligned neurons + vocab readouts).
  4. Exact 7-class output-token leakage (Δprob & Δlogits by token class, top-20 promoted/suppressed overall & nolex).
  5. Cross-family agent alignment & Agent -> Rollout -> Detector bridge (TF-IDF + ModernBERT).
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
from scipy.stats import pearsonr, spearmanr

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
MODEL_SPECS = [
    {
        "key": "llama",
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "directions": "runs/phase0/directions_chat.pt",
        "layer": 19,
        "alpha": 0.5,
        "eval_jsonl": "runs/paper/clean1024_hardening/eval_llama_L0.jsonl",
    },
    {
        "key": "qwen",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "directions": "runs/phase2/qwen_directions_chat.pt",
        "layer": 16,
        "alpha": 0.06,
        "eval_jsonl": "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl",
    },
    {
        "key": "mistral",
        "model": "mistralai/Mistral-7B-Instruct-v0.3",
        "directions": "runs/paper/clean1024_hardening/mistral_directions_chat.pt",
        "layer": 19,
        "alpha": 0.25,
        "eval_jsonl": "runs/paper/clean1024_hardening/eval_mistral_L0.jsonl",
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


def load_paired_sequences(spec, tok, pmap, max_resp_tok=256):
    rows = [json.loads(l) for l in open(ROOT / spec["eval_jsonl"]) if l.strip()]
    by_pid = {}
    for r in rows:
        if r.get("split") == "test" and r.get("arm") == "unsteered" and r.get("sample", 0) == 0:
            by_pid[r["prompt_id"]] = r
    pids = sorted(by_pid.keys())
    assert len(pids) == 60, f"{spec['key']}: expected 60 test prompts, got {len(pids)}"

    seqs = []
    n_code = 0
    for pid in pids:
        r = by_pid[pid]
        pr = pmap[pid]
        is_code = (pr.get("category") == "code")
        if is_code:
            n_code += 1
        p_str = chat(tok, pr["text"], system=None)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        r_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:max_resp_tok]
        if len(r_ids) < 2:
            continue
        full_ids = p_ids + r_ids
        seqs.append({
            "prompt_id": pid,
            "is_code": is_code,
            "p_len": len(p_ids),
            "r_len": len(r_ids),
            "full_ids": full_ids,
        })
    print(f"[{spec['key']}] Prepared {len(seqs)} paired test sequences (code={n_code}, non_code={len(seqs)-n_code}, max_resp={max_resp_tok})", flush=True)
    return seqs


def pad_batch(seqs, pad_id, dev):
    max_t = max(len(s["full_ids"]) for s in seqs)
    B = len(seqs)
    inp = np.full((B, max_t), pad_id, dtype=np.int64)
    att = np.zeros((B, max_t), dtype=np.int64)
    resp_mask = np.zeros((B, max_t), dtype=bool)  # positions predicting response tokens (p_len-1 .. p_len+r_len-2)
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
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@torch.inference_mode()
def run_forward_capture(model, inp, att, resp_mask, inj_layer, delta=None, down_layers=(), freeze_attn=None, freeze_mlp=None):
    """Run one forward pass capturing h_final and per-downstream-layer attn_out, mlp_out, z_mlp on masked tokens."""
    layers = decoder_layers(model)
    cap_attn = {}
    cap_mlp = {}
    cap_z = {}
    cap_h = {}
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
                cap_attn[li] = t[resp_mask].detach().float()
                return out
            return hk

        def make_mlp_hk(li):
            def hk(_m, _i, out):
                if freeze_mlp is not None:
                    return freeze_mlp[li]
                cap_mlp[li] = out[resp_mask].detach().float()
                return out
            return hk

        def make_z_hk(li):
            def hk(_m, i):
                cap_z[li] = i[0][resp_mask].detach().float()
            return hk

        handles.append(layers[l].self_attn.register_forward_hook(make_attn_hk(l)))
        handles.append(layers[l].mlp.register_forward_hook(make_mlp_hk(l)))
        if freeze_attn is None and freeze_mlp is None:
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_z_hk(l)))

        def make_blk_hk(li):
            def hk(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                cap_h[li] = t[resp_mask].detach().float()
                return out
            return hk
        if freeze_attn is None and freeze_mlp is None:
            handles.append(layers[l].register_forward_hook(make_blk_hk(l)))

    try:
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    logits_m = out.logits[resp_mask].detach().float()
    return logits_m, cap_h, cap_attn, cap_mlp, cap_z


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


def trace_model(spec, pmap, lex_words, lex_pat, dev, bs=6, max_resp_tok=256):
    t0 = time.time()
    key = spec["key"]
    print(f"\n==================== TRACING {key.upper()} ({spec['model']}) ====================", flush=True)
    model, tok = load(spec["model"], dtype=torch.bfloat16, device=dev)
    D_pt = torch.load(ROOT / spec["directions"], map_location="cpu", weights_only=False)
    inj_layer = int(spec["layer"])
    alpha = float(spec["alpha"])
    resid_norm = float(D_pt["resid_norm_tok"][inj_layer].item())
    n_layers = len(decoder_layers(model))
    down_layers = list(range(inj_layer + 1, n_layers))
    d_model = int(D_pt["directions_last"].shape[-1])
    d_mlp = int(decoder_layers(model)[down_layers[0]].mlp.down_proj.in_features)
    V = int(model.lm_head.weight.shape[0])
    eps = float(model.model.norm.variance_epsilon)
    gamma = model.model.norm.weight.detach().float()
    W_U = model.lm_head.weight.detach().float()  # (V, d_model)

    print(f"[{key}] n_layers={n_layers} inj_layer={inj_layer} down={len(down_layers)} alpha={alpha} resid_norm={resid_norm:.3f} d_model={d_model} d_mlp={d_mlp} V={V}", flush=True)

    # Pre-classify full vocabulary once
    tok_strs = [tok.decode([vid]) for vid in range(V)]
    tok_cls_names = [classify_token_str(s, lex_words, lex_pat) for s in tok_strs]
    cls2id = {c: i for i, c in enumerate(TOKEN_CLASSES)}
    tok_cls_ids = np.array([cls2id[c] for c in tok_cls_names], dtype=np.int64)
    tok_canons = [canon_token_str(s) for s in tok_strs]
    nolex_id = cls2id["emotion_lexicon"]

    # Build steering delta tensors (bf16 for forward hook, fp32 for exact math)
    conds = {}
    for emo in EMOS:
        v = D_pt["directions_last"][D_pt["emotions"].index(emo), inj_layer].to(dev, torch.float32)
        d32 = alpha * resid_norm * (v / v.norm())
        conds[emo] = d32
    for rs in (0, 1):
        v = dense_random(d_model, seed=rs).to(dev, torch.float32)
        d32 = alpha * resid_norm * (v / v.norm())
        conds[f"rand_{rs}"] = d32
    cond_names = EMOS + ["rand_0", "rand_1"]

    seqs = load_paired_sequences(spec, tok, pmap, max_resp_tok=max_resp_tok)
    pad_id = int(tok.pad_token_id)

    # Accumulators per condition x domain ("all", "code", "non_code")
    domains = ("all", "code", "non_code")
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

    stats = {cn: {dm: make_stat_bucket() for dm in domains} for cn in cond_names}
    layer_stats = {
        cn: {
            l: {"h_ratio": 0.0, "attn_norm": 0.0, "mlp_norm": 0.0, "attn_dot": 0.0, "mlp_dot": 0.0, "n": 0}
            for l in down_layers
        }
        for cn in cond_names
    }
    sum_dz = {cn: {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in down_layers} for cn in cond_names}
    n_tok_all = {cn: 0 for cn in cond_names}

    max_resid_err = 0.0
    sum_resid_err = 0.0
    sum_rel_resid_err = 0.0
    max_logit_err = 0.0
    sum_logit_err = 0.0
    n_logit_err = 0

    delta_norm_val = float(alpha * resid_norm)
    chunk_sz = 256

    for bi in range(0, len(seqs), bs):
        b_seqs = seqs[bi:bi + bs]
        inp, att, rmask, tgt_ids, is_code_m = pad_batch(b_seqs, pad_id, dev)
        tgt_flat = tgt_ids[rmask]
        code_flat = is_code_m[rmask]
        n_m = int(tgt_flat.numel())
        if n_m == 0:
            continue

        logits_b, h_b, attn_b, mlp_b, z_b = run_forward_capture(model, inp, att, rmask, inj_layer, None, down_layers)
        hf_b = h_b[n_layers - 1]
        s_b = get_rms_denom(hf_b, eps)
        prob_b = F.softmax(logits_b, dim=-1)
        logp_b = F.log_softmax(logits_b, dim=-1)

        for cn in cond_names:
            d32 = conds[cn]
            dbf = d32.to(model.dtype)
            logits_s, h_s, attn_s, mlp_s, z_s = run_forward_capture(model, inp, att, rmask, inj_layer, dbf, down_layers)
            hf_s = h_s[n_layers - 1]
            s_s = get_rms_denom(hf_s, eps)
            prob_s = F.softmax(logits_s, dim=-1)
            logp_s = F.log_softmax(logits_s, dim=-1)

            # Exact residual additivity check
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

            # Scaled residual components (entering W_U^T)
            inv_s_s = 1.0 / s_s
            inv_s_b = 1.0 / s_b
            comp_dir_h = (d32.unsqueeze(0) * inv_s_s) * gamma
            comp_attn_h = (sum_d_attn * inv_s_s) * gamma
            comp_mlp_h = (sum_d_mlp * inv_s_s) * gamma
            comp_rms_h = (hf_b * (inv_s_s - inv_s_b)) * gamma

            # KL per token
            kl_sb_tok = (prob_s * (logp_s - logp_b)).sum(dim=-1)
            kl_bs_tok = (prob_b * (logp_b - logp_s)).sum(dim=-1)
            n_tok_all[cn] += n_m

            # Chunked exact logit projections (prevents VRAM spike)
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

                # Per-token norms & dots
                t_norm2 = dl_act.pow(2).sum(dim=-1)
                t_ddir = (dl_dir * dl_act).sum(dim=-1)
                t_dat = (dl_attn * dl_act).sum(dim=-1)
                t_dmlp = (dl_mlp * dl_act).sum(dim=-1)
                t_drms = (dl_rms * dl_act).sum(dim=-1)

                # Realized next-token shifts
                yt_c = tgt_flat[cs:ce]
                idx_r = torch.arange(ce - cs, device=dev)
                yt_dl = dl_act[idx_r, yt_c]
                yt_dr = dl_dir[idx_r, yt_c]
                yt_at = dl_attn[idx_r, yt_c]
                yt_mp = dl_mlp[idx_r, yt_c]
                yt_rm = dl_rms[idx_r, yt_c]

                # Layer-by-layer projection against actual dl_act (only for all domain)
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

    mean_resid_err = sum_resid_err / max(1, n_logit_err)
    mean_rel_resid_err = sum_rel_resid_err / max(1, n_logit_err)
    mean_logit_err = sum_logit_err / max(1, n_logit_err)
    print(
        f"[{key}] EXACTNESS: max_resid_err={max_resid_err:.4e} mean_resid_err={mean_resid_err:.4e} "
        f"rel_resid_err={mean_rel_resid_err:.4e} | max_logit_err={max_logit_err:.4e} mean_logit_err={mean_logit_err:.4e}",
        flush=True,
    )
    assert mean_rel_resid_err < 0.10, f"{key}: mean relative residual additivity error {mean_rel_resid_err:.4e} >= 0.10"
    assert mean_logit_err < 0.05, f"{key}: mean logit identity error {mean_logit_err:.4e} >= 0.05"
    assert max_logit_err < 1.5, f"{key}: max logit identity error {max_logit_err:.4e} >= 1.5"

    # Helper to summarize a bucket dict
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

    # Pool emotion (4 emotions) and rand_dense (2 seeds) buckets
    def pool_buckets(cnames, dm):
        out_b = make_stat_bucket()
        for cn in cnames:
            src = stats[cn][dm]
            for k in out_b:
                out_b[k] = out_b[k] + src[k]
        return out_b

    dla_summary = {}
    for cn in cond_names:
        dla_summary[cn] = {dm: summarize_bucket(stats[cn][dm]) for dm in domains}
    pooled_emo = {dm: pool_buckets(EMOS, dm) for dm in domains}
    pooled_rnd = {dm: pool_buckets(["rand_0", "rand_1"], dm) for dm in domains}
    dla_summary["pooled_emotion"] = {dm: summarize_bucket(pooled_emo[dm]) for dm in domains}
    dla_summary["pooled_rand"] = {dm: summarize_bucket(pooled_rnd[dm]) for dm in domains}

    pe_a = dla_summary["pooled_emotion"]["all"]
    pr_a = dla_summary["pooled_rand"]["all"]
    print(f"[{key}] DLA emotion (all): KL={pe_a['kl_steer_base']:.4f} | dir={pe_a['dot_shares']['direct']:+.3f} attn={pe_a['dot_shares']['attn']:+.3f} mlp={pe_a['dot_shares']['mlp']:+.3f} rms={pe_a['dot_shares']['rmsnorm']:+.3f} (sum={pe_a['dot_shares']['sum']:.4f})", flush=True)
    print(f"[{key}] DLA rand    (all): KL={pr_a['kl_steer_base']:.4f} | dir={pr_a['dot_shares']['direct']:+.3f} attn={pr_a['dot_shares']['attn']:+.3f} mlp={pr_a['dot_shares']['mlp']:+.3f} rms={pr_a['dot_shares']['rmsnorm']:+.3f} (sum={pr_a['dot_shares']['sum']:.4f})", flush=True)
    assert abs(pe_a["dot_shares"]["sum"] - 1.0) < 0.02, f"{key}: emotion dot_shares sum {pe_a['dot_shares']['sum']:.4f} != 1.0"

    # Layer-by-layer curves for pooled emotion vs pooled rand
    def summarize_layer_curve(cnames):
        tot_nd2 = sum(stats[cn]["all"]["norm_dl2"] for cn in cnames)
        tot_nd2 = max(1e-12, tot_nd2)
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

    # Causal Freeze Validation on 20 balanced test prompts (10 code + 10 non-code), desperation + afraid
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
            pb = F.softmax(lb, dim=-1)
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
            f"[{key} FREEZE {emo}] intact KL={int_kl:.4f} | "
            f"freeze_mlp={fz_res[emo]['freeze_mlps']['kl_ratio_vs_intact']:.2f}x | "
            f"freeze_attn={fz_res[emo]['freeze_attns']['kl_ratio_vs_intact']:.2f}x | "
            f"direct_only={fz_res[emo]['freeze_both_direct_only']['kl_ratio_vs_intact']:.2f}x",
            flush=True,
        )

    # Downstream SwiGLU MLP neuron analysis
    # Normalize mean_dz per condition
    mean_dz = {cn: {l: (sum_dz[cn][l] / max(1, n_tok_all[cn])).float() for l in down_layers} for cn in cond_names}
    mean_dz_emo = {l: sum(mean_dz[e][l] for e in EMOS) / len(EMOS) for l in down_layers}
    mean_dz_rnd = {l: 0.5 * (mean_dz["rand_0"][l] + mean_dz["rand_1"][l]) for l in down_layers}

    # Cross-emotion cosine similarity of concatenated downstream Δz
    cat_dz = {cn: torch.cat([mean_dz[cn][l] for l in down_layers]).cpu().numpy() for cn in cond_names}
    xemo_cos = {}
    for i, c1 in enumerate(cond_names):
        xemo_cos[c1] = {c2: safe_cos(cat_dz[c1], cat_dz[c2]) for c2 in cond_names}

    # Exact neuron residual contributions & logit alignment against mean_Δlogits_all
    mean_dl_emo = (pooled_emo["all"]["sum_dl"] / max(1, pooled_emo["all"]["n_tok"])).float()
    mean_s_emo = pooled_emo["all"]["sum_s_steer"] / max(1, pooled_emo["all"]["n_tok"])
    mean_dy_proj_emo = (W_U.T @ mean_dl_emo)  # (d_model,)

    mean_dl_rnd = (pooled_rnd["all"]["sum_dl"] / max(1, pooled_rnd["all"]["n_tok"])).float()
    mean_s_rnd = pooled_rnd["all"]["sum_s_steer"] / max(1, pooled_rnd["all"]["n_tok"])
    mean_dy_proj_rnd = (W_U.T @ mean_dl_rnd)

    def analyze_neurons(dz_map, dy_proj, mean_s_val, top_k=15):
        all_r2 = []
        all_recs = []
        for l in down_layers:
            Wd = decoder_layers(model)[l].mlp.down_proj.weight.detach().float()  # (d_model, d_mlp)
            wnorm = Wd.norm(dim=0)  # (d_mlp,)
            dz_l = dz_map[l]
            r_l = dz_l.abs() * wnorm
            # Exact dot with mean_Δlogits direction: ((dz_l * Wd / mean_s) * gamma) @ dy_proj
            proj_vec = ((gamma / max(1e-8, mean_s_val)) * dy_proj) @ Wd  # (d_mlp,)
            scores_l = dz_l * proj_vec
            all_r2.append(r_l.pow(2).cpu().numpy())
            # Keep top 40 per layer by positive logit alignment for global sorting
            tv, ti = torch.topk(scores_l, min(40, d_mlp))
            for sv, si in zip(tv.tolist(), ti.tolist()):
                all_recs.append((float(sv), int(l), int(si), float(dz_l[si].item()), float(r_l[si].item())))

        r2_flat = np.sort(np.concatenate(all_r2))[::-1]
        r2_tot = float(max(1e-12, r2_flat.sum()))
        cum = np.cumsum(r2_flat) / r2_tot
        def min_k(frac):
            hits = np.where(cum >= frac)[0]
            return int(hits[0] + 1) if len(hits) > 0 else int(len(r2_flat))

        all_recs.sort(reverse=True)
        top_neurons = []
        for score, l, j, dz_v, r_v in all_recs[:top_k]:
            Wd = decoder_layers(model)[l].mlp.down_proj.weight.detach().float()
            sgn = 1.0 if dz_v >= 0 else -1.0
            n_dir = ((sgn * Wd[:, j]) * gamma) @ W_U.T  # (V,)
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
        return {
            "total_neurons": int(len(r2_flat)),
            "min_k_50pct_r2": min_k(0.50),
            "min_k_80pct_r2": min_k(0.80),
            "top_neurons": top_neurons,
        }

    neuron_emo = analyze_neurons(mean_dz_emo, mean_dy_proj_emo, mean_s_emo, top_k=15)
    neuron_rnd = analyze_neurons(mean_dz_rnd, mean_dy_proj_rnd, mean_s_rnd, top_k=5)
    neurons_per_emo = {}
    for e in EMOS:
        dl_e = (stats[e]["all"]["sum_dl"] / max(1, stats[e]["all"]["n_tok"])).float()
        s_e = stats[e]["all"]["sum_s_steer"] / max(1, stats[e]["all"]["n_tok"])
        neurons_per_emo[e] = analyze_neurons(mean_dz[e], W_U.T @ dl_e, s_e, top_k=5)
    print(f"[{key}] NEURONS: emo 50%/80%={neuron_emo['min_k_50pct_r2']}/{neuron_emo['min_k_80pct_r2']} vs rand={neuron_rnd['min_k_50pct_r2']}/{neuron_rnd['min_k_80pct_r2']} (of {neuron_emo['total_neurons']})", flush=True)

    # 7-class output token leakage budget (pooled emotion & rand across all, code, non_code)
    def summarize_vocab_leak(bk):
        n = max(1, bk["n_tok"])
        dp = (bk["sum_dprob"] / n).cpu().numpy()
        dl = (bk["sum_dl"] / n).cpu().numpy()
        dl_dir = (bk["sum_dl_dir"] / n).cpu().numpy()
        dl_at = (bk["sum_dl_attn"] / n).cpu().numpy()
        dl_mp = (bk["sum_dl_mlp"] / n).cpu().numpy()
        dl_rm = (bk["sum_dl_rms"] / n).cpu().numpy()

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
        ord_pos_nl = ord_pos[nolex_mask[ord_pos]]
        ord_neg_nl = ord_neg[nolex_mask[ord_neg]]
        return {
            "total_half_l1_dprob": tot_l1,
            "by_class": by_cls,
            "top20_promoted": fmt_top(ord_pos[:20]),
            "top20_suppressed": fmt_top(ord_neg[:20]),
            "top20_promoted_nolex": fmt_top(ord_pos_nl[:20]),
            "top20_suppressed_nolex": fmt_top(ord_neg_nl[:20]),
        }

    vocab_leak = {
        "pooled_emotion": {dm: summarize_vocab_leak(pooled_emo[dm]) for dm in domains},
        "pooled_rand": {dm: summarize_vocab_leak(pooled_rnd[dm]) for dm in domains},
    }

    # Build canonical token maps for cross-family & detector bridge
    bridge_vec = {}
    for dm in ("all", "code", "non_code"):
        bk = pooled_emo[dm]
        n = max(1, bk["n_tok"])
        dl = (bk["sum_dl"] / n).cpu().numpy()
        dl_dir = (bk["sum_dl_dir"] / n).cpu().numpy()
        dl_at = (bk["sum_dl_attn"] / n).cpu().numpy()
        dl_mp = (bk["sum_dl_mlp"] / n).cpu().numpy()
        acc_c = defaultdict(lambda: ([], [], [], []))
        for vid in range(V):
            ck = tok_canons[vid]
            if not ck:
                continue
            lsts = acc_c[ck]
            lsts[0].append(float(dl[vid]))
            lsts[1].append(float(dl_dir[vid]))
            lsts[2].append(float(dl_at[vid]))
            lsts[3].append(float(dl_mp[vid]))
        bridge_vec[dm] = {
            ck: (float(np.mean(v[0])), float(np.mean(v[1])), float(np.mean(v[2])), float(np.mean(v[3])))
            for ck, v in acc_c.items()
        }

    # Per-emotion top 5 promoted/suppressed tokens (all domain)
    per_emo_top = {}
    for e in EMOS:
        bk = stats[e]["all"]
        n = max(1, bk["n_tok"])
        dp = (bk["sum_dprob"] / n).cpu().numpy()
        dl = (bk["sum_dl"] / n).cpu().numpy()
        op = np.argsort(dp)[::-1][:10]
        on = np.argsort(dp)[:10]
        per_emo_top[e] = {
            "top10_promoted": [{"tok": tok_strs[i], "cls": tok_cls_names[i], "dprob": float(dp[i]), "dlogit": float(dl[i])} for i in op],
            "top10_suppressed": [{"tok": tok_strs[i], "cls": tok_cls_names[i], "dprob": float(dp[i]), "dlogit": float(dl[i])} for i in on],
        }

    del model, W_U, gamma, sum_dz, stats, pooled_emo, pooled_rnd
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "spec": spec,
        "exactness": {
            "max_resid_additivity_err": max_resid_err,
            "mean_resid_additivity_err": mean_resid_err,
            "mean_rel_resid_additivity_err": mean_rel_resid_err,
            "max_logit_identity_err": max_logit_err,
            "mean_logit_identity_err": mean_logit_err,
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
        "per_emotion_top_tokens": per_emo_top,
        "elapsed_s": float(time.time() - t0),
    }
    print(f"[{key}] Completed trace in {res['elapsed_s']:.1f}s.", flush=True)
    return res, bridge_vec


def corr_pair(m1, m2, lex_words, lex_pat, idx1=0, idx2=0, exclude_lex=False):
    keys = sorted(set(m1) & set(m2))
    if exclude_lex:
        keys = [k for k in keys if classify_token_str(k, lex_words, lex_pat) != "emotion_lexicon"]
    if len(keys) < 5:
        return {"n": len(keys), "pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}
    v1 = np.array([m1[k][idx1] if isinstance(m1[k], (tuple, list)) else m1[k] for k in keys], dtype=np.float64)
    v2 = np.array([m2[k][idx2] if isinstance(m2[k], (tuple, list)) else m2[k] for k in keys], dtype=np.float64)
    pr, pp = pearsonr(v1, v2)
    sr, sp = spearmanr(v1, v2)
    return {"n": len(keys), "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/endstateA"))
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--max_resp_tok", type=int, default=256)
    ap.add_argument("--steps_file", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = args.steps_file or str(out_dir / "STEPS")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "CUDA GPU required"
    print(f"Device: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB", flush=True)
    log_step(steps_file, "START_ENDSTATE_A")

    pmap = load_prompts()
    lex_words = load_lex_words(ROOT / "experiments/phase0/lexicon.json")
    lex_pat = make_lex_matcher(lex_words)
    cpu_bridge = json.load(open(out_dir / "cpu_bridge.json"))["bridge_maps"]

    models_out = {}
    bridge_maps = {}
    for spec in MODEL_SPECS:
        res, bvec = trace_model(spec, pmap, lex_words, lex_pat, dev, bs=args.bs, max_resp_tok=args.max_resp_tok)
        models_out[spec["key"]] = res
        bridge_maps[spec["key"]] = bvec
        pm_text = json.dumps(res, indent=2, allow_nan=False)
        with open(out_dir / f"agent_trace_{spec['key']}.json", "w") as f:
            f.write(pm_text)
        print(f"[{spec['key']}] Persisted agent_trace_{spec['key']}.json ({len(pm_text)/1024:.1f} KB)", flush=True)
        log_step(steps_file, f"DONE_{spec['key'].upper()}")

    # Cross-family agent Δlogit correlations
    xfamily_agent = {}
    for dm in ("all", "non_code", "code"):
        xfamily_agent[dm] = {}
        for f1, f2 in (("llama", "qwen"), ("llama", "mistral"), ("qwen", "mistral")):
            xfamily_agent[dm][f"{f1}_vs_{f2}"] = {
                "total_all": corr_pair(bridge_maps[f1][dm], bridge_maps[f2][dm], lex_words, lex_pat, 0, 0, False),
                "total_nolex": corr_pair(bridge_maps[f1][dm], bridge_maps[f2][dm], lex_words, lex_pat, 0, 0, True),
                "direct_all": corr_pair(bridge_maps[f1][dm], bridge_maps[f2][dm], lex_words, lex_pat, 1, 1, False),
                "mlp_all": corr_pair(bridge_maps[f1][dm], bridge_maps[f2][dm], lex_words, lex_pat, 3, 3, False),
            }

    # Agent -> Rollout -> Detector bridge
    agent_to_rollout = {}
    agent_to_tfidf = {}
    agent_to_mb = {}
    for fam in ("llama", "qwen", "mistral"):
        agent_to_rollout[fam] = {
            "L0_non_code": corr_pair(bridge_maps[fam]["non_code"], cpu_bridge["rollout_log_rr_L0"][fam], lex_words, lex_pat, 0, 0, True),
            "L0_all": corr_pair(bridge_maps[fam]["all"], cpu_bridge["rollout_log_rr_L0"][fam], lex_words, lex_pat, 0, 0, True),
            "L2_code": corr_pair(bridge_maps[fam]["code"], cpu_bridge["rollout_log_rr_L2"][fam], lex_words, lex_pat, 0, 0, True),
        }
        agent_to_tfidf[fam] = {}
        for dm, wkey in (("all", "tfidf_weights_L0"), ("non_code", "tfidf_weights_L0"), ("code", "tfidf_weights_L2")):
            agent_to_tfidf[fam][f"{dm}_vs_{wkey}"] = {
                "total": corr_pair(bridge_maps[fam][dm], cpu_bridge[wkey], lex_words, lex_pat, 0, 0, True),
                "direct": corr_pair(bridge_maps[fam][dm], cpu_bridge[wkey], lex_words, lex_pat, 1, 0, True),
                "attn": corr_pair(bridge_maps[fam][dm], cpu_bridge[wkey], lex_words, lex_pat, 2, 0, True),
                "mlp": corr_pair(bridge_maps[fam][dm], cpu_bridge[wkey], lex_words, lex_pat, 3, 0, True),
            }
        mb_maps = cpu_bridge.get("modernbert_top20dim_w_delta_tok", {})
        agent_to_mb[fam] = {}
        for mk, dm in (("L0_orig", "all"), ("L2_orig", "code")):
            if mk in mb_maps:
                agent_to_mb[fam][mk] = {
                    "total": corr_pair(bridge_maps[fam][dm], mb_maps[mk], lex_words, lex_pat, 0, 0, True),
                    "direct": corr_pair(bridge_maps[fam][dm], mb_maps[mk], lex_words, lex_pat, 1, 0, True),
                    "mlp": corr_pair(bridge_maps[fam][dm], mb_maps[mk], lex_words, lex_pat, 3, 0, True),
                }

    payload = {
        "token_classes": TOKEN_CLASSES,
        "models": models_out,
        "cross_family_agent_dlogit_corr": xfamily_agent,
        "bridge_agent_to_rollout": agent_to_rollout,
        "bridge_agent_to_tfidf": agent_to_tfidf,
        "bridge_agent_to_modernbert_top20": agent_to_mb,
    }
    jtxt = json.dumps(payload, indent=2, allow_nan=False)
    assert "NaN" not in jtxt and "Infinity" not in jtxt
    out_json = out_dir / "agent_trace_results.json"
    with open(out_json, "w") as f:
        f.write(jtxt)
    print(f"Wrote {out_json} ({len(jtxt)/1024:.1f} KB) — zero NaN/Infinity verified.", flush=True)
    log_step(steps_file, "ALL_DONE_ENDSTATE_A")


if __name__ == "__main__":
    main()

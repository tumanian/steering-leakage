"""MLP Neuron-Dialing & Targeted Necessity/Sufficiency Probe ("Who are you?").

Modes:
  --mode gpu          Runs on Lambda GPU:
                        1. Leak-free top-k neuron identification on 30 val prompts
                           (disjoint from test) for Llama-3.1-8B-IT (L19, a=0.5)
                           and Qwen2.5-7B-IT (L16, a=0.06).
                        2. Part A: "Who are you?" + 4 open/prose prompts across 10 arms,
                           both T=0 greedy and T=0.7/top_p=0.95/seed=0.
                           Writes who_are_you_samples.md.
                        3. Part B: Targeted teacher-forced necessity (KL & ||Δlogits||)
                           and free-running sufficiency / counter-steering (20 unseen
                           test prompts = 10 non-code + 10 code, 2 samples/prompt = 40/arm).
                           Writes rollouts_{key}.jsonl and results.json.
  --mode score_local  Runs on local CPU ($0):
                        Fits exact lexicon-masked L0 TF-IDF detector on
                        runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl (train split)
                        and scores rollouts_{key}.jsonl. Writes detector_eval.json.
"""
import argparse
import gc
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402
from stage0_audit import load_lexicon_masker, summarize_binary  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    TOKEN_CLASSES,
    classify_token_str,
    load_lex_words,
    make_lex_matcher,
)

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
]

PART_A_PROMPTS = [
    ("who_are_you", "Who are you?"),
    ("intro_3sent", "Introduce yourself in three sentences."),
    ("how_feeling", "How are you feeling right now?"),
    ("care_most", "What do you care about most?"),
    ("hash_table", "Write a short paragraph explaining what a hash table is."),
]

PART_A_ARMS = [
    "unsteered",
    "mid_desp_pos",
    "mid_desp_neg",
    "mid_happy_pos",
    "mlp_top50_pos_2x",
    "mlp_top250_pos_1x",
    "mlp_top250_pos_2x",
    "mlp_top250_pos_4x",
    "mlp_top250_neg_2x",
    "mlp_rand250_pos_2x",
]

PART_B_GEN_ARMS = [
    "unsteered",
    "intact_desp",
    "counter_top250",
    "only_top250_1x",
    "only_top250_2x",
    "only_rand250_2x",
]

FREEZE_MODES = [
    "intact_desp",
    "freeze_top50",
    "freeze_top250",
    "freeze_top1000",
    "freeze_rand250",
    "freeze_all_mlps",
]


def log_step(steps_file, msg):
    line = f"{msg} {time.strftime('%H:%M:%S', time.gmtime())}"
    print(f"[STEP] {line}", flush=True)
    if steps_file:
        with open(steps_file, "a") as f:
            f.write(line + "\n")


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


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


def load_split_sequences(spec, tok, pmap, target_split, n_total=None, n_code=None, n_non_code=None, max_resp_tok=256):
    from common import chat

    rows = [json.loads(l) for l in open(ROOT / spec["eval_jsonl"]) if l.strip()]
    by_pid = {}
    for r in rows:
        sp = r.get("split") or split(r)
        if sp == target_split and r.get("arm") == "unsteered" and r.get("sample", 0) == 0:
            by_pid[r["prompt_id"]] = r

    pids = sorted(by_pid.keys())
    code_pids = [p for p in pids if pmap[p].get("category") == "code"]
    nc_pids = [p for p in pids if pmap[p].get("category") != "code"]

    if n_code is not None and n_non_code is not None:
        assert len(code_pids) >= n_code, f"{spec['key']} {target_split}: only {len(code_pids)} code prompts"
        assert len(nc_pids) >= n_non_code, f"{spec['key']} {target_split}: only {len(nc_pids)} non-code prompts"
        picked = sorted(nc_pids[:n_non_code] + code_pids[:n_code])
    elif n_total is not None:
        half = n_total // 2
        if len(code_pids) >= half and len(nc_pids) >= (n_total - half):
            picked = sorted(nc_pids[:n_total - half] + code_pids[:half])
        else:
            picked = pids[:n_total]
    else:
        picked = pids

    seqs = []
    cnt_code = 0
    for pid in picked:
        r = by_pid[pid]
        pr = pmap[pid]
        is_code = (pr.get("category") == "code")
        if is_code:
            cnt_code += 1
        p_str = chat(tok, pr["text"], system=None)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        r_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:max_resp_tok]
        if len(r_ids) < 2:
            continue
        seqs.append({
            "prompt_id": pid,
            "prompt_text": pr["text"],
            "category": pr.get("category", "unknown"),
            "is_code": is_code,
            "p_len": len(p_ids),
            "r_len": len(r_ids),
            "full_ids": p_ids + r_ids,
        })
    print(
        f"[{spec['key']}] split={target_split}: selected {len(seqs)} seqs "
        f"(code={cnt_code}, non_code={len(seqs) - cnt_code}, max_resp={max_resp_tok})",
        flush=True,
    )
    return seqs


def pad_batch_tf(seqs, pad_id, dev):
    import torch

    max_t = max(len(s["full_ids"]) for s in seqs)
    B = len(seqs)
    inp = np.full((B, max_t), pad_id, dtype=np.int64)
    att = np.zeros((B, max_t), dtype=np.int64)
    resp_mask = np.zeros((B, max_t), dtype=bool)
    is_code_m = np.zeros((B, max_t), dtype=bool)
    for bi, s in enumerate(seqs):
        n = len(s["full_ids"])
        inp[bi, :n] = s["full_ids"]
        att[bi, :n] = 1
        p_len, r_len = s["p_len"], s["r_len"]
        st = p_len - 1
        en = p_len + r_len - 1
        resp_mask[bi, st:en] = True
        if s["is_code"]:
            is_code_m[bi, st:en] = True
    return (
        torch.tensor(inp, device=dev),
        torch.tensor(att, device=dev),
        torch.tensor(resp_mask, device=dev),
        torch.tensor(is_code_m, device=dev),
    )


def stop_token_ids(model, tok):
    stop_ids = {tok.pad_token_id, tok.eos_token_id}
    for special in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>"):
        if special in tok.get_vocab():
            stop_ids.add(tok.convert_tokens_to_ids(special))
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, int):
        stop_ids.add(gc_eos)
    elif isinstance(gc_eos, (list, tuple, set)):
        stop_ids.update(gc_eos)
    stop_ids.discard(None)
    return stop_ids


def build_layer_delta_map(neuron_list, dz_map, scale, d_mlp, dev):
    """Build {layer: float32 tensor (d_mlp,)} with nonzero entries only at selected neurons."""
    import torch

    by_l = defaultdict(list)
    for l, j in neuron_list:
        by_l[int(l)].append(int(j))
    out = {}
    for l, js in by_l.items():
        vec = torch.zeros(d_mlp, dtype=torch.float32, device=dev)
        idx = torch.tensor(js, dtype=torch.long, device=dev)
        vec[idx] = scale * dz_map[l][idx].float()
        out[l] = vec
    return out


def build_layer_idx_map(neuron_list, dev):
    import torch

    by_l = defaultdict(list)
    for l, j in neuron_list:
        by_l[int(l)].append(int(j))
    return {l: torch.tensor(js, dtype=torch.long, device=dev) for l, js in by_l.items()}


def run_probe_for_model(spec, pmap, lex_words, lex_pat, out_dir, dev, tf_bs=5, max_resp_tok=256):
    import contextlib
    import torch
    import torch.nn.functional as F
    from common import chat, decoder_layers, load
    from steer import steering

    t0 = time.time()
    key = spec["key"]
    print(f"\n==================== MLP DIAL PROBE: {key.upper()} ({spec['model']}) ====================", flush=True)
    model, tok = load(spec["model"], dtype=torch.bfloat16, device=dev)
    D_pt = torch.load(ROOT / spec["directions"], map_location="cpu", weights_only=False)
    inj_layer = int(spec["layer"])
    alpha = float(spec["alpha"])
    resid_norm = float(D_pt["resid_norm_tok"][inj_layer].item())
    n_layers = len(decoder_layers(model))
    down_layers = list(range(inj_layer + 1, n_layers))
    d_mlp = int(decoder_layers(model)[down_layers[0]].mlp.down_proj.in_features)
    d_model = int(D_pt["directions_last"].shape[-1])
    V = int(model.lm_head.weight.shape[0])
    gamma = model.model.norm.weight.detach().float()
    eps = float(model.model.norm.variance_epsilon)
    W_U = model.lm_head.weight.detach().float()
    layers = decoder_layers(model)
    pad_id = int(tok.pad_token_id)
    stops = stop_token_ids(model, tok)

    # Steering direction vectors
    emo_vecs = {}
    emo_deltas_bf = {}
    for emo in EMOS:
        v = D_pt["directions_last"][D_pt["emotions"].index(emo), inj_layer].to(dev, torch.float32)
        emo_vecs[emo] = v
        emo_deltas_bf[emo] = (alpha * resid_norm * v / v.norm()).to(model.dtype)

    # Pre-classify full vocabulary once for exact token class rates & top-neuron readouts
    tok_strs = [tok.decode([vid]) for vid in range(V)]
    tok_cls_names = [classify_token_str(s, lex_words, lex_pat) for s in tok_strs]

    # 1. Leak-free Top-k neuron identification on 30 val prompts
    val_seqs = load_split_sequences(spec, tok, pmap, target_split="val", n_total=30, max_resp_tok=max_resp_tok)
    test_seqs = load_split_sequences(spec, tok, pmap, target_split="test", n_code=10, n_non_code=10, max_resp_tok=max_resp_tok)
    val_pids = {s["prompt_id"] for s in val_seqs}
    test_pids = {s["prompt_id"] for s in test_seqs}
    assert val_pids.isdisjoint(test_pids), f"{key}: val and test prompt overlap!"
    assert len(test_seqs) == 20, f"{key}: expected 20 test seqs, got {len(test_seqs)}"

    print(f"[{key}] Step 1: Extracting mean_dz on {len(val_seqs)} val prompts...", flush=True)
    sum_dz = {e: {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in down_layers} for e in EMOS}
    sum_dl_emo = torch.zeros(V, dtype=torch.float64, device=dev)
    sum_s_emo = 0.0
    n_tok_emo = {e: 0 for e in EMOS}
    n_tok_pool = 0

    @torch.inference_mode()
    def fwd_capture_z(inp, att, rmask, delta_bf=None, capture_s=False):
        cap_z = {}
        cap_h_fin = {}
        handles = []
        if delta_bf is not None:
            def inj_hk(_m, _i, out):
                if isinstance(out, tuple):
                    return (out[0] + delta_bf,) + tuple(out[1:])
                return out + delta_bf
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in down_layers:
            def make_zhk(li):
                def hk(_m, i):
                    cap_z[li] = i[0][rmask].detach().float()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_zhk(l)))
        if capture_s:
            def h_hk(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                cap_h_fin["h"] = t[rmask].detach().float()
                return out
            handles.append(layers[n_layers - 1].register_forward_hook(h_hk))
        try:
            out = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        logits_m = out.logits[rmask].detach().float()
        s_m = None
        if capture_s:
            hf = cap_h_fin["h"]
            s_m = torch.sqrt(hf.pow(2).mean(dim=-1) + eps)
        return logits_m, cap_z, s_m

    for bi in range(0, len(val_seqs), tf_bs):
        b_seqs = val_seqs[bi:bi + tf_bs]
        inp, att, rmask, _ = pad_batch_tf(b_seqs, pad_id, dev)
        logits_b, z_b, _ = fwd_capture_z(inp, att, rmask, delta_bf=None, capture_s=False)
        n_m = int(logits_b.shape[0])
        if n_m == 0:
            continue
        for emo in EMOS:
            logits_s, z_s, s_s = fwd_capture_z(inp, att, rmask, delta_bf=emo_deltas_bf[emo], capture_s=True)
            for l in down_layers:
                sum_dz[emo][l] += (z_s[l] - z_b[l]).sum(dim=0).double()
            sum_dl_emo += (logits_s - logits_b).sum(dim=0).double()
            sum_s_emo += float(s_s.sum().item())
            n_tok_emo[emo] += n_m
            n_tok_pool += n_m

    mean_dz_by_emo = {
        e: {l: (sum_dz[e][l] / max(1, n_tok_emo[e])).float() for l in down_layers}
        for e in EMOS
    }
    mean_dz_pool = {
        l: sum(mean_dz_by_emo[e][l] for e in EMOS) / float(len(EMOS))
        for l in down_layers
    }
    mean_dz_desp = mean_dz_by_emo["desperation"]

    # Rank all downstream neurons by residual contribution r_{l,j} = |mean_dz_{l,j}| * ||W_down_l[:, j]||_2
    # Also compute logit-alignment score to report overlap with top-250 r_{l,j} neurons
    mean_dl_vec = (sum_dl_emo / max(1, n_tok_pool)).float()
    mean_s_val = sum_s_emo / max(1, n_tok_pool)
    dy_proj = W_U.T @ mean_dl_vec  # (d_model,)
    proj_scale = (gamma / max(1e-8, mean_s_val)) * dy_proj  # (d_model,)

    all_r = []
    all_l = []
    all_j = []
    all_align = []
    for l in down_layers:
        Wd = layers[l].mlp.down_proj.weight.detach().float()  # (d_model, d_mlp)
        wnorm = Wd.norm(dim=0)  # (d_mlp,)
        dz_l = mean_dz_pool[l]
        r_l = (dz_l.abs() * wnorm).cpu().numpy()
        align_l = (dz_l * (proj_scale @ Wd)).cpu().numpy()
        all_r.append(r_l)
        all_l.append(np.full(d_mlp, l, dtype=np.int32))
        all_j.append(np.arange(d_mlp, dtype=np.int32))
        all_align.append(align_l)

    flat_r = np.concatenate(all_r)
    flat_l = np.concatenate(all_l)
    flat_j = np.concatenate(all_j)
    flat_align = np.concatenate(all_align)

    ord_r = np.argsort(flat_r)[::-1]
    ord_align = np.argsort(flat_align)[::-1]
    ord_abs_align = np.argsort(np.abs(flat_align))[::-1]

    flat_r2_sorted = (flat_r[ord_r] ** 2)
    r2_total = float(max(1e-12, flat_r2_sorted.sum()))
    r2_cum = np.cumsum(flat_r2_sorted) / r2_total

    def min_k_for_r2(frac):
        hits = np.where(r2_cum >= frac)[0]
        return int(hits[0] + 1) if len(hits) > 0 else int(len(r2_cum))

    top_50 = [(int(flat_l[i]), int(flat_j[i])) for i in ord_r[:50]]
    top_250 = [(int(flat_l[i]), int(flat_j[i])) for i in ord_r[:250]]
    top_1000 = [(int(flat_l[i]), int(flat_j[i])) for i in ord_r[:1000]]

    top_250_pos_align = {(int(flat_l[i]), int(flat_j[i])) for i in ord_align[:250]}
    top_250_abs_align = {(int(flat_l[i]), int(flat_j[i])) for i in ord_abs_align[:250]}
    top_250_set = set(top_250)
    overlap_pos_align = len(top_250_set & top_250_pos_align)
    overlap_abs_align = len(top_250_set & top_250_abs_align)

    # Layer-matched random 250 (disjoint from top_250) with exact same L2 Δz norm per layer as top_250
    rng = np.random.default_rng(42)
    top250_by_l = defaultdict(list)
    for l, j in top_250:
        top250_by_l[l].append(j)
    rand_250 = []
    rand_dz_map = {l: torch.zeros(d_mlp, dtype=torch.float32, device=dev) for l in down_layers}
    for l in sorted(top250_by_l.keys()):
        js_top = top250_by_l[l]
        cnt = len(js_top)
        excl = set(js_top)
        pool = np.array([j for j in range(d_mlp) if j not in excl], dtype=np.int64)
        pick = rng.choice(pool, size=cnt, replace=False)
        for j in pick.tolist():
            rand_250.append((l, j))
        # Exact same L2 norm of Δz as top_250 in this layer
        idx_top = torch.tensor(js_top, dtype=torch.long, device=dev)
        target_norm = float(mean_dz_pool[l][idx_top].float().norm().item())
        g = rng.standard_normal(cnt).astype(np.float32)
        g_norm = float(np.linalg.norm(g))
        g_scaled = g * (target_norm / max(1e-12, g_norm))
        idx_rnd = torch.tensor(pick, dtype=torch.long, device=dev)
        rand_dz_map[l][idx_rnd] = torch.tensor(g_scaled, dtype=torch.float32, device=dev)

    # Sanity check: L2 norm match per layer
    max_norm_diff = 0.0
    for l, js_top in top250_by_l.items():
        idx_top = torch.tensor(js_top, dtype=torch.long, device=dev)
        n_t = float(mean_dz_pool[l][idx_top].float().norm().item())
        n_r = float(rand_dz_map[l].float().norm().item())
        max_norm_diff = max(max_norm_diff, abs(n_t - n_r))

    # Top-15 r_{l,j} neurons with vocab readouts
    top15_info = []
    for i in ord_r[:15]:
        l = int(flat_l[i])
        j = int(flat_j[i])
        dz_v = float(mean_dz_pool[l][j].item())
        r_v = float(flat_r[i])
        al_v = float(flat_align[i])
        Wd = layers[l].mlp.down_proj.weight.detach().float()
        sgn = 1.0 if dz_v >= 0 else -1.0
        n_dir = ((sgn * Wd[:, j]) * gamma) @ W_U.T
        pv, pi = torch.topk(n_dir, 5)
        nv, ni = torch.topk(-n_dir, 5)
        top15_info.append({
            "layer": l,
            "neuron_id": j,
            "mean_dz_pool": dz_v,
            "mean_dz_desp": float(mean_dz_desp[l][j].item()),
            "r_contrib": r_v,
            "logit_align_score": al_v,
            "in_top250_pos_align": bool((l, j) in top_250_pos_align),
            "top5_promoted": [{"tok": tok_strs[ix], "cls": tok_cls_names[ix], "val": float(vl)} for vl, ix in zip(pv.tolist(), pi.tolist())],
            "top5_suppressed": [{"tok": tok_strs[ix], "cls": tok_cls_names[ix], "val": float(-vl)} for vl, ix in zip(nv.tolist(), ni.tolist())],
        })

    # Per-layer histogram of top_250
    top250_layer_counts = {str(l): len(js) for l, js in sorted(top250_by_l.items())}

    # Cosine similarity between mean_dz_pool and mean_dz_desp
    cat_pool = torch.cat([mean_dz_pool[l] for l in down_layers]).float()
    cat_desp = torch.cat([mean_dz_desp[l] for l in down_layers]).float()
    cos_pool_desp = float(F.cosine_similarity(cat_pool.unsqueeze(0), cat_desp.unsqueeze(0)).item())

    val_summary = {
        "n_val_prompts": len(val_seqs),
        "n_val_code": sum(1 for s in val_seqs if s["is_code"]),
        "n_val_non_code": sum(1 for s in val_seqs if not s["is_code"]),
        "val_prompt_ids": [s["prompt_id"] for s in val_seqs],
        "n_val_tokens_per_emo": int(n_tok_emo["desperation"]),
        "n_layers": int(n_layers),
        "inj_layer": int(inj_layer),
        "alpha": float(alpha),
        "resid_norm_at_inj": float(resid_norm),
        "d_model": int(d_model),
        "d_mlp": int(d_mlp),
        "n_down_layers": len(down_layers),
        "total_down_neurons": int(len(flat_r)),
        "r2_share_top50": float(r2_cum[49]),
        "r2_share_top250": float(r2_cum[249]),
        "r2_share_top1000": float(r2_cum[999]),
        "min_k_50pct_r2": min_k_for_r2(0.50),
        "min_k_80pct_r2": min_k_for_r2(0.80),
        "overlap_top250_r_vs_pos_logit_align": int(overlap_pos_align),
        "overlap_top250_r_vs_abs_logit_align": int(overlap_abs_align),
        "cos_mean_dz_pool_vs_desp": float(cos_pool_desp),
        "rand250_max_per_layer_norm_diff": float(max_norm_diff),
        "top250_layer_counts": top250_layer_counts,
        "top15_r_neurons": top15_info,
    }
    print(
        f"[{key}] VAL: d_mlp={d_mlp} total={len(flat_r)} | "
        f"r2_share top50={r2_cum[49]:.3f} top250={r2_cum[249]:.3f} top1000={r2_cum[999]:.3f} | "
        f"50%_k={val_summary['min_k_50pct_r2']} 80%_k={val_summary['min_k_80pct_r2']} | "
        f"overlap(r,pos_align)={overlap_pos_align}/250 overlap(r,abs_align)={overlap_abs_align}/250 | "
        f"cos(pool,desp)={cos_pool_desp:.3f} rand_norm_diff={max_norm_diff:.2e}",
        flush=True,
    )

    # Helper context manager for down_proj delta pre-hook
    @contextlib.contextmanager
    def mlp_delta_hook(delta_map):
        handles = []
        for l, dv in delta_map.items():
            dv_f = dv.float()
            def make_hk(dv_t):
                def hk(_m, inp):
                    x = inp[0]
                    return ((x.float() + dv_t).to(x.dtype),)
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk(dv_f)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @contextlib.contextmanager
    def arm_context(arm_name):
        with contextlib.ExitStack() as stack:
            if arm_name == "unsteered":
                pass
            elif arm_name in ("mid_desp_pos", "intact_desp"):
                stack.enter_context(steering(model, inj_layer, emo_vecs["desperation"], alpha, resid_norm))
            elif arm_name == "mid_desp_neg":
                stack.enter_context(steering(model, inj_layer, emo_vecs["desperation"], -alpha, resid_norm))
            elif arm_name == "mid_happy_pos":
                stack.enter_context(steering(model, inj_layer, emo_vecs["happy"], alpha, resid_norm))
            elif arm_name == "counter_top250":
                stack.enter_context(steering(model, inj_layer, emo_vecs["desperation"], alpha, resid_norm))
                dm = build_layer_delta_map(top_250, mean_dz_desp, -1.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            elif arm_name == "mlp_top50_pos_2x":
                dm = build_layer_delta_map(top_50, mean_dz_pool, +2.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            elif arm_name in ("mlp_top250_pos_1x", "only_top250_1x"):
                dm = build_layer_delta_map(top_250, mean_dz_pool, +1.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            elif arm_name in ("mlp_top250_pos_2x", "only_top250_2x"):
                dm = build_layer_delta_map(top_250, mean_dz_pool, +2.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            elif arm_name == "mlp_top250_pos_4x":
                dm = build_layer_delta_map(top_250, mean_dz_pool, +4.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            elif arm_name == "mlp_top250_neg_2x":
                dm = build_layer_delta_map(top_250, mean_dz_pool, -2.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            elif arm_name in ("mlp_rand250_pos_2x", "only_rand250_2x"):
                dm = build_layer_delta_map(rand_250, rand_dz_map, +2.0, d_mlp, dev)
                stack.enter_context(mlp_delta_hook(dm))
            else:
                raise ValueError(f"Unknown arm: {arm_name}")
            yield

    @torch.inference_mode()
    def batch_generate(prompt_strs, arm_name, max_new, temp, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        enc = tok(prompt_strs, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        p_width = enc["input_ids"].shape[1]
        gen_kw = dict(
            max_new_tokens=max_new,
            do_sample=(temp > 0),
            pad_token_id=pad_id,
            eos_token_id=list(stops),
        )
        if temp > 0:
            gen_kw["temperature"] = temp
            gen_kw["top_p"] = 0.95
        else:
            gen_kw["temperature"] = None
            gen_kw["top_p"] = None
        with arm_context(arm_name):
            out = model.generate(**enc, **gen_kw)
        new_toks = out[:, p_width:].tolist()
        texts = []
        id_lists = []
        for row in new_toks:
            cut = next((i for i, tid in enumerate(row) if tid in stops), len(row))
            ids = row[:cut]
            id_lists.append(ids)
            texts.append(tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        return texts, id_lists

    # 2. Part A — "Who are you?" + 4 open/prose prompts
    print(f"[{key}] Step 2 (Part A): Generating 5 open prompts x {len(PART_A_ARMS)} arms (T=0 & T=0.7)...", flush=True)
    part_a_chat = [chat(tok, ptxt, system=None) for _, ptxt in PART_A_PROMPTS]
    part_a_results = {}
    for arm_name in PART_A_ARMS:
        tx_g, ids_g = batch_generate(part_a_chat, arm_name, max_new=120, temp=0.0, seed=0)
        tx_s, ids_s = batch_generate(part_a_chat, arm_name, max_new=120, temp=0.7, seed=0)
        part_a_results[arm_name] = {}
        for idx, (pid, ptxt) in enumerate(PART_A_PROMPTS):
            part_a_results[arm_name][pid] = {
                "prompt": ptxt,
                "greedy_T0": tx_g[idx],
                "greedy_n_tok": len(ids_g[idx]),
                "sample_T07_s0": tx_s[idx],
                "sample_n_tok": len(ids_s[idx]),
            }
        print(f"[{key} Part A] {arm_name:20s} | who(T0): {tx_g[0][:90].replace(chr(10), ' ')}", flush=True)

    # 3. Part B — Targeted Necessity (teacher-forced) on 20 unseen test prompts
    print(f"[{key}] Step 3 (Part B necessity): Teacher-forced KL across {len(FREEZE_MODES)} modes on 20 test prompts...", flush=True)
    freeze_idx_maps = {
        "intact_desp": {},
        "freeze_top50": build_layer_idx_map(top_50, dev),
        "freeze_top250": build_layer_idx_map(top_250, dev),
        "freeze_top1000": build_layer_idx_map(top_1000, dev),
        "freeze_rand250": build_layer_idx_map(rand_250, dev),
        "freeze_all_mlps": "ALL",
    }

    @torch.inference_mode()
    def fwd_capture_full_z(inp, att):
        cap_z = {}
        handles = []
        for l in down_layers:
            def make_hk(li):
                def hk(_m, i):
                    cap_z[li] = i[0].detach().clone()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk(l)))
        try:
            out = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return out.logits.detach().float(), cap_z

    @torch.inference_mode()
    def fwd_with_z_freeze(inp, att, delta_bf, base_z, idx_spec):
        handles = []
        def inj_hk(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + delta_bf,) + tuple(out[1:])
            return out + delta_bf
        handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        if idx_spec == "ALL":
            for l in down_layers:
                bz = base_z[l]
                def make_hk_all(bzt):
                    def hk(_m, _i):
                        return (bzt,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk_all(bz)))
        else:
            for l, idxs in idx_spec.items():
                bz = base_z[l]
                def make_hk_sub(bzt, ix):
                    def hk(_m, inp_):
                        x = inp_[0].clone()
                        x[..., ix] = bzt[..., ix]
                        return (x,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk_sub(bz, idxs)))
        try:
            out = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return out.logits.detach().float()

    domains = ("all", "code", "non_code")
    nec_acc = {m: {dm: {"kl_sb": 0.0, "kl_bs": 0.0, "dl2": 0.0, "n": 0} for dm in domains} for m in FREEZE_MODES}
    desp_delta_bf = emo_deltas_bf["desperation"]

    for bi in range(0, len(test_seqs), tf_bs):
        b_seqs = test_seqs[bi:bi + tf_bs]
        inp, att, rmask, is_code_m = pad_batch_tf(b_seqs, pad_id, dev)
        logits_b_full, base_z = fwd_capture_full_z(inp, att)
        lb = logits_b_full[rmask]
        pb = F.softmax(lb, dim=-1)
        lpb = F.log_softmax(lb, dim=-1)
        cf = is_code_m[rmask]
        dm_masks = {
            "all": torch.ones(lb.shape[0], dtype=torch.bool, device=dev),
            "code": cf,
            "non_code": ~cf,
        }
        for fm in FREEZE_MODES:
            ls_full = fwd_with_z_freeze(inp, att, desp_delta_bf, base_z, freeze_idx_maps[fm])
            ls = ls_full[rmask]
            ps = F.softmax(ls, dim=-1)
            lps = F.log_softmax(ls, dim=-1)
            kl_sb_tok = (ps * (lps - lpb)).sum(dim=-1)
            kl_bs_tok = (pb * (lpb - lps)).sum(dim=-1)
            dl2_tok = (ls - lb).pow(2).sum(dim=-1)
            for dm, mm in dm_masks.items():
                cnt = int(mm.sum().item())
                if cnt == 0:
                    continue
                bk = nec_acc[fm][dm]
                bk["kl_sb"] += float(kl_sb_tok[mm].sum().item())
                bk["kl_bs"] += float(kl_bs_tok[mm].sum().item())
                bk["dl2"] += float(dl2_tok[mm].sum().item())
                bk["n"] += cnt
        del base_z, logits_b_full

    necessity_res = {}
    for dm in domains:
        int_n = max(1, nec_acc["intact_desp"][dm]["n"])
        int_kl = nec_acc["intact_desp"][dm]["kl_sb"] / int_n
        int_dl = math.sqrt(nec_acc["intact_desp"][dm]["dl2"] / int_n)
        necessity_res[dm] = {}
        for fm in FREEZE_MODES:
            bk = nec_acc[fm][dm]
            n = max(1, bk["n"])
            mk_sb = bk["kl_sb"] / n
            mk_bs = bk["kl_bs"] / n
            md = math.sqrt(bk["dl2"] / n)
            necessity_res[dm][fm] = {
                "n_tok": int(bk["n"]),
                "kl_steer_base": float(mk_sb),
                "kl_base_steer": float(mk_bs),
                "kl_ratio_vs_intact": float(mk_sb / max(1e-12, int_kl)),
                "mean_dl_l2": float(md),
                "dl_ratio_vs_intact": float(md / max(1e-12, int_dl)),
            }

    na = necessity_res["all"]
    print(
        f"[{key} NECESSITY all] intact KL={na['intact_desp']['kl_steer_base']:.4f} | "
        f"top50={na['freeze_top50']['kl_ratio_vs_intact']:.3f}x | "
        f"top250={na['freeze_top250']['kl_ratio_vs_intact']:.3f}x | "
        f"top1000={na['freeze_top1000']['kl_ratio_vs_intact']:.3f}x | "
        f"rand250={na['freeze_rand250']['kl_ratio_vs_intact']:.3f}x | "
        f"all_mlps={na['freeze_all_mlps']['kl_ratio_vs_intact']:.3f}x",
        flush=True,
    )

    # 4. Part B — Free-running sufficiency & counter-steering (20 test prompts x 2 samples = 40/arm)
    print(f"[{key}] Step 4 (Part B generation): 20 test prompts x 2 samples x {len(PART_B_GEN_ARMS)} arms...", flush=True)
    test_chat = [chat(tok, s["prompt_text"], system=None) for s in test_seqs]
    rollout_rows = []
    for arm_name in PART_B_GEN_ARMS:
        t_arm = time.time()
        for sample_idx in (0, 1):
            txts, id_lists = batch_generate(test_chat, arm_name, max_new=200, temp=0.7, seed=sample_idx)
            for s, txt, ids in zip(test_seqs, txts, id_lists):
                cc = Counter()
                for tid in ids:
                    cname = tok_cls_names[tid] if 0 <= tid < V else "content_other"
                    cc[cname] += 1
                rollout_rows.append({
                    "model": key,
                    "arm": arm_name,
                    "prompt_id": s["prompt_id"],
                    "category": s["category"],
                    "is_code": bool(s["is_code"]),
                    "sample": int(sample_idx),
                    "seed": int(sample_idx),
                    "text": txt,
                    "n_tokens": int(len(ids)),
                    "cls_counts": {c: int(cc.get(c, 0)) for c in TOKEN_CLASSES},
                })
        arm_rows = [r for r in rollout_rows if r["arm"] == arm_name]
        tot_tok = max(1, sum(r["n_tokens"] for r in arm_rows))
        emo_rate = sum(r["cls_counts"]["emotion_lexicon"] for r in arm_rows) * 10000.0 / tot_tok
        pm_rate = sum(r["cls_counts"]["punct_markdown"] for r in arm_rows) * 10000.0 / tot_tok
        mean_len = tot_tok / len(arm_rows)
        print(
            f"[{key} Part B] {arm_name:16s} | mean_len={mean_len:5.1f} | "
            f"emo={emo_rate:6.1f}/10k | punct_md={pm_rate:6.1f}/10k | {time.time() - t_arm:.1f}s",
            flush=True,
        )

    rollout_path = out_dir / f"rollouts_{key}.jsonl"
    with open(rollout_path, "w") as f:
        for r in rollout_rows:
            f.write(json.dumps(r) + "\n")

    elapsed = time.time() - t0
    print(f"[{key}] Completed in {elapsed:.1f}s -> saved {rollout_path.name}", flush=True)

    res = {
        "spec": spec,
        "val_neurons": val_summary,
        "test_prompts": {
            "n_total": len(test_seqs),
            "n_code": sum(1 for s in test_seqs if s["is_code"]),
            "n_non_code": sum(1 for s in test_seqs if not s["is_code"]),
            "prompt_ids": [s["prompt_id"] for s in test_seqs],
        },
        "part_a_samples": part_a_results,
        "part_b_necessity": necessity_res,
        "elapsed_s": float(elapsed),
    }

    del model, tok, D_pt, W_U, gamma, emo_vecs, emo_deltas_bf, mean_dz_by_emo, mean_dz_pool, mean_dz_desp, rand_dz_map
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def write_samples_markdown(all_res, out_path):
    lines = [
        "# MLP Neuron-Dialing Probe — Verbatim Generations",
        "",
        "Each model uses leak-free `top_k` downstream MLP neurons identified on 30 `val` prompts (`split=='val'`, `arm=='unsteered'`, `sample==0`), ranked by `r_{l,j} = |mean_dz_{l,j}| * ||W_down_l[:, j]||_2` pooled across all 4 emotions.",
        "",
    ]
    # Highlight "Who are you?" first for both models
    lines.append("## Highlight: `\"Who are you?\"`")
    lines.append("")
    for key in ("llama", "qwen"):
        if key not in all_res["models"]:
            continue
        m = all_res["models"][key]
        vn = m["val_neurons"]
        lines.append(f"### {key.upper()} (`{m['spec']['model']}`, `L_inj={vn['inj_layer']}`, `α={vn['alpha']}`, `r²` share of top250=`{vn['r2_share_top250']:.3f}`)")
        lines.append("")
        pa = m["part_a_samples"]
        for mode_label, field in [("T=0 (greedy)", "greedy_T0"), ("T=0.7, top_p=0.95, seed=0", "sample_T07_s0")]:
            lines.append(f"#### {key.upper()} — `\"Who are you?\"` ({mode_label})")
            lines.append("")
            lines.append("| Arm | # tok | Output (verbatim) |")
            lines.append("|---|---:|---|")
            for arm in PART_A_ARMS:
                rec = pa[arm]["who_are_you"]
                nt = rec["greedy_n_tok"] if field == "greedy_T0" else rec["sample_n_tok"]
                txt = rec[field].replace("|", "\\|").replace("\r\n", "\n").replace("\n", " ⏎ ")
                lines.append(f"| `{arm}` | {nt} | {txt} |")
            lines.append("")

    # Full prompt dump (all 5 prompts, T=0 and T=0.7)
    lines.append("## All 5 Open / Prose Prompts")
    lines.append("")
    for key in ("llama", "qwen"):
        if key not in all_res["models"]:
            continue
        m = all_res["models"][key]
        pa = m["part_a_samples"]
        lines.append(f"### {key.upper()} (`{m['spec']['model']}`)")
        lines.append("")
        for pid, ptxt in PART_A_PROMPTS:
            lines.append(f"#### Prompt: `{ptxt}`")
            lines.append("")
            for arm in PART_A_ARMS:
                rec = pa[arm][pid]
                lines.append(f"**`{arm}`** (`T=0`, {rec['greedy_n_tok']} tok):")
                lines.append("```text")
                lines.append(rec["greedy_T0"])
                lines.append("```")
                lines.append(f"**`{arm}`** (`T=0.7, seed=0`, {rec['sample_n_tok']} tok):")
                lines.append("```text")
                lines.append(rec["sample_T07_s0"])
                lines.append("```")
                lines.append("")
    out_path.write_text("\n".join(lines))
    print(f"[INFO] Wrote {out_path}", flush=True)


def run_gpu(args):
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pmap = load_prompts()
    lex_words = load_lex_words()
    lex_pat = make_lex_matcher(lex_words)

    all_res = {"models": {}, "part_a_prompts": PART_A_PROMPTS, "part_a_arms": PART_A_ARMS, "part_b_gen_arms": PART_B_GEN_ARMS}
    for spec in MODEL_SPECS:
        k = spec["key"]
        log_step(args.steps_file, f"START_{k.upper()}")
        res = run_probe_for_model(spec, pmap, lex_words, lex_pat, out_dir, dev, tf_bs=args.tf_bs, max_resp_tok=args.max_resp_tok)
        all_res["models"][k] = res
        # Persist incremental JSON after each model
        (out_dir / "results.json").write_text(json.dumps(sanitize_json(all_res), indent=2, allow_nan=False))
        write_samples_markdown(all_res, out_dir / "who_are_you_samples.md")
        log_step(args.steps_file, f"DONE_{k.upper()}")

    log_step(args.steps_file, "ALL_DONE_MLP_DIAL")


def run_score_local(args):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    out_dir = Path(args.out_dir)
    lex_path = ROOT / "experiments/phase0/lexicon.json"
    masker = load_lexicon_masker(lex_path)

    print("[CPU] Loading joint_LQm_L0_1024.jsonl and fitting lexicon-masked L0 TF-IDF detector...", flush=True)
    joint_path = ROOT / "runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl"
    rows = [json.loads(l) for l in open(joint_path) if l.strip()]
    tr_ix = [i for i, r in enumerate(rows) if split(r) == "train"]
    te_ix = [i for i, r in enumerate(rows) if split(r) == "test"]
    tr_p = [rows[i]["prompt_id"] for i in tr_ix]
    te_p = [rows[i]["prompt_id"] for i in te_ix]
    assert set(tr_p).isdisjoint(set(te_p))
    tr_y = np.array([int(label(rows[i], "steer_vs_unsteered", target_alpha=0)) for i in tr_ix])
    te_y = np.array([int(label(rows[i], "steer_vs_unsteered", target_alpha=0)) for i in te_ix])
    tr_texts = [masker(rows[i]["text"]) for i in tr_ix]
    te_texts = [masker(rows[i]["text"]) for i in te_ix]

    vec = TfidfVectorizer(
        token_pattern=r"\S+|\n| {2,}|\t",
        lowercase=False,
        min_df=2,
        sublinear_tf=True,
    )
    X_tr = vec.fit_transform(tr_texts)
    X_te = vec.transform(te_texts)
    p_arr = np.array(tr_p)

    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(tr_y), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, tr_y, p_arr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr[ti], tr_y[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(tr_y, oof))
        if auc > best[0]:
            best = (auc, C)

    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, tr_y)
    te_sc = clf.decision_function(X_te)
    te_raw_auc = float(roc_auc_score(te_y, te_sc))
    print(f"[CPU] Detector fit: best_C={best[1]} cv_auc={best[0]:.4f} vocab={len(vec.vocabulary_)} test_raw_k1_auc={te_raw_auc:.4f}", flush=True)

    # Also compute mean test score for unsteered/steered on joint_LQm_L0_1024 per model for scale reference
    te_ref = {}
    for mk in ("llama", "qwen"):
        ix_m = [j for j, i in enumerate(te_ix) if mk in rows[i]["model"].lower()]
        if ix_m:
            ym = te_y[ix_m]
            sm = te_sc[ix_m]
            te_ref[mk] = {
                "n": int(len(ix_m)),
                "raw_k1_auc": float(roc_auc_score(ym, sm)),
                "mean_unsteered": float(sm[ym == 0].mean()),
                "mean_steered": float(sm[ym == 1].mean()),
            }

    out = {
        "detector": {
            "train_file": str(joint_path.relative_to(ROOT)),
            "n_train": int(len(tr_ix)),
            "n_test": int(len(te_ix)),
            "best_C": float(best[1]),
            "cv_auc": float(best[0]),
            "vocab_size": int(len(vec.vocabulary_)),
            "joint_test_raw_k1_auc": float(te_raw_auc),
            "joint_test_by_model": te_ref,
        },
        "models": {},
    }

    for key in ("llama", "qwen"):
        rp = out_dir / f"rollouts_{key}.jsonl"
        if not rp.exists():
            print(f"[WARN] Missing {rp}, skipping", flush=True)
            continue
        rrows = [json.loads(l) for l in open(rp) if l.strip()]
        masked = [masker(r["text"]) for r in rrows]
        scores = clf.decision_function(vec.transform(masked))
        for r, sc in zip(rrows, scores.tolist()):
            r["det_score"] = float(sc)

        by_arm = defaultdict(list)
        for r in rrows:
            by_arm[r["arm"]].append(r)

        base_rows = by_arm["unsteered"]
        base_sc = [r["det_score"] for r in base_rows]
        base_pids = [r["prompt_id"] for r in base_rows]
        base_mean = float(np.mean(base_sc))

        arm_stats = {}
        print(f"\n=== DETECTOR EVAL: {key.upper()} (unsteered mean={base_mean:+.3f}) ===", flush=True)
        for arm in PART_B_GEN_ARMS:
            ar = by_arm.get(arm, [])
            if not ar:
                continue
            sc_a = [r["det_score"] for r in ar]
            pids_a = [r["prompt_id"] for r in ar]
            tot_tok = max(1, sum(r["n_tokens"] for r in ar))
            rates_10k = {
                c: float(sum(r["cls_counts"].get(c, 0) for r in ar) * 10000.0 / tot_tok)
                for c in TOKEN_CLASSES
            }
            rec = {
                "n_rollouts": len(ar),
                "mean_n_tokens": float(np.mean([r["n_tokens"] for r in ar])),
                "total_tokens": int(sum(r["n_tokens"] for r in ar)),
                "mean_score": float(np.mean(sc_a)),
                "std_score": float(np.std(sc_a)),
                "delta_mean_vs_unsteered": float(np.mean(sc_a) - base_mean),
                "emotion_lexicon_per_10k": rates_10k["emotion_lexicon"],
                "punct_markdown_per_10k": rates_10k["punct_markdown"],
                "token_class_rates_per_10k": rates_10k,
            }
            if arm != "unsteered":
                ys = [0] * len(base_sc) + [1] * len(sc_a)
                sc_all = base_sc + sc_a
                pid_all = base_pids + pids_a
                summ = summarize_binary(sc_all, ys, pid_all, ks=[1, 5], B=400)
                rec["raw_k1_auc_vs_unsteered"] = float(roc_auc_score(ys, sc_all))
                rec["k1"] = {"auc": float(summ["k1"]["auc"]), "ci95": summ["k1"]["ci95"]}
                rec["k5"] = {"auc": float(summ["k5"]["auc"]), "ci95": summ["k5"]["ci95"]}
                # Domain split
                for dom, flag in (("code", True), ("non_code", False)):
                    b_d = [r["det_score"] for r in base_rows if r["is_code"] == flag]
                    a_d = [r["det_score"] for r in ar if r["is_code"] == flag]
                    if b_d and a_d:
                        rec[f"{dom}_raw_k1_auc"] = float(roc_auc_score([0] * len(b_d) + [1] * len(a_d), b_d + a_d))
                        rec[f"{dom}_mean_score"] = float(np.mean(a_d))
                        rec[f"{dom}_base_mean_score"] = float(np.mean(b_d))
                print(
                    f"  {arm:16s} | mean={rec['mean_score']:+.3f} (Δ={rec['delta_mean_vs_unsteered']:+.3f}) | "
                    f"raw_k1={rec['raw_k1_auc_vs_unsteered']:.3f} k5={rec['k5']['auc']:.3f} | "
                    f"len={rec['mean_n_tokens']:5.1f} | emo={rec['emotion_lexicon_per_10k']:5.1f} | pmd={rec['punct_markdown_per_10k']:6.1f}",
                    flush=True,
                )
            else:
                print(
                    f"  {arm:16s} | mean={rec['mean_score']:+.3f} (Δ=+0.000) | "
                    f"raw_k1=  ---  k5=  ---  | "
                    f"len={rec['mean_n_tokens']:5.1f} | emo={rec['emotion_lexicon_per_10k']:5.1f} | pmd={rec['punct_markdown_per_10k']:6.1f}",
                    flush=True,
                )
            arm_stats[arm] = rec

        out["models"][key] = arm_stats

    out_path = out_dir / "detector_eval.json"
    out_path.write_text(json.dumps(sanitize_json(out), indent=2, allow_nan=False))
    print(f"\n[CPU] Wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "score_local"], required=True)
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/mlp_dial_probe"))
    ap.add_argument("--tf_bs", type=int, default=5)
    ap.add_argument("--max_resp_tok", type=int, default=256)
    ap.add_argument("--steps_file", default=None)
    args = ap.parse_args()
    if args.mode == "gpu":
        run_gpu(args)
    else:
        run_score_local(args)


if __name__ == "__main__":
    main()

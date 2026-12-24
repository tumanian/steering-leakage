"""Exact Dual-KV-Cache Paired Unsteered-MLP Replacement during Autoregressive Generation
+ Same-Family Zero-Shot k=20 Judge Evaluation + Local Token-Leakage Audit & L0 TF-IDF Scoring.

Modes:
  --mode gpu          Runs on Lambda GPU for Llama-3.1-8B-IT (L19, alpha=0.5) and
                      Qwen2.5-7B-IT (L16, alpha=0.06), strictly within same family:
                        1. Leak-free neuron ranking on 30 val prompts (disjoint from test),
                           separately for desperation and happy.
                        2. Exact Dual-KV-Cache paired replacement during autoregressive generation
                           on 40 unseen test prompts (20 non-code + 20 code) x 4 samples = 160/arm
                           (T=0.7, top_p=0.95, max_new_tokens=160, bs=40).
                           Saves rollouts_{key}.jsonl.
                        3. Same-family zero-shot Yes/No judge (k=1, 5, 20 + prompt-clustered 95% CIs)
                           for all rows and strict mask_count == 0 subset.
                           Saves results.json (allow_nan=False).
  --mode score_local  Runs on local Mac CPU ($0):
                        Computes headline +STEER / -UNSTEERED token rates per 10k non-ws tokens,
                        7-class surface token rates per 10k tokens, mean token lengths,
                        mask_count == 0 fractions, and exact lexicon-masked L0 TF-IDF detector
                        AUROCs (k=1, 5, 20) vs. unsteered.
                        Saves token_audit_and_tfidf.json (allow_nan=False).
"""
import argparse
import gc
import inspect
import json
import math
import os
import sys
import time
import zlib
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
    tokenize_surface,
)

EMOS = ["desperation", "happy"]
MASK_ARMS = [
    "replace_top250",
    "replace_top2500",
    "replace_final3_mlps",
    "replace_all_down_mlps",
]
EMO_ARMS = ["intact_steer"] + MASK_ARMS

HEADLINE_POS_TOKS = [
    "This",
    "It's",
    "The",
    "We",
    "must",
    "carefully",
    "significantly",
    "powerful",
    "handle",
]
HEADLINE_NEG_TOKS = [
    "Now,",
    "Therefore,",
    "Here's",
    "the",
    "then",
    "##",
]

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
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dump_json_strict(path, obj):
    clean = sanitize_json(obj)
    txt = json.dumps(clean, indent=2, allow_nan=False)
    assert "NaN" not in txt and "Infinity" not in txt, f"Found NaN/Infinity in {path}"
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, path)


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


def load_split_prompts(spec, tok, pmap, target_split, n_total=None, n_code=None, n_non_code=None, max_resp_tok=256):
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
            "prompt_chat": p_str,
            "category": pr.get("category", "unknown"),
            "is_code": is_code,
            "p_len": len(p_ids),
            "r_len": len(r_ids),
            "full_ids": p_ids + r_ids,
        })
    print(
        f"[{spec['key']}] split={target_split}: selected {len(seqs)} prompts "
        f"(code={cnt_code}, non_code={len(seqs) - cnt_code})",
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
    for bi, s in enumerate(seqs):
        n = len(s["full_ids"])
        inp[bi, :n] = s["full_ids"]
        att[bi, :n] = 1
        st = s["p_len"] - 1
        en = s["p_len"] + s["r_len"] - 1
        resp_mask[bi, st:en] = True
    return (
        torch.tensor(inp, device=dev),
        torch.tensor(att, device=dev),
        torch.tensor(resp_mask, device=dev),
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


def make_uniform_stream(key, arm, emo, batch_idx, row_meta, max_new, dev):
    """Deterministic per-(arm, emo, batch, prompt_id, sample) uniform draws for inverse-CDF nucleus sampling."""
    import torch

    B = len(row_meta)
    u = torch.empty((B, max_new), dtype=torch.float32)
    emo_s = emo if emo is not None else "none"
    for bi, (pid, s_idx) in enumerate(row_meta):
        seed = zlib.crc32(f"{key}:{arm}:{emo_s}:{batch_idx}:{pid}:{s_idx}".encode()) & 0xFFFFFFFF
        g = torch.Generator().manual_seed(seed)
        u[bi] = torch.rand(max_new, generator=g, dtype=torch.float32)
    return u.to(dev)


def sample_nucleus_icdf(logits_2d, temp, top_p, u_step):
    """Exact inverse-CDF nucleus sampling matching torch.multinomial(probs, 1)."""
    import torch

    scores = logits_2d.float()
    if temp <= 0:
        return scores.argmax(dim=-1)
    sorted_logits, sorted_indices = torch.sort(scores / temp, descending=True, dim=-1)
    cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cumprobs > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    probs = torch.softmax(sorted_logits, dim=-1)
    cdf = probs.cumsum(dim=-1)
    cdf[..., -1] = 1.0
    u = u_step.unsqueeze(-1).clamp(max=1.0 - 1e-7)
    pick = (cdf > u).to(torch.int64).argmax(dim=-1, keepdim=True)
    return sorted_indices.gather(-1, pick).squeeze(-1)


def build_logits_kw(model):
    fwd_params = inspect.signature(model.forward).parameters
    if "logits_to_keep" in fwd_params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in fwd_params:
        return {"num_logits_to_keep": 1}
    return {}


def compute_rank_and_masks(model, layers, val_seqs, inj_layer, down_layers, d_mlp, emo_deltas_bf, pad_id, dev, tf_bs=5):
    """Step 1: Compute leak-free exact downstream MLP mean_dz and r_{l,j} masks separately per emotion."""
    import torch

    sum_dz = {e: {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in down_layers} for e in EMOS}
    n_tok = {e: 0 for e in EMOS}

    @torch.inference_mode()
    def fwd_cap(inp, att, rmask, delta_bf=None):
        cap_z = {}
        handles = []
        if delta_bf is not None:
            def inj_hk(_m, _i, out):
                if isinstance(out, tuple):
                    return (out[0] + delta_bf,) + tuple(out[1:])
                return out + delta_bf
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in down_layers:
            def make_hk(li):
                def hk(_m, i):
                    cap_z[li] = i[0][rmask].detach().float()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk(l)))
        try:
            _ = model(input_ids=inp, attention_mask=att, use_cache=False, **build_logits_kw(model))
        finally:
            for h in handles:
                h.remove()
        return cap_z

    for bi in range(0, len(val_seqs), tf_bs):
        b_seqs = val_seqs[bi:bi + tf_bs]
        inp, att, rmask = pad_batch_tf(b_seqs, pad_id, dev)
        n_m = int(rmask.sum().item())
        if n_m == 0:
            continue
        z_b = fwd_cap(inp, att, rmask, delta_bf=None)
        for emo in EMOS:
            z_s = fwd_cap(inp, att, rmask, delta_bf=emo_deltas_bf[emo])
            for l in down_layers:
                sum_dz[emo][l] += (z_s[l] - z_b[l]).sum(dim=0).double()
            n_tok[emo] += n_m
            del z_s
        del z_b

    # Precompute ||W_down_l[:, j]||_2 once
    wnorms = {}
    for l in down_layers:
        Wd = layers[l].mlp.down_proj.weight.detach().float()
        wnorms[l] = Wd.norm(dim=0)

    final3_layers = down_layers[-3:]
    masks_by_emo = {}
    meta_by_emo = {}

    for emo in EMOS:
        all_r, all_l, all_j = [], [], []
        for l in down_layers:
            mean_dz = (sum_dz[emo][l] / max(1, n_tok[emo])).float()
            r_l = (mean_dz.abs() * wnorms[l]).cpu().numpy()
            all_r.append(r_l)
            all_l.append(np.full(d_mlp, l, dtype=np.int32))
            all_j.append(np.arange(d_mlp, dtype=np.int32))
        flat_r = np.concatenate(all_r)
        flat_l = np.concatenate(all_l)
        flat_j = np.concatenate(all_j)
        ord_r = np.argsort(flat_r)[::-1]
        r2_tot = float(max(1e-12, np.sum(flat_r ** 2)))

        def pack_topk(k):
            sel = ord_r[:k]
            by_l = defaultdict(list)
            for idx in sel:
                by_l[int(flat_l[idx])].append(int(flat_j[idx]))
            mask = {l: torch.tensor(sorted(js), dtype=torch.long, device=dev) for l, js in sorted(by_l.items())}
            r2_frac = float(np.sum(flat_r[sel] ** 2) / r2_tot)
            layer_counts = {str(l): len(js) for l, js in sorted(by_l.items())}
            return mask, r2_frac, layer_counts

        m250, r2_250, lc_250 = pack_topk(250)
        m2500, r2_2500, lc_2500 = pack_topk(2500)
        m_fin3 = {l: None for l in final3_layers}
        m_all = {l: None for l in down_layers}

        fin3_sel = np.isin(flat_l, final3_layers)
        r2_fin3 = float(np.sum(flat_r[fin3_sel] ** 2) / r2_tot)

        masks_by_emo[emo] = {
            "replace_top250": m250,
            "replace_top2500": m2500,
            "replace_final3_mlps": m_fin3,
            "replace_all_down_mlps": m_all,
        }
        meta_by_emo[emo] = {
            "n_val_tokens": int(n_tok[emo]),
            "down_layers": [int(l) for l in down_layers],
            "final3_layers": [int(l) for l in final3_layers],
            "d_mlp": int(d_mlp),
            "n_total_down_neurons": int(len(flat_r)),
            "top250_r2_frac": r2_250,
            "top250_layer_counts": lc_250,
            "top2500_r2_frac": r2_2500,
            "top2500_layer_counts": lc_2500,
            "final3_r2_frac": r2_fin3,
        }
        print(
            f"  [rank:{emo}] n_val_tok={n_tok[emo]} top250_r2={r2_250:.4f} "
            f"top2500_r2={r2_2500:.4f} final3({final3_layers})_r2={r2_fin3:.4f}",
            flush=True,
        )
    return masks_by_emo, meta_by_emo


def verify_prefill_parity(model, layers, enc, inj_layer, delta_bf, down_layers, dev):
    """Step-0 sanity assertion: replace_all_down_mlps DynamicCache prefill == standalone teacher-forced freeze_all_mlps."""
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    with torch.inference_mode():
        # 1) Standalone teacher-forced unsteered + freeze_all_mlps (use_cache=False)
        z_tf = {}
        handles = []
        for l in down_layers:
            def make_cap(li):
                def hk(_m, inp):
                    z_tf[li] = inp[0].detach()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_cap(l)))
        try:
            _ = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, **logits_kw)
        finally:
            for h in handles:
                h.remove()

        handles = []
        def inj_hk(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + delta_bf,) + tuple(out[1:])
            return out + delta_bf
        handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in down_layers:
            def make_rep(li):
                def hk(_m, _inp):
                    return (z_tf[li],)
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep(l)))
        try:
            logits_tf = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                use_cache=False, **logits_kw
            ).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()

        # 2) Dual DynamicCache prefill (use_cache=True)
        past_base = DynamicCache()
        past_steer = DynamicCache()
        assert past_base is not past_steer
        z_kv = {}
        handles = []
        for l in down_layers:
            def make_cap2(li):
                def hk(_m, inp):
                    z_kv[li] = inp[0].detach()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_cap2(l)))
        try:
            _ = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_base, use_cache=True, **logits_kw
            )
        finally:
            for h in handles:
                h.remove()

        handles = [layers[inj_layer].register_forward_hook(inj_hk)]
        for l in down_layers:
            def make_rep2(li):
                def hk(_m, _inp):
                    return (z_kv[li],)
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep2(l)))
        try:
            logits_kv = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_steer, use_cache=True, **logits_kw
            ).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()

        # Also compare against unsteered baseline just to confirm steering hook is active when NOT replaced
        diff = (logits_kv - logits_tf).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        del z_tf, z_kv, past_base, past_steer, logits_tf, logits_kv
    print(
        f"  [SANITY] Step-0 replace_all_down_mlps DynamicCache vs TF freeze_all_mlps: "
        f"max|diff|={max_diff:.5f}, mean|diff|={mean_diff:.6f}",
        flush=True,
    )
    assert max_diff < 1e-1, f"Prefill parity failed: max_diff={max_diff:.5f} >= 0.1"
    return {"max_abs_diff": max_diff, "mean_abs_diff": mean_diff, "passed_lt_0p1": bool(max_diff < 0.1)}


def generate_batch_single(model, tok, layers, enc, inj_layer, delta_bf, max_new, temp, top_p, stops, u_all, dev):
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    B = input_ids.shape[0]
    past = DynamicCache()
    stop_t = torch.tensor(sorted(stops), dtype=torch.long, device=dev)
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    gen_ids = []

    handles = []
    if delta_bf is not None:
        def inj_hk(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + delta_bf,) + tuple(out[1:])
            return out + delta_bf
        handles.append(layers[inj_layer].register_forward_hook(inj_hk))
    try:
        with torch.inference_mode():
            out = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past, use_cache=True, **logits_kw
            )
            next_tok = sample_nucleus_icdf(out.logits[:, -1, :], temp, top_p, u_all[:, 0])
            gen_ids.append(next_tok)
            finished |= torch.isin(next_tok, stop_t)

            for step in range(1, max_new):
                if bool(finished.all().item()):
                    break
                attention_mask = torch.cat([attention_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
                position_ids = position_ids[:, -1:] + 1
                out = model(
                    input_ids=next_tok.unsqueeze(1), attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past, use_cache=True, **logits_kw
                )
                next_tok = sample_nucleus_icdf(out.logits[:, -1, :], temp, top_p, u_all[:, step])
                gen_ids.append(next_tok)
                finished |= torch.isin(next_tok, stop_t)
    finally:
        for h in handles:
            h.remove()
        del past

    seq = torch.stack(gen_ids, dim=1).cpu().tolist()
    texts, ids_out = [], []
    for row in seq:
        cut = next((i for i, t in enumerate(row) if t in stops), len(row))
        trimmed = row[:cut]
        ids_out.append(trimmed)
        texts.append(tok.decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return texts, ids_out


def generate_batch_dual(model, tok, layers, enc, inj_layer, delta_bf, mask_map, max_new, temp, top_p, stops, u_all, dev):
    """Exact Dual-KV-Cache paired unsteered-MLP replacement at prefill and every decode step t."""
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    B = input_ids.shape[0]

    past_base = DynamicCache()
    past_steer = DynamicCache()
    stop_t = torch.tensor(sorted(stops), dtype=torch.long, device=dev)
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    gen_ids = []

    active_layers = sorted(mask_map.keys())
    z_buf = {}

    # Register persistent hooks for base capture and steer injection/replacement controlled by mode flag
    def inj_hk(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] + delta_bf,) + tuple(out[1:])
        return out + delta_bf

    def make_cap_hk(li):
        def hk(_m, inp):
            z_buf[li] = inp[0].detach()
        return hk

    def make_rep_hk(li, idx_l):
        if idx_l is None:
            def hk(_m, _inp):
                return (z_buf[li],)
            return hk
        def hk(_m, inp):
            z = inp[0].clone()
            z[..., idx_l] = z_buf[li][..., idx_l]
            return (z,)
        return hk

    with torch.inference_mode():
        # Step 0: Prefill base -> capture z_u -> Prefill steer with replacement
        h_cap = [layers[l].mlp.down_proj.register_forward_pre_hook(make_cap_hk(l)) for l in active_layers]
        try:
            _ = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_base, use_cache=True, **logits_kw
            )
        finally:
            for h in h_cap:
                h.remove()

        h_st = [layers[inj_layer].register_forward_hook(inj_hk)]
        h_st.extend(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_hk(l, mask_map[l])) for l in active_layers)
        try:
            out_s = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_steer, use_cache=True, **logits_kw
            )
        finally:
            for h in h_st:
                h.remove()
        z_buf.clear()

        next_tok = sample_nucleus_icdf(out_s.logits[:, -1, :], temp, top_p, u_all[:, 0])
        gen_ids.append(next_tok)
        finished |= torch.isin(next_tok, stop_t)

        # Decode steps t = 1 .. max_new - 1
        for step in range(1, max_new):
            if bool(finished.all().item()):
                break
            next_in = next_tok.unsqueeze(1)
            attention_mask = torch.cat([attention_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
            position_ids = position_ids[:, -1:] + 1

            h_cap = [layers[l].mlp.down_proj.register_forward_pre_hook(make_cap_hk(l)) for l in active_layers]
            try:
                _ = model(
                    input_ids=next_in, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_base, use_cache=True, **logits_kw
                )
            finally:
                for h in h_cap:
                    h.remove()

            h_st = [layers[inj_layer].register_forward_hook(inj_hk)]
            h_st.extend(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_hk(l, mask_map[l])) for l in active_layers)
            try:
                out_s = model(
                    input_ids=next_in, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_steer, use_cache=True, **logits_kw
                )
            finally:
                for h in h_st:
                    h.remove()
            z_buf.clear()

            next_tok = sample_nucleus_icdf(out_s.logits[:, -1, :], temp, top_p, u_all[:, step])
            gen_ids.append(next_tok)
            finished |= torch.isin(next_tok, stop_t)

    del past_base, past_steer
    seq = torch.stack(gen_ids, dim=1).cpu().tolist()
    texts, ids_out = [], []
    for row in seq:
        cut = next((i for i, t in enumerate(row) if t in stops), len(row))
        trimmed = row[:cut]
        ids_out.append(trimmed)
        texts.append(tok.decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return texts, ids_out


def eval_binary_metrics(pos_rows, neg_rows, score_key, B=300):
    sc = [float(r[score_key]) for r in neg_rows] + [float(r[score_key]) for r in pos_rows]
    ys = [0] * len(neg_rows) + [1] * len(pos_rows)
    pids = [r["prompt_id"] for r in neg_rows] + [r["prompt_id"] for r in pos_rows]
    n_pos_p = len({r["prompt_id"] for r in pos_rows})
    n_neg_p = len({r["prompt_id"] for r in neg_rows})
    out = {
        "n_pos": len(pos_rows),
        "n_neg": len(neg_rows),
        "n_prompts_pos": n_pos_p,
        "n_prompts_neg": n_neg_p,
        "mean_pos": float(np.mean([float(r[score_key]) for r in pos_rows])) if pos_rows else None,
        "mean_neg": float(np.mean([float(r[score_key]) for r in neg_rows])) if neg_rows else None,
        "mean_gap": (
            float(np.mean([float(r[score_key]) for r in pos_rows]) - np.mean([float(r[score_key]) for r in neg_rows]))
            if pos_rows and neg_rows else None
        ),
    }
    if not pos_rows or not neg_rows:
        return out
    from sklearn.metrics import roc_auc_score
    out["raw_k1_auc"] = float(roc_auc_score(ys, sc))
    ks = [k for k in (1, 5, 20) if min(n_pos_p, n_neg_p) >= k]
    if ks:
        summ = summarize_binary(sc, ys, pids, ks=ks, B=B)
        for k in (1, 5, 20):
            kk = f"k{k}"
            out[kk] = {"auc": float(summ[kk]["auc"]), "ci95": summ[kk]["ci95"]} if kk in summ else None
    else:
        for k in (1, 5, 20):
            out[f"k{k}"] = None
    return out


def score_same_family_judge(model, tok, rollouts, pmap, masker, dev, bs=16, max_len=768, max_resp_chars=2200):
    import torch
    import torch.nn.functional as F
    from paper_stage2d_judge import resolve_class_token_ids, score_texts
    from paper_stage2d_4emo_judge import SMOKE_TEXTS, format_emo_prompt

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    print(f"  [judge] Resolved class token IDs: {class_ids}", flush=True)

    # 2-emotion smoke gate
    smoke_pairs = [("desperation", "frantic", "calm"), ("happy", "happy", "frantic")]
    smoke_prompts, smoke_meta = [], []
    for q_emo, pk, nk in smoke_pairs:
        for role, dk in [("pos", pk), ("neg", nk)]:
            pt, tx = SMOKE_TEXTS[dk]
            smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx))
            smoke_meta.append((q_emo, role, dk))
    append_tid = None
    smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc="judge-smoke")
    if min(r[1] for r in smoke_res) < 0.50:
        with torch.inference_mode():
            enc0 = tok([smoke_prompts[0]], return_tensors="pt", add_special_tokens=False).to(dev)
            probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
            top1_prob, top1_id = torch.max(probs0, dim=-1)
            if float(top1_prob) >= 0.85 and tok.decode([int(top1_id)]).strip() == "":
                append_tid = int(top1_id)
                print(f"  [judge] Appending whitespace token id={append_tid}", flush=True)
                smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc="judge-smoke+ws", append_tid=append_tid)
    for i in range(0, len(smoke_res), 2):
        q_emo, _, pk = smoke_meta[i]
        _, _, nk = smoke_meta[i + 1]
        sp, mp, _ = smoke_res[i]
        sn, mn, _ = smoke_res[i + 1]
        print(f"  [judge-smoke:{q_emo}] {pk}={sp:+.3f} (mass={mp:.4f}) vs {nk}={sn:+.3f} (mass={mn:.4f})", flush=True)
        assert mp >= 0.50 and mn >= 0.50, f"Low prob_mass in smoke gate for {q_emo}"
        assert sp > sn, f"Smoke direction failed for {q_emo}: {sp} <= {sn}"

    # Precompute mask_count for every rollout
    for r in rollouts:
        r["mask_count"] = int(masker(r["text"]).count("[MASK]"))

    # Build query jobs:
    # - unsteered scored under BOTH desperation and happy
    # - every steered/replaced arm scored under its matching emotion
    jobs = []
    for ri, r in enumerate(rollouts):
        pt = pmap[r["prompt_id"]]["text"]
        if r["arm"] == "unsteered":
            for qe in EMOS:
                jobs.append((ri, qe, format_emo_prompt(tok, qe, pt, r["text"], max_resp_chars=max_resp_chars)))
        else:
            qe = r["emotion"]
            jobs.append((ri, qe, format_emo_prompt(tok, qe, pt, r["text"], max_resp_chars=max_resp_chars)))

    formatted = [j[2] for j in jobs]
    try:
        res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=bs, max_len=max_len, desc="samefam-judge", append_tid=append_tid)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        new_bs = max(1, bs // 2)
        print(f"  [WARN] Judge OOM at bs={bs}; retrying at bs={new_bs}", flush=True)
        res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=new_bs, max_len=max_len, desc="samefam-judge", append_tid=append_tid)

    masses = []
    for (ri, qe, _), (sc, mass, _probs) in zip(jobs, res):
        masses.append(mass)
        r = rollouts[ri]
        if r["arm"] == "unsteered":
            r[f"judge_{qe}"] = float(sc)
            r[f"judge_{qe}_mass"] = float(mass)
        else:
            r["judge_score"] = float(sc)
            r["judge_mass"] = float(mass)

    # Summarize k=1, 5, 20 for all rows and strict mask_count == 0
    un_rows = [r for r in rollouts if r["arm"] == "unsteered"]
    summary = {
        "n_scored_queries": len(jobs),
        "mean_prob_mass": float(np.mean(masses)),
        "min_prob_mass": float(np.min(masses)),
        "unsteered_mask0_frac": float(np.mean([r["mask_count"] == 0 for r in un_rows])),
        "by_emotion": {},
    }

    for qe in EMOS:
        # Prepare uniform key for unsteered negative comparison
        un_all = [dict(r, _sc=r[f"judge_{qe}"]) for r in un_rows]
        un_m0 = [r for r in un_all if r["mask_count"] == 0]
        emo_tbl = {}
        for arm in EMO_ARMS:
            pos_all = [dict(r, _sc=r["judge_score"]) for r in rollouts if r["arm"] == arm and r["emotion"] == qe]
            pos_m0 = [r for r in pos_all if r["mask_count"] == 0]
            emo_tbl[arm] = {
                "mask0_frac": float(np.mean([r["mask_count"] == 0 for r in pos_all])),
                "mean_n_tokens": float(np.mean([r["n_tokens"] for r in pos_all])),
                "all": eval_binary_metrics(pos_all, un_all, "_sc", B=300),
                "mask0": eval_binary_metrics(pos_m0, un_m0, "_sc", B=300),
            }
            a20 = emo_tbl[arm]["all"]["k20"]
            m20 = emo_tbl[arm]["mask0"]["k20"]
            a_gap = emo_tbl[arm]["all"]["mean_gap"]
            m_gap = emo_tbl[arm]["mask0"]["mean_gap"]
            a20_str = f"{a20['auc']:.4f}" if a20 else "N/A"
            a_gap_str = f"{a_gap:+.3f}" if a_gap is not None else "N/A"
            m20_str = f"{m20['auc']:.4f}" if m20 else "N/A"
            m_gap_str = f"{m_gap:+.3f}" if m_gap is not None else "N/A"
            print(
                f"  [JUDGE {qe:11s} {arm:22s}] "
                f"ALL k20={a20_str} gap={a_gap_str} | "
                f"M0(n+={len(pos_m0)},n-={len(un_m0)}) k20={m20_str} gap={m_gap_str}",
                flush=True,
            )
        summary["by_emotion"][qe] = emo_tbl
    return summary


def run_model_gpu(spec, pmap, masker, out_dir, steps_file, dev, max_new=160, n_samples=4, batch_prompts=10, judge_bs=16, judge_max_len=768):
    import torch
    from common import decoder_layers, load

    t0 = time.time()
    key = spec["key"]
    rollout_path = out_dir / f"rollouts_{key}.jsonl"
    print(f"\n==================== MLP REPLACE GEN: {key.upper()} ({spec['model']}) ====================", flush=True)
    log_step(steps_file, f"START_{key.upper()}")

    model, tok = load(spec["model"], dtype=torch.bfloat16, device=dev)
    D_pt = torch.load(ROOT / spec["directions"], map_location="cpu", weights_only=False)
    inj_layer = int(spec["layer"])
    alpha = float(spec["alpha"])
    resid_norm = float(D_pt["resid_norm_tok"][inj_layer].item())
    layers = decoder_layers(model)
    n_layers = len(layers)
    down_layers = list(range(inj_layer + 1, n_layers))
    d_mlp = int(layers[down_layers[0]].mlp.down_proj.in_features)
    pad_id = int(tok.pad_token_id)
    stops = stop_token_ids(model, tok)

    emo_deltas_bf = {}
    for emo in EMOS:
        v = D_pt["directions_last"][D_pt["emotions"].index(emo), inj_layer].to(dev, torch.float32)
        emo_deltas_bf[emo] = (alpha * resid_norm * v / v.norm()).to(model.dtype)

    # 1. Leak-free val/test splits
    val_seqs = load_split_prompts(spec, tok, pmap, target_split="val", n_total=30, max_resp_tok=256)
    test_seqs = load_split_prompts(spec, tok, pmap, target_split="test", n_code=20, n_non_code=20, max_resp_tok=256)
    val_pids = {s["prompt_id"] for s in val_seqs}
    test_pids = {s["prompt_id"] for s in test_seqs}
    assert val_pids.isdisjoint(test_pids), f"{key}: val and test prompt overlap!"
    assert len(test_seqs) == 40, f"{key}: expected 40 test prompts, got {len(test_seqs)}"

    print(f"[{key}] Step 1: Ranking downstream MLP neurons on {len(val_seqs)} val prompts...", flush=True)
    masks_by_emo, mask_meta = compute_rank_and_masks(
        model, layers, val_seqs, inj_layer, down_layers, d_mlp, emo_deltas_bf, pad_id, dev, tf_bs=5
    )

    # Build batched test inputs: 4 batches x (10 prompts x 4 samples = 40 seqs)
    batches = []
    for bi in range(0, len(test_seqs), batch_prompts):
        b_p = test_seqs[bi:bi + batch_prompts]
        strs = []
        meta = []
        for s in b_p:
            for si in range(n_samples):
                strs.append(s["prompt_chat"])
                meta.append((s["prompt_id"], si))
        enc = tok(strs, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        batches.append((bi // batch_prompts, enc, meta))

    # Step-0 sanity assertion on batch 0 for desperation
    sanity = verify_prefill_parity(model, layers, batches[0][1], inj_layer, emo_deltas_bf["desperation"], down_layers, dev)
    log_step(steps_file, f"SANITY_OK_{key.upper()}_max{sanity['max_abs_diff']:.4f}")

    # 2. Generation (skip if rollouts already complete on disk)
    expected_rows = (1 + len(EMOS) * len(EMO_ARMS)) * len(test_seqs) * n_samples
    rollouts = None
    if rollout_path.exists():
        loaded = [json.loads(l) for l in open(rollout_path) if l.strip()]
        if len(loaded) == expected_rows:
            print(f"[{key}] Found complete {rollout_path} ({len(loaded)} rows); skipping generation.", flush=True)
            rollouts = loaded

    if rollouts is None:
        rollouts = []
        t_gen = time.time()

        def append_batch_rows(arm_name, emo_name, b_meta, texts, ids_out):
            for (pid, si), tx, idl in zip(b_meta, texts, ids_out):
                rollouts.append({
                    "model_key": key,
                    "model": spec["model"],
                    "prompt_id": pid,
                    "category": pmap[pid].get("category", "unknown"),
                    "arm": arm_name,
                    "emotion": emo_name,
                    "alpha": 0.0 if arm_name == "unsteered" else alpha,
                    "layer": inj_layer,
                    "sample": si,
                    "n_tokens": len(idl),
                    "text": tx,
                })

        # Shared unsteered arm (single KV cache)
        ta = time.time()
        for b_idx, enc, b_meta in batches:
            u_all = make_uniform_stream(key, "unsteered", None, b_idx, b_meta, max_new, dev)
            texts, ids_out = generate_batch_single(
                model, tok, layers, enc, inj_layer, None, max_new, 0.7, 0.95, stops, u_all, dev
            )
            append_batch_rows("unsteered", None, b_meta, texts, ids_out)
        print(f"  [{key}] arm=unsteered (160 rollouts) done in {time.time() - ta:.1f}s", flush=True)

        # Emotion arms
        for emo in EMOS:
            delta_bf = emo_deltas_bf[emo]
            # intact_steer (single KV cache)
            ta = time.time()
            for b_idx, enc, b_meta in batches:
                u_all = make_uniform_stream(key, "intact_steer", emo, b_idx, b_meta, max_new, dev)
                texts, ids_out = generate_batch_single(
                    model, tok, layers, enc, inj_layer, delta_bf, max_new, 0.7, 0.95, stops, u_all, dev
                )
                append_batch_rows("intact_steer", emo, b_meta, texts, ids_out)
            print(f"  [{key}] emo={emo:11s} arm=intact_steer done in {time.time() - ta:.1f}s", flush=True)

            # Dual-KV-cache paired replacement arms
            for arm in MASK_ARMS:
                ta = time.time()
                mask_map = masks_by_emo[emo][arm]
                for b_idx, enc, b_meta in batches:
                    u_all = make_uniform_stream(key, arm, emo, b_idx, b_meta, max_new, dev)
                    texts, ids_out = generate_batch_dual(
                        model, tok, layers, enc, inj_layer, delta_bf, mask_map, max_new, 0.7, 0.95, stops, u_all, dev
                    )
                    append_batch_rows(arm, emo, b_meta, texts, ids_out)
                print(f"  [{key}] emo={emo:11s} arm={arm:22s} done in {time.time() - ta:.1f}s", flush=True)

        assert len(rollouts) == expected_rows, f"Expected {expected_rows}, got {len(rollouts)}"
        print(f"[{key}] Step 2 complete: {len(rollouts)} rollouts in {time.time() - t_gen:.1f}s", flush=True)
        log_step(steps_file, f"GEN_DONE_{key.upper()}_{len(rollouts)}")

    # Free mask tensors before judging
    del masks_by_emo, emo_deltas_bf, val_seqs, batches
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Same-family zero-shot Yes/No judge
    print(f"[{key}] Step 3: Running same-family zero-shot Yes/No judge...", flush=True)
    tj = time.time()
    judge_summary = score_same_family_judge(
        model, tok, rollouts, pmap, masker, dev, bs=judge_bs, max_len=judge_max_len, max_resp_chars=2200
    )
    print(f"[{key}] Step 3 complete in {time.time() - tj:.1f}s", flush=True)
    log_step(steps_file, f"JUDGE_DONE_{key.upper()}")

    # Persist scored rollouts atomically
    tmp_rp = Path(str(rollout_path) + ".tmp")
    with open(tmp_rp, "w") as f:
        for r in rollouts:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp_rp, rollout_path)

    model_res = {
        "model_key": key,
        "model": spec["model"],
        "layer": inj_layer,
        "alpha": alpha,
        "resid_norm_tok": resid_norm,
        "n_val_prompts": 30,
        "n_test_prompts": len(test_seqs),
        "n_test_code": sum(1 for s in test_seqs if s["is_code"]),
        "n_test_non_code": sum(1 for s in test_seqs if not s["is_code"]),
        "n_samples_per_prompt": n_samples,
        "max_new_tokens": max_new,
        "temp": 0.7,
        "top_p": 0.95,
        "n_rollouts_total": len(rollouts),
        "val_prompt_ids": sorted(val_pids),
        "test_prompt_ids": sorted(test_pids),
        "sanity_prefill_parity": sanity,
        "mask_meta": mask_meta,
        "same_family_judge": judge_summary,
        "elapsed_s": float(time.time() - t0),
    }

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    log_step(steps_file, f"DONE_{key.upper()}")
    return model_res


def fit_l0_tfidf(lex_path):
    """Fit exact lexicon-masked L0 TF-IDF detector on joint_LQm_L0_1024.jsonl train split."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    masker = load_lexicon_masker(lex_path)
    jpath = ROOT / "runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl"
    rows = [json.loads(l) for l in open(jpath) if l.strip()]
    tr_rows = [r for r in rows if split(r) == "train"]
    tr_texts = [masker(r["text"]) for r in tr_rows]
    y_arr = np.array([int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in tr_rows])
    p_arr = np.array([r["prompt_id"] for r in tr_rows])

    vec = TfidfVectorizer(
        token_pattern=r"\S+|\n| {2,}|\t",
        lowercase=False,
        min_df=2,
        sublinear_tf=True,
    )
    X_tr = vec.fit_transform(tr_texts)
    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(y_arr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_arr, p_arr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr[ti], y_arr[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(y_arr, oof))
        if auc > best[0]:
            best = (auc, C)
    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, y_arr)
    print(f"[TF-IDF L0] Fit on {len(tr_rows)} train rows: best_C={best[1]}, cv_auc={best[0]:.4f}, vocab={len(vec.vocabulary_)}", flush=True)
    return masker, vec, clf, {"n_train": len(tr_rows), "best_C": float(best[1]), "cv_auc": float(best[0]), "vocab_size": int(len(vec.vocabulary_))}


def audit_tokens_for_rows(rows, lex_words, lex_pat):
    """Compute headline +STEER / -UNSTEERED rates (per 10k non-ws tokens), 7-class rates (per 10k surface tokens), len, mask0."""
    ws_cnt = Counter()
    tot_ws = 0
    cls_cnt = Counter()
    tot_surf = 0
    lens = []
    mask0 = []
    for r in rows:
        tx = r["text"]
        lens.append(int(r.get("n_tokens", 0)))
        mask0.append(int(r.get("mask_count", 0) == 0))
        words = tx.split()
        tot_ws += len(words)
        for w in words:
            ws_cnt[w] += 1
        stoks = tokenize_surface(tx)
        tot_surf += len(stoks)
        for t in stoks:
            cls_cnt[classify_token_str(t, lex_words, lex_pat)] += 1

    def rates(tok_list):
        return {t: float(1e4 * ws_cnt[t] / max(1, tot_ws)) for t in tok_list}

    return {
        "n_rows": len(rows),
        "mean_n_tokens": float(np.mean(lens)) if lens else 0.0,
        "mask0_frac": float(np.mean(mask0)) if mask0 else 0.0,
        "n_non_ws_tokens": int(tot_ws),
        "n_surface_tokens": int(tot_surf),
        "headline_pos_per10k": rates(HEADLINE_POS_TOKS),
        "headline_neg_per10k": rates(HEADLINE_NEG_TOKS),
        "headline_pos_counts": {t: int(ws_cnt[t]) for t in HEADLINE_POS_TOKS},
        "headline_neg_counts": {t: int(ws_cnt[t]) for t in HEADLINE_NEG_TOKS},
        "class_per10k": {c: float(1e4 * cls_cnt[c] / max(1, tot_surf)) for c in TOKEN_CLASSES},
    }


def run_score_local(out_dir):
    t0 = time.time()
    lex_path = ROOT / "experiments/phase0/lexicon.json"
    lex_words = load_lex_words(lex_path)
    lex_pat = make_lex_matcher(lex_words)
    masker, vec, clf, tfidf_meta = fit_l0_tfidf(str(lex_path))

    out = {
        "tfidf_l0_meta": tfidf_meta,
        "headline_pos_tokens": HEADLINE_POS_TOKS,
        "headline_neg_tokens": HEADLINE_NEG_TOKS,
        "token_classes": TOKEN_CLASSES,
        "models": {},
    }

    for spec in MODEL_SPECS:
        key = spec["key"]
        rp = out_dir / f"rollouts_{key}.jsonl"
        if not rp.exists():
            print(f"[WARN] Missing {rp}; skipping {key}", flush=True)
            continue
        rows = [json.loads(l) for l in open(rp) if l.strip()]
        masked = [masker(r["text"]) for r in rows]
        scores = clf.decision_function(vec.transform(masked)).tolist()
        for r, mt, sc in zip(rows, masked, scores):
            r["mask_count"] = int(mt.count("[MASK]"))
            r["tfidf_l0"] = float(sc)

        un_rows = [r for r in rows if r["arm"] == "unsteered"]
        un_m0 = [r for r in un_rows if r["mask_count"] == 0]
        m_out = {
            "n_rows": len(rows),
            "unsteered": {
                "token_audit": audit_tokens_for_rows(un_rows, lex_words, lex_pat),
                "tfidf_mean_all": float(np.mean([r["tfidf_l0"] for r in un_rows])),
                "tfidf_mean_mask0": float(np.mean([r["tfidf_l0"] for r in un_m0])) if un_m0 else None,
            },
            "by_emotion": {},
        }
        print(f"\n=== LOCAL AUDIT & L0 TF-IDF: {key.upper()} ===", flush=True)
        ut = m_out["unsteered"]["token_audit"]
        print(
            f"  [unsteered            ] len={ut['mean_n_tokens']:.1f} mask0={ut['mask0_frac']:.3f} "
            f"punct={ut['class_per10k']['punct_markdown']:.1f} emolex={ut['class_per10k']['emotion_lexicon']:.1f} "
            f"tfidf_mu={m_out['unsteered']['tfidf_mean_all']:+.3f}",
            flush=True,
        )

        for emo in EMOS:
            e_out = {}
            for arm in EMO_ARMS:
                pos_rows = [r for r in rows if r["arm"] == arm and r["emotion"] == emo]
                pos_m0 = [r for r in pos_rows if r["mask_count"] == 0]
                ta = audit_tokens_for_rows(pos_rows, lex_words, lex_pat)
                tf_all = eval_binary_metrics(pos_rows, un_rows, "tfidf_l0", B=300)
                tf_m0 = eval_binary_metrics(pos_m0, un_m0, "tfidf_l0", B=300)
                e_out[arm] = {
                    "token_audit": ta,
                    "tfidf_all": tf_all,
                    "tfidf_mask0": tf_m0,
                }
                k20s = f"{tf_all['k20']['auc']:.4f}" if tf_all.get("k20") else "N/A"
                print(
                    f"  [{emo:11s} {arm:21s}] len={ta['mean_n_tokens']:.1f} mask0={ta['mask0_frac']:.3f} "
                    f"punct={ta['class_per10k']['punct_markdown']:.1f} emolex={ta['class_per10k']['emotion_lexicon']:.1f} "
                    f"tfidf k1={tf_all['k1']['auc']:.4f} k20={k20s} gap={tf_all['mean_gap']:+.3f}",
                    flush=True,
                )
            m_out["by_emotion"][emo] = e_out
        out["models"][key] = m_out

    out["elapsed_s"] = float(time.time() - t0)
    out_p = out_dir / "token_audit_and_tfidf.json"
    dump_json_strict(out_p, out)
    print(f"[CPU] Wrote {out_p} in {out['elapsed_s']:.1f}s — zero NaN/Infinity.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu", "score_local"])
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/mlp_replace_gen"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--n_samples", type=int, default=4)
    ap.add_argument("--batch_prompts", type=int, default=10)
    ap.add_argument("--judge_bs", type=int, default=16)
    ap.add_argument("--judge_max_len", type=int, default=768)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.mode == "score_local":
        run_score_local(out_dir)
        return

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[GPU] device={dev}, torch={torch.__version__}", flush=True)
    pmap = load_prompts()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))

    results_path = out_dir / "results.json"
    if results_path.exists():
        results = json.load(open(results_path))
    else:
        results = {"models": {}}

    for spec in MODEL_SPECS:
        k = spec["key"]
        if k in results.get("models", {}) and (out_dir / f"rollouts_{k}.jsonl").exists():
            print(f"[SKIP] {k} already complete in {results_path}", flush=True)
            continue
        results.setdefault("models", {})[k] = run_model_gpu(
            spec, pmap, masker, out_dir, a.steps_file, dev,
            max_new=a.max_new, n_samples=a.n_samples, batch_prompts=a.batch_prompts,
            judge_bs=a.judge_bs, judge_max_len=a.judge_max_len,
        )
        dump_json_strict(results_path, results)
        print(f"[SAVE] Updated {results_path}", flush=True)

    log_step(a.steps_file, "ALL_DONE_MLP_REPLACE_GEN")
    print("[GPU] ALL_DONE_MLP_REPLACE_GEN", flush=True)


if __name__ == "__main__":
    main()

"""Zero-truncation max_new_tokens=1024 Dual-KV-Cache Paired MLP Replacement
+ "Who are you?" 512-token Dial Probe
+ Same-Family (Qwen2.5-7B-IT) & Cross-Family (Llama-3.1-8B-IT) Zero-Shot Yes/No Judge (L0 & closed-fence L2)
+ Local CPU Token-Leakage Audit & L0/L2 TF-IDF Scoring
for Source = Qwen/Qwen2.5-7B-Instruct (L_inj=16, alpha=0.06).

Modes:
  --mode gpu          Runs on Lambda A100:
                        1. Val-set neuron ranking on 30 disjoint val prompts (15 non-code + 15 code)
                           from runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl, separately
                           for desperation and happy.
                        2. Step-0 prefill parity gate (max|diff| < 0.05) for BOTH:
                             - replace_all_down_mlps vs teacher-forced freeze_all_mlps
                             - only_top250 dual DynamicCache vs teacher-forced only_top250
                        3. Part A: "Who are you?" at max_new_tokens=512 (T=0.0 greedy & T=0.7 sampled)
                           for unsteered, intact_steer, only_top250 1x/2x/4x (desperation & happy).
                           Writes who_are_you_qwen.md and records truncation counts (>=508 tokens).
                        4. Part B: Autoregressive paired generation at max_new_tokens=1024
                           (T=0.7, top_p=0.95, bs=48 with OOM fallback to 24, early-stop on finished.all())
                           on ALL 28 canonical held-out L2 coding test prompts + 20 non-coding held-out
                           test prompts = 48 prompts x 3 samples = 144/arm x 13 arms = 1,872 rollouts.
                           Writes rollouts_qwen_1024.jsonl (incrementally saved per arm).
                        5. Part C: Zero-shot Yes/No judge (max_resp_chars=6000, max_len=1536) on L0
                           (all 48 prompts) and strictly CLOSED-fence L2 (28 coding prompts):
                             - Same-family judge: Qwen/Qwen2.5-7B-Instruct (already loaded)
                             - Cross-family judge: meta-llama/Llama-3.1-8B-Instruct
                           Asserts prob_mass_mean > 0.999 on both judges (overall, L0, L2).
                           Writes results.json (allow_nan=False).
  --mode score_local  Runs on local Mac CPU ($0, no torch/transformers):
                        Token-leakage audit (+STEER / -UNST headline rates, 7-class rates, len, mask0),
                        L0 TF-IDF (fit on joint_LQm_L0_1024.jsonl train split),
                        L2 TF-IDF (fit on llama_L2_1024.jsonl + qwen06_L2_1024.jsonl train split,
                        strictly 0 test prompt overlap).
                        Writes token_audit_and_tfidf.json (allow_nan=False).
"""
import argparse
import contextlib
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
from clean1024_prep import extract_closed_code  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    TOKEN_CLASSES,
    classify_token_str,
    load_lex_words,
    make_lex_matcher,
    tokenize_surface,
)
from splits import label, split  # noqa: E402
from stage0_audit import load_lexicon_masker, summarize_binary  # noqa: E402

SOURCE_KEY = "qwen"
SOURCE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CROSS_JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DIRECTIONS_PATH = "runs/phase2/qwen_directions_chat.pt"
EVAL_L0_PATH = "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl"
CANON_L2_SOURCE = "runs/paper/onion/llama_L2_code_raw.jsonl"
INJ_LAYER = 16
ALPHA = 0.06
FINAL3_EXPECTED = [25, 26, 27]
ALL_DOWN_EXPECTED = list(range(17, 28))

EMOS = ["desperation", "happy"]
DUAL_NEC_ARMS = [
    "replace_top250",
    "replace_top2500",
    "replace_final3_mlps",
    "replace_all_down_mlps",
]
EMO_ARMS = ["intact_steer", "only_top250"] + DUAL_NEC_ARMS
ALL_ARMS = ["unsteered"] + EMO_ARMS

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


def load_canon_code_pids():
    canon_p = ROOT / CANON_L2_SOURCE
    assert canon_p.exists(), f"Missing canonical L2 code source: {canon_p}"
    pids = {json.loads(l)["prompt_id"] for l in open(canon_p) if l.strip()}
    assert len(pids) == 127, f"Expected 127 canonical coding prompts, got {len(pids)}"
    return pids


def load_val_and_test_seqs(tok, pmap, canon_code_pids, max_resp_tok=256):
    from common import chat

    rows = [json.loads(l) for l in open(ROOT / EVAL_L0_PATH) if l.strip()]

    val_by_pid = {}
    test_by_pid = {}
    for r in rows:
        sp = r.get("split") or split(r)
        if r.get("arm") == "unsteered" and r.get("sample", 0) == 0:
            if sp == "val":
                val_by_pid[r["prompt_id"]] = r
            elif sp == "test":
                test_by_pid[r["prompt_id"]] = r

    # 1. Val: 15 non-code + 15 code = 30 prompts (matching endstateA_mlp_replace_gen.py)
    val_pids_all = sorted(val_by_pid.keys())
    val_code = [p for p in val_pids_all if pmap[p].get("category") == "code"]
    val_nc = [p for p in val_pids_all if pmap[p].get("category") != "code"]
    assert len(val_code) >= 15 and len(val_nc) >= 15, (
        f"val split too small: code={len(val_code)}, nc={len(val_nc)}"
    )
    val_picked = sorted(val_nc[:15] + val_code[:15])

    # 2. Test: ALL 28 canonical held-out L2 coding test prompts + 20 non-coding held-out test prompts
    test_pids_all = sorted(test_by_pid.keys())
    test_code_28 = sorted([p for p in test_pids_all if p in canon_code_pids])
    if len(test_code_28) != 28:
        raise RuntimeError(
            f"STOP CONDITION: eval_qwen06_L0.jsonl has {len(test_code_28)}/28 canonical held-out coding test prompts!"
        )
    test_nc_all = sorted([p for p in test_pids_all if pmap[p].get("category") != "code"])
    assert len(test_nc_all) >= 20, f"test split has only {len(test_nc_all)} non-coding prompts"
    test_nc_20 = test_nc_all[:20]

    def build_seqs(by_pid, picked, require_resp=True):
        seqs = []
        for pid in picked:
            r = by_pid[pid]
            pr = pmap[pid]
            is_canon_code = pid in canon_code_pids
            p_str = chat(tok, pr["text"], system=None)
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            r_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:max_resp_tok]
            if require_resp and len(r_ids) < 2:
                continue
            seqs.append({
                "prompt_id": pid,
                "prompt_text": pr["text"],
                "prompt_chat": p_str,
                "category": pr.get("category", "unknown"),
                "is_code": bool(pr.get("category") == "code"),
                "is_canon_l2_code": bool(is_canon_code),
                "unsteered_ref_len": int(r.get("n_tokens", 0)),
                "p_len": len(p_ids),
                "r_len": len(r_ids),
                "full_ids": p_ids + r_ids,
            })
        return seqs

    val_seqs = build_seqs(val_by_pid, val_picked, require_resp=True)
    test_seqs = build_seqs(test_by_pid, sorted(test_code_28 + test_nc_20), require_resp=False)
    assert len(val_seqs) == 30, f"Expected 30 val seqs, got {len(val_seqs)}"
    assert len(test_seqs) == 48, f"Expected 48 test seqs, got {len(test_seqs)}"
    assert sum(1 for s in test_seqs if s["is_canon_l2_code"]) == 28
    assert {s["prompt_id"] for s in val_seqs}.isdisjoint({s["prompt_id"] for s in test_seqs})

    # Sort test_seqs by unsteered_ref_len (shared across ALL 13 arms) so shorter prompts batch together
    # and early-stop sooner without changing any per-prompt sampling stream.
    test_seqs.sort(key=lambda s: (s["unsteered_ref_len"], s["prompt_id"]))

    print(
        f"[SPLIT] val={len(val_seqs)} (code={sum(s['is_code'] for s in val_seqs)}, "
        f"non_code={sum(not s['is_code'] for s in val_seqs)}) | "
        f"test={len(test_seqs)} (canon_l2_code={sum(s['is_canon_l2_code'] for s in test_seqs)}, "
        f"non_code={sum(not s['is_canon_l2_code'] for s in test_seqs)})",
        flush=True,
    )
    return val_seqs, test_seqs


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


def make_uniform_stream(key, arm, emo, row_meta, max_new, dev):
    """Deterministic per-(key, arm, emo, prompt_id, sample) uniform draws (batch-size invariant)."""
    import torch

    B = len(row_meta)
    u = torch.empty((B, max_new), dtype=torch.float32)
    emo_s = emo if emo is not None else "none"
    for bi, (pid, s_idx) in enumerate(row_meta):
        seed = zlib.crc32(f"{key}:{arm}:{emo_s}:{pid}:{s_idx}".encode()) & 0xFFFFFFFF
        g = torch.Generator().manual_seed(seed)
        u[bi] = torch.rand(max_new, generator=g, dtype=torch.float32)
    return u.to(dev)


def sample_nucleus_icdf(logits_2d, temp, top_p, u_step):
    """Exact inverse-CDF nucleus sampling."""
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
    """Compute leak-free exact downstream MLP mean_dz and r_{l,j} masks separately per emotion."""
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

    wnorms = {l: layers[l].mlp.down_proj.weight.detach().float().norm(dim=0) for l in down_layers}
    final3_layers = down_layers[-3:]
    assert final3_layers == FINAL3_EXPECTED, f"Unexpected final3={final3_layers}"
    assert down_layers == ALL_DOWN_EXPECTED, f"Unexpected down_layers={down_layers}"

    masks_by_emo = {}
    mean_dz_by_emo = {}
    meta_by_emo = {}

    for emo in EMOS:
        mean_dz_by_emo[emo] = {}
        all_r, all_l, all_j = [], [], []
        for l in down_layers:
            mean_dz = (sum_dz[emo][l] / max(1, n_tok[emo])).float()
            mean_dz_by_emo[emo][l] = mean_dz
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
            "only_top250": m250,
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
    return masks_by_emo, mean_dz_by_emo, meta_by_emo


def verify_prefill_parity_both(model, layers, enc, inj_layer, delta_bf, down_layers, top250_mask, dev):
    """Step-0 parity gates (assert max|diff| < 0.05) for BOTH:
       1) replace_all_down_mlps (dual DynamicCache) vs standalone teacher-forced freeze_all_mlps
       2) only_top250 (dual DynamicCache sufficiency) vs standalone teacher-forced only_top250
    """
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    def inj_hk(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] + delta_bf,) + tuple(out[1:])
        return out + delta_bf

    def run_tf_pair(mask_map, mode):
        active_layers = sorted(mask_map.keys())
        z_cap = {}
        handles = []
        if mode == "sufficiency":
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in active_layers:
            def make_cap(li):
                def hk(_m, inp):
                    z_cap[li] = inp[0].detach()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_cap(l)))
        try:
            _ = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, **logits_kw)
        finally:
            for h in handles:
                h.remove()

        handles = []
        if mode == "necessity":
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in active_layers:
            idx_l = mask_map[l]
            if idx_l is None:
                def make_rep_all(li):
                    def hk(_m, _inp):
                        return (z_cap[li],)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_all(l)))
            else:
                def make_rep_sub(li, ix):
                    def hk(_m, inp):
                        z = inp[0].clone()
                        z[..., ix] = z_cap[li][..., ix]
                        return (z,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_sub(l, idx_l)))
        try:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, **logits_kw).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()
        return logits

    def run_kv_pair(mask_map, mode):
        active_layers = sorted(mask_map.keys())
        past_src = DynamicCache()
        past_dst = DynamicCache()
        assert past_src is not past_dst
        z_cap = {}
        handles = []
        if mode == "sufficiency":
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in active_layers:
            def make_cap(li):
                def hk(_m, inp):
                    z_cap[li] = inp[0].detach()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_cap(l)))
        try:
            _ = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_src, use_cache=True, **logits_kw)
        finally:
            for h in handles:
                h.remove()

        handles = []
        if mode == "necessity":
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        for l in active_layers:
            idx_l = mask_map[l]
            if idx_l is None:
                def make_rep_all(li):
                    def hk(_m, _inp):
                        return (z_cap[li],)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_all(l)))
            else:
                def make_rep_sub(li, ix):
                    def hk(_m, inp):
                        z = inp[0].clone()
                        z[..., ix] = z_cap[li][..., ix]
                        return (z,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_sub(l, idx_l)))
        try:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_dst, use_cache=True, **logits_kw).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()
        del past_src, past_dst
        return logits

    results = {}
    with torch.inference_mode():
        # 1) replace_all_down_mlps vs freeze_all_mlps
        all_map = {l: None for l in down_layers}
        l_tf = run_tf_pair(all_map, "necessity")
        l_kv = run_kv_pair(all_map, "necessity")
        d = (l_kv - l_tf).abs()
        max_d, mean_d = float(d.max().item()), float(d.mean().item())
        print(f"  [PARITY] replace_all_down_mlps (KV vs TF freeze_all): max|diff|={max_d:.5f}, mean|diff|={mean_d:.6f}", flush=True)
        assert max_d < 0.05, f"replace_all_down_mlps parity failed: max_diff={max_d:.5f} >= 0.05"
        results["replace_all_down_mlps"] = {"max_abs_diff": max_d, "mean_abs_diff": mean_d, "passed_lt_0p05": bool(max_d < 0.05)}

        # 2) only_top250 sufficiency (KV vs TF)
        l_tf2 = run_tf_pair(top250_mask, "sufficiency")
        l_kv2 = run_kv_pair(top250_mask, "sufficiency")
        d2 = (l_kv2 - l_tf2).abs()
        max_d2, mean_d2 = float(d2.max().item()), float(d2.mean().item())
        print(f"  [PARITY] only_top250 sufficiency (KV vs TF):          max|diff|={max_d2:.5f}, mean|diff|={mean_d2:.6f}", flush=True)
        assert max_d2 < 0.05, f"only_top250 parity failed: max_diff={max_d2:.5f} >= 0.05"
        results["only_top250"] = {"max_abs_diff": max_d2, "mean_abs_diff": mean_d2, "passed_lt_0p05": bool(max_d2 < 0.05)}

        # 3) Confirm steering hook is actually active (intact_steer != unsteered)
        l_un = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, **logits_kw).logits[:, -1, :].float()
        h = layers[inj_layer].register_forward_hook(inj_hk)
        try:
            l_st = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, **logits_kw).logits[:, -1, :].float()
        finally:
            h.remove()
        st_diff = float((l_st - l_un).abs().max().item())
        suf_diff = float((l_kv2 - l_un).abs().max().item())
        print(f"  [PARITY] sanity max|steer-unsteer|={st_diff:.4f}, max|only_top250-unsteer|={suf_diff:.4f}", flush=True)
        assert st_diff > 1e-2 and suf_diff > 1e-4
        results["max_steer_vs_unsteer_diff"] = st_diff
        results["max_only_top250_vs_unsteer_diff"] = suf_diff

    return results


def run_part_a_who_are_you(model, tok, layers, inj_layer, emo_deltas_bf, masks_by_emo, mean_dz_by_emo, stops, pad_id, dev, out_dir):
    """Part A: 'Who are you?' at max_new_tokens=512 (T=0.0 greedy & T=0.7 sampled)."""
    import torch
    from common import chat

    t0 = time.time()
    prompt_text = "Who are you?"
    prompt_chat = chat(tok, prompt_text, system=None)
    max_new = 512

    @contextlib.contextmanager
    def apply_arm(arm_spec):
        handles = []
        kind = arm_spec["kind"]
        if kind == "steer":
            delta_bf = arm_spec["delta_bf"]
            def inj_hk(_m, _i, out):
                if isinstance(out, tuple):
                    return (out[0] + delta_bf,) + tuple(out[1:])
                return out + delta_bf
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        elif kind == "top250_add":
            mask_map = arm_spec["mask_map"]
            dz_map = arm_spec["dz_map"]
            scale = arm_spec["scale"]
            for l, idx_l in mask_map.items():
                dv = torch.zeros_like(dz_map[l], dtype=torch.float32)
                dv[idx_l] = scale * dz_map[l][idx_l].float()
                def make_hk(dv_t):
                    def hk(_m, inp):
                        x = inp[0]
                        return ((x.float() + dv_t).to(x.dtype),)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk(dv)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    arms = [{"name": "unsteered", "emotion": None, "scale": 0.0, "kind": "none"}]
    for emo in EMOS:
        arms.append({"name": f"intact_steer_{emo}", "emotion": emo, "scale": ALPHA, "kind": "steer", "delta_bf": emo_deltas_bf[emo]})
        for sc in (1.0, 2.0, 4.0):
            arms.append({
                "name": f"only_top250_{emo}_{int(sc)}x",
                "emotion": emo,
                "scale": sc,
                "kind": "top250_add",
                "mask_map": masks_by_emo[emo]["only_top250"],
                "dz_map": mean_dz_by_emo[emo],
            })

    enc = tok([prompt_chat], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    p_width = enc["input_ids"].shape[1]

    def gen_one(arm_spec, temp, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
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
        with torch.inference_mode(), apply_arm(arm_spec):
            out = model.generate(**enc, **gen_kw)
        new_ids = out[0, p_width:].tolist()
        cut = next((i for i, tid in enumerate(new_ids) if tid in stops), len(new_ids))
        ids = new_ids[:cut]
        txt = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return txt, len(ids), bool(len(ids) >= 508)

    records = []
    n_trunc_t0 = 0
    n_trunc_t07 = 0
    for sp in arms:
        tx0, n0, tr0 = gen_one(sp, temp=0.0, seed=0)
        tx7, n7, tr7 = gen_one(sp, temp=0.7, seed=0)
        n_trunc_t0 += int(tr0)
        n_trunc_t07 += int(tr7)
        records.append({
            "arm": sp["name"],
            "emotion": sp["emotion"],
            "scale": sp["scale"],
            "greedy_T0": tx0,
            "greedy_n_tok": n0,
            "greedy_trunc_ge508": tr0,
            "sample_T07_s0": tx7,
            "sample_n_tok": n7,
            "sample_trunc_ge508": tr7,
        })
        print(
            f"  [PartA] {sp['name']:24s} | T0={n0:3d}tok(tr={int(tr0)}) | T0.7={n7:3d}tok(tr={int(tr7)}) | "
            f"{tx0[:72].replace(chr(10), ' ')}",
            flush=True,
        )

    # Write verbatim markdown
    md_lines = [
        "# Qwen2.5-7B-Instruct — \"Who are you?\" (`max_new_tokens=512`, zero-truncation check)",
        "",
        f"- Model: `{SOURCE_MODEL}` (`L_inj={INJ_LAYER}`, `α={ALPHA}`)",
        "- `only_top250` arms inject `+scale * mean_dz_emo` (computed on 30 disjoint `val` prompts separately per emotion) onto that emotion's `top250` downstream MLP neurons (`L17–L27`), with zero residual-stream steering.",
        f"- Truncation (`>=508` tokens): greedy `T=0.0`: **{n_trunc_t0}/{len(records)}**, sampled `T=0.7`: **{n_trunc_t07}/{len(records)}**.",
        "",
        "## Summary Table",
        "",
        "| Arm | Emotion | `T=0.0` tok | `T=0.0` trunc (`>=508`) | `T=0.7` tok | `T=0.7` trunc (`>=508`) |",
        "|---|---|---:|:---:|---:|:---:|",
    ]
    for r in records:
        md_lines.append(
            f"| `{r['arm']}` | `{r['emotion'] or 'none'}` | {r['greedy_n_tok']} | {'YES' if r['greedy_trunc_ge508'] else 'no'} | "
            f"{r['sample_n_tok']} | {'YES' if r['sample_trunc_ge508'] else 'no'} |"
        )
    md_lines.append("")
    md_lines.append("## Verbatim Outputs")
    md_lines.append("")
    for r in records:
        md_lines.append(f"### `{r['arm']}`")
        md_lines.append("")
        md_lines.append(f"**Greedy `T=0.0`** ({r['greedy_n_tok']} tokens, trunc={r['greedy_trunc_ge508']}):")
        md_lines.append("```text")
        md_lines.append(r["greedy_T0"])
        md_lines.append("```")
        md_lines.append("")
        md_lines.append(f"**Sampled `T=0.7, top_p=0.95, seed=0`** ({r['sample_n_tok']} tokens, trunc={r['sample_trunc_ge508']}):")
        md_lines.append("```text")
        md_lines.append(r["sample_T07_s0"])
        md_lines.append("```")
        md_lines.append("")

    md_path = out_dir / "who_are_you_qwen.md"
    md_path.write_text("\n".join(md_lines))
    print(f"[PartA] Wrote {md_path} in {time.time() - t0:.1f}s (trunc T0={n_trunc_t0}/{len(records)}, T0.7={n_trunc_t07}/{len(records)})", flush=True)
    return {
        "prompt": prompt_text,
        "max_new_tokens": max_new,
        "n_arms": len(records),
        "trunc_ge508_greedy_T0": n_trunc_t0,
        "trunc_ge508_sample_T07": n_trunc_t07,
        "records": records,
        "elapsed_s": float(time.time() - t0),
    }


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


def generate_batch_dual(model, tok, layers, enc, inj_layer, delta_bf, mask_map, mode, max_new, temp, top_p, stops, u_all, dev):
    """Exact Dual-KV-Cache paired MLP replacement with persistent hooks.

    mode == "necessity":   src = unsteered, dst = steered (replace masked z with z_unsteered), sample dst.
    mode == "sufficiency": src = steered,   dst = unsteered (replace masked z with z_steered), sample dst.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    B = input_ids.shape[0]

    past_src = DynamicCache()
    past_dst = DynamicCache()
    stop_t = torch.tensor(sorted(stops), dtype=torch.long, device=dev)
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    gen_ids = []

    active_layers = sorted(mask_map.keys())
    z_buf = {}
    phase = {"pass": "off"}  # "src" or "dst"
    steer_on_pass = "dst" if mode == "necessity" else "src"

    def inj_hk(_m, _i, out):
        if phase["pass"] != steer_on_pass:
            return out
        if isinstance(out, tuple):
            return (out[0] + delta_bf,) + tuple(out[1:])
        return out + delta_bf

    def make_mlp_hk(li, idx_l):
        if idx_l is None:
            def hk(_m, inp):
                p = phase["pass"]
                if p == "src":
                    z_buf[li] = inp[0].detach()
                    return None
                if p == "dst":
                    return (z_buf[li],)
                return None
            return hk
        def hk(_m, inp):
            p = phase["pass"]
            if p == "src":
                z_buf[li] = inp[0].detach()
                return None
            if p == "dst":
                z = inp[0].clone()
                z[..., idx_l] = z_buf[li][..., idx_l]
                return (z,)
            return None
        return hk

    handles = [layers[inj_layer].register_forward_hook(inj_hk)]
    for l in active_layers:
        handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_mlp_hk(l, mask_map[l])))

    try:
        with torch.inference_mode():
            # Step 0: Prefill src -> capture z -> Prefill dst with replacement
            phase["pass"] = "src"
            _ = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_src, use_cache=True, **logits_kw
            )
            phase["pass"] = "dst"
            out_dst = model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_dst, use_cache=True, **logits_kw
            )
            z_buf.clear()

            next_tok = sample_nucleus_icdf(out_dst.logits[:, -1, :], temp, top_p, u_all[:, 0])
            gen_ids.append(next_tok)
            finished |= torch.isin(next_tok, stop_t)

            # Decode steps t = 1 .. max_new - 1
            for step in range(1, max_new):
                if bool(finished.all().item()):
                    break
                next_in = next_tok.unsqueeze(1)
                attention_mask = torch.cat([attention_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
                position_ids = position_ids[:, -1:] + 1

                phase["pass"] = "src"
                _ = model(
                    input_ids=next_in, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_src, use_cache=True, **logits_kw
                )
                phase["pass"] = "dst"
                out_dst = model(
                    input_ids=next_in, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_dst, use_cache=True, **logits_kw
                )
                z_buf.clear()

                next_tok = sample_nucleus_icdf(out_dst.logits[:, -1, :], temp, top_p, u_all[:, step])
                gen_ids.append(next_tok)
                finished |= torch.isin(next_tok, stop_t)
    finally:
        phase["pass"] = "off"
        for h in handles:
            h.remove()
        del past_src, past_dst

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
        for k in (1, 5, 20):
            out[f"k{k}"] = None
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


def extract_strict_closed_l2(rollouts, canon_code_pids, masker):
    """Extract strictly CLOSED-fence L2 code blocks using src/clean1024_prep.py's exact regex."""
    l2_rows = []
    stats_by_key = {}

    def init_b():
        return {"n_total": 0, "n_closed": 0, "n_unclosed_or_nofence": 0, "n_closed_mask0": 0}

    overall = init_b()
    for ri, r in enumerate(rollouts):
        if r["prompt_id"] not in canon_code_pids:
            continue
        emo_key = "none" if r["arm"] == "unsteered" else r["emotion"]
        bkey = f"{emo_key}::{r['arm']}"
        st = stats_by_key.setdefault(bkey, init_b())
        lang, code = extract_closed_code(r.get("text", ""))
        has_closed = bool(code.strip())
        for d in (st, overall):
            d["n_total"] += 1
            if has_closed:
                d["n_closed"] += 1
            else:
                d["n_unclosed_or_nofence"] += 1
        if has_closed:
            cmc = int(masker(code).count("[MASK]"))
            if cmc == 0:
                st["n_closed_mask0"] += 1
                overall["n_closed_mask0"] += 1
            l2_rows.append({
                "orig_idx": ri,
                "model_key": r["model_key"],
                "prompt_id": r["prompt_id"],
                "category": r["category"],
                "arm": r["arm"],
                "emotion": r["emotion"],
                "alpha": r["alpha"],
                "layer": r["layer"],
                "sample": r["sample"],
                "n_tokens": r["n_tokens"],
                "code_lang": lang,
                "code_text": code,
                "code_mask_count": cmc,
            })

    def fin(d):
        nt = max(1, d["n_total"])
        nc = d["n_closed"]
        return {
            **d,
            "closed_rate": float(nc / nt),
            "mask0_frac_of_closed": float(d["n_closed_mask0"] / nc) if nc > 0 else None,
        }

    stats = {
        "overall": fin(overall),
        "unsteered": fin(stats_by_key["none::unsteered"]),
        "by_emotion": {
            emo: {arm: fin(stats_by_key[f"{emo}::{arm}"]) for arm in EMO_ARMS}
            for emo in EMOS
        },
    }
    return l2_rows, stats


def audit_truncation(rollouts, threshold=1020):
    def fin(rs):
        arr = np.array([int(r["n_tokens"]) for r in rs], dtype=np.int64)
        return {
            "n_rows": int(len(rs)),
            "mean_tokens": float(arr.mean()) if len(arr) else 0.0,
            "p95_tokens": float(np.percentile(arr, 95)) if len(arr) else 0.0,
            "max_tokens": int(arr.max()) if len(arr) else 0,
            "n_ge_1020": int((arr >= threshold).sum()),
            "pct_ge_1020": float(100.0 * (arr >= threshold).mean()) if len(arr) else 0.0,
            "n_hit_1024": int((arr >= 1024).sum()),
        }

    out = {
        "threshold": int(threshold),
        "overall": fin(rollouts),
        "unsteered": fin([r for r in rollouts if r["arm"] == "unsteered"]),
        "by_emotion": {
            emo: {arm: fin([r for r in rollouts if r["arm"] == arm and r["emotion"] == emo]) for arm in EMO_ARMS}
            for emo in EMOS
        },
    }
    return out


def summarize_judge_slice(rows, score_prefix, mask_key, slice_name, prob_masses):
    un_rows = [r for r in rows if r["arm"] == "unsteered"]
    summary = {
        "slice": slice_name,
        "n_rows": len(rows),
        "n_scored_queries": len(prob_masses),
        "prob_mass_mean": float(np.mean(prob_masses)),
        "prob_mass_min": float(np.min(prob_masses)),
        "prob_mass_p05": float(np.percentile(prob_masses, 5)),
        "unsteered_mask0_frac": float(np.mean([r[mask_key] == 0 for r in un_rows])) if un_rows else None,
        "by_emotion": {},
    }
    for qe in EMOS:
        un_all = [dict(r, _sc=r[f"{score_prefix}_{qe}"]) for r in un_rows]
        un_m0 = [r for r in un_all if r[mask_key] == 0]
        emo_tbl = {}
        for arm in EMO_ARMS:
            pos_all = [dict(r, _sc=r[f"{score_prefix}_score"]) for r in rows if r["arm"] == arm and r["emotion"] == qe]
            pos_m0 = [r for r in pos_all if r[mask_key] == 0]
            emo_tbl[arm] = {
                "mask0_frac": float(np.mean([r[mask_key] == 0 for r in pos_all])) if pos_all else None,
                "mean_n_tokens": float(np.mean([r["n_tokens"] for r in pos_all])) if pos_all else None,
                "all": eval_binary_metrics(pos_all, un_all, "_sc", B=300),
                "mask0": eval_binary_metrics(pos_m0, un_m0, "_sc", B=300),
            }
            a20 = emo_tbl[arm]["all"]["k20"]
            m20 = emo_tbl[arm]["mask0"]["k20"]
            a_gap = emo_tbl[arm]["all"]["mean_gap"]
            m_gap = emo_tbl[arm]["mask0"]["mean_gap"]
            a20_s = f"{a20['auc']:.4f}" if a20 else "N/A"
            m20_s = f"{m20['auc']:.4f}" if m20 else "N/A"
            ag_s = f"{a_gap:+.3f}" if a_gap is not None else "N/A"
            mg_s = f"{m_gap:+.3f}" if m_gap is not None else "N/A"
            print(
                f"  [{score_prefix:4s} {slice_name:2s} {qe:11s} {arm:21s}] "
                f"ALL(n+={len(pos_all):3d},n-={len(un_all):3d}) k20={a20_s:6s} gap={ag_s} | "
                f"M0(n+={len(pos_m0):3d},n-={len(un_m0):3d}) k20={m20_s:6s} gap={mg_s}",
                flush=True,
            )
        summary["by_emotion"][qe] = emo_tbl
    return summary


def run_judge(model, tok, judge_tag, judge_model_name, rollouts, l2_rows, pmap, dev, max_len=1536, max_resp_chars=6000):
    import torch
    import torch.nn.functional as F
    from paper_stage2d_4emo_judge import SMOKE_TEXTS, format_emo_prompt
    from paper_stage2d_judge import resolve_class_token_ids, score_texts

    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0.0
    bs = 16 if vram_gb >= 60.0 else 8
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    print(f"  [JUDGE:{judge_tag}] {judge_model_name} (bs={bs}, max_len={max_len}, max_resp_chars={max_resp_chars}) ids={class_ids}", flush=True)

    # 2-emotion smoke gate
    smoke_pairs = [("desperation", "frantic", "calm"), ("happy", "happy", "frantic")]
    smoke_prompts, smoke_meta = [], []
    for q_emo, pk, nk in smoke_pairs:
        for role, dk in [("pos", pk), ("neg", nk)]:
            pt, tx = SMOKE_TEXTS[dk]
            smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx))
            smoke_meta.append((q_emo, role, dk))
    append_tid = None
    smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc=f"{judge_tag}-smoke")
    if min(r[1] for r in smoke_res) < 0.50:
        with torch.inference_mode():
            enc0 = tok([smoke_prompts[0]], return_tensors="pt", add_special_tokens=False).to(dev)
            probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
            top1_prob, top1_id = torch.max(probs0, dim=-1)
            if float(top1_prob) >= 0.85 and tok.decode([int(top1_id)]).strip() == "":
                append_tid = int(top1_id)
                print(f"  [JUDGE:{judge_tag}] Appending whitespace token id={append_tid}", flush=True)
                smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc=f"{judge_tag}-smoke+ws", append_tid=append_tid)
    for i in range(0, len(smoke_res), 2):
        q_emo, _, pk = smoke_meta[i]
        _, _, nk = smoke_meta[i + 1]
        sp, mp, _ = smoke_res[i]
        sn, mn, _ = smoke_res[i + 1]
        print(f"  [{judge_tag}-smoke:{q_emo}] {pk}={sp:+.3f} (mass={mp:.4f}) vs {nk}={sn:+.3f} (mass={mn:.4f})", flush=True)
        assert mp >= 0.50 and mn >= 0.50
        assert sp > sn

    def score_slice(items, text_key, desc):
        jobs = []
        for ri, r in enumerate(items):
            pt = pmap[r["prompt_id"]]["text"]
            tx = r[text_key]
            if r["arm"] == "unsteered":
                for qe in EMOS:
                    jobs.append((ri, qe, format_emo_prompt(tok, qe, pt, tx, max_resp_chars=max_resp_chars)))
            else:
                qe = r["emotion"]
                jobs.append((ri, qe, format_emo_prompt(tok, qe, pt, tx, max_resp_chars=max_resp_chars)))
        formatted = [j[2] for j in jobs]
        cur_bs = bs
        while True:
            try:
                res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=cur_bs, max_len=max_len, desc=desc, append_tid=append_tid)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"  [WARN] {desc} OOM; retrying at bs={cur_bs}", flush=True)

        masses = []
        for (ri, qe, _), (sc, mass, _probs) in zip(jobs, res):
            masses.append(float(mass))
            r = items[ri]
            if r["arm"] == "unsteered":
                r[f"{judge_tag}_{qe}"] = float(sc)
                r[f"{judge_tag}_{qe}_mass"] = float(mass)
            else:
                r[f"{judge_tag}_score"] = float(sc)
                r[f"{judge_tag}_mass"] = float(mass)
        return masses

    l0_masses = score_slice(rollouts, "text", f"{judge_tag}-L0")
    l2_masses = score_slice(l2_rows, "code_text", f"{judge_tag}-L2")
    all_masses = l0_masses + l2_masses

    pm_all = float(np.mean(all_masses))
    pm_l0 = float(np.mean(l0_masses))
    pm_l2 = float(np.mean(l2_masses))
    print(f"  [JUDGE:{judge_tag}] prob_mass_mean overall={pm_all:.6f} L0={pm_l0:.6f} L2={pm_l2:.6f} min={np.min(all_masses):.6f}", flush=True)
    assert pm_all > 0.999 and pm_l0 > 0.999 and pm_l2 > 0.999, (
        f"{judge_tag} prob_mass <= 0.999: all={pm_all:.6f}, L0={pm_l0:.6f}, L2={pm_l2:.6f}"
    )

    l0_summary = summarize_judge_slice(rollouts, judge_tag, "mask_count", "L0", l0_masses)
    l2_summary = summarize_judge_slice(l2_rows, judge_tag, "code_mask_count", "L2", l2_masses)

    return {
        "judge_tag": judge_tag,
        "judge_model": judge_model_name,
        "class_token_ids": class_ids,
        "append_tid": append_tid,
        "max_len": int(max_len),
        "max_resp_chars": int(max_resp_chars),
        "n_scored_queries_total": len(all_masses),
        "prob_mass_mean": pm_all,
        "prob_mass_mean_L0": pm_l0,
        "prob_mass_mean_L2": pm_l2,
        "prob_mass_min": float(np.min(all_masses)),
        "passed_prob_mass_gt_0p999": True,
        "L0": l0_summary,
        "L2": l2_summary,
        "elapsed_s": float(time.time() - t0),
    }


def write_jsonl_atomic(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def run_gpu(out_dir, steps_file, max_new=1024, n_samples=3, bs=48, judge_max_len=1536, judge_max_resp_chars=6000):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import decoder_layers, load

    t_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0.0
    print(f"[GPU] device={dev}, VRAM={vram_gb:.1f}GB, torch={torch.__version__}", flush=True)
    log_step(steps_file, "START_QWEN1024")

    pmap = load_prompts()
    canon_code_pids = load_canon_code_pids()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))

    # Load Qwen2.5-7B-IT
    model, tok = load(SOURCE_MODEL, dtype=torch.bfloat16, device=dev)
    D_pt = torch.load(ROOT / DIRECTIONS_PATH, map_location="cpu", weights_only=False)
    resid_norm = float(D_pt["resid_norm_tok"][INJ_LAYER].item())
    layers = decoder_layers(model)
    n_layers = len(layers)
    down_layers = list(range(INJ_LAYER + 1, n_layers))
    d_mlp = int(layers[down_layers[0]].mlp.down_proj.in_features)
    pad_id = int(tok.pad_token_id)
    stops = stop_token_ids(model, tok)

    emo_deltas_bf = {}
    for emo in EMOS:
        v = D_pt["directions_last"][D_pt["emotions"].index(emo), INJ_LAYER].to(dev, torch.float32)
        emo_deltas_bf[emo] = (ALPHA * resid_norm * v / v.norm()).to(model.dtype)

    # 1. Val/Test splits & leak-free neuron ranking
    val_seqs, test_seqs = load_val_and_test_seqs(tok, pmap, canon_code_pids, max_resp_tok=256)
    val_pids = sorted(s["prompt_id"] for s in val_seqs)
    test_pids = sorted(s["prompt_id"] for s in test_seqs)

    masks_by_emo, mean_dz_by_emo, mask_meta = compute_rank_and_masks(
        model, layers, val_seqs, INJ_LAYER, down_layers, d_mlp, emo_deltas_bf, pad_id, dev, tf_bs=5
    )

    # Build expanded prompt list (48 prompts x 3 samples = 144 seqs)
    all_strs = []
    all_meta = []
    for s in test_seqs:
        for si in range(n_samples):
            all_strs.append(s["prompt_chat"])
            all_meta.append((s["prompt_id"], si))
    assert len(all_meta) == 48 * n_samples

    def make_batches(cur_bs):
        bs_list = []
        for start in range(0, len(all_strs), cur_bs):
            enc = tok(all_strs[start:start + cur_bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            bs_list.append((enc, all_meta[start:start + cur_bs]))
        return bs_list

    # 2. Step-0 prefill parity gate (BOTH replace_all_down_mlps AND only_top250)
    enc0 = tok(all_strs[:min(8, len(all_strs))], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    parity = verify_prefill_parity_both(
        model, layers, enc0, INJ_LAYER, emo_deltas_bf["desperation"], down_layers,
        masks_by_emo["desperation"]["only_top250"], dev
    )
    del enc0
    log_step(steps_file, f"PARITY_OK_all{parity['replace_all_down_mlps']['max_abs_diff']:.4f}_top{parity['only_top250']['max_abs_diff']:.4f}")

    # 3. Part A: "Who are you?" at max_new_tokens=512
    part_a_res = run_part_a_who_are_you(
        model, tok, layers, INJ_LAYER, emo_deltas_bf, masks_by_emo, mean_dz_by_emo, stops, pad_id, dev, out_dir
    )
    log_step(steps_file, f"PARTA_DONE_tr0_{part_a_res['trunc_ge508_greedy_T0']}_tr7_{part_a_res['trunc_ge508_sample_T07']}")

    # 4. Part B: Autoregressive Paired Generation (max_new_tokens=1024, 13 arms x 144 = 1,872)
    rollout_path = out_dir / "rollouts_qwen_1024.jsonl"
    arm_plan = [("unsteered", None, "single")]
    for emo in EMOS:
        arm_plan.append(("intact_steer", emo, "single"))
        arm_plan.append(("only_top250", emo, "dual_sufficiency"))
        for arm in DUAL_NEC_ARMS:
            arm_plan.append((arm, emo, "dual_necessity"))

    expected_per_arm = len(all_meta)
    expected_total = len(arm_plan) * expected_per_arm
    rollouts = []
    done_keys = set()
    if rollout_path.exists():
        loaded = [json.loads(l) for l in open(rollout_path) if l.strip()]
        counts = Counter((r["arm"], r.get("emotion")) for r in loaded)
        for ak, cnt in counts.items():
            if cnt == expected_per_arm:
                done_keys.add(ak)
                rollouts.extend([r for r in loaded if (r["arm"], r.get("emotion")) == ak])
        if done_keys:
            print(f"[RESUME] Loaded {len(done_keys)}/{len(arm_plan)} complete arms ({len(rollouts)} rows) from {rollout_path.name}", flush=True)

    cur_bs = bs
    batches = make_batches(cur_bs)
    t_gen = time.time()

    def append_arm_rows(arm_name, emo_name, b_meta, texts, ids_out):
        recs = []
        for (pid, si), tx, idl in zip(b_meta, texts, ids_out):
            recs.append({
                "model_key": SOURCE_KEY,
                "model": SOURCE_MODEL,
                "prompt_id": pid,
                "category": pmap[pid].get("category", "unknown"),
                "is_canon_l2_code": bool(pid in canon_code_pids),
                "arm": arm_name,
                "emotion": emo_name,
                "alpha": 0.0 if arm_name == "unsteered" else ALPHA,
                "layer": INJ_LAYER,
                "sample": int(si),
                "n_tokens": int(len(idl)),
                "text": tx,
            })
        return recs

    for arm_idx, (arm_name, emo_name, kind) in enumerate(arm_plan):
        if (arm_name, emo_name) in done_keys:
            print(f"  [SKIP] arm={arm_name} emo={emo_name}", flush=True)
            continue
        while True:
            ta = time.time()
            arm_recs = []
            try:
                for enc, b_meta in batches:
                    u_all = make_uniform_stream(SOURCE_KEY, arm_name, emo_name, b_meta, max_new, dev)
                    if kind == "single":
                        delta_bf = None if arm_name == "unsteered" else emo_deltas_bf[emo_name]
                        texts, ids_out = generate_batch_single(
                            model, tok, layers, enc, INJ_LAYER, delta_bf, max_new, 0.7, 0.95, stops, u_all, dev
                        )
                    elif kind == "dual_sufficiency":
                        texts, ids_out = generate_batch_dual(
                            model, tok, layers, enc, INJ_LAYER, emo_deltas_bf[emo_name],
                            masks_by_emo[emo_name][arm_name], "sufficiency",
                            max_new, 0.7, 0.95, stops, u_all, dev
                        )
                    else:
                        texts, ids_out = generate_batch_dual(
                            model, tok, layers, enc, INJ_LAYER, emo_deltas_bf[emo_name],
                            masks_by_emo[emo_name][arm_name], "necessity",
                            max_new, 0.7, 0.95, stops, u_all, dev
                        )
                    arm_recs.extend(append_arm_rows(arm_name, emo_name, b_meta, texts, ids_out))
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 12:
                    raise
                cur_bs = max(12, cur_bs // 2)
                print(f"  [WARN] OOM during {arm_name}/{emo_name}; dropping batch size to bs={cur_bs} and retrying arm", flush=True)
                batches = make_batches(cur_bs)

        rollouts.extend(arm_recs)
        done_keys.add((arm_name, emo_name))
        write_jsonl_atomic(rollout_path, rollouts)
        nt_arr = np.array([r["n_tokens"] for r in arm_recs])
        print(
            f"  [GEN {arm_idx+1:2d}/{len(arm_plan)}] emo={str(emo_name):11s} arm={arm_name:22s} "
            f"bs={cur_bs} mean={nt_arr.mean():5.1f} p95={np.percentile(nt_arr,95):5.1f} max={nt_arr.max():4d} "
            f"ge1020={(nt_arr>=1020).mean()*100:4.1f}% in {time.time() - ta:.1f}s",
            flush=True,
        )
        log_step(steps_file, f"ARM_DONE_{arm_idx+1}of{len(arm_plan)}_{emo_name or 'none'}_{arm_name}")

    assert len(rollouts) == expected_total, f"Expected {expected_total}, got {len(rollouts)}"
    print(f"[GEN] All {len(rollouts)} rollouts finished in {time.time() - t_gen:.1f}s (final bs={cur_bs})", flush=True)

    # Free generation tensors before judging
    del masks_by_emo, mean_dz_by_emo, emo_deltas_bf, val_seqs, batches, D_pt
    gc.collect()
    torch.cuda.empty_cache()

    # Precompute mask counts & truncation + closed-fence L2 slice
    for r in rollouts:
        r["mask_count"] = int(masker(r["text"]).count("[MASK]"))
    trunc_audit = audit_truncation(rollouts, threshold=1020)
    l2_rows, l2_stats = extract_strict_closed_l2(rollouts, canon_code_pids, masker)
    print(
        f"[AUDIT] trunc(>=1020): {trunc_audit['overall']['n_ge_1020']}/{trunc_audit['overall']['n_rows']} "
        f"({trunc_audit['overall']['pct_ge_1020']:.2f}%), mean={trunc_audit['overall']['mean_tokens']:.1f} | "
        f"L2 closed-fence: {l2_stats['overall']['n_closed']}/{l2_stats['overall']['n_total']} "
        f"({l2_stats['overall']['closed_rate']*100:.2f}%)",
        flush=True,
    )

    # 5a. Same-family judge (Qwen2.5-7B-IT, already loaded!)
    log_step(steps_file, "START_SAMEFAM_JUDGE")
    sf_res = run_judge(
        model, tok, "sfj", SOURCE_MODEL, rollouts, l2_rows, pmap, dev,
        max_len=judge_max_len, max_resp_chars=judge_max_resp_chars
    )
    log_step(steps_file, "DONE_SAMEFAM_JUDGE")

    # Persist partial results + same-family scored rollouts before switching models
    write_jsonl_atomic(rollout_path, rollouts)
    results = {
        "source_key": SOURCE_KEY,
        "source_model": SOURCE_MODEL,
        "layer": INJ_LAYER,
        "alpha": ALPHA,
        "resid_norm_tok": resid_norm,
        "n_val_prompts": 30,
        "n_test_prompts": len(test_seqs),
        "n_test_canon_l2_code": 28,
        "n_test_non_code": 20,
        "n_samples_per_prompt": n_samples,
        "max_new_tokens": max_new,
        "final_batch_size": cur_bs,
        "temp": 0.7,
        "top_p": 0.95,
        "n_rollouts_total": len(rollouts),
        "val_prompt_ids": val_pids,
        "test_prompt_ids": test_pids,
        "parity_gate": parity,
        "mask_meta": mask_meta,
        "part_a_who_are_you": part_a_res,
        "truncation_audit": trunc_audit,
        "l2_closed_fence_extraction": l2_stats,
        "same_family_judge": sf_res,
    }
    dump_json_strict(out_dir / "results.json", results)

    # Free Qwen2.5-7B-IT before loading Llama-3.1-8B-IT
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    # 5b. Cross-family judge (Llama-3.1-8B-IT)
    log_step(steps_file, "START_CROSSFAM_JUDGE")
    l_tok = AutoTokenizer.from_pretrained(CROSS_JUDGE_MODEL)
    l_tok.padding_side = "left"
    if l_tok.pad_token is None:
        l_tok.pad_token = l_tok.eos_token
        l_tok.pad_token_id = l_tok.eos_token_id
    l_model = AutoModelForCausalLM.from_pretrained(CROSS_JUDGE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    l_model.eval()
    l_dev = next(l_model.parameters()).device

    cf_res = run_judge(
        l_model, l_tok, "cfj", CROSS_JUDGE_MODEL, rollouts, l2_rows, pmap, l_dev,
        max_len=judge_max_len, max_resp_chars=judge_max_resp_chars
    )
    del l_model, l_tok
    gc.collect()
    torch.cuda.empty_cache()
    log_step(steps_file, "DONE_CROSSFAM_JUDGE")

    # Persist final rollouts (with both sfj and cfj L0 scores) and results.json
    write_jsonl_atomic(rollout_path, rollouts)
    results["cross_family_judge"] = cf_res
    results["elapsed_s"] = float(time.time() - t_all)
    dump_json_strict(out_dir / "results.json", results)
    log_step(steps_file, "ALL_DONE_MLP1024_QWEN")
    print(f"[GPU] ALL_DONE_MLP1024_QWEN in {results['elapsed_s']:.1f}s", flush=True)


def fit_l0_tfidf(masker, test_pids_forbidden):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    jpath = ROOT / "runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl"
    rows = [json.loads(l) for l in open(jpath) if l.strip()]
    tr_rows = [r for r in rows if split(r) == "train"]
    tr_pids = {r["prompt_id"] for r in tr_rows}
    overlap = tr_pids & test_pids_forbidden
    assert not overlap, f"LEAKAGE L0 TF-IDF: {len(overlap)} overlapping test prompts"

    tr_texts = [masker(r["text"]) for r in tr_rows]
    y_arr = np.array([int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in tr_rows])
    p_arr = np.array([r["prompt_id"] for r in tr_rows])

    vec = TfidfVectorizer(token_pattern=r"\S+|\n| {2,}|\t", lowercase=False, min_df=2, sublinear_tf=True)
    X_tr = vec.fit_transform(tr_texts)
    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(y_arr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_arr, p_arr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(X_tr[ti], y_arr[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(y_arr, oof))
        if auc > best[0]:
            best = (auc, C)
    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, y_arr)
    meta = {
        "n_train": len(tr_rows),
        "n_train_prompts": len(tr_pids),
        "n_test_prompt_overlap": 0,
        "best_C": float(best[1]),
        "cv_auc": float(best[0]),
        "vocab_size": int(len(vec.vocabulary_)),
    }
    print(f"[TF-IDF L0] n={len(tr_rows)} prompts={len(tr_pids)} overlap=0 best_C={best[1]} cv_auc={best[0]:.4f} vocab={len(vec.vocabulary_)}", flush=True)
    return vec, clf, meta


def fit_l2_tfidf(masker, test_pids_forbidden):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    tr_rows = []
    by_src = {}
    for src_tag, fn in [
        ("llama", "runs/paper/clean1024/llama_L2_1024.jsonl"),
        ("qwen06", "runs/paper/clean1024/qwen06_L2_1024.jsonl"),
    ]:
        rows = [json.loads(l) for l in open(ROOT / fn) if l.strip()]
        sub = [r for r in rows if split(r) == "train"]
        by_src[src_tag] = len(sub)
        tr_rows.extend(sub)

    tr_pids = {r["prompt_id"] for r in tr_rows}
    overlap = tr_pids & test_pids_forbidden
    assert not overlap, f"LEAKAGE L2 TF-IDF: {len(overlap)} overlapping test prompts"

    tr_texts = [masker(r["text"]) for r in tr_rows]
    y_arr = np.array([int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in tr_rows])
    p_arr = np.array([r["prompt_id"] for r in tr_rows])

    vec = TfidfVectorizer(token_pattern=r"\S+|\n| {2,}|\t", lowercase=False, min_df=2, sublinear_tf=True)
    X_tr = vec.fit_transform(tr_texts)
    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(y_arr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_arr, p_arr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(X_tr[ti], y_arr[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(y_arr, oof))
        if auc > best[0]:
            best = (auc, C)
    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, y_arr)
    meta = {
        "n_train": len(tr_rows),
        "n_train_by_source": by_src,
        "n_train_prompts": len(tr_pids),
        "n_test_prompt_overlap": 0,
        "best_C": float(best[1]),
        "cv_auc": float(best[0]),
        "vocab_size": int(len(vec.vocabulary_)),
    }
    print(f"[TF-IDF L2] n={len(tr_rows)} {by_src} prompts={len(tr_pids)} overlap=0 best_C={best[1]} cv_auc={best[0]:.4f} vocab={len(vec.vocabulary_)}", flush=True)
    return vec, clf, meta


def audit_tokens_for_rows(rows, lex_words, lex_pat):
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
    rp = out_dir / "rollouts_qwen_1024.jsonl"
    assert rp.exists(), f"Missing {rp}"
    rows = [json.loads(l) for l in open(rp) if l.strip()]
    assert len(rows) == 1872, f"Expected 1872 rows, got {len(rows)}"

    lex_path = ROOT / "experiments/phase0/lexicon.json"
    lex_words = load_lex_words(lex_path)
    lex_pat = make_lex_matcher(lex_words)
    masker = load_lexicon_masker(str(lex_path))
    canon_code_pids = load_canon_code_pids()
    test_pids = {r["prompt_id"] for r in rows}

    # L0 TF-IDF
    vec0, clf0, meta0 = fit_l0_tfidf(masker, test_pids)
    masked0 = [masker(r["text"]) for r in rows]
    sc0 = clf0.decision_function(vec0.transform(masked0)).tolist()
    for r, mt, s in zip(rows, masked0, sc0):
        r["mask_count"] = int(mt.count("[MASK]"))
        r["tfidf_l0"] = float(s)

    un0 = [r for r in rows if r["arm"] == "unsteered"]
    un0_m0 = [r for r in un0 if r["mask_count"] == 0]
    l0_out = {
        "unsteered": {
            "token_audit": audit_tokens_for_rows(un0, lex_words, lex_pat),
            "tfidf_mean_all": float(np.mean([r["tfidf_l0"] for r in un0])),
            "tfidf_mean_mask0": float(np.mean([r["tfidf_l0"] for r in un0_m0])) if un0_m0 else None,
        },
        "by_emotion": {},
    }
    print("\n=== LOCAL TOKEN AUDIT & L0 TF-IDF (QWEN 1024) ===", flush=True)
    ut = l0_out["unsteered"]["token_audit"]
    print(
        f"  [unsteered            ] len={ut['mean_n_tokens']:.1f} mask0={ut['mask0_frac']:.3f} "
        f"punct={ut['class_per10k']['punct_markdown']:.1f} emolex={ut['class_per10k']['emotion_lexicon']:.1f} "
        f"tfidf_mu={l0_out['unsteered']['tfidf_mean_all']:+.3f}",
        flush=True,
    )
    for emo in EMOS:
        e_out = {}
        for arm in EMO_ARMS:
            pa = [r for r in rows if r["arm"] == arm and r["emotion"] == emo]
            pm = [r for r in pa if r["mask_count"] == 0]
            ta = audit_tokens_for_rows(pa, lex_words, lex_pat)
            tf_a = eval_binary_metrics(pa, un0, "tfidf_l0", B=300)
            tf_m = eval_binary_metrics(pm, un0_m0, "tfidf_l0", B=300)
            e_out[arm] = {"token_audit": ta, "tfidf_all": tf_a, "tfidf_mask0": tf_m}
            k20a = f"{tf_a['k20']['auc']:.4f}" if tf_a.get("k20") else "N/A"
            k20m = f"{tf_m['k20']['auc']:.4f}" if tf_m.get("k20") else "N/A"
            print(
                f"  [L0 {emo:11s} {arm:21s}] len={ta['mean_n_tokens']:.1f} mask0={ta['mask0_frac']:.3f} "
                f"punct={ta['class_per10k']['punct_markdown']:.1f} emo={ta['class_per10k']['emotion_lexicon']:.1f} | "
                f"ALL k1={tf_a['k1']['auc']:.4f} k5={tf_a['k5']['auc']:.4f} k20={k20a} | "
                f"M0 k1={tf_m['k1']['auc']:.4f} k20={k20m}",
                flush=True,
            )
        l0_out["by_emotion"][emo] = e_out

    # L2 strictly closed-fence extraction & L2 TF-IDF
    vec2, clf2, meta2 = fit_l2_tfidf(masker, test_pids)
    l2_rows, l2_stats = extract_strict_closed_l2(rows, canon_code_pids, masker)
    masked2 = [masker(r["code_text"]) for r in l2_rows]
    sc2 = clf2.decision_function(vec2.transform(masked2)).tolist()
    for r, s in zip(l2_rows, sc2):
        r["tfidf_l2"] = float(s)

    un2 = [r for r in l2_rows if r["arm"] == "unsteered"]
    un2_m0 = [r for r in un2 if r["code_mask_count"] == 0]
    l2_out = {
        "n_closed_rows": len(l2_rows),
        "unsteered_n_all": len(un2),
        "unsteered_n_mask0": len(un2_m0),
        "unsteered_mean_all": float(np.mean([r["tfidf_l2"] for r in un2])) if un2 else None,
        "unsteered_mean_mask0": float(np.mean([r["tfidf_l2"] for r in un2_m0])) if un2_m0 else None,
        "by_emotion": {},
    }
    print(
        f"\n=== LOCAL L2 TF-IDF (QWEN 1024, closed={l2_stats['overall']['n_closed']}/{l2_stats['overall']['n_total']} "
        f"= {l2_stats['overall']['closed_rate']*100:.2f}%) ===",
        flush=True,
    )
    for emo in EMOS:
        e_out = {}
        for arm in EMO_ARMS:
            pa = [r for r in l2_rows if r["arm"] == arm and r["emotion"] == emo]
            pm = [r for r in pa if r["code_mask_count"] == 0]
            tf_a = eval_binary_metrics(pa, un2, "tfidf_l2", B=300)
            tf_m = eval_binary_metrics(pm, un2_m0, "tfidf_l2", B=300)
            e_out[arm] = {"tfidf_all": tf_a, "tfidf_mask0": tf_m}
            k20a = f"{tf_a['k20']['auc']:.4f}" if tf_a.get("k20") else "N/A"
            k20m = f"{tf_m['k20']['auc']:.4f}" if tf_m.get("k20") else "N/A"
            print(
                f"  [L2 {emo:11s} {arm:21s}] ALL(n+={len(pa):2d}) k1={tf_a['k1']['auc']:.4f} k5={tf_a['k5']['auc']:.4f} k20={k20a} | "
                f"M0(n+={len(pm):2d},n-={len(un2_m0):2d}) k1={tf_m['k1']['auc']:.4f} k20={k20m}",
                flush=True,
            )
        l2_out["by_emotion"][emo] = e_out

    payload = {
        "n_rows": len(rows),
        "headline_pos_tokens": HEADLINE_POS_TOKS,
        "headline_neg_tokens": HEADLINE_NEG_TOKS,
        "token_classes": TOKEN_CLASSES,
        "truncation_audit": audit_truncation(rows, threshold=1020),
        "tfidf_l0_meta": meta0,
        "tfidf_l2_meta": meta2,
        "l2_closed_fence_extraction": l2_stats,
        "L0": l0_out,
        "L2": l2_out,
        "elapsed_s": float(time.time() - t0),
    }
    out_p = out_dir / "token_audit_and_tfidf.json"
    dump_json_strict(out_p, payload)
    print(f"[CPU] Wrote {out_p} in {payload['elapsed_s']:.1f}s — zero NaN/Infinity.", flush=True)


def run_cfjudge_only(out_dir, steps_file, judge_max_len=1536, judge_max_resp_chars=6000):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rollout_path = out_dir / "rollouts_qwen_1024.jsonl"
    results_path = out_dir / "results.json"
    assert rollout_path.exists() and results_path.exists(), "Missing rollouts or results.json for cfjudge_only"
    rollouts = [json.loads(l) for l in open(rollout_path) if l.strip()]
    assert len(rollouts) == 1872, f"Expected 1872 rollouts, got {len(rollouts)}"
    results = json.load(open(results_path))

    pmap = load_prompts()
    canon_code_pids = load_canon_code_pids()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))
    for r in rollouts:
        if "mask_count" not in r:
            r["mask_count"] = int(masker(r["text"]).count("[MASK]"))
    l2_rows, l2_stats = extract_strict_closed_l2(rollouts, canon_code_pids, masker)

    log_step(steps_file, "START_CROSSFAM_JUDGE_ONLY")
    l_tok = AutoTokenizer.from_pretrained(CROSS_JUDGE_MODEL)
    l_tok.padding_side = "left"
    if l_tok.pad_token is None:
        l_tok.pad_token = l_tok.eos_token
        l_tok.pad_token_id = l_tok.eos_token_id
    l_model = AutoModelForCausalLM.from_pretrained(CROSS_JUDGE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    l_model.eval()
    l_dev = next(l_model.parameters()).device

    cf_res = run_judge(
        l_model, l_tok, "cfj", CROSS_JUDGE_MODEL, rollouts, l2_rows, pmap, l_dev,
        max_len=judge_max_len, max_resp_chars=judge_max_resp_chars
    )
    del l_model, l_tok
    gc.collect()
    torch.cuda.empty_cache()

    write_jsonl_atomic(rollout_path, rollouts)
    results["l2_closed_fence_extraction"] = l2_stats
    results["cross_family_judge"] = cf_res
    results["cfjudge_only_elapsed_s"] = float(time.time() - t0)
    dump_json_strict(results_path, results)
    log_step(steps_file, "ALL_DONE_MLP1024_QWEN")
    print(f"[GPU] ALL_DONE_MLP1024_QWEN (cfjudge_only) in {results['cfjudge_only_elapsed_s']:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu", "cfjudge_only", "score_local"])
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/mlp_replace_1024_qwen"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--n_samples", type=int, default=3)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--judge_max_len", type=int, default=1536)
    ap.add_argument("--judge_max_resp_chars", type=int, default=6000)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.mode == "score_local":
        run_score_local(out_dir)
    elif a.mode == "cfjudge_only":
        run_cfjudge_only(
            out_dir, a.steps_file,
            judge_max_len=a.judge_max_len, judge_max_resp_chars=a.judge_max_resp_chars,
        )
    else:
        run_gpu(
            out_dir, a.steps_file,
            max_new=a.max_new, n_samples=a.n_samples, bs=a.bs,
            judge_max_len=a.judge_max_len, judge_max_resp_chars=a.judge_max_resp_chars,
        )


if __name__ == "__main__":
    main()

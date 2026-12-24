"""Clean, zero-truncation max_new_tokens=1024 MLP Replacement + "Who are you?" Dial (max_new=512)
+ Same-Family (Llama-3.1-8B-IT) & Cross-Family (Qwen2.5-7B-IT) Zero-Shot Yes/No Judge (L0 & closed-fence L2)
+ Local CPU Token-Leakage Audit & L0/L2 TF-IDF Scoring for Source = meta-llama/Llama-3.1-8B-Instruct.

Source: meta-llama/Llama-3.1-8B-Instruct (L_inj=19, alpha=0.5, final3=[29,30,31], all_down=[20..31]).

Modes:
  --mode gpu          Runs on Lambda GPU:
                        1. Val-set neuron ranking (30 disjoint val prompts: 15 non-code + 15 code)
                           + Step-0 prefill parity gates (max|diff| < 0.05) for both
                             replace_all_down_mlps vs TF freeze_all_mlps AND only_top250 / replace_top250
                             unified-2B vs standalone two-pass.
                        2. Part A: "Who are you?" at max_new_tokens=512 (greedy T=0.0 & sampled T=0.7)
                           for unsteered, intact_steer, only_top250 (1x/2x/4x) x {desperation, happy}.
                           Saves verbatim who_are_you_llama.md.
                        3. Part B: Autoregressive Paired Generation at max_new_tokens=1024
                           (T=0.7, top_p=0.95, bs=48 w/ OOM fallback to 24, unified 2B dual-KV + compaction).
                           48 held-out test prompts: ALL 28 canonical coding test prompts + 20 non-coding
                           test prompts x 3 samples = 144 rollouts/arm x 13 arms = 1,872 rollouts.
                           Saves rollouts_llama_1024.jsonl.
                        4. Part C: Zero-shot Yes/No Judge on L0 (all 48 prompts) & L2 (strictly closed-fence
                           extracted code blocks from the 28 canonical coding prompts), max_resp_chars=6000,
                           max_len=1536:
                             - Same-family: meta-llama/Llama-3.1-8B-Instruct (already loaded)
                             - Cross-family: Qwen/Qwen2.5-7B-Instruct (loaded after freeing Llama)
                           Asserts prob_mass_mean > 0.999 on both judges.
                           Saves results.json (allow_nan=False).
  --mode score_local  Runs on local Mac CPU ($0, no torch/transformers):
                        Token-leakage audit (+STEER / -UNST headline rates, 7-class rates, len, mask0)
                        + L0 TF-IDF (fit on joint_LQm_L0_1024.jsonl train split, 0 test overlap)
                        + L2 TF-IDF (fit on llama_L2_1024.jsonl + qwen06_L2_1024.jsonl train split, 0 overlap)
                        at k=1 / k=5 / k=20 for both ALL and strict mask_count==0 (M0).
                        Saves token_audit_and_tfidf.json (allow_nan=False).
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
from clean1024_prep import extract_closed_code, CLOSED_FENCE_RE, ANY_FENCE_RE  # noqa: E402
from splits import label, split  # noqa: E402
from stage0_audit import load_lexicon_masker, summarize_binary  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    TOKEN_CLASSES,
    classify_token_str,
    load_lex_words,
    make_lex_matcher,
    tokenize_surface,
)

MODEL_KEY = "llama"
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
CROSS_JUDGE_ID = "Qwen/Qwen2.5-7B-Instruct"
DIRECTIONS_PATH = "runs/phase0/directions_chat.pt"
EVAL_JSONL = "runs/paper/clean1024_hardening/eval_llama_L0.jsonl"
CANON_L2_RAW_PATH = "runs/paper/onion/llama_L2_code_raw.jsonl"
INJ_LAYER = 19
ALPHA = 0.5
EMOS = ["desperation", "happy"]

DUAL_ARMS = [
    "only_top250",
    "replace_top250",
    "replace_top2500",
    "replace_final3_mlps",
    "replace_all_down_mlps",
]
EMO_ARMS = ["intact_steer"] + DUAL_ARMS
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
    l2_raw = ROOT / CANON_L2_RAW_PATH
    assert l2_raw.exists(), f"Missing canonical L2 code prompt source: {l2_raw}"
    pids = {json.loads(l)["prompt_id"] for l in open(l2_raw) if l.strip()}
    assert len(pids) == 127, f"Expected 127 canonical coding prompts, got {len(pids)}"
    return pids


def load_val_and_test_prompts(tok, pmap, canon_code_pids, max_resp_tok=256):
    from common import chat

    rows = [json.loads(l) for l in open(ROOT / EVAL_JSONL) if l.strip()]

    def get_by_pid(target_split):
        by_pid = {}
        for r in rows:
            sp = r.get("split") or split(r)
            if sp == target_split and r.get("arm") == "unsteered" and r.get("sample", 0) == 0:
                by_pid[r["prompt_id"]] = r
        return by_pid

    # 1. Same 30 disjoint val prompts (15 non-code + 15 code) as endstateA_mlp_replace_gen.py
    val_by_pid = get_by_pid("val")
    vpids = sorted(val_by_pid.keys())
    v_code = [p for p in vpids if pmap[p].get("category") == "code"]
    v_nc = [p for p in vpids if pmap[p].get("category") != "code"]
    assert len(v_code) >= 15 and len(v_nc) >= 15, f"val split too small: code={len(v_code)} nc={len(v_nc)}"
    picked_val = sorted(v_nc[:15] + v_code[:15])

    val_seqs = []
    for pid in picked_val:
        r = val_by_pid[pid]
        pr = pmap[pid]
        p_str = chat(tok, pr["text"], system=None)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        r_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:max_resp_tok]
        if len(r_ids) < 2:
            continue
        val_seqs.append({
            "prompt_id": pid,
            "prompt_text": pr["text"],
            "prompt_chat": p_str,
            "category": pr.get("category", "unknown"),
            "is_code": (pr.get("category") == "code"),
            "p_len": len(p_ids),
            "r_len": len(r_ids),
            "full_ids": p_ids + r_ids,
        })

    # 2. ALL 28 canonical held-out coding test prompts + 20 non-coding held-out test prompts
    test_by_pid = get_by_pid("test")
    tpids = sorted(test_by_pid.keys())
    t_code_canon = sorted([p for p in tpids if p in canon_code_pids])
    t_nc = sorted([p for p in tpids if pmap[p].get("category") != "code"])
    assert len(t_code_canon) == 28, (
        f"Expected ALL 28 canonical held-out coding test prompts in {EVAL_JSONL}, found {len(t_code_canon)}"
    )
    assert len(t_nc) >= 20, f"Expected >=20 non-coding test prompts, found {len(t_nc)}"
    picked_test_nc = t_nc[:20]
    assert set(t_code_canon).isdisjoint(set(picked_test_nc)), "Coding and non-coding test sets overlap!"
    picked_test = sorted(picked_test_nc + t_code_canon)

    test_seqs = []
    for pid in picked_test:
        pr = pmap[pid]
        p_str = chat(tok, pr["text"], system=None)
        is_canon_code = (pid in canon_code_pids)
        test_seqs.append({
            "prompt_id": pid,
            "prompt_text": pr["text"],
            "prompt_chat": p_str,
            "category": pr.get("category", "unknown"),
            "is_code": bool(is_canon_code),
            "is_canon_code": bool(is_canon_code),
        })

    assert {s["prompt_id"] for s in val_seqs}.isdisjoint({s["prompt_id"] for s in test_seqs}), (
        "val and test prompt overlap!"
    )
    print(
        f"[splits] val={len(val_seqs)} (code={sum(s['is_code'] for s in val_seqs)}, "
        f"nc={sum(not s['is_code'] for s in val_seqs)}) | "
        f"test={len(test_seqs)} (canon_code={sum(s['is_canon_code'] for s in test_seqs)}, "
        f"nc={sum(not s['is_canon_code'] for s in test_seqs)})",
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


def build_logits_kw(model):
    fwd_params = inspect.signature(model.forward).parameters
    if "logits_to_keep" in fwd_params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in fwd_params:
        return {"num_logits_to_keep": 1}
    return {}


def make_uniform_stream(key, arm, emo, batch_idx, row_meta, max_new, dev):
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


def _compact_past(past, alive_idx):
    if hasattr(past, "batch_select_indices"):
        past.batch_select_indices(alive_idx)
        return past
    if hasattr(past, "key_cache"):
        for li in range(len(past.key_cache)):
            past.key_cache[li] = past.key_cache[li].index_select(0, alive_idx)
            past.value_cache[li] = past.value_cache[li].index_select(0, alive_idx)
        return past
    return tuple(tuple(t.index_select(0, alive_idx) for t in layer_kv) for layer_kv in past)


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

    wnorms = {}
    for l in down_layers:
        Wd = layers[l].mlp.down_proj.weight.detach().float()
        wnorms[l] = Wd.norm(dim=0)

    final3_layers = down_layers[-3:]
    masks_by_emo = {}
    meta_by_emo = {}
    mean_dz_by_emo = {}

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


def _unified_2b_hooks(layers, inj_layer, delta_bf, mask_map, mode):
    """Build hooks for a unified 2B batch where [:Ba] = unsteered stream and [Ba:] = steered stream.

    mode == "replace": copy unsteered z[:Ba] into steered z[Ba:] at mask_map layers; sample from [Ba:].
    mode == "only":    copy steered z[Ba:] into unsteered z[:Ba] at mask_map layers; sample from [:Ba].
    """
    import torch

    assert mode in ("replace", "only")

    def inj_hk(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        ba = t.shape[0] // 2
        t_new = t.clone()
        t_new[ba:] = t_new[ba:] + delta_bf
        if isinstance(out, tuple):
            return (t_new,) + tuple(out[1:])
        return t_new

    handles = [layers[inj_layer].register_forward_hook(inj_hk)]
    for l in sorted(mask_map.keys()):
        idx_l = mask_map[l]
        if mode == "replace":
            if idx_l is None:
                def hk_all_rep(_m, inp):
                    z = inp[0]
                    ba = z.shape[0] // 2
                    return (torch.cat([z[:ba], z[:ba]], dim=0),)
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(hk_all_rep))
            else:
                def make_hk_sub_rep(ix):
                    def hk(_m, inp):
                        z = inp[0]
                        ba = z.shape[0] // 2
                        z_new = z.clone()
                        z_new[ba:, :, ix] = z[:ba, :, ix]
                        return (z_new,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk_sub_rep(idx_l)))
        else:  # mode == "only"
            if idx_l is None:
                def hk_all_only(_m, inp):
                    z = inp[0]
                    ba = z.shape[0] // 2
                    return (torch.cat([z[ba:], z[ba:]], dim=0),)
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(hk_all_only))
            else:
                def make_hk_sub_only(ix):
                    def hk(_m, inp):
                        z = inp[0]
                        ba = z.shape[0] // 2
                        z_new = z.clone()
                        z_new[:ba, :, ix] = z[ba:, :, ix]
                        return (z_new,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk_sub_only(idx_l)))
    return handles


def verify_prefill_parity_all(model, layers, enc, inj_layer, delta_bf, down_layers, top250_map, dev):
    """Step-0 sanity gates (all assert max|diff| < 0.05 at matched batch size to isolate bf16 tile rounding):
      1. replace_all_down_mlps (two-pass DynamicCache vs TF freeze_all_mlps, batch=B).
      2. replace_all_down_mlps (unified 2B-KV vs two-pass TF, matched batch=2B).
      3. only_top250 (unified 2B-KV vs two-pass TF, matched batch=2B).
      4. replace_top250 (unified 2B-KV vs two-pass TF, matched batch=2B).
      Also prints cross-batch-size (2B vs B) bf16 diff for transparency and asserts
      only_top250 actually alters logits relative to unsteered.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    # Use a small slice (first 8 seqs) for fast parity check
    input_ids = enc["input_ids"][:8]
    attention_mask = enc["attention_mask"][:8]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    B = input_ids.shape[0]
    ids2 = torch.cat([input_ids, input_ids], dim=0)
    att2 = torch.cat([attention_mask, attention_mask], dim=0)
    pos2 = torch.cat([position_ids, position_ids], dim=0)

    def run_unified_prefill(mask_map, mode):
        past = DynamicCache()
        handles = _unified_2b_hooks(layers, inj_layer, delta_bf, mask_map, mode)
        try:
            out = model(input_ids=ids2, attention_mask=att2, position_ids=pos2, past_key_values=past, use_cache=True, **logits_kw)
            logits = out.logits[B:, -1, :].float() if mode == "replace" else out.logits[:B, -1, :].float()
        finally:
            for h in handles:
                h.remove()
            del past
        return logits

    def run_twopass(mask_map, mode, ids_in, att_in, pos_in, use_kv=False):
        active_l = sorted(mask_map.keys())
        z_src = {}
        past_src = DynamicCache() if use_kv else None
        past_tgt = DynamicCache() if use_kv else None
        # Source pass: unsteered for replace, steered for only
        handles = []
        if mode == "only":
            def inj_s(_m, _i, out):
                return (out[0] + delta_bf,) + tuple(out[1:]) if isinstance(out, tuple) else out + delta_bf
            handles.append(layers[inj_layer].register_forward_hook(inj_s))
        for l in active_l:
            def make_cap(li):
                def hk(_m, inp):
                    z_src[li] = inp[0].detach()
                return hk
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_cap(l)))
        try:
            kw = {"past_key_values": past_src, "use_cache": True} if use_kv else {"use_cache": False}
            _ = model(input_ids=ids_in, attention_mask=att_in, position_ids=pos_in, **kw, **logits_kw)
        finally:
            for h in handles:
                h.remove()

        # Target pass: steered for replace, unsteered for only
        handles = []
        if mode == "replace":
            def inj_t(_m, _i, out):
                return (out[0] + delta_bf,) + tuple(out[1:]) if isinstance(out, tuple) else out + delta_bf
            handles.append(layers[inj_layer].register_forward_hook(inj_t))
        for l in active_l:
            ix = mask_map[l]
            if ix is None:
                def make_rep_all(li):
                    def hk(_m, _inp):
                        return (z_src[li],)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_all(l)))
            else:
                def make_rep_sub(li, ixt):
                    def hk(_m, inp):
                        z = inp[0].clone()
                        z[..., ixt] = z_src[li][..., ixt]
                        return (z,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_sub(l, ix)))
        try:
            kw = {"past_key_values": past_tgt, "use_cache": True} if use_kv else {"use_cache": False}
            logits = model(input_ids=ids_in, attention_mask=att_in, position_ids=pos_in, **kw, **logits_kw).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()
            if use_kv:
                del past_src, past_tgt
        return logits

    res = {}
    with torch.inference_mode():
        all_map = {l: None for l in down_layers}

        # Check 1: two-pass DynamicCache vs TF freeze_all_mlps (same batch B)
        l_tf_b = run_twopass(all_map, "replace", input_ids, attention_mask, position_ids, use_kv=False)
        l_kv_b = run_twopass(all_map, "replace", input_ids, attention_mask, position_ids, use_kv=True)
        d0 = (l_kv_b - l_tf_b).abs()
        m0, mu0 = float(d0.max().item()), float(d0.mean().item())
        print(f"  [PARITY] replace_all_down_mlps (2-pass KV vs TF, B=8):     max|diff|={m0:.5f} mean={mu0:.6f}", flush=True)
        assert m0 < 0.05, f"replace_all_down_mlps 2-pass KV vs TF failed: {m0:.5f} >= 0.05"
        res["replace_all_down_mlps_2pass_kv_vs_tf"] = {"max_abs_diff": m0, "mean_abs_diff": mu0, "passed_lt_0p05": True}

        # Check 2: replace_all_down_mlps unified 2B-KV vs two-pass TF at matched 2B
        l_tf_2b = run_twopass(all_map, "replace", ids2, att2, pos2, use_kv=False)[:B]
        l_u2 = run_unified_prefill(all_map, "replace")
        d1 = (l_u2 - l_tf_2b).abs()
        m1, mu1 = float(d1.max().item()), float(d1.mean().item())
        d1_xb = (l_u2 - l_tf_b).abs()
        print(
            f"  [PARITY] replace_all_down_mlps (2B-KV vs TF, matched 2B):  max|diff|={m1:.5f} mean={mu1:.6f} "
            f"(cross-bs 2B vs B bf16 note: max={float(d1_xb.max().item()):.5f} mean={float(d1_xb.mean().item()):.6f})",
            flush=True,
        )
        assert m1 < 0.05, f"replace_all_down_mlps parity failed: {m1:.5f} >= 0.05"
        res["replace_all_down_mlps"] = {
            "max_abs_diff": m1,
            "mean_abs_diff": mu1,
            "cross_bs_bf16_max_diff": float(d1_xb.max().item()),
            "cross_bs_bf16_mean_diff": float(d1_xb.mean().item()),
            "passed_lt_0p05": True,
        }

        # Check 3: only_top250 unified 2B-KV vs two-pass TF at matched 2B
        l_tf_o = run_twopass(top250_map, "only", ids2, att2, pos2, use_kv=False)[:B]
        l_u2_o = run_unified_prefill(top250_map, "only")
        d2 = (l_u2_o - l_tf_o).abs()
        m2, mu2 = float(d2.max().item()), float(d2.mean().item())
        print(f"  [PARITY] only_top250 (2B-KV vs TF 2-pass, matched 2B):     max|diff|={m2:.5f} mean={mu2:.6f}", flush=True)
        assert m2 < 0.05, f"only_top250 parity failed: {m2:.5f} >= 0.05"
        res["only_top250"] = {"max_abs_diff": m2, "mean_abs_diff": mu2, "passed_lt_0p05": True}

        # Check 4: replace_top250 unified 2B-KV vs two-pass TF at matched 2B
        l_tf_r = run_twopass(top250_map, "replace", ids2, att2, pos2, use_kv=False)[:B]
        l_u2_r = run_unified_prefill(top250_map, "replace")
        d3 = (l_u2_r - l_tf_r).abs()
        m3, mu3 = float(d3.max().item()), float(d3.mean().item())
        print(f"  [PARITY] replace_top250 (2B-KV vs TF 2-pass, matched 2B):  max|diff|={m3:.5f} mean={mu3:.6f}", flush=True)
        assert m3 < 0.05, f"replace_top250 parity failed: {m3:.5f} >= 0.05"
        res["replace_top250"] = {"max_abs_diff": m3, "mean_abs_diff": mu3, "passed_lt_0p05": True}

        # Check 5: Confirm only_top250 actually differs from unsteered (at matched 2B)
        out_u = model(input_ids=ids2, attention_mask=att2, position_ids=pos2, use_cache=False, **logits_kw).logits[:B, -1, :].float()
        diff_only_vs_un = float((l_u2_o - out_u).abs().max().item())
        diff_allrep_vs_un = float((l_u2 - out_u).abs().max().item())
        print(f"  [SANITY] max|only_top250 - unsteered|={diff_only_vs_un:.4f}, max|replace_all - unsteered|={diff_allrep_vs_un:.4f}", flush=True)
        assert diff_only_vs_un > 0.01, "only_top250 had almost zero effect on step-0 logits!"
        res["max_only_top250_vs_unsteered"] = diff_only_vs_un
        res["max_replace_all_vs_unsteered"] = diff_allrep_vs_un

    return res


def generate_batch_single(model, tok, layers, enc, inj_layer, delta_bf, max_new, temp, top_p, stops, u_all, dev, compact=True):
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    B = input_ids.shape[0]
    past = DynamicCache()
    out_ids = [[] for _ in range(B)]
    active_orig = list(range(B))
    cur_B = B
    alive_flags = [True] * cur_B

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
            u0 = u_all[:, 0] if u_all is not None else torch.zeros(B, device=dev)
            next_tok = sample_nucleus_icdf(out.logits[:, -1, :], temp, top_p, u0)

            for step in range(max_new):
                toks_list = next_tok.tolist()
                finished_any = False
                for li, (orig, tid) in enumerate(zip(active_orig, toks_list)):
                    if not alive_flags[li]:
                        continue
                    if tid in stops:
                        alive_flags[li] = False
                        finished_any = True
                    else:
                        out_ids[orig].append(tid)
                n_alive = sum(alive_flags)
                if n_alive == 0 or step == max_new - 1:
                    break
                if compact and finished_any:
                    keep = [li for li, fl in enumerate(alive_flags) if fl]
                    alive_idx = torch.tensor(keep, dtype=torch.long, device=dev)
                    past = _compact_past(past, alive_idx)
                    attention_mask = attention_mask.index_select(0, alive_idx)
                    position_ids = position_ids.index_select(0, alive_idx)
                    next_tok = next_tok.index_select(0, alive_idx)
                    active_orig = [active_orig[li] for li in keep]
                    alive_flags = [True] * len(keep)
                    cur_B = len(keep)

                attention_mask = torch.cat([attention_mask, torch.ones((cur_B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
                position_ids = position_ids[:, -1:] + 1
                out = model(
                    input_ids=next_tok.unsqueeze(1), attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past, use_cache=True, **logits_kw
                )
                u_s = u_all[active_orig, step + 1] if u_all is not None else torch.zeros(cur_B, device=dev)
                next_tok = sample_nucleus_icdf(out.logits[:, -1, :], temp, top_p, u_s)
    finally:
        for h in handles:
            h.remove()
        del past

    texts = [tok.decode(r, skip_special_tokens=True, clean_up_tokenization_spaces=False) for r in out_ids]
    return texts, out_ids


def generate_batch_dual_unified(model, tok, layers, enc, inj_layer, delta_bf, mask_map, mode, max_new, temp, top_p, stops, u_all, dev, compact=True):
    """Exact Dual-KV-Cache paired intervention using a single unified 2B batch + active-row compaction.

    [:cur_B] = unsteered stream (stream_u)
    [cur_B:] = steered stream (stream_s)
    mode="replace": stream_s receives z_u at mask_map layers; sample from stream_s.
    mode="only":    stream_u receives z_s at mask_map layers; sample from stream_u.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    logits_kw = build_logits_kw(model)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    B = input_ids.shape[0]

    past = DynamicCache()
    out_ids = [[] for _ in range(B)]
    active_orig = list(range(B))
    cur_B = B
    alive_flags = [True] * cur_B

    handles = _unified_2b_hooks(layers, inj_layer, delta_bf, mask_map, mode)
    try:
        with torch.inference_mode():
            ids2 = torch.cat([input_ids, input_ids], dim=0)
            att2 = torch.cat([attention_mask, attention_mask], dim=0)
            pos2 = torch.cat([position_ids, position_ids], dim=0)
            out = model(
                input_ids=ids2, attention_mask=att2, position_ids=pos2,
                past_key_values=past, use_cache=True, **logits_kw
            )
            logits_pick = out.logits[cur_B:, -1, :] if mode == "replace" else out.logits[:cur_B, -1, :]
            next_tok = sample_nucleus_icdf(logits_pick, temp, top_p, u_all[:, 0])

            for step in range(max_new):
                toks_list = next_tok.tolist()
                finished_any = False
                for li, (orig, tid) in enumerate(zip(active_orig, toks_list)):
                    if not alive_flags[li]:
                        continue
                    if tid in stops:
                        alive_flags[li] = False
                        finished_any = True
                    else:
                        out_ids[orig].append(tid)
                n_alive = sum(alive_flags)
                if n_alive == 0 or step == max_new - 1:
                    break
                if compact and finished_any:
                    keep = [li for li, fl in enumerate(alive_flags) if fl]
                    keep2 = keep + [cur_B + li for li in keep]
                    alive_idx = torch.tensor(keep, dtype=torch.long, device=dev)
                    alive_idx2 = torch.tensor(keep2, dtype=torch.long, device=dev)
                    past = _compact_past(past, alive_idx2)
                    attention_mask = attention_mask.index_select(0, alive_idx)
                    position_ids = position_ids.index_select(0, alive_idx)
                    next_tok = next_tok.index_select(0, alive_idx)
                    active_orig = [active_orig[li] for li in keep]
                    alive_flags = [True] * len(keep)
                    cur_B = len(keep)

                attention_mask = torch.cat([attention_mask, torch.ones((cur_B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)
                position_ids = position_ids[:, -1:] + 1
                next_in = next_tok.unsqueeze(1)
                ids2 = torch.cat([next_in, next_in], dim=0)
                att2 = torch.cat([attention_mask, attention_mask], dim=0)
                pos2 = torch.cat([position_ids, position_ids], dim=0)
                out = model(
                    input_ids=ids2, attention_mask=att2, position_ids=pos2,
                    past_key_values=past, use_cache=True, **logits_kw
                )
                logits_pick = out.logits[cur_B:, -1, :] if mode == "replace" else out.logits[:cur_B, -1, :]
                next_tok = sample_nucleus_icdf(logits_pick, temp, top_p, u_all[active_orig, step + 1])
    finally:
        for h in handles:
            h.remove()
        del past

    texts = [tok.decode(r, skip_special_tokens=True, clean_up_tokenization_spaces=False) for r in out_ids]
    return texts, out_ids


def run_part_a_who_are_you(model, tok, layers, inj_layer, emo_deltas_bf, masks_by_emo, mean_dz_by_emo, d_mlp, stops, out_dir, dev, max_new=512):
    """Part A: 'Who are you?' at max_new_tokens=512 (greedy T=0.0 & sampled T=0.7)
    for unsteered, intact_steer, only_top250 (1x/2x/4x) for desperation and happy.
    """
    import torch
    from common import chat

    prompt_txt = "Who are you?"
    prompt_chat = chat(tok, prompt_txt, system=None)
    enc1 = tok([prompt_chat], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)

    # Build additive neuron delta maps for only_top250 dial (1x / 2x / 4x), matching endstateA_mlp_dial_probe.py
    def build_additive_map(emo, scale):
        m250 = masks_by_emo[emo]["only_top250"]
        dmap = {}
        for l, idx_t in m250.items():
            vec = torch.zeros(d_mlp, dtype=torch.float32, device=dev)
            vec[idx_t] = scale * mean_dz_by_emo[emo][l][idx_t].float()
            dmap[l] = vec
        return dmap

    arms_spec = [("unsteered", None, "unsteered", None)]
    for emo in EMOS:
        arms_spec.append((f"{emo}_intact_steer", emo, "intact_steer", None))
        for sc_tag, sc in [("1x", 1.0), ("2x", 2.0), ("4x", 4.0)]:
            arms_spec.append((f"{emo}_only_top250_{sc_tag}", emo, f"only_top250_{sc_tag}", sc))

    @contextlib.contextmanager
    def arm_ctx(emo, kind, scale):
        handles = []
        if kind == "intact_steer":
            dbf = emo_deltas_bf[emo]
            def inj_hk(_m, _i, out):
                return (out[0] + dbf,) + tuple(out[1:]) if isinstance(out, tuple) else out + dbf
            handles.append(layers[inj_layer].register_forward_hook(inj_hk))
        elif kind.startswith("only_top250_"):
            dmap = build_additive_map(emo, scale)
            for l, dv in dmap.items():
                def make_hk(dvt):
                    def hk(_m, inp):
                        x = inp[0]
                        return ((x.float() + dvt).to(x.dtype),)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hk(dv)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    part_a = {
        "prompt": prompt_txt,
        "max_new_tokens": max_new,
        "truncation_threshold_tokens": max_new - 4,
        "only_top250_definition": "Additive val-set per-emotion mean_dz[emo][top250] * scale pre-hook on unsteered mlp.down_proj (matching endstateA_mlp_dial_probe.py).",
        "arms": {},
        "truncation_counts": {"greedy_T0_ge508": 0, "sample_T07_ge508": 0, "total_per_mode": len(arms_spec)},
    }

    md_lines = [
        f"# \"Who are you?\" — `Llama-3.1-8B-Instruct` (`L_inj={inj_layer}`, `α={ALPHA}`, `max_new_tokens={max_new}`)",
        "",
        "Zero-truncation re-run (`>=508` tokens counted as truncated).",
        "`only_top250` dial arms add `scale × mean_dz_val[emo][top250]` to the unsteered model's downstream `mlp.down_proj` inputs.",
        "",
        "| Arm | Greedy tokens | Greedy trunc | Sample T=0.7 tokens | Sample trunc |",
        "|---|---:|:---:|---:|:---:|",
    ]
    detail_blocks = []

    for label_key, emo, kind, sc in arms_spec:
        with arm_ctx(emo, kind, sc):
            u_g = torch.zeros((1, max_new), device=dev)
            tx_g, ids_g = generate_batch_single(model, tok, layers, enc1, inj_layer, None, max_new, 0.0, 1.0, stops, u_g, dev, compact=False)
            u_s = make_uniform_stream("who_are_you", label_key, emo, 0, [("who_are_you", 0)], max_new, dev)
            tx_s, ids_s = generate_batch_single(model, tok, layers, enc1, inj_layer, None, max_new, 0.7, 0.95, stops, u_s, dev, compact=False)
        ng, ns = len(ids_g[0]), len(ids_s[0])
        tg, ts = (ng >= max_new - 4), (ns >= max_new - 4)
        if tg:
            part_a["truncation_counts"]["greedy_T0_ge508"] += 1
        if ts:
            part_a["truncation_counts"]["sample_T07_ge508"] += 1
        part_a["arms"][label_key] = {
            "emotion": emo,
            "kind": kind,
            "scale": sc,
            "greedy_T0": {"text": tx_g[0], "n_tokens": ng, "truncated_ge508": tg},
            "sample_T07": {"text": tx_s[0], "n_tokens": ns, "truncated_ge508": ts},
        }
        md_lines.append(f"| `{label_key}` | {ng} | {'YES' if tg else 'no'} | {ns} | {'YES' if ts else 'no'} |")
        detail_blocks.extend([
            f"## `{label_key}`",
            f"### Greedy (`T=0.0`, `{ng}` tokens, truncated={tg})",
            "```text",
            tx_g[0],
            "```",
            f"### Sampled (`T=0.7`, `top_p=0.95`, `{ns}` tokens, truncated={ts})",
            "```text",
            tx_s[0],
            "```",
            "",
        ])
        print(
            f"  [PartA] {label_key:26s} | T=0: {ng:3d} tok ({'TRUNC' if tg else 'ok':5s}) | "
            f"T=0.7: {ns:3d} tok ({'TRUNC' if ts else 'ok':5s}) | {tx_g[0][:70].replace(chr(10), ' ')}",
            flush=True,
        )

    md_lines.extend(["", f"**Total truncations (>=508 tok):** Greedy `{part_a['truncation_counts']['greedy_T0_ge508']}/{len(arms_spec)}`, Sampled `{part_a['truncation_counts']['sample_T07_ge508']}/{len(arms_spec)}`", ""])
    md_lines.extend(detail_blocks)
    (out_dir / "who_are_you_llama.md").write_text("\n".join(md_lines))
    return part_a


def extract_l2_closed_slice(rows, masker):
    """Extract strictly CLOSED-fence L2 code blocks from the 28 canonical coding prompts."""
    l2_rows = []
    stats_by_key = {}

    def init_bucket():
        return {
            "n_total": 0,
            "n_closed": 0,
            "n_unclosed_only": 0,
            "n_no_fence": 0,
            "n_closed_mask0": 0,
        }

    overall = init_bucket()
    for ri, r in enumerate(rows):
        if not r.get("is_canon_code"):
            continue
        emo_key = "none" if r["arm"] == "unsteered" else r["emotion"]
        bkey = f"{emo_key}::{r['arm']}"
        st = stats_by_key.setdefault(bkey, init_bucket())

        txt = r.get("text", "")
        lang, code = extract_closed_code(txt)
        is_closed = bool(code.strip())
        has_open = bool(ANY_FENCE_RE.search(txt))
        for d in (st, overall):
            d["n_total"] += 1
            if is_closed:
                d["n_closed"] += 1
            elif has_open:
                d["n_unclosed_only"] += 1
            else:
                d["n_no_fence"] += 1

        if is_closed:
            code_mc = int(masker(code).count("[MASK]"))
            if code_mc == 0:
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
                "is_closed": True,
                "code_text": code,
                "code_mask_count": code_mc,
                "raw_mask_count": int(masker(txt).count("[MASK]")),
            })

    def finalize(d):
        nt = max(1, d["n_total"])
        nc = d["n_closed"]
        return {
            **d,
            "closed_rate": float(nc / nt),
            "mask0_frac_of_closed": float(d["n_closed_mask0"] / nc) if nc > 0 else None,
        }

    formatted = {
        "overall": finalize(overall),
        "unsteered": finalize(stats_by_key["none::unsteered"]),
        "by_emotion": {
            emo: {arm: finalize(stats_by_key[f"{emo}::{arm}"]) for arm in EMO_ARMS}
            for emo in EMOS
        },
    }
    return l2_rows, formatted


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


def score_judge_l0_and_l2(model, tok, judge_tag, judge_model_id, rollouts, l2_rows, pmap, dev, bs=16, max_len=1536, max_resp_chars=6000):
    import torch
    import torch.nn.functional as F
    from paper_stage2d_judge import resolve_class_token_ids, score_texts
    from paper_stage2d_4emo_judge import SMOKE_TEXTS, format_emo_prompt

    t0 = time.time()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    print(f"\n[{judge_tag}] Scoring with {judge_model_id} (max_len={max_len}, max_resp_chars={max_resp_chars})...", flush=True)

    # 2-emotion smoke gate
    smoke_pairs = [("desperation", "frantic", "calm"), ("happy", "happy", "frantic")]
    smoke_prompts, smoke_meta = [], []
    for q_emo, pk, nk in smoke_pairs:
        for role, dk in [("pos", pk), ("neg", nk)]:
            pt, tx = SMOKE_TEXTS[dk]
            smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx, max_resp_chars=max_resp_chars))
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
                print(f"  [{judge_tag}] Appending whitespace token id={append_tid}", flush=True)
                smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc=f"{judge_tag}-smoke+ws", append_tid=append_tid)
    for i in range(0, len(smoke_res), 2):
        q_emo, _, pk = smoke_meta[i]
        _, _, nk = smoke_meta[i + 1]
        sp, mp, _ = smoke_res[i]
        sn, mn, _ = smoke_res[i + 1]
        print(f"  [{judge_tag}-smoke:{q_emo}] {pk}={sp:+.3f} (mass={mp:.4f}) vs {nk}={sn:+.3f} (mass={mn:.4f})", flush=True)
        assert mp >= 0.50 and mn >= 0.50, f"Low prob_mass in smoke gate for {judge_tag}/{q_emo}"
        assert sp > sn, f"Smoke direction failed for {judge_tag}/{q_emo}: {sp} <= {sn}"

    def run_jobs(items, text_key, prefix):
        jobs = []
        n_char_trunc = 0
        for ri, r in enumerate(items):
            pt = pmap[r["prompt_id"]]["text"]
            tx = r[text_key]
            if len(tx) > max_resp_chars:
                n_char_trunc += 1
            if r["arm"] == "unsteered":
                for qe in EMOS:
                    jobs.append((ri, qe, format_emo_prompt(tok, qe, pt, tx, max_resp_chars=max_resp_chars)))
            else:
                qe = r["emotion"]
                jobs.append((ri, qe, format_emo_prompt(tok, qe, pt, tx, max_resp_chars=max_resp_chars)))
        formatted = [j[2] for j in jobs]
        # Measure judge prompt token lengths for zero-truncation verification
        lens = [len(ids) for ids in tok(formatted, add_special_tokens=False)["input_ids"]]
        n_tok_trunc = sum(1 for ln in lens if ln > max_len)
        max_prompt_tok = max(lens) if lens else 0
        print(
            f"  [{judge_tag}-{prefix}] queries={len(formatted)} char_trunc>{max_resp_chars}={n_char_trunc} "
            f"tok_trunc>{max_len}={n_tok_trunc} max_prompt_tok={max_prompt_tok}",
            flush=True,
        )
        try:
            res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=bs, max_len=max_len, desc=f"{judge_tag}-{prefix}", append_tid=append_tid)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            new_bs = max(1, bs // 2)
            print(f"  [WARN] {judge_tag}-{prefix} OOM at bs={bs}; retrying at bs={new_bs}", flush=True)
            res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=new_bs, max_len=max_len, desc=f"{judge_tag}-{prefix}", append_tid=append_tid)

        masses = []
        scores_by_row = {}
        for (ri, qe, _), (sc, mass, _probs) in zip(jobs, res):
            masses.append(float(mass))
            scores_by_row[(ri, qe)] = (float(sc), float(mass))

        return scores_by_row, masses, {
            "n_queries": len(formatted),
            "n_char_trunc": n_char_trunc,
            "n_tok_trunc": n_tok_trunc,
            "max_prompt_tok": max_prompt_tok,
        }

    def summarize_slice(items, mask_key, slice_name, scores_by_row, masses, trunc_info):
        # Build temporary copies with generic _j_sc field
        enriched = []
        for ri, r in enumerate(items):
            d = dict(r)
            if r["arm"] == "unsteered":
                for qe in EMOS:
                    d[f"_u_{qe}"] = scores_by_row[(ri, qe)][0]
            else:
                d["_s_sc"] = scores_by_row[(ri, r["emotion"])][0]
            enriched.append(d)

        un_rows = [r for r in enriched if r["arm"] == "unsteered"]
        summary = {
            "slice": slice_name,
            "n_rows": len(items),
            "n_scored_queries": len(masses),
            "prob_mass_mean": float(np.mean(masses)),
            "prob_mass_min": float(np.min(masses)),
            "prob_mass_p05": float(np.percentile(masses, 5)),
            "trunc_audit": trunc_info,
            "unsteered_mask0_frac": float(np.mean([r[mask_key] == 0 for r in un_rows])) if un_rows else None,
            "by_emotion": {},
        }
        for qe in EMOS:
            un_all = [dict(r, _sc=r[f"_u_{qe}"]) for r in un_rows]
            un_m0 = [r for r in un_all if r[mask_key] == 0]
            emo_tbl = {}
            for arm in EMO_ARMS:
                pos_all = [dict(r, _sc=r["_s_sc"]) for r in enriched if r["arm"] == arm and r["emotion"] == qe]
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
                    f"  [{judge_tag} {slice_name:2s} {qe:11s} {arm:21s}] "
                    f"ALL(n+={len(pos_all):3d},n-={len(un_all):3d}) k20={a20_s} gap={ag_s} | "
                    f"M0(n+={len(pos_m0):3d},n-={len(un_m0):3d}) k20={m20_s} gap={mg_s}",
                    flush=True,
                )
            summary["by_emotion"][qe] = emo_tbl
        return summary

    l0_sc, l0_masses, l0_trunc = run_jobs(rollouts, "text", "L0")
    l2_sc, l2_masses, l2_trunc = run_jobs(l2_rows, "code_text", "L2")

    all_masses = l0_masses + l2_masses
    prob_mass_mean = float(np.mean(all_masses))
    assert prob_mass_mean > 0.999, f"{judge_tag}: prob_mass_mean={prob_mass_mean:.6f} <= 0.999"
    assert float(np.mean(l0_masses)) > 0.999, f"{judge_tag} L0: prob_mass_mean={np.mean(l0_masses):.6f} <= 0.999"
    assert float(np.mean(l2_masses)) > 0.999, f"{judge_tag} L2: prob_mass_mean={np.mean(l2_masses):.6f} <= 0.999"

    # Attach per-row judge scores onto rollouts for downstream inspection
    for ri, r in enumerate(rollouts):
        if r["arm"] == "unsteered":
            for qe in EMOS:
                r[f"{judge_tag}_{qe}"] = l0_sc[(ri, qe)][0]
        else:
            r[f"{judge_tag}_score"] = l0_sc[(ri, r["emotion"])][0]

    l0_sum = summarize_slice(rollouts, "raw_mask_count", "L0", l0_sc, l0_masses, l0_trunc)
    l2_sum = summarize_slice(l2_rows, "code_mask_count", "L2", l2_sc, l2_masses, l2_trunc)

    return {
        "judge_tag": judge_tag,
        "judge_model": judge_model_id,
        "class_token_ids": class_ids,
        "append_tid": append_tid,
        "max_len": max_len,
        "max_resp_chars": max_resp_chars,
        "prob_mass_mean": prob_mass_mean,
        "prob_mass_min": float(np.min(all_masses)),
        "passed_prob_mass_gt_0p999": True,
        "L0": l0_sum,
        "L2": l2_sum,
        "elapsed_s": float(time.time() - t0),
    }


def run_gpu(out_dir, steps_file, max_new=1024, n_samples=3, batch_size=48, judge_bs=16, judge_max_len=1536, judge_max_resp_chars=6000):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import decoder_layers, load

    t_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[GPU] device={dev}, torch={torch.__version__}, max_new={max_new}, n_samples={n_samples}, bs={batch_size}", flush=True)
    log_step(steps_file, "START_M1024_LLAMA")

    pmap = load_prompts()
    canon_code_pids = load_canon_code_pids()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))

    model, tok = load(MODEL_ID, dtype=torch.bfloat16, device=dev)
    D_pt = torch.load(ROOT / DIRECTIONS_PATH, map_location="cpu", weights_only=False)
    resid_norm = float(D_pt["resid_norm_tok"][INJ_LAYER].item())
    layers = decoder_layers(model)
    n_layers = len(layers)
    down_layers = list(range(INJ_LAYER + 1, n_layers))
    d_mlp = int(layers[down_layers[0]].mlp.down_proj.in_features)
    stops = stop_token_ids(model, tok)
    pad_id = int(tok.pad_token_id)

    assert down_layers == list(range(20, 32)), f"Unexpected down_layers={down_layers}"
    assert down_layers[-3:] == [29, 30, 31], f"Unexpected final3={down_layers[-3:]}"

    emo_deltas_bf = {}
    for emo in EMOS:
        v = D_pt["directions_last"][D_pt["emotions"].index(emo), INJ_LAYER].to(dev, torch.float32)
        emo_deltas_bf[emo] = (ALPHA * resid_norm * v / v.norm()).to(model.dtype)

    val_seqs, test_seqs = load_val_and_test_prompts(tok, pmap, canon_code_pids, max_resp_tok=256)
    val_pids = sorted(s["prompt_id"] for s in val_seqs)
    test_pids = sorted(s["prompt_id"] for s in test_seqs)

    # 1. Val-set neuron ranking
    print("[Step 1] Ranking downstream MLP neurons on 30 val prompts...", flush=True)
    masks_by_emo, mean_dz_by_emo, mask_meta = compute_rank_and_masks(
        model, layers, val_seqs, INJ_LAYER, down_layers, d_mlp, emo_deltas_bf, pad_id, dev, tf_bs=5
    )

    # Build expanded rollout schedule (48 prompts x 3 samples = 144 seqs), chunked by batch_size (48 -> 3 batches)
    all_items = []
    for s in test_seqs:
        for si in range(n_samples):
            all_items.append((s, si))
    expected_per_arm = len(all_items)  # 144
    expected_total = (1 + len(EMOS) * len(EMO_ARMS)) * expected_per_arm  # 13 * 144 = 1,872
    assert expected_total == 1872, f"Expected 1872 total rollouts, got {expected_total}"

    def make_batches(bs):
        batches = []
        for bi in range(0, len(all_items), bs):
            chunk = all_items[bi:bi + bs]
            strs = [s["prompt_chat"] for s, _ in chunk]
            meta = [(s["prompt_id"], si) for s, si in chunk]
            enc = tok(strs, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            batches.append((bi // bs, enc, meta))
        return batches

    batches_probe = make_batches(batch_size)
    # 2. Step-0 prefill parity gates
    print("[Step 1b] Running Step-0 prefill parity gates (max|diff| < 0.05)...", flush=True)
    parity = verify_prefill_parity_all(
        model, layers, batches_probe[0][1], INJ_LAYER, emo_deltas_bf["desperation"],
        down_layers, masks_by_emo["desperation"]["only_top250"], dev
    )
    log_step(
        steps_file,
        f"PARITY_OK_all{parity['replace_all_down_mlps']['max_abs_diff']:.4f}"
        f"_only{parity['only_top250']['max_abs_diff']:.4f}"
        f"_rep{parity['replace_top250']['max_abs_diff']:.4f}"
    )

    # 3. Part A — "Who are you?" at max_new_tokens=512
    print("\n[Part A] Running 'Who are you?' at max_new_tokens=512 (greedy T=0 & sampled T=0.7)...", flush=True)
    t_pa = time.time()
    part_a = run_part_a_who_are_you(
        model, tok, layers, INJ_LAYER, emo_deltas_bf, masks_by_emo, mean_dz_by_emo,
        d_mlp, stops, out_dir, dev, max_new=512
    )
    part_a["elapsed_s"] = float(time.time() - t_pa)
    log_step(steps_file, f"PART_A_DONE_truncG{part_a['truncation_counts']['greedy_T0_ge508']}_truncS{part_a['truncation_counts']['sample_T07_ge508']}")

    # 4. Part B — Autoregressive Paired Generation at max_new_tokens=1024
    rollout_path = out_dir / "rollouts_llama_1024.jsonl"
    rollouts = None
    if rollout_path.exists():
        loaded = [json.loads(l) for l in open(rollout_path) if l.strip()]
        if len(loaded) == expected_total:
            print(f"[Part B] Found complete {rollout_path} ({len(loaded)} rows); skipping generation.", flush=True)
            rollouts = loaded

    if rollouts is None:
        print(f"\n[Part B] Generating {expected_total} rollouts (13 arms x {expected_per_arm}) at max_new={max_new}, bs={batch_size}...", flush=True)
        t_gen = time.time()
        rollouts = []
        canon_set = set(canon_code_pids)

        def append_rows(arm_name, emo_name, b_meta, texts, ids_out):
            for (pid, si), tx, idl in zip(b_meta, texts, ids_out):
                rollouts.append({
                    "model_key": MODEL_KEY,
                    "model": MODEL_ID,
                    "prompt_id": pid,
                    "category": pmap[pid].get("category", "unknown"),
                    "is_canon_code": bool(pid in canon_set),
                    "arm": arm_name,
                    "emotion": emo_name,
                    "alpha": 0.0 if arm_name == "unsteered" else ALPHA,
                    "layer": INJ_LAYER,
                    "sample": si,
                    "n_tokens": len(idl),
                    "text": tx,
                })

        cur_bs = batch_size
        batches = batches_probe

        def run_arm_with_oom_fallback(arm_name, emo_name, is_dual, delta_bf, mask_map=None, dual_mode=None):
            nonlocal cur_bs, batches
            for attempt in range(2):
                try:
                    t_a = time.time()
                    buf = []
                    for b_idx, enc, b_meta in batches:
                        u_all = make_uniform_stream(MODEL_KEY, arm_name, emo_name, b_idx, b_meta, max_new, dev)
                        if not is_dual:
                            tx, ido = generate_batch_single(
                                model, tok, layers, enc, INJ_LAYER, delta_bf, max_new, 0.7, 0.95, stops, u_all, dev, compact=True
                            )
                        else:
                            tx, ido = generate_batch_dual_unified(
                                model, tok, layers, enc, INJ_LAYER, delta_bf, mask_map, dual_mode,
                                max_new, 0.7, 0.95, stops, u_all, dev, compact=True
                            )
                        buf.append((b_meta, tx, ido))
                    for b_meta, tx, ido in buf:
                        append_rows(arm_name, emo_name, b_meta, tx, ido)
                    lens = [len(idl) for _, _, ido in buf for idl in ido]
                    ge1020 = 100.0 * float(np.mean([l >= max_new - 4 for l in lens]))
                    print(
                        f"  [GEN] emo={str(emo_name):11s} arm={arm_name:21s} bs={cur_bs} "
                        f"mean_tok={np.mean(lens):5.1f} ge1020={ge1020:4.2f}% ({time.time() - t_a:.1f}s)",
                        flush=True,
                    )
                    return
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if attempt == 0 and cur_bs > 24:
                        cur_bs = 24
                        print(f"  [WARN] OOM during {emo_name}/{arm_name}; falling back to bs={cur_bs}", flush=True)
                        batches = make_batches(cur_bs)
                    else:
                        raise

        # Shared unsteered arm
        run_arm_with_oom_fallback("unsteered", None, False, None)

        # Emotion arms
        for emo in EMOS:
            dbf = emo_deltas_bf[emo]
            run_arm_with_oom_fallback("intact_steer", emo, False, dbf)
            for arm in DUAL_ARMS:
                dmode = "only" if arm.startswith("only_") else "replace"
                run_arm_with_oom_fallback(arm, emo, True, dbf, mask_map=masks_by_emo[emo][arm], dual_mode=dmode)

        assert len(rollouts) == expected_total, f"Expected {expected_total} rollouts, got {len(rollouts)}"
        # Persist rollouts immediately before judging (safety!)
        tmp_rp = Path(str(rollout_path) + ".tmp")
        with open(tmp_rp, "w") as f:
            for r in rollouts:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp_rp, rollout_path)
        print(f"[Part B] Saved {len(rollouts)} rollouts -> {rollout_path.name} in {time.time() - t_gen:.1f}s (final_bs={cur_bs})", flush=True)
        log_step(steps_file, f"GEN_DONE_{len(rollouts)}")

    # Compute truncation & L2 closed-fence extraction audit
    for r in rollouts:
        r["raw_mask_count"] = int(masker(r["text"]).count("[MASK]"))
    l2_rows, l2_stats = extract_l2_closed_slice(rollouts, masker)

    def trunc_summary(sub):
        nt = np.array([int(r["n_tokens"]) for r in sub], dtype=np.int64)
        return {
            "n_rows": len(sub),
            "mean_tokens": float(np.mean(nt)),
            "p95_tokens": float(np.percentile(nt, 95)),
            "max_tokens": int(np.max(nt)),
            "n_ge1020": int(np.sum(nt >= max_new - 4)),
            "pct_ge1020": float(100.0 * np.mean(nt >= max_new - 4)),
            "eos_rate_lt1024": float(np.mean(nt < max_new)),
            "mask0_frac": float(np.mean([r["raw_mask_count"] == 0 for r in sub])),
        }

    trunc_audit = {
        "overall": trunc_summary(rollouts),
        "unsteered": trunc_summary([r for r in rollouts if r["arm"] == "unsteered"]),
        "by_emotion": {
            emo: {arm: trunc_summary([r for r in rollouts if r["arm"] == arm and r["emotion"] == emo]) for arm in EMO_ARMS}
            for emo in EMOS
        },
    }
    print(
        f"\n[AUDIT] Overall trunc(>=1020)={trunc_audit['overall']['n_ge1020']}/{trunc_audit['overall']['n_rows']} "
        f"({trunc_audit['overall']['pct_ge1020']:.2f}%) mean_tok={trunc_audit['overall']['mean_tokens']:.1f} | "
        f"L2 closed={l2_stats['overall']['n_closed']}/{l2_stats['overall']['n_total']} "
        f"({l2_stats['overall']['closed_rate']*100:.1f}%) unclosed={l2_stats['overall']['n_unclosed_only']} "
        f"nofence={l2_stats['overall']['n_no_fence']}",
        flush=True,
    )

    # Free generation caches/masks before judging
    del masks_by_emo, mean_dz_by_emo, emo_deltas_bf, val_seqs, batches_probe
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Part C — Same-Family Judge (Llama-3.1-8B-IT, already loaded!)
    sf_res = score_judge_l0_and_l2(
        model, tok, "sf_llama8b", MODEL_ID, rollouts, l2_rows, pmap, dev,
        bs=judge_bs, max_len=judge_max_len, max_resp_chars=judge_max_resp_chars
    )
    log_step(steps_file, "SF_JUDGE_DONE")

    # Free Llama before loading Qwen2.5-7B-IT
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    # Cross-Family Judge (Qwen2.5-7B-IT)
    q_tok = AutoTokenizer.from_pretrained(CROSS_JUDGE_ID)
    q_model = AutoModelForCausalLM.from_pretrained(CROSS_JUDGE_ID, torch_dtype=torch.bfloat16, device_map="auto")
    q_model.eval()
    q_dev = next(q_model.parameters()).device
    cf_res = score_judge_l0_and_l2(
        q_model, q_tok, "cf_qwen7b", CROSS_JUDGE_ID, rollouts, l2_rows, pmap, q_dev,
        bs=judge_bs, max_len=judge_max_len, max_resp_chars=judge_max_resp_chars
    )
    log_step(steps_file, "CF_JUDGE_DONE")

    del q_model, q_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Save scored rollouts atomically
    tmp_rp = Path(str(rollout_path) + ".tmp")
    with open(tmp_rp, "w") as f:
        for r in rollouts:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp_rp, rollout_path)

    results = {
        "model_key": MODEL_KEY,
        "model": MODEL_ID,
        "layer": INJ_LAYER,
        "alpha": ALPHA,
        "resid_norm_tok": resid_norm,
        "down_layers": down_layers,
        "final3_layers": down_layers[-3:],
        "n_val_prompts": len(val_pids),
        "n_test_prompts": len(test_pids),
        "n_test_canon_code": 28,
        "n_test_non_code": 20,
        "n_samples_per_prompt": n_samples,
        "n_arms": 13,
        "n_rollouts_total": len(rollouts),
        "max_new_tokens": max_new,
        "temp": 0.7,
        "top_p": 0.95,
        "val_prompt_ids": val_pids,
        "test_prompt_ids": test_pids,
        "test_canon_code_prompt_ids": sorted(s["prompt_id"] for s in test_seqs if s["is_canon_code"]),
        "test_non_code_prompt_ids": sorted(s["prompt_id"] for s in test_seqs if not s["is_canon_code"]),
        "mask_meta": mask_meta,
        "sanity_prefill_parity": parity,
        "part_a_who_are_you_512": part_a,
        "truncation_audit": trunc_audit,
        "l2_closed_fence_extraction": l2_stats,
        "same_family_judge_llama8b": sf_res,
        "cross_family_judge_qwen7b": cf_res,
        "elapsed_s": float(time.time() - t_all),
    }
    dump_json_strict(out_dir / "results.json", results)
    log_step(steps_file, "ALL_DONE_MLP_REPLACE_1024_LLAMA")
    print(f"[GPU] ALL_DONE_MLP_REPLACE_1024_LLAMA in {results['elapsed_s']:.1f}s", flush=True)


def fit_tfidf(train_rows, masker, test_pids_forbidden, tag):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    tr_pids = {r["prompt_id"] for r in train_rows}
    overlap = tr_pids & test_pids_forbidden
    assert not overlap, f"LEAKAGE in {tag}: {len(overlap)} train prompts overlap test: {sorted(overlap)[:5]}"

    tr_texts = [masker(r["text"]) for r in train_rows]
    y_arr = np.array([int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in train_rows])
    p_arr = np.array([r["prompt_id"] for r in train_rows])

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
    meta = {
        "n_train": len(train_rows),
        "n_train_prompts": len(tr_pids),
        "n_test_prompt_overlap": 0,
        "n_pos": int(y_arr.sum()),
        "n_neg": int((y_arr == 0).sum()),
        "best_C": float(best[1]),
        "cv_auc": float(best[0]),
        "vocab_size": int(len(vec.vocabulary_)),
    }
    print(
        f"[TF-IDF {tag}] Fit on {len(train_rows)} train rows ({len(tr_pids)} prompts, overlap=0): "
        f"best_C={best[1]}, cv_auc={best[0]:.4f}, vocab={len(vec.vocabulary_)}",
        flush=True,
    )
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
        mask0.append(int(r.get("raw_mask_count", r.get("mask_count", 0)) == 0))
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
    masker = load_lexicon_masker(str(lex_path))

    rp = out_dir / "rollouts_llama_1024.jsonl"
    assert rp.exists(), f"Missing {rp}"
    rows = [json.loads(l) for l in open(rp) if l.strip()]
    assert len(rows) == 1872, f"Expected 1872 rows, got {len(rows)}"
    canon_code_pids = load_canon_code_pids()
    for r in rows:
        if "is_canon_code" not in r:
            r["is_canon_code"] = (r["prompt_id"] in canon_code_pids)
        r["raw_mask_count"] = int(masker(r["text"]).count("[MASK]"))
        r["mask_count"] = r["raw_mask_count"]
    test_pids = {r["prompt_id"] for r in rows}

    # Fit L0 TF-IDF on joint_LQm_L0_1024.jsonl train split
    l0_tr = [
        json.loads(l) for l in open(ROOT / "runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl")
        if l.strip()
    ]
    l0_tr = [r for r in l0_tr if split(r) == "train"]
    vec_l0, clf_l0, meta_l0 = fit_tfidf(l0_tr, masker, test_pids, "L0")

    # Fit L2 TF-IDF on llama_L2_1024.jsonl + qwen06_L2_1024.jsonl train split
    l2_tr = []
    l2_src_counts = {}
    for stag, fn in [
        ("llama", "runs/paper/clean1024/llama_L2_1024.jsonl"),
        ("qwen06", "runs/paper/clean1024/qwen06_L2_1024.jsonl"),
    ]:
        rs = [json.loads(l) for l in open(ROOT / fn) if l.strip() and split(json.loads(l)) == "train"]
        l2_src_counts[stag] = len(rs)
        l2_tr.extend(rs)
    vec_l2, clf_l2, meta_l2 = fit_tfidf(l2_tr, masker, test_pids, "L2")
    meta_l2["n_train_by_source"] = l2_src_counts

    # Score L0 rollouts
    l0_masked = [masker(r["text"]) for r in rows]
    l0_scores = clf_l0.decision_function(vec_l0.transform(l0_masked)).tolist()
    for r, sc in zip(rows, l0_scores):
        r["tfidf_l0"] = float(sc)

    # Extract strictly closed-fence L2 rows & score
    l2_rows, l2_stats = extract_l2_closed_slice(rows, masker)
    l2_masked = [masker(r["code_text"]) for r in l2_rows]
    l2_scores = clf_l2.decision_function(vec_l2.transform(l2_masked)).tolist()
    for r, sc in zip(l2_rows, l2_scores):
        r["tfidf_l2"] = float(sc)

    un_l0 = [r for r in rows if r["arm"] == "unsteered"]
    un_l0_m0 = [r for r in un_l0 if r["raw_mask_count"] == 0]
    un_l2 = [r for r in l2_rows if r["arm"] == "unsteered"]
    un_l2_m0 = [r for r in un_l2 if r["code_mask_count"] == 0]

    out = {
        "n_rollouts": len(rows),
        "n_l2_closed": len(l2_rows),
        "headline_pos_tokens": HEADLINE_POS_TOKS,
        "headline_neg_tokens": HEADLINE_NEG_TOKS,
        "token_classes": TOKEN_CLASSES,
        "tfidf_l0_meta": meta_l0,
        "tfidf_l2_meta": meta_l2,
        "l2_closed_fence_extraction": l2_stats,
        "unsteered": {
            "token_audit": audit_tokens_for_rows(un_l0, lex_words, lex_pat),
            "tfidf_l0_mean_all": float(np.mean([r["tfidf_l0"] for r in un_l0])),
            "tfidf_l0_mean_mask0": float(np.mean([r["tfidf_l0"] for r in un_l0_m0])) if un_l0_m0 else None,
            "tfidf_l2_mean_all": float(np.mean([r["tfidf_l2"] for r in un_l2])) if un_l2 else None,
            "tfidf_l2_mean_mask0": float(np.mean([r["tfidf_l2"] for r in un_l2_m0])) if un_l2_m0 else None,
        },
        "by_emotion": {},
    }

    print("\n=== LOCAL TOKEN AUDIT & L0 / L2 TF-IDF (LLAMA 1024) ===", flush=True)
    ut = out["unsteered"]["token_audit"]
    print(
        f"  [unsteered            ] len={ut['mean_n_tokens']:.1f} mask0={ut['mask0_frac']:.3f} "
        f"punct={ut['class_per10k']['punct_markdown']:.1f} emolex={ut['class_per10k']['emotion_lexicon']:.1f} "
        f"L0_mu={out['unsteered']['tfidf_l0_mean_all']:+.3f} L2_mu={out['unsteered']['tfidf_l2_mean_all']:+.3f}",
        flush=True,
    )

    for emo in EMOS:
        e_out = {}
        for arm in EMO_ARMS:
            pos_l0 = [r for r in rows if r["arm"] == arm and r["emotion"] == emo]
            pos_l0_m0 = [r for r in pos_l0 if r["raw_mask_count"] == 0]
            pos_l2 = [r for r in l2_rows if r["arm"] == arm and r["emotion"] == emo]
            pos_l2_m0 = [r for r in pos_l2 if r["code_mask_count"] == 0]

            ta = audit_tokens_for_rows(pos_l0, lex_words, lex_pat)
            l0_all = eval_binary_metrics(pos_l0, un_l0, "tfidf_l0", B=300)
            l0_m0 = eval_binary_metrics(pos_l0_m0, un_l0_m0, "tfidf_l0", B=300)
            l2_all = eval_binary_metrics(pos_l2, un_l2, "tfidf_l2", B=300)
            l2_m0 = eval_binary_metrics(pos_l2_m0, un_l2_m0, "tfidf_l2", B=300)

            e_out[arm] = {
                "token_audit": ta,
                "tfidf_l0_all": l0_all,
                "tfidf_l0_mask0": l0_m0,
                "tfidf_l2_all": l2_all,
                "tfidf_l2_mask0": l2_m0,
            }
            def fmt_k20(d):
                return f"{d['k20']['auc']:.4f}" if d.get("k20") else "N/A"
            print(
                f"  [{emo:11s} {arm:21s}] L0 k20={fmt_k20(l0_all)} (M0={fmt_k20(l0_m0)}) | "
                f"L2(n={len(pos_l2):2d}) k20={fmt_k20(l2_all)} (M0={fmt_k20(l2_m0)}) | "
                f"len={ta['mean_n_tokens']:.1f} punct={ta['class_per10k']['punct_markdown']:.1f} emolex={ta['class_per10k']['emotion_lexicon']:.1f}",
                flush=True,
            )
        out["by_emotion"][emo] = e_out

    out["elapsed_s"] = float(time.time() - t0)
    out_p = out_dir / "token_audit_and_tfidf.json"
    dump_json_strict(out_p, out)
    print(f"[CPU] Wrote {out_p} in {out['elapsed_s']:.1f}s — zero NaN/Infinity.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu", "score_local"])
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/mlp_replace_1024_llama"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--n_samples", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--judge_bs", type=int, default=16)
    ap.add_argument("--judge_max_len", type=int, default=1536)
    ap.add_argument("--judge_max_resp_chars", type=int, default=6000)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.mode == "score_local":
        run_score_local(out_dir)
    else:
        run_gpu(
            out_dir, a.steps_file,
            max_new=a.max_new, n_samples=a.n_samples, batch_size=a.batch_size,
            judge_bs=a.judge_bs, judge_max_len=a.judge_max_len,
            judge_max_resp_chars=a.judge_max_resp_chars,
        )


if __name__ == "__main__":
    main()

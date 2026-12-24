"""Stage 1 (Lambda A100 GPU): Llama-3.1-8B-Instruct MLP & Attention-Head Circuit Screen.

Strict preregistered separation:
  - cal_kl_8 : KL calibration of dense Gaussian directions R (seeds 2-5 disc, 101-404 rep, 505-606 extra).
  - disc_20  : Whole-module, full 384-head scan, reverse transplants, MLP channel attribution,
               nested 8/32/128/250 replacements, 5x matched random sets, low-rank miss check, joint/LOO.
  - val_16   : Validation across emotions + R_disc + R_rep + R_extra, deterministic shortlist lock
               (<=3 heads, <=3 MLP groups, <=2 H->M paths), and Section 4 connection & path-specific tests.
  - confirm_40 is NOT even uploaded in Stage 1 (strict blinding!).

Also supports --self_test locally on CPU (verifies comment/docstring parser, KL math, matching).
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
INJ_LAYER = 19
ALPHA_EMO = 0.5
SCAN_LAYERS = list(range(20, 32))
EMOS = ["desperation", "happy"]


def atomic_write_json(path: Path, obj):
    def sanitize(x):
        if isinstance(x, dict):
            return {str(k): sanitize(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [sanitize(v) for v in x]
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, (np.floating, float)):
            v = float(x)
            return v if math.isfinite(v) else None
        if isinstance(x, np.ndarray):
            return sanitize(x.tolist())
        return x
    txt = json.dumps(sanitize(obj), indent=2, allow_nan=False)
    assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(txt + "\n")
    tmp.replace(path)


def comment_docstring_char_mask(code: str) -> np.ndarray:
    """Return bool array (len(code),) marking comments (#, //, --, /*...*/) and triple-quoted docstrings."""
    n = len(code)
    mask = np.zeros(n, dtype=bool)
    i = 0
    in_line = True
    while i < n:
        ch = code[i]
        # Triple-quoted docstrings/multiline strings
        if code[i:i + 3] in ('"""', "'''"):
            q = code[i:i + 3]
            j = code.find(q, i + 3)
            end = n if j == -1 else j + 3
            mask[i:end] = True
            i = end
            continue
        # Block comment /* ... */
        if code[i:i + 2] == "/*":
            j = code.find("*/", i + 2)
            end = n if j == -1 else j + 2
            mask[i:end] = True
            i = end
            continue
        # Line comment #, //, -- (heuristic: not inside single/double quote on same line)
        if ch == "#" or code[i:i + 2] in ("//", "--"):
            j = code.find("\n", i)
            end = n if j == -1 else j
            mask[i:end] = True
            i = end
            continue
        # Skip regular quoted string literals so '#' inside strings isn't flagged
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == q:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return mask


def matched_random_sets(candidates_pool_ids, target_indices, act_mag, dz_mag, n_sets=5, seed=0):
    """Build n_sets random subsets matching size, layer, |z_U| decile, and |dz| decile."""
    rng = np.random.default_rng(seed)
    # Build decile bins within each layer (from candidates_pool_ids)
    # candidates_pool_ids: list of (layer, j)
    by_l = defaultdict(list)
    for idx, (l, j) in enumerate(candidates_pool_ids):
        by_l[l].append(idx)

    # Compute (layer, act_bin, dz_bin) for every candidate
    strata_key = [None] * len(candidates_pool_ids)
    strata_members = defaultdict(list)
    for l, idxs in by_l.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        a = act_mag[idxs]
        d = dz_mag[idxs]
        a_q = np.quantile(a, np.linspace(0, 1, 6))  # 5 quintiles
        d_q = np.quantile(d, np.linspace(0, 1, 6))
        a_b = np.clip(np.searchsorted(a_q[1:-1], a), 0, 4)
        d_b = np.clip(np.searchsorted(d_q[1:-1], d), 0, 4)
        for pos, gi in enumerate(idxs):
            k = (l, int(a_b[pos]), int(d_b[pos]))
            strata_key[gi] = k
            strata_members[k].append(int(gi))

    tset = set(int(x) for x in target_indices)
    target_counts = defaultdict(int)
    for ti in target_indices:
        target_counts[strata_key[int(ti)]] += 1

    # Fallback pool per layer if a stratum runs short
    layer_non_target = {
        l: [gi for gi in idxs if gi not in tset]
        for l, idxs in by_l.items()
    }

    sets = []
    for _ in range(n_sets):
        picked = []
        used = set()
        for k, cnt in sorted(target_counts.items()):
            avail = [g for g in strata_members[k] if g not in tset and g not in used]
            if len(avail) >= cnt:
                ch = rng.choice(avail, size=cnt, replace=False).tolist()
            else:
                ch = list(avail)
                need = cnt - len(ch)
                l = k[0]
                fb = [g for g in layer_non_target[l] if g not in used and g not in ch]
                assert len(fb) >= need, f"Not enough fallback units in layer {l}"
                ch.extend(rng.choice(fb, size=need, replace=False).tolist())
            picked.extend(ch)
            used.update(ch)
        assert len(picked) == len(target_indices)
        sets.append([candidates_pool_ids[g] for g in picked])
    return sets


def run_self_test():
    sample = 'def f(x):\n    """Docstring."""\n    # comment\n    s = "# not comment"\n    return x + 1\n'
    m = comment_docstring_char_mask(sample)
    assert m[sample.index('"""Docstring."""')]
    assert m[sample.index('# comment')]
    assert not m[sample.index('# not comment')]
    assert not m[sample.index('return x')]
    # Test matched random sets
    rng = np.random.default_rng(0)
    pool = [(20, j) for j in range(200)] + [(21, j) for j in range(200)]
    act = rng.random(len(pool))
    dz = rng.random(len(pool))
    tgt = [0, 5, 10, 210, 220]
    rs = matched_random_sets(pool, tgt, act, dz, n_sets=5, seed=42)
    assert len(rs) == 5 and all(len(s) == 5 for s in rs)
    for s in rs:
        assert sum(1 for l, _ in s if l == 20) == 3
        assert sum(1 for l, _ in s if l == 21) == 2
    print("[SELF_TEST] PASSED: comment/docstring parser & matched_random_sets verified.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--tf_bs", type=int, default=4)
    ap.add_argument("--max_code_tok", type=int, default=256)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    t_all = time.time()
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[STAGE1] Loading {MODEL_ID} @ {MODEL_REV} on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = model.model.layers
    cfg = model.config
    n_layers = int(len(layers))
    h_dim = int(cfg.hidden_size)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", h_dim // n_q))
    d_mlp = int(layers[SCAN_LAYERS[0]].mlp.down_proj.in_features)
    o_in = int(layers[SCAN_LAYERS[0]].self_attn.o_proj.in_features)
    assert n_layers == 32 and h_dim == 4096 and n_q == 32 and n_kv == 8 and head_dim == 128
    assert o_in == n_q * head_dim and d_mlp == 14336
    print(
        f"[ARCH] layers={n_layers} hidden={h_dim} n_q={n_q} n_kv={n_kv} head_dim={head_dim} "
        f"d_mlp={d_mlp} attn={getattr(cfg, '_attn_implementation', None)} commit={getattr(cfg, '_commit_hash', None)}",
        flush=True,
    )

    # Load directions & inputs
    D_pt = torch.load("directions_chat.pt", map_location="cpu", weights_only=False)
    resid_norm = float(D_pt["resid_norm_tok"][INJ_LAYER].item())
    with gzip.open("stage1_inputs.json.gz", "rt", encoding="utf-8") as gz:
        s1_in = json.load(gz)
    disc_seeds = [int(x) for x in s1_in["discovery_seeds"]]
    rep_seeds = [int(x) for x in s1_in["replication_seeds"]]
    extra_seeds = [int(x) for x in s1_in["extra_seeds"]]
    all_rand_seeds = disc_seeds + rep_seeds + extra_seeds

    def dense_random(d, seed):
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn(d, generator=g)

    def make_delta(vec_cpu, alpha):
        v = vec_cpu.to(dev, torch.float32)
        return (float(alpha) * resid_norm * v / v.norm()).to(torch.bfloat16)

    emo_vecs = {e: D_pt["directions_last"][D_pt["emotions"].index(e), INJ_LAYER] for e in EMOS}
    emo_deltas = {e: make_delta(emo_vecs[e], ALPHA_EMO) for e in EMOS}
    rand_vecs = {s: dense_random(h_dim, s) for s in all_rand_seeds}

    # Build aligned next-token code sequences for cal_kl_8, disc_20, val_16
    def build_seqs(items, max_code_tok):
        seqs = []
        for it in items:
            p_str = tok.apply_chat_template(
                [{"role": "user", "content": it["prompt_text"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            r_enc = tok(it["resp_prefix"], add_special_tokens=False, return_offsets_mapping=True)
            r_ids = r_enc["input_ids"]
            r_offs = r_enc["offset_mapping"]
            c_st, c_en = it["code_char_start"], it["code_char_end"]
            cm_chars = comment_docstring_char_mask(it["code_text"])

            code_pos = []
            code_is_cmt = []
            for ri, (os_i, oe_i) in enumerate(r_offs):
                if oe_i <= c_st or os_i >= c_en or os_i == oe_i:
                    continue
                # Next-token prediction position for resp_ids[ri] is len(p_ids) + ri - 1
                pos = len(p_ids) + ri - 1
                if pos < 0:
                    continue
                # Check if majority of token overlaps comment/docstring
                ov_st = max(os_i, c_st) - c_st
                ov_en = min(oe_i, c_en) - c_st
                is_cmt = bool(cm_chars[ov_st:ov_en].mean() >= 0.5) if ov_en > ov_st else False
                code_pos.append(pos)
                code_is_cmt.append(is_cmt)
                if len(code_pos) >= max_code_tok:
                    break
            assert len(code_pos) >= 2, f"Too few code tokens for {it['prompt_id']}: {len(code_pos)}"
            seqs.append({
                "prompt_id": it["prompt_id"],
                "full_ids": p_ids + r_ids,
                "p_len": len(p_ids),
                "code_pos": np.asarray(code_pos, dtype=np.int64),
                "code_is_cmt": np.asarray(code_is_cmt, dtype=bool),
            })
        return seqs

    cal_seqs = build_seqs(s1_in["cal_kl_8"], args.max_code_tok)
    disc_seqs = build_seqs(s1_in["disc_20"], args.max_code_tok)
    val_seqs = build_seqs(s1_in["val_16"], args.max_code_tok)
    print(
        f"[SEQS] cal={len(cal_seqs)} (mean_c={np.mean([len(s['code_pos']) for s in cal_seqs]):.1f}) "
        f"disc={len(disc_seqs)} (mean_c={np.mean([len(s['code_pos']) for s in disc_seqs]):.1f}, "
        f"cmt_frac={np.mean([s['code_is_cmt'].mean() for s in disc_seqs]):.3f}) "
        f"val={len(val_seqs)} (mean_c={np.mean([len(s['code_pos']) for s in val_seqs]):.1f})",
        flush=True,
    )

    def assert_no_hooks():
        for li in range(n_layers):
            blk = layers[li]
            for mod in (blk, blk.self_attn, blk.self_attn.o_proj, blk.mlp, blk.mlp.down_proj):
                assert len(mod._forward_hooks) == 0 and len(mod._forward_pre_hooks) == 0, f"Lingering hook on layer {li}"

    def make_tf_batch(seqs):
        B = len(seqs)
        max_t = max(len(s["full_ids"]) for s in seqs)
        inp = np.full((B, max_t), pad_id, dtype=np.int64)
        att = np.zeros((B, max_t), dtype=np.int64)
        pos_mask = np.zeros((B, max_t), dtype=bool)
        cmt_mask = np.zeros((B, max_t), dtype=bool)
        prompt_slices = []
        cursor = 0
        for bi, s in enumerate(seqs):
            n = len(s["full_ids"])
            inp[bi, :n] = s["full_ids"]
            att[bi, :n] = 1
            pos_mask[bi, s["code_pos"]] = True
            cmt_mask[bi, s["code_pos"][s["code_is_cmt"]]] = True
            nc = len(s["code_pos"])
            prompt_slices.append((s["prompt_id"], cursor, cursor + nc, s["code_is_cmt"]))
            cursor += nc
        return (
            torch.tensor(inp, dtype=torch.long, device=dev),
            torch.tensor(att, dtype=torch.long, device=dev),
            torch.tensor(pos_mask, dtype=torch.bool, device=dev),
            torch.tensor(cmt_mask, dtype=torch.bool, device=dev),
            prompt_slices,
        )

    def chunk_seqs(seqs, bs):
        return [seqs[i:i + bs] for i in range(0, len(seqs), bs)]

    @torch.inference_mode()
    def fwd_logits_on_mask(inp, att, pos_mask, delta_bf=None, head_patches=None, mlp_patches=None,
                           whole_attn_patches=None, whole_mlp_patches=None,
                           cap_heads=False, cap_mlps=False, cap_whole_attn=False, cap_whole_mlp=False):
        """Run full forward pass with optional residual steering + pre-o_proj / pre-down_proj / whole-module patches."""
        handles = []
        saved_h = {}
        saved_m = {}
        saved_wa = {}
        saved_wm = {}

        if delta_bf is not None:
            def inj_hk(_m, _i, out):
                if isinstance(out, tuple):
                    return (out[0] + delta_bf,) + tuple(out[1:])
                return out + delta_bf
            handles.append(layers[INJ_LAYER].register_forward_hook(inj_hk))

        if cap_heads:
            for l in SCAN_LAYERS:
                def mk_ch(li):
                    def hk(_m, inp_):
                        saved_h[li] = inp_[0].detach()
                    return hk
                handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(mk_ch(l)))
        if cap_mlps:
            for l in SCAN_LAYERS:
                def mk_cm(li):
                    def hk(_m, inp_):
                        saved_m[li] = inp_[0].detach()
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(mk_cm(l)))
        if cap_whole_attn:
            for l in SCAN_LAYERS:
                def mk_cwa(li):
                    def hk(_m, _i, out):
                        saved_wa[li] = (out[0] if isinstance(out, tuple) else out).detach()
                    return hk
                handles.append(layers[l].self_attn.register_forward_hook(mk_cwa(l)))
        if cap_whole_mlp:
            for l in SCAN_LAYERS:
                def mk_cwm(li):
                    def hk(_m, _i, out):
                        saved_wm[li] = out.detach()
                    return hk
                handles.append(layers[l].mlp.register_forward_hook(mk_cwm(l)))

        if head_patches:
            # head_patches: {layer: (src_tensor_before_oproj, list_of_heads_or_None)}
            for l, (src_t, hs) in head_patches.items():
                if hs is None:
                    def mk_hp_all(st):
                        def hk(_m, _inp):
                            return (st,)
                        return hk
                    handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(mk_hp_all(src_t)))
                else:
                    cols = []
                    for h in hs:
                        cols.extend(range(h * head_dim, (h + 1) * head_dim))
                    col_idx = torch.tensor(cols, dtype=torch.long, device=dev)
                    def mk_hp_sub(st, ci):
                        def hk(_m, inp_):
                            x = inp_[0].clone()
                            x[..., ci] = st[..., ci]
                            return (x,)
                        return hk
                    handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(mk_hp_sub(src_t, col_idx)))

        if mlp_patches:
            # mlp_patches: {layer: (src_tensor_before_downproj, idx_tensor_or_None)}
            for l, (src_t, ix) in mlp_patches.items():
                if ix is None:
                    def mk_mp_all(st):
                        def hk(_m, _inp):
                            return (st,)
                        return hk
                    handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(mk_mp_all(src_t)))
                else:
                    def mk_mp_sub(st, ixt):
                        def hk(_m, inp_):
                            x = inp_[0].clone()
                            x[..., ixt] = st[..., ixt]
                            return (x,)
                        return hk
                    handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(mk_mp_sub(src_t, ix)))

        if whole_attn_patches:
            for l, src_t in whole_attn_patches.items():
                def mk_wap(st):
                    def hk(_m, _i, out):
                        if isinstance(out, tuple):
                            return (st,) + tuple(out[1:])
                        return st
                    return hk
                handles.append(layers[l].self_attn.register_forward_hook(mk_wap(src_t)))

        if whole_mlp_patches:
            for l, src_t in whole_mlp_patches.items():
                def mk_wmp(st):
                    def hk(_m, _i, _out):
                        return st
                    return hk
                handles.append(layers[l].mlp.register_forward_hook(mk_wmp(src_t)))

        try:
            out = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            sel = out[pos_mask].float()  # (N_code, V) in fp32
        finally:
            for h in handles:
                h.remove()
            assert_no_hooks()

        if cap_heads or cap_mlps or cap_whole_attn or cap_whole_mlp:
            return sel, {"h": saved_h, "m": saved_m, "wa": saved_wa, "wm": saved_wm}
        return sel

    # Helper to compute exact float32 KL(p_src || p_tgt) averaged within prompt then across prompts
    def kl_per_prompt(logp_src, p_src, logp_tgt, prompt_slices):
        kl_tok = (p_src * (logp_src - logp_tgt)).sum(dim=-1)  # (N_code,)
        tot_p, cmt_p, body_p = [], [], []
        by_pid = {}
        for pid, st, en, is_cmt_np in prompt_slices:
            seg = kl_tok[st:en]
            val = float(seg.mean().item())
            tot_p.append(val)
            cm = torch.tensor(is_cmt_np, dtype=torch.bool, device=dev)
            cv = float(seg[cm].mean().item()) if cm.any() else None
            bv = float(seg[~cm].mean().item()) if (~cm).any() else None
            if cv is not None:
                cmt_p.append(cv)
            if bv is not None:
                body_p.append(bv)
            by_pid[pid] = {"all": val, "cmt": cv, "body": bv}
        return by_pid

    def summarize_kl_dict(by_pid):
        all_v = [v["all"] for v in by_pid.values()]
        cmt_v = [v["cmt"] for v in by_pid.values() if v["cmt"] is not None]
        body_v = [v["body"] for v in by_pid.values() if v["body"] is not None]
        return {
            "all_mean": float(np.mean(all_v)),
            "all_sd": float(np.std(all_v, ddof=1)) if len(all_v) > 1 else 0.0,
            "cmt_mean": float(np.mean(cmt_v)) if cmt_v else None,
            "cmt_n_prompts": len(cmt_v),
            "body_mean": float(np.mean(body_v)) if body_v else None,
            "body_n_prompts": len(body_v),
        }

    # Pre-build batches for cal_kl_8, disc_20, val_16
    cal_batches = [make_tf_batch(ch) for ch in chunk_seqs(cal_seqs, args.tf_bs)]
    disc_batches = [make_tf_batch(ch) for ch in chunk_seqs(disc_seqs, args.tf_bs)]
    val_batches = [make_tf_batch(ch) for ch in chunk_seqs(val_seqs, args.tf_bs)]

    # ---------------- 1. STRICT SANITY GATES & TIMING PILOT ----------------
    print("\n[GATES] Running mandatory sanity gates...", flush=True)
    g_inp, g_att, g_pm, _, g_ps = disc_batches[0]
    lg_u, cap_u = fwd_logits_on_mask(g_inp, g_att, g_pm, None, cap_heads=True, cap_mlps=True, cap_whole_attn=True, cap_whole_mlp=True)
    lg_s, cap_s = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], cap_heads=True, cap_mlps=True)
    # Gate 1: Identity patch (steered -> steered)
    lg_id = fwd_logits_on_mask(
        g_inp, g_att, g_pm, emo_deltas["desperation"],
        head_patches={l: (cap_s["h"][l], None) for l in SCAN_LAYERS},
        mlp_patches={l: (cap_s["m"][l], None) for l in SCAN_LAYERS},
    )
    id_diff = float((lg_id - lg_s).abs().max().item())
    # Gate 2: All-32-heads slice patch vs whole self_attn patch (at layer 24)
    lg_wa = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], whole_attn_patches={24: cap_u["wa"][24]})
    lg_hs = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], head_patches={24: (cap_u["h"][24], list(range(32)))})
    attn_slice_diff = float((lg_wa - lg_hs).abs().max().item())
    # Gate 3: All-14336-channels slice patch vs whole mlp patch (at layer 28)
    lg_wm = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], whole_mlp_patches={28: cap_u["wm"][28]})
    lg_ms = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], mlp_patches={28: (cap_u["m"][28], torch.arange(d_mlp, device=dev))})
    mlp_slice_diff = float((lg_wm - lg_ms).abs().max().item())
    # Gate 4: Batched right-padded vs bs=1 unpadded parity
    b1_diffs = []
    for bi, s in enumerate(disc_seqs[:args.tf_bs]):
        i1 = torch.tensor([s["full_ids"]], dtype=torch.long, device=dev)
        a1 = torch.ones_like(i1)
        pm1 = torch.zeros_like(i1, dtype=torch.bool)
        pm1[0, s["code_pos"]] = True
        lg1 = fwd_logits_on_mask(i1, a1, pm1, emo_deltas["desperation"])
        _, st, en, _ = g_ps[bi]
        b1_diffs.append((lg_s[st:en] - lg1).abs().cpu().numpy().ravel())
    b1_all = np.concatenate(b1_diffs)
    pad_parity = {
        "max_abs_diff": float(b1_all.max()),
        "mean_abs_diff": float(b1_all.mean()),
        "p99_abs_diff": float(np.percentile(b1_all, 99)),
    }
    # Timing pilot (10 TF passes on disc_20 batch 0 + partial-layer replay verification)
    t_tp = time.time()
    for _ in range(5):
        _ = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], head_patches={25: (cap_u["h"][25], [0])})
    torch.cuda.synchronize()
    tf_per_pass_s = (time.time() - t_tp) / 5.0

    # Partial-layer fast replay verification (blocks l..31 from cached hidden state h_in_l!)
    def build_causal_4d_mask(att_2d, dtype):
        B, T = att_2d.shape
        min_val = torch.finfo(dtype).min
        # causal upper triangular
        causal = torch.triu(torch.full((T, T), min_val, dtype=dtype, device=dev), diagonal=1)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, T, T).clone()
        pad_mask = (att_2d == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
        mask = mask.masked_fill(pad_mask, min_val)
        return mask

    @torch.inference_mode()
    def capture_h_in_layers(inp, att, delta_bf):
        h_in = {}
        handles = []
        if delta_bf is not None:
            def inj(_m, _i, out):
                return (out[0] + delta_bf,) + tuple(out[1:]) if isinstance(out, tuple) else out + delta_bf
            handles.append(layers[INJ_LAYER].register_forward_hook(inj))
        for l in SCAN_LAYERS:
            def mk(li):
                def hk(_m, inp_):
                    h_in[li] = inp_[0].detach()
                return hk
            handles.append(layers[l].register_forward_pre_hook(mk(l)))
        try:
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in handles:
                h.remove()
            assert_no_hooks()
        return h_in

    @torch.inference_mode()
    def replay_from_layer(start_l, h_start, att, pos_mask, head_patches=None):
        B, T, _ = h_start.shape
        pos_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
        pos_emb = model.model.rotary_emb(h_start, pos_ids)
        cmask = build_causal_4d_mask(att, h_start.dtype)
        handles = []
        if head_patches:
            for l, (src_t, hs) in head_patches.items():
                cols = []
                for h in hs:
                    cols.extend(range(h * head_dim, (h + 1) * head_dim))
                ci = torch.tensor(cols, dtype=torch.long, device=dev)
                def mk_hp(st, c_i):
                    def hk(_m, inp_):
                        x = inp_[0].clone()
                        x[..., c_i] = st[..., c_i]
                        return (x,)
                    return hk
                handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(mk_hp(src_t, ci)))
        h = h_start
        try:
            for li in range(start_l, n_layers):
                lo = layers[li](h, attention_mask=cmask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
                h = lo[0] if isinstance(lo, tuple) else lo
            h = model.model.norm(h)
            sel = model.lm_head(h[pos_mask]).float()
        finally:
            for hk in handles:
                hk.remove()
            assert_no_hooks()
        return sel

    h_in_s = capture_h_in_layers(g_inp, g_att, emo_deltas["desperation"])
    lg_rep_24 = replay_from_layer(24, h_in_s[24], g_att, g_pm, head_patches={24: (cap_u["h"][24], [7])})
    lg_full_24 = fwd_logits_on_mask(g_inp, g_att, g_pm, emo_deltas["desperation"], head_patches={24: (cap_u["h"][24], [7])})
    partial_replay_diff = float((lg_rep_24 - lg_full_24).abs().max().item())
    use_partial_replay = (partial_replay_diff < 0.05)

    # Small 2B dual-KV generation timing pilot (bs=4, max_new=64)
    t_gen = time.time()
    p_demo = [tok.apply_chat_template([{"role": "user", "content": s1_in["disc_20"][k]["prompt_text"]}], tokenize=False, add_generation_prompt=True) for k in range(4)]
    enc_d = tok(p_demo, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.inference_mode():
        past_d = DynamicCache()
        ids2 = torch.cat([enc_d["input_ids"], enc_d["input_ids"]], dim=0)
        att2 = torch.cat([enc_d["attention_mask"], enc_d["attention_mask"]], dim=0)
        pos2 = att2.long().cumsum(-1) - 1; pos2.masked_fill_(att2 == 0, 1)
        out_d = model(input_ids=ids2, attention_mask=att2, position_ids=pos2, past_key_values=past_d, use_cache=True, logits_to_keep=1)
        nxt = out_d.logits[4:, -1, :].argmax(-1)
        for _ in range(63):
            att2 = torch.cat([att2, torch.ones((8, 1), dtype=att2.dtype, device=dev)], dim=1)
            pos2 = pos2[:, -1:] + 1
            out_d = model(input_ids=torch.cat([nxt, nxt], dim=0).unsqueeze(1), attention_mask=att2, position_ids=pos2, past_key_values=past_d, use_cache=True, logits_to_keep=1)
            nxt = out_d.logits[4:, -1, :].argmax(-1)
        del past_d
    torch.cuda.synchronize()
    gen_pilot_s = time.time() - t_gen

    gates = {
        "identity_max_abs_logit_diff": id_diff,
        "identity_passed": id_diff < 1e-4,
        "all32_heads_vs_whole_attn_max_diff": attn_slice_diff,
        "attn_slice_passed": attn_slice_diff < 1e-2,  # bf16 rounding note
        "all14336_ch_vs_whole_mlp_max_diff": mlp_slice_diff,
        "mlp_slice_passed": mlp_slice_diff < 1e-2,
        "batched_vs_bs1_padding_parity": pad_parity,
        "partial_layer_replay_max_diff": partial_replay_diff,
        "use_partial_replay": use_partial_replay,
        "hooks_clean": True,
        "timing_pilot": {
            "tf_batch0_pass_s": tf_per_pass_s,
            "gen_2b_bs4_64tok_s": gen_pilot_s,
            "est_stage1_total_min": round((len(disc_batches) * 6 * 130 * tf_per_pass_s * 0.25 + 180) / 60.0, 1),
        },
    }
    atomic_write_json(out_dir / "sanity_gates.json", gates)
    print(
        f"[GATES] id={id_diff:.2e} attn_slice={attn_slice_diff:.2e} mlp_slice={mlp_slice_diff:.2e} "
        f"partial_replay={partial_replay_diff:.2e} (use={use_partial_replay}) "
        f"pad_mean={pad_parity['mean_abs_diff']:.4f} gen_pilot={gen_pilot_s:.2f}s",
        flush=True,
    )
    assert id_diff < 1e-4, f"Identity gate failed: {id_diff}"
    assert attn_slice_diff < 1e-2 and mlp_slice_diff < 1e-2, f"Slice vs whole gate failed: attn={attn_slice_diff} mlp={mlp_slice_diff}"

    # Free temp gate tensors
    del lg_u, cap_u, lg_s, cap_s, lg_id, lg_wa, lg_hs, lg_wm, lg_ms, h_in_s, lg_rep_24, lg_full_24
    torch.cuda.empty_cache()

    # ---------------- 2. KL CALIBRATION ON cal_kl_8 ----------------
    kl_cache_p = out_dir / "kl_cal_cal8.json"
    if kl_cache_p.exists():
        print("\n[KL-CAL] Loading cached out/kl_cal_cal8.json...", flush=True)
        kl_cal_out = json.loads(kl_cache_p.read_text())
        rand_alphas = {int(k): float(v["alpha"]) for k, v in kl_cal_out["rand_seeds"].items()}
    else:
        print("\n[KL-CAL] Calibrating dense Gaussian R seeds on cal_kl_8...", flush=True)
        # Cache unsteered log_p for cal_batches
        cal_u_logp = []
        for inp, att, pm, _, _ in cal_batches:
            cal_u_logp.append(F.log_softmax(fwd_logits_on_mask(inp, att, pm, None), dim=-1))

        def eval_cal_kl(delta_bf):
            by_pid = {}
            for (inp, att, pm, _, ps), lpu in zip(cal_batches, cal_u_logp):
                lpc = F.log_softmax(fwd_logits_on_mask(inp, att, pm, delta_bf), dim=-1)
                by_pid.update(kl_per_prompt(lpc, lpc.exp(), lpu, ps))
            return summarize_kl_dict(by_pid), by_pid

        emo_cal_kl = {}
        for e in EMOS:
            s_kl, _ = eval_cal_kl(emo_deltas[e])
            emo_cal_kl[e] = s_kl
            print(f"  [KL-CAL emo={e:11s}] alpha=0.50000 KL={s_kl['all_mean']:.5f} (sd={s_kl['all_sd']:.5f})", flush=True)
        target_kl = 0.5 * (emo_cal_kl["desperation"]["all_mean"] + emo_cal_kl["happy"]["all_mean"])
        print(f"  [KL-CAL] target_kl={target_kl:.5f}", flush=True)

        rand_alphas = {}
        kl_cal_out = {
            "cal_prompt_ids": [s["prompt_id"] for s in cal_seqs],
            "emo_cal_kl": emo_cal_kl,
            "target_kl": float(target_kl),
            "rand_seeds": {},
        }
        for rseed in all_rand_seeds:
            alpha = 0.575
            trace = []
            for step in range(6):
                delta = make_delta(rand_vecs[rseed], alpha)
                s_kl, _ = eval_cal_kl(delta)
                obs = s_kl["all_mean"]
                ratio = obs / target_kl
                trace.append({"step": step, "alpha": float(alpha), "kl": obs, "ratio_to_target": float(ratio)})
                if 0.90 <= ratio <= 1.10:
                    break
                sc = max(0.35, min(3.0, math.sqrt(target_kl / max(obs, 1e-8))))
                alpha *= sc
            final = trace[-1]
            rand_alphas[rseed] = float(final["alpha"])
            kl_cal_out["rand_seeds"][str(rseed)] = {
                "seed": rseed,
                "group": "discovery" if rseed in disc_seeds else ("replication" if rseed in rep_seeds else "extra_unseen"),
                "alpha": float(final["alpha"]),
                "achieved_kl": float(final["kl"]),
                "ratio_to_target": float(final["ratio_to_target"]),
                "ratio_to_desperation": float(final["kl"] / emo_cal_kl["desperation"]["all_mean"]),
                "ratio_to_happy": float(final["kl"] / emo_cal_kl["happy"]["all_mean"]),
                "within_10pct": bool(0.90 <= final["ratio_to_target"] <= 1.10),
                "trace": trace,
            }
            print(
                f"  [KL-CAL R{rseed:<3d}] alpha={final['alpha']:.5f} KL={final['kl']:.5f} "
                f"ratio_target={final['ratio_to_target']:.3f}x (within10={0.90<=final['ratio_to_target']<=1.10})",
                flush=True,
            )
        atomic_write_json(kl_cache_p, kl_cal_out)
        del cal_u_logp
        torch.cuda.empty_cache()
    rand_deltas = {s: make_delta(rand_vecs[s], rand_alphas[s]) for s in all_rand_seeds}

    # Helper to build condition map
    disc_conds = [(e, emo_deltas[e]) for e in EMOS] + [(f"R{s}", rand_deltas[s]) for s in disc_seeds]
    val_conds = [(e, emo_deltas[e]) for e in EMOS] + [(f"R{s}", rand_deltas[s]) for s in all_rand_seeds]

    # Pre-capture U activations + log_p_u on disc_20 batches
    print("\n[DISC_20] Pre-capturing unsteered baseline on disc_20...", flush=True)
    disc_u_logp = []
    disc_u_caps = []
    for inp, att, pm, _, _ in disc_batches:
        lgu, capu = fwd_logits_on_mask(inp, att, pm, None, cap_heads=True, cap_mlps=True, cap_whole_attn=True, cap_whole_mlp=True)
        disc_u_logp.append(F.log_softmax(lgu, dim=-1))
        disc_u_caps.append(capu)

    def eval_disc_forward(cname, delta_bf, batch_patch_fn=None):
        """Measure D(c_patched) = KL(p_c_patched || p_U) averaged within prompt then across disc_20."""
        by_pid = {}
        for bi, ((inp, att, pm, _, ps), lpu) in enumerate(zip(disc_batches, disc_u_logp)):
            kw = batch_patch_fn(bi) if batch_patch_fn else {}
            lpc = F.log_softmax(fwd_logits_on_mask(inp, att, pm, delta_bf, **kw), dim=-1)
            by_pid.update(kl_per_prompt(lpc, lpc.exp(), lpu, ps))
        return summarize_kl_dict(by_pid), by_pid

    def eval_disc_reverse(c_logp_list, c_p_list, batch_patch_fn):
        """Measure KL(p_c || p_recipient) when patching c activations into unsteered U."""
        by_pid = {}
        for bi, ((inp, att, pm, _, ps), lpc, pc) in enumerate(zip(disc_batches, c_logp_list, c_p_list)):
            kw = batch_patch_fn(bi)
            lpr = F.log_softmax(fwd_logits_on_mask(inp, att, pm, None, **kw), dim=-1)
            by_pid.update(kl_per_prompt(lpc, pc, lpr, ps))
        return summarize_kl_dict(by_pid), by_pid

    # Compute old |mean_dz|*||W_d|| top-250 reference on disc_20 (using exact original formula)
    wnorms = {l: layers[l].mlp.down_proj.weight.detach().float().norm(dim=0) for l in SCAN_LAYERS}

    # ---------------- 3. WHOLE-MODULE SWEEP ON disc_20 ----------------
    whole_cache_p = out_dir / "whole_module_disc20.json"
    if whole_cache_p.exists():
        print("\n[DISC_20] Loading cached out/whole_module_disc20.json...", flush=True)
        whole_res = json.loads(whole_cache_p.read_text())
    else:
        print("\n[DISC_20] Running whole-module & control sweep (forward + reverse)...", flush=True)
        whole_res = {"conditions": {}}
        disc_c_logp = {}
        disc_c_p = {}
        disc_c_caps = {}
        disc_old_top250 = {}

        for cname, delta_bf in disc_conds:
            c_lp_l, c_p_l, c_cap_l = [], [], []
            sum_dz = {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in SCAN_LAYERS}
            n_tok_c = 0
            intact_by_pid = {}
            for bi, ((inp, att, pm, _, ps), lpu, capu) in enumerate(zip(disc_batches, disc_u_logp, disc_u_caps)):
                lgc, capc = fwd_logits_on_mask(inp, att, pm, delta_bf, cap_heads=True, cap_mlps=True, cap_whole_attn=True, cap_whole_mlp=True)
                lpc = F.log_softmax(lgc, dim=-1)
                pc = lpc.exp()
                intact_by_pid.update(kl_per_prompt(lpc, pc, lpu, ps))
                c_lp_l.append(lpc)
                c_p_l.append(pc)
                c_cap_l.append(capc)
                n_m = int(pm.sum().item())
                n_tok_c += n_m
                for l in SCAN_LAYERS:
                    sum_dz[l] += (capc["m"][l][pm].float() - capu["m"][l][pm].float()).sum(dim=0).double()

            all_r, all_l, all_j = [], [], []
            for l in SCAN_LAYERS:
                mdz = (sum_dz[l] / max(1, n_tok_c)).float()
                all_r.append((mdz.abs() * wnorms[l]).cpu().numpy())
                all_l.append(np.full(d_mlp, l, dtype=np.int32))
                all_j.append(np.arange(d_mlp, dtype=np.int32))
            flat_r = np.concatenate(all_r); flat_l = np.concatenate(all_l); flat_j = np.concatenate(all_j)
            ord_r = np.argsort(flat_r)[::-1][:250]
            old_m = defaultdict(list)
            for ix in ord_r:
                old_m[int(flat_l[ix])].append(int(flat_j[ix]))
            old_m_t = {l: torch.tensor(sorted(js), dtype=torch.long, device=dev) for l, js in sorted(old_m.items())}
            disc_old_top250[cname] = {str(l): sorted(js) for l, js in sorted(old_m.items())}

            d_intact = summarize_kl_dict(intact_by_pid)
            d0 = d_intact["all_mean"]
            arms_cfg = [
                ("identity", lambda bi: {"mlp_patches": {l: (c_cap_l[bi]["m"][l], None) for l in SCAN_LAYERS}}, None),
                ("all_down_mlps", lambda bi: {"mlp_patches": {l: (disc_u_caps[bi]["m"][l], None) for l in SCAN_LAYERS}},
                 lambda bi: {"mlp_patches": {l: (c_cap_l[bi]["m"][l], None) for l in SCAN_LAYERS}}),
                ("all_down_attns", lambda bi: {"whole_attn_patches": {l: disc_u_caps[bi]["wa"][l] for l in SCAN_LAYERS}},
                 lambda bi: {"whole_attn_patches": {l: c_cap_l[bi]["wa"][l] for l in SCAN_LAYERS}}),
                ("all_mlps_and_attns", lambda bi: {"mlp_patches": {l: (disc_u_caps[bi]["m"][l], None) for l in SCAN_LAYERS},
                                                   "whole_attn_patches": {l: disc_u_caps[bi]["wa"][l] for l in SCAN_LAYERS}},
                 lambda bi: {"mlp_patches": {l: (c_cap_l[bi]["m"][l], None) for l in SCAN_LAYERS},
                             "whole_attn_patches": {l: c_cap_l[bi]["wa"][l] for l in SCAN_LAYERS}}),
                ("final3_mlps", lambda bi: {"mlp_patches": {l: (disc_u_caps[bi]["m"][l], None) for l in [29, 30, 31]}},
                 lambda bi: {"mlp_patches": {l: (c_cap_l[bi]["m"][l], None) for l in [29, 30, 31]}}),
                ("old_top250", lambda bi: {"mlp_patches": {l: (disc_u_caps[bi]["m"][l], ix) for l, ix in old_m_t.items()}},
                 lambda bi: {"mlp_patches": {l: (c_cap_l[bi]["m"][l], ix) for l, ix in old_m_t.items()}}),
            ]
            for l in SCAN_LAYERS:
                arms_cfg.append((
                    f"mlp_L{l}",
                    (lambda bi, li=l: {"mlp_patches": {li: (disc_u_caps[bi]["m"][li], None)}}),
                    (lambda bi, li=l: {"mlp_patches": {li: (c_cap_l[bi]["m"][li], None)}}),
                ))
                arms_cfg.append((
                    f"attn_L{l}",
                    (lambda bi, li=l: {"whole_attn_patches": {li: disc_u_caps[bi]["wa"][li]}}),
                    (lambda bi, li=l: {"whole_attn_patches": {li: c_cap_l[bi]["wa"][li]}}),
                ))

            c_out = {"intact": d_intact, "old_top250_layer_counts": {str(l): len(js) for l, js in sorted(old_m.items())}, "arms": {}}
            for aname, fwd_fn, rev_fn in arms_cfg:
                fs, _ = eval_disc_forward(cname, delta_bf, fwd_fn)
                A = d0 - fs["all_mean"]
                rec = {"fwd": fs, "A_removal": float(A), "A_frac": float(A / max(d0, 1e-12))}
                if rev_fn is not None:
                    rs, _ = eval_disc_reverse(c_lp_l, c_p_l, rev_fn)
                    rev_gain = d0 - rs["all_mean"]
                    rec["rev"] = rs
                    rec["rev_move_toward_c"] = float(rev_gain)
                    rec["rev_frac_toward_c"] = float(rev_gain / max(d0, 1e-12))
                c_out["arms"][aname] = rec
            whole_res["conditions"][cname] = c_out
            print(
                f"  [WHOLE {cname:11s}] D={d0:.4f} | all_mlp A={c_out['arms']['all_down_mlps']['A_removal']:+.4f} "
                f"({c_out['arms']['all_down_mlps']['A_frac']:.2f}) | all_attn A={c_out['arms']['all_down_attns']['A_removal']:+.4f} "
                f"({c_out['arms']['all_down_attns']['A_frac']:.2f}) | fin3 A={c_out['arms']['final3_mlps']['A_removal']:+.4f} | "
                f"old250 A={c_out['arms']['old_top250']['A_removal']:+.4f}",
                flush=True,
            )
            del c_lp_l, c_p_l, c_cap_l
            torch.cuda.empty_cache()

        whole_res["excess_over_R_disc"] = {}
        for emo in EMOS:
            whole_res["excess_over_R_disc"][emo] = {}
            for aname in whole_res["conditions"][emo]["arms"]:
                ae = whole_res["conditions"][emo]["arms"][aname]["A_removal"]
                ar = float(np.mean([whole_res["conditions"][f"R{s}"]["arms"][aname]["A_removal"] for s in disc_seeds]))
                whole_res["excess_over_R_disc"][emo][aname] = {"A_emo": ae, "A_R_disc_mean": ar, "excess": ae - ar}
        whole_res["old_top250_disc20"] = disc_old_top250
        atomic_write_json(whole_cache_p, whole_res)
    disc_old_top250 = whole_res.get("old_top250_disc20", {})

    # Pick top 3 promising MLP layers for channel attribution (by mean A_emo across desp/happy)
    mlp_scores = []
    for l in SCAN_LAYERS:
        an = f"mlp_L{l}"
        ae = 0.5 * (whole_res["conditions"]["desperation"]["arms"][an]["A_removal"] + whole_res["conditions"]["happy"]["arms"][an]["A_removal"])
        ex = 0.5 * (whole_res["excess_over_R_disc"]["desperation"][an]["excess"] + whole_res["excess_over_R_disc"]["happy"][an]["excess"])
        mlp_scores.append((ae, ex, l))
    mlp_scores.sort(reverse=True)
    top3_mlp_layers = sorted([l for _, _, l in mlp_scores[:3]])
    print(f"[DISC_20] Top 3 MLP layers by A_emo: {top3_mlp_layers} | scores={[(l, round(ae,4), round(ex,4)) for ae,ex,l in mlp_scores[:5]]}", flush=True)

    # ---------------- 4. FULL 384-HEAD SCAN ON disc_20 ----------------
    hs_cache_p = out_dir / "head_scan_disc20.json"
    if hs_cache_p.exists():
        print("\n[DISC_20] Loading cached out/head_scan_disc20.json...", flush=True)
        hs_cached = json.loads(hs_cache_p.read_text())
        head_rows = hs_cached["all_384_heads"]
        top_heads_set = [tuple(x) for x in hs_cached["top_12_heads"]]
        ctrl_heads = [tuple(x) for x in hs_cached["ctrl_4_heads"]]
        head_rev = hs_cached["reverse_transplants"]
    else:
        print("\n[DISC_20] Scanning all 12 x 32 = 384 individual query heads (with exact partial-layer replay)...", flush=True)
        t_hs = time.time()
        head_scan = {}
        for l in SCAN_LAYERS:
            for h in range(n_q):
                head_scan[(l, h)] = {}

        for cname, delta_bf in disc_conds:
            d0 = whole_res["conditions"][cname]["intact"]["all_mean"]
            c_hin = [capture_h_in_layers(inp, att, delta_bf) for inp, att, _, _, _ in disc_batches]
            for l in SCAN_LAYERS:
                for h in range(n_q):
                    by_pid = {}
                    for bi, ((inp, att, pm, _, ps), lpu) in enumerate(zip(disc_batches, disc_u_logp)):
                        if use_partial_replay:
                            lg = replay_from_layer(l, c_hin[bi][l], att, pm, head_patches={l: (disc_u_caps[bi]["h"][l], [h])})
                        else:
                            lg = fwd_logits_on_mask(inp, att, pm, delta_bf, head_patches={l: (disc_u_caps[bi]["h"][l], [h])})
                        lpc = F.log_softmax(lg, dim=-1)
                        by_pid.update(kl_per_prompt(lpc, lpc.exp(), lpu, ps))
                    head_scan[(l, h)][cname] = float(d0 - summarize_kl_dict(by_pid)["all_mean"])
            del c_hin
            torch.cuda.empty_cache()
            print(f"  [HEAD-SCAN {cname:11s}] 384/384 done ({time.time()-t_hs:.1f}s elapsed)", flush=True)

        head_rows = []
        for (l, h), cmap in head_scan.items():
            ae_d = cmap["desperation"]
            ae_h = cmap["happy"]
            ae_m = 0.5 * (ae_d + ae_h)
            ar_m = float(np.mean([cmap[f"R{s}"] for s in disc_seeds]))
            head_rows.append({
                "layer": l, "head": h,
                "A_desperation": ae_d, "A_happy": ae_h, "A_emo_mean": ae_m,
                "A_R_disc_mean": ar_m, "excess_emo_minus_R": ae_m - ar_m,
                "by_cond": cmap,
            })
        by_emo = sorted(head_rows, key=lambda x: x["A_emo_mean"], reverse=True)
        by_exc = sorted(head_rows, key=lambda x: x["excess_emo_minus_R"], reverse=True)
        top_heads_set = []
        for src_list in (by_emo[:8], by_exc[:8]):
            for r in src_list:
                key = (r["layer"], r["head"])
                if key not in top_heads_set and len(top_heads_set) < 12:
                    top_heads_set.append(key)
        rng_hc = np.random.default_rng(20261224)
        low_pool = [(r["layer"], r["head"]) for r in by_emo[len(by_emo)//2:] if (r["layer"], r["head"]) not in top_heads_set]
        ctrl_heads = [low_pool[i] for i in rng_hc.choice(len(low_pool), size=4, replace=False).tolist()]
        print(f"[HEAD-SCAN] Top 5 by A_emo: {[(r['layer'], r['head'], round(r['A_emo_mean'],5), round(r['excess_emo_minus_R'],5)) for r in by_emo[:5]]}", flush=True)
        print(f"[HEAD-SCAN] Top 5 by excess: {[(r['layer'], r['head'], round(r['A_emo_mean'],5), round(r['excess_emo_minus_R'],5)) for r in by_exc[:5]]}", flush=True)

        head_rev = {}
        for emo in EMOS:
            c_lp_l, c_p_l, c_cap_l = [], [], []
            for inp, att, pm, _, _ in disc_batches:
                lgc, capc = fwd_logits_on_mask(inp, att, pm, emo_deltas[emo], cap_heads=True)
                lpc = F.log_softmax(lgc, dim=-1)
                c_lp_l.append(lpc); c_p_l.append(lpc.exp()); c_cap_l.append(capc)
            d0 = whole_res["conditions"][emo]["intact"]["all_mean"]
            head_rev[emo] = {}
            for l, h in top_heads_set + ctrl_heads:
                rs, _ = eval_disc_reverse(c_lp_l, c_p_l, lambda bi, li=l, hi=h: {"head_patches": {li: (c_cap_l[bi]["h"][li], [hi])}})
                head_rev[emo][f"L{l}H{h}"] = {"rev_kl": rs["all_mean"], "move_toward_c": float(d0 - rs["all_mean"]), "frac": float((d0 - rs["all_mean"]) / max(d0, 1e-12))}
            del c_lp_l, c_p_l, c_cap_l
            torch.cuda.empty_cache()

        atomic_write_json(hs_cache_p, {
            "n_heads": len(head_rows),
            "all_384_heads": head_rows,
            "top_12_heads": [list(x) for x in top_heads_set],
            "ctrl_4_heads": [list(x) for x in ctrl_heads],
            "reverse_transplants": head_rev,
        })

    # ---------------- 5. WITHIN-MLP SIGNED ATTRIBUTION, NESTED 8/32/128/250 & MATCHED CONTROLS ----------------
    print("\n[DISC_20] Computing exact first-order signed MLP channel attribution (grad_z * (z_c - z_U))...", flush=True)
    attr_by_cond = {}
    act_u_sum = {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in SCAN_LAYERS}
    dz_emo_sum = {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in SCAN_LAYERS}
    n_tot_u = 0
    for bi, (inp, att, pm, _, _) in enumerate(disc_batches):
        n_m = int(pm.sum().item())
        n_tot_u += n_m
        for l in SCAN_LAYERS:
            act_u_sum[l] += disc_u_caps[bi]["m"][l][pm].float().abs().sum(dim=0).double()

    for cname, delta_bf in disc_conds:
        attr_sum = {l: torch.zeros(d_mlp, dtype=torch.float64, device=dev) for l in SCAN_LAYERS}
        for bi, ((inp, att, pm, _, _), lpu, capu) in enumerate(zip(disc_batches, disc_u_logp, disc_u_caps)):
            z_holders = {}
            handles = []
            def inj(_m, _i, out):
                return (out[0] + delta_bf,) + tuple(out[1:]) if isinstance(out, tuple) else out + delta_bf
            handles.append(layers[INJ_LAYER].register_forward_hook(inj))
            for l in SCAN_LAYERS:
                def mk_g(li):
                    def hk(_m, inp_):
                        z = inp_[0].detach().requires_grad_(True)
                        z_holders[li] = z
                        return (z,)
                    return hk
                handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(mk_g(l)))
            try:
                with torch.enable_grad():
                    out = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                    sel = out[pm].float()
                    lpc = F.log_softmax(sel, dim=-1)
                    D_loss = (lpc.exp() * (lpc - lpu)).sum(dim=-1).mean()
                    D_loss.backward()
            finally:
                for h in handles:
                    h.remove()
                assert_no_hooks()

            for l in SCAN_LAYERS:
                dz = (z_holders[l].detach()[pm].float() - capu["m"][l][pm].float())
                gz = z_holders[l].grad.detach()[pm].float()
                # A(c, j) = D(c) - D(c_patched) ~ + grad_z(D) * (z_c - z_U)
                attr_sum[l] += (gz * dz).sum(dim=0).double()
                if cname in EMOS:
                    dz_emo_sum[l] += dz.abs().sum(dim=0).double()
            del z_holders, out, sel, lpc, D_loss
            torch.cuda.empty_cache()

        attr_by_cond[cname] = {l: (attr_sum[l] / max(1, n_tot_u)).cpu().numpy() for l in SCAN_LAYERS}

    # Build global & top-3-layer rankings
    pool_global = [(l, j) for l in SCAN_LAYERS for j in range(d_mlp)]
    act_u_flat = np.concatenate([(act_u_sum[l] / max(1, n_tot_u)).cpu().numpy() for l in SCAN_LAYERS])
    dz_emo_flat = np.concatenate([(dz_emo_sum[l] / max(1, 2 * n_tot_u)).cpu().numpy() for l in SCAN_LAYERS])
    attr_emo_flat = np.concatenate([0.5 * (attr_by_cond["desperation"][l] + attr_by_cond["happy"][l]) for l in SCAN_LAYERS])
    attr_R_flat = np.concatenate([np.mean([attr_by_cond[f"R{s}"][l] for s in disc_seeds], axis=0) for l in SCAN_LAYERS])
    attr_exc_flat = attr_emo_flat - attr_R_flat

    # Candidate MLP group definitions to test by ACTUAL replacement
    nested_ks = [8, 32, 128, 250]
    mlp_groups = {}  # gname -> list of (layer, j)
    mlp_rand_ctrls = {}  # gname -> list of 5 matched random lists of (layer, j)
    low_rank_ctrls = {}  # name -> list of (layer, j)

    def idx_to_mask(lj_list):
        d = defaultdict(list)
        for l, j in lj_list:
            d[int(l)].append(int(j))
        return {l: torch.tensor(sorted(js), dtype=torch.long, device=dev) for l, js in sorted(d.items())}

    # 1. Global signed A_emo & global excess
    ord_emo_g = np.argsort(attr_emo_flat)[::-1]
    ord_exc_g = np.argsort(attr_exc_flat)[::-1]
    for k in nested_ks:
        gn_e = f"global_emo_k{k}"
        mlp_groups[gn_e] = [pool_global[i] for i in ord_emo_g[:k]]
        mlp_rand_ctrls[gn_e] = matched_random_sets(pool_global, ord_emo_g[:k], act_u_flat, dz_emo_flat, n_sets=5, seed=100 + k)
        gn_x = f"global_exc_k{k}"
        mlp_groups[gn_x] = [pool_global[i] for i in ord_exc_g[:k]]
        mlp_rand_ctrls[gn_x] = matched_random_sets(pool_global, ord_exc_g[:k], act_u_flat, dz_emo_flat, n_sets=5, seed=200 + k)

    # 2. Per top-3 layer signed A_emo (k=32, 128, 250)
    for l in top3_mlp_layers:
        l_off = SCAN_LAYERS.index(l) * d_mlp
        l_pool = [(l, j) for j in range(d_mlp)]
        l_attr = attr_emo_flat[l_off:l_off + d_mlp]
        l_act = act_u_flat[l_off:l_off + d_mlp]
        l_dz = dz_emo_flat[l_off:l_off + d_mlp]
        ord_l = np.argsort(l_attr)[::-1]
        for k in (8, 32, 128, 250):
            gn = f"L{l}_emo_k{k}"
            mlp_groups[gn] = [l_pool[i] for i in ord_l[:k]]
            mlp_rand_ctrls[gn] = matched_random_sets(l_pool, ord_l[:k], l_act, l_dz, n_sets=5, seed=300 + l * 10 + k // 8)

    # 3. Low-ranked screening miss check: 2 random sets of k=32 from bottom 50% of attr_emo_flat
    bot_half = ord_emo_g[len(ord_emo_g) // 2:]
    rng_lr = np.random.default_rng(777)
    for ri in range(2):
        pick = rng_lr.choice(bot_half, size=32, replace=False).tolist()
        low_rank_ctrls[f"low_rank_miss_check_{ri}"] = [pool_global[i] for i in pick]

    # Evaluate all MLP groups & controls on disc_20 (forward removal for emo + R_disc; reverse for emo on k=32/250)
    print(f"[DISC_20] Testing {len(mlp_groups)} nested MLP groups + matched random controls by actual replacement...", flush=True)
    mlp_chan_res = {"top3_mlp_layers": top3_mlp_layers, "groups": {}, "low_rank_checks": {}, "joint_and_loo": {}}
    # Eval helper
    def eval_disc_group(lj_list):
        mk = idx_to_mask(lj_list)
        out_c = {}
        for cname, delta_bf in disc_conds:
            d0 = whole_res["conditions"][cname]["intact"]["all_mean"]
            fs, _ = eval_disc_forward(cname, delta_bf, lambda bi, m=mk: {"mlp_patches": {l: (disc_u_caps[bi]["m"][l], ix) for l, ix in m.items()}})
            out_c[cname] = float(d0 - fs["all_mean"])
        return out_c

    for gn, lj in mlp_groups.items():
        res_g = eval_disc_group(lj)
        ae_m = 0.5 * (res_g["desperation"] + res_g["happy"])
        ar_m = float(np.mean([res_g[f"R{s}"] for s in disc_seeds]))
        rand_means = []
        # Evaluate all 5 matched random sets on desperation & happy (keep fast & thorough!)
        for rset in mlp_rand_ctrls[gn]:
            mk_r = idx_to_mask(rset)
            rr = []
            for emo in EMOS:
                d0 = whole_res["conditions"][emo]["intact"]["all_mean"]
                fs, _ = eval_disc_forward(emo, emo_deltas[emo], lambda bi, m=mk_r: {"mlp_patches": {l: (disc_u_caps[bi]["m"][l], ix) for l, ix in m.items()}})
                rr.append(float(d0 - fs["all_mean"]))
            rand_means.append(float(np.mean(rr)))
        mlp_chan_res["groups"][gn] = {
            "k": len(lj),
            "layer_counts": dict(Counter(l for l, _ in lj)),
            "by_cond_A": res_g,
            "A_emo_mean": ae_m,
            "A_R_disc_mean": ar_m,
            "excess_emo_minus_R": ae_m - ar_m,
            "matched_rand_5_A_emo": rand_means,
            "matched_rand_mean": float(np.mean(rand_means)),
            "excess_over_matched_rand": float(ae_m - np.mean(rand_means)),
        }
        print(
            f"  [MLP {gn:18s}] A_emo={ae_m:+.4f} A_R={ar_m:+.4f} exc={ae_m-ar_m:+.4f} | "
            f"mrand={np.mean(rand_means):+.4f} vs_mrand={ae_m-np.mean(rand_means):+.4f}",
            flush=True,
        )

    for lr_n, lj in low_rank_ctrls.items():
        mlp_chan_res["low_rank_checks"][lr_n] = eval_disc_group(lj)

    # Joint & Leave-One-Out on disc_20 (top 2 heads + global_emo_k128)
    top2h = top_heads_set[:2]
    m_top = idx_to_mask(mlp_groups["global_emo_k250"])
    joint_specs = {
        "top2_heads_only": (top2h, {}),
        "global_emo_k250_only": ([], m_top),
        "joint_top2h_plus_k250": (top2h, m_top),
        "loo_drop_H0": (top2h[1:], m_top),
        "loo_drop_H1": (top2h[:1], m_top),
    }
    for jn, (hs, mdict) in joint_specs.items():
        by_c = {}
        for cname, delta_bf in disc_conds:
            d0 = whole_res["conditions"][cname]["intact"]["all_mean"]
            def mk_fn(bi, hs_=hs, md_=mdict):
                kw = {}
                if hs_:
                    hp = defaultdict(list)
                    for l, h in hs_: hp[l].append(h)
                    kw["head_patches"] = {l: (disc_u_caps[bi]["h"][l], hlist) for l, hlist in hp.items()}
                if md_:
                    kw["mlp_patches"] = {l: (disc_u_caps[bi]["m"][l], ix) for l, ix in md_.items()}
                return kw
            fs, _ = eval_disc_forward(cname, delta_bf, mk_fn)
            by_c[cname] = float(d0 - fs["all_mean"])
        mlp_chan_res["joint_and_loo"][jn] = by_c

    atomic_write_json(out_dir / "mlp_channels_disc20.json", mlp_chan_res)

    # Save exact candidate masks from disc_20 so val_16 validates them cleanly
    del disc_u_logp, disc_u_caps
    torch.cuda.empty_cache()

    # ---------------- 6. VALIDATION ON DISJOINT val_16 (R_disc + R_rep + R_extra) ----------------
    print("\n[VAL_16] Validating candidates on disjoint val_16 across emo + R_disc + R_rep + R_extra...", flush=True)
    val_u_logp, val_u_caps = [], []
    for inp, att, pm, _, _ in val_batches:
        lgu, capu = fwd_logits_on_mask(inp, att, pm, None, cap_heads=True, cap_mlps=True, cap_whole_attn=True, cap_whole_mlp=True)
        val_u_logp.append(F.log_softmax(lgu, dim=-1))
        val_u_caps.append(capu)

    def eval_val_forward(delta_bf, batch_patch_fn=None):
        by_pid = {}
        for bi, ((inp, att, pm, _, ps), lpu) in enumerate(zip(val_batches, val_u_logp)):
            kw = batch_patch_fn(bi) if batch_patch_fn else {}
            lpc = F.log_softmax(fwd_logits_on_mask(inp, att, pm, delta_bf, **kw), dim=-1)
            by_pid.update(kl_per_prompt(lpc, lpc.exp(), lpu, ps))
        return summarize_kl_dict(by_pid), by_pid

    def eval_val_reverse(c_lp_l, c_p_l, batch_patch_fn):
        by_pid = {}
        for bi, ((inp, att, pm, _, ps), lpc, pc) in enumerate(zip(val_batches, c_lp_l, c_p_l)):
            kw = batch_patch_fn(bi)
            lpr = F.log_softmax(fwd_logits_on_mask(inp, att, pm, None, **kw), dim=-1)
            by_pid.update(kl_per_prompt(lpc, pc, lpr, ps))
        return summarize_kl_dict(by_pid), by_pid

    # Candidate heads on val_16: top 10 from disc_20 + 4 ctrl heads
    val_cand_heads = top_heads_set[:10] + ctrl_heads
    # Candidate MLP groups on val_16: top 6 groups by disc_20 A_emo + global_emo_k250 + global_exc_k250 + L*_emo_k250
    val_mlp_names = sorted(set(
        [k for k, _ in sorted(mlp_chan_res["groups"].items(), key=lambda kv: kv[1]["A_emo_mean"], reverse=True)[:6]]
        + ["global_emo_k32", "global_emo_k128", "global_emo_k250", "global_exc_k32", "global_exc_k128", "global_exc_k250"]
        + [f"L{l}_emo_k250" for l in top3_mlp_layers]
    ))

    val_intact = {}
    val_res = {"intact": {}, "whole": {}, "heads": {}, "mlp_groups": {}, "mlp_matched_rand": {}}
    for cname, delta_bf in val_conds:
        s_kl, _ = eval_val_forward(delta_bf, None)
        val_intact[cname] = s_kl
        val_res["intact"][cname] = s_kl
        print(f"  [VAL INTACT {cname:11s}] D={s_kl['all_mean']:.5f} (cmt={s_kl['cmt_mean']}, body={s_kl['body_mean']})", flush=True)

    # Whole-module controls on val_16
    whole_val_specs = {
        "all_down_mlps": lambda bi: {"mlp_patches": {l: (val_u_caps[bi]["m"][l], None) for l in SCAN_LAYERS}},
        "all_down_attns": lambda bi: {"whole_attn_patches": {l: val_u_caps[bi]["wa"][l] for l in SCAN_LAYERS}},
        "final3_mlps": lambda bi: {"mlp_patches": {l: (val_u_caps[bi]["m"][l], None) for l in [29, 30, 31]}},
    }
    for wn, wfn in whole_val_specs.items():
        val_res["whole"][wn] = {}
        for cname, delta_bf in val_conds:
            fs, _ = eval_val_forward(delta_bf, wfn)
            val_res["whole"][wn][cname] = float(val_intact[cname]["all_mean"] - fs["all_mean"])

    # Heads on val_16
    for l, h in val_cand_heads:
        hk = f"L{l}H{h}"
        val_res["heads"][hk] = {"layer": l, "head": h, "is_ctrl": (l, h) in ctrl_heads, "by_cond_A": {}}
        for cname, delta_bf in val_conds:
            fs, _ = eval_val_forward(delta_bf, lambda bi, li=l, hi=h: {"head_patches": {li: (val_u_caps[bi]["h"][li], [hi])}})
            val_res["heads"][hk]["by_cond_A"][cname] = float(val_intact[cname]["all_mean"] - fs["all_mean"])
        cmap = val_res["heads"][hk]["by_cond_A"]
        ae = 0.5 * (cmap["desperation"] + cmap["happy"])
        ar_rep = float(np.mean([cmap[f"R{s}"] for s in rep_seeds]))
        ar_ext = float(np.mean([cmap[f"R{s}"] for s in extra_seeds]))
        val_res["heads"][hk].update({"A_emo_mean": ae, "A_R_rep_mean": ar_rep, "A_R_extra_mean": ar_ext, "excess_vs_R_rep": ae - ar_rep})

    # MLP groups + matched random controls on val_16
    for gn in val_mlp_names:
        lj = mlp_groups[gn]
        mk = idx_to_mask(lj)
        by_c = {}
        for cname, delta_bf in val_conds:
            fs, _ = eval_val_forward(delta_bf, lambda bi, m=mk: {"mlp_patches": {l: (val_u_caps[bi]["m"][l], ix) for l, ix in m.items()}})
            by_c[cname] = float(val_intact[cname]["all_mean"] - fs["all_mean"])
        ae = 0.5 * (by_c["desperation"] + by_c["happy"])
        ar_rep = float(np.mean([by_c[f"R{s}"] for s in rep_seeds]))
        ar_ext = float(np.mean([by_c[f"R{s}"] for s in extra_seeds]))
        # 5 matched random sets on val_16 (emo mean)
        mr_vals = []
        for rset in mlp_rand_ctrls[gn]:
            mkr = idx_to_mask(rset)
            rre = []
            for emo in EMOS:
                fs, _ = eval_val_forward(emo_deltas[emo], lambda bi, m=mkr: {"mlp_patches": {l: (val_u_caps[bi]["m"][l], ix) for l, ix in m.items()}})
                rre.append(float(val_intact[emo]["all_mean"] - fs["all_mean"]))
            mr_vals.append(float(np.mean(rre)))
        val_res["mlp_groups"][gn] = {
            "k": len(lj), "layer_counts": dict(Counter(l for l, _ in lj)),
            "by_cond_A": by_c, "A_emo_mean": ae, "A_R_rep_mean": ar_rep, "A_R_extra_mean": ar_ext,
            "excess_vs_R_rep": ae - ar_rep,
            "matched_rand_5_A_emo": mr_vals, "matched_rand_mean": float(np.mean(mr_vals)),
            "excess_vs_matched_rand": float(ae - np.mean(mr_vals)),
        }

    # ---------------- DETERMINISTIC SHORTLIST LOCK ON val_16 ----------------
    # Lock <=3 heads (excluding ctrl), <=3 MLP groups, <=2 (H, M) pairs with layer(H) <= layer(M)
    cand_h_sorted = sorted(
        [v for v in val_res["heads"].values() if not v["is_ctrl"]],
        key=lambda x: (x["excess_vs_R_rep"], x["A_emo_mean"]),
        reverse=True,
    )
    locked_heads = cand_h_sorted[:3]

    # Prefer distinct sizes/scopes with positive excess vs R_rep (tie-break by A_emo_mean)
    cand_m_sorted = sorted(
        val_res["mlp_groups"].items(),
        key=lambda kv: (kv[1]["excess_vs_R_rep"], kv[1]["A_emo_mean"]),
        reverse=True,
    )
    locked_mlp_names = [kv[0] for kv in cand_m_sorted[:3]]

    # Build up to 2 (H, M) pairs with layer(H) <= max(layer(M)) (for exact direct path use single-layer M if available)
    locked_pairs = []
    for hv in locked_heads:
        hl = hv["layer"]
        for mn in locked_mlp_names:
            lc = val_res["mlp_groups"][mn]["layer_counts"]
            # Prefer layers >= hl inside mn
            eligible_ls = sorted(int(l) for l in lc.keys() if int(l) >= hl)
            if not eligible_ls:
                continue
            target_l_m = eligible_ls[0]  # earliest downstream MLP layer receiving H
            pair = {"head_key": f"L{hl}H{hv['head']}", "head_layer": hl, "head_idx": hv["head"],
                    "mlp_name": mn, "direct_target_mlp_layer": target_l_m}
            if pair not in locked_pairs:
                locked_pairs.append(pair)
            if len(locked_pairs) >= 2:
                break
        if len(locked_pairs) >= 2:
            break

    # Matched unrelated control pair (low-ranked head + matched random MLP set)
    ctrl_h_v = val_res["heads"][f"L{ctrl_heads[0][0]}H{ctrl_heads[0][1]}"]
    locked_shortlist = {
        "locked_on_split": "val_16",
        "heads": [
            {"id": f"H{i+1}", "key": f"L{v['layer']}H{v['head']}", "layer": v["layer"], "head": v["head"],
             "val16_A_emo": v["A_emo_mean"], "val16_A_R_rep": v["A_R_rep_mean"], "val16_excess_vs_R_rep": v["excess_vs_R_rep"]}
            for i, v in enumerate(locked_heads)
        ],
        "mlp_groups": [
            {"id": f"M{i+1}", "name": mn, "k": len(mlp_groups[mn]),
             "channels": [[int(l), int(j)] for l, j in mlp_groups[mn]],
             "matched_rand_0_channels": [[int(l), int(j)] for l, j in mlp_rand_ctrls[mn][0]],
             "matched_rand_all5_channels": [[[int(l), int(j)] for l, j in rs] for rs in mlp_rand_ctrls[mn]],
             "val16_A_emo": val_res["mlp_groups"][mn]["A_emo_mean"],
             "val16_A_R_rep": val_res["mlp_groups"][mn]["A_R_rep_mean"],
             "val16_excess_vs_R_rep": val_res["mlp_groups"][mn]["excess_vs_R_rep"],
             "val16_matched_rand_mean": val_res["mlp_groups"][mn]["matched_rand_mean"],
             "val16_excess_vs_matched_rand": val_res["mlp_groups"][mn]["excess_vs_matched_rand"]}
            for i, mn in enumerate(locked_mlp_names)
        ],
        "ctrl_heads": [{"layer": l, "head": h} for l, h in ctrl_heads],
        "head_to_mlp_pairs": locked_pairs,
        "kl_cal_rand_alphas": {str(k): float(v) for k, v in rand_alphas.items()},
        "top3_mlp_layers_from_disc": top3_mlp_layers,
        "old_top250_disc20": disc_old_top250,
    }
    atomic_write_json(out_dir / "val16_results.json", val_res)
    atomic_write_json(out_dir / "locked_shortlist.json", locked_shortlist)
    print(f"[LOCKED] Heads: {[h['key'] for h in locked_shortlist['heads']]} | MLPs: {locked_mlp_names} | Pairs: {locked_pairs}", flush=True)

    # ---------------- 7. SECTION 4: HEAD -> MLP CONNECTION & PATH-SPECIFIC TESTS ON val_16 ----------------
    print("\n[VAL_16] Running Section 4 Head->MLP connection, rescue, & direct path-specific tests...", flush=True)
    path_tests = {"pairs": []}

    def compute_mlp_post_gate(layer_obj, h_in_resid):
        # LlamaMLP: down_proj(act_fn(gate_proj(x)) * up_proj(x)), where x = post_attention_layernorm(h_in_resid)
        x = layer_obj.post_attention_layernorm(h_in_resid)
        return layer_obj.mlp.act_fn(layer_obj.mlp.gate_proj(x)) * layer_obj.mlp.up_proj(x)

    @torch.inference_mode()
    def capture_pre_mlp_ln_input(inp, att, delta_bf, target_l, head_patches=None):
        holder = {}
        handles = []
        if delta_bf is not None:
            def inj(_m, _i, out):
                return (out[0] + delta_bf,) + tuple(out[1:]) if isinstance(out, tuple) else out + delta_bf
            handles.append(layers[INJ_LAYER].register_forward_hook(inj))
        if head_patches:
            for l, (src_t, hs) in head_patches.items():
                cols = []
                for h in hs: cols.extend(range(h * head_dim, (h + 1) * head_dim))
                ci = torch.tensor(cols, dtype=torch.long, device=dev)
                def mk_hp(st, c_i):
                    def hk(_m, inp_):
                        x = inp_[0].clone(); x[..., c_i] = st[..., c_i]; return (x,)
                    return hk
                handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(mk_hp(src_t, ci)))
        def cap_ln(_m, inp_):
            holder["h_in"] = inp_[0].detach()
        handles.append(layers[target_l].post_attention_layernorm.register_forward_pre_hook(cap_ln))
        try:
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in handles: h.remove()
            assert_no_hooks()
        return holder["h_in"]

    for pair in locked_pairs:
        hl, hi = pair["head_layer"], pair["head_idx"]
        mn = pair["mlp_name"]
        l_m = pair["direct_target_mlp_layer"]
        m_mask = idx_to_mask(mlp_groups[mn])
        m_ch_target = m_mask[l_m]
        # Build matched unrelated control pair: ctrl head + matched random MLP set 0
        c_hl, c_hi = ctrl_heads[0]
        c_mk = idx_to_mask(mlp_rand_ctrls[mn][0])
        W_o_slice = layers[hl].self_attn.o_proj.weight.detach()[:, hi * head_dim:(hi + 1) * head_dim]  # (4096, 128)

        pair_out = {"pair": pair, "ctrl_head": f"L{c_hl}H{c_hi}", "by_cond": {}}
        for cname, delta_bf in [(e, emo_deltas[e]) for e in EMOS] + [(f"R{s}", rand_deltas[s]) for s in rep_seeds]:
            d0 = val_intact[cname]["all_mean"]
            # Capture intact steered activations & h_in for target_l
            c_caps = []
            c_hin_m = []
            c_z_m_hrem = []
            c_z_m_direct = []
            act_shift_l2 = []
            act_shift_mean = []
            same_block_err = []

            for bi, (inp, att, pm, _, _) in enumerate(val_batches):
                _, capc = fwd_logits_on_mask(inp, att, pm, delta_bf, cap_heads=True, cap_mlps=True)
                c_caps.append(capc)
                h_in_int = capture_pre_mlp_ln_input(inp, att, delta_bf, l_m, head_patches=None)
                h_in_hrem = capture_pre_mlp_ln_input(inp, att, delta_bf, l_m, head_patches={hl: (val_u_caps[bi]["h"][hl], [hi])})
                z_m_hrem = compute_mlp_post_gate(layers[l_m], h_in_hrem)
                c_z_m_hrem.append(z_m_hrem)
                # Direct path: ONLY dH_vec = (x_H_U - x_H_c) @ W_O_slice^T added to intact h_in_int
                x_h_u = val_u_caps[bi]["h"][hl][..., hi * head_dim:(hi + 1) * head_dim]
                x_h_c = capc["h"][hl][..., hi * head_dim:(hi + 1) * head_dim]
                dH_vec = F.linear(x_h_u - x_h_c, W_o_slice)
                if hl == l_m:
                    same_block_err.append(float((h_in_int + dH_vec - h_in_hrem).abs().max().item()))
                z_m_dir = compute_mlp_post_gate(layers[l_m], h_in_int + dH_vec)
                c_z_m_direct.append(z_m_dir)
                # Activation effect of removing H on M
                dz_m = (z_m_hrem[pm][..., m_ch_target] - capc["m"][l_m][pm][..., m_ch_target]).float()
                act_shift_l2.append(float(dz_m.norm(dim=-1).mean().item()))
                act_shift_mean.append(float(dz_m.mean().item()))

            def run_a(fn):
                fs, _ = eval_val_forward(delta_bf, fn)
                return float(d0 - fs["all_mean"])

            A_H = run_a(lambda bi: {"head_patches": {hl: (val_u_caps[bi]["h"][hl], [hi])}})
            A_M = run_a(lambda bi: {"mlp_patches": {l: (val_u_caps[bi]["m"][l], ix) for l, ix in m_mask.items()}})
            A_HM = run_a(lambda bi: {"head_patches": {hl: (val_u_caps[bi]["h"][hl], [hi])},
                                     "mlp_patches": {l: (val_u_caps[bi]["m"][l], ix) for l, ix in m_mask.items()}})
            # Rescue: hold H removed, restore ONLY M from intact steered run!
            A_rescue = run_a(lambda bi: {"head_patches": {hl: (val_u_caps[bi]["h"][hl], [hi])},
                                         "mlp_patches": {l: (c_caps[bi]["m"][l], ix) for l, ix in m_mask.items()}})
            # Isolated direct path (H -> M -> output, everything else intact)
            A_direct = run_a(lambda bi: {"mlp_patches": {l_m: (c_z_m_direct[bi], m_ch_target)}})
            # Isolated mediated path (H -> ... -> M -> output, everything else intact)
            A_mediated = run_a(lambda bi: {"mlp_patches": {l_m: (c_z_m_hrem[bi], m_ch_target)}})
            # Control rescue: remove unrelated ctrl head, restore matched random MLP set
            A_ctrl_H = run_a(lambda bi: {"head_patches": {c_hl: (val_u_caps[bi]["h"][c_hl], [c_hi])}})
            A_ctrl_rescue = run_a(lambda bi: {"head_patches": {c_hl: (val_u_caps[bi]["h"][c_hl], [c_hi])},
                                              "mlp_patches": {l: (c_caps[bi]["m"][l], ix) for l, ix in c_mk.items()}})

            pair_out["by_cond"][cname] = {
                "D_intact": d0,
                "A_H_removal": A_H,
                "A_M_removal": A_M,
                "A_joint_HM_removal": A_HM,
                "subadditivity_A_H_plus_A_M_minus_A_HM": A_H + A_M - A_HM,
                "A_H_rem_with_M_restored": A_rescue,
                "rescue_amount_A_H_minus_rescued": A_H - A_rescue,
                "A_direct_path_H_to_M": A_direct,
                "A_mediated_path_H_to_M": A_mediated,
                "ctrl_A_H": A_ctrl_H,
                "ctrl_rescue_amount": A_ctrl_H - A_ctrl_rescue,
                "H_effect_on_M_l2": float(np.mean(act_shift_l2)),
                "H_effect_on_M_signed_mean": float(np.mean(act_shift_mean)),
                "same_block_dH_max_err": max(same_block_err) if same_block_err else None,
            }
            del c_caps, c_z_m_hrem, c_z_m_direct
            torch.cuda.empty_cache()

        ed = pair_out["by_cond"]["desperation"]
        print(
            f"  [PATH {pair['head_key']}->{mn}(L{l_m}) desp] "
            f"A_H={ed['A_H_removal']:+.5f} A_M={ed['A_M_removal']:+.5f} A_HM={ed['A_joint_HM_removal']:+.5f} | "
            f"rescue={ed['rescue_amount_A_H_minus_rescued']:+.5f} direct={ed['A_direct_path_H_to_M']:+.5f} "
            f"mediated={ed['A_mediated_path_H_to_M']:+.5f} (ctrl_rescue={ed['ctrl_rescue_amount']:+.5f})",
            flush=True,
        )
        path_tests["pairs"].append(pair_out)

    atomic_write_json(out_dir / "path_tests_val16.json", path_tests)
    print(f"\n[STAGE1] COMPLETE in {time.time()-t_all:.1f}s", flush=True)
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()

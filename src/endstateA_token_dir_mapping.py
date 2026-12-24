"""Token-Level Steering-Direction Mapping Probe (Cross-Family Reader -> Source L0).

Measures whether the specific signal-bearing tokens in mask-free cross-family L0 rollouts
(leak-free train-fit TF-IDF weights and zero-shot judge embedding-gradient saliency)
actually map onto the reader's own original steering directions v_e[l] more strongly than
all_resp, tfidf_neg10, and tfidf_bg50 background tokens across ALL layers.

Pairs:
  1. llama8b_reads_qwen: meta-llama/Llama-3.1-8B-Instruct reading eval_qwen06_L0.jsonl
     onto runs/phase0/directions_chat.pt (directions_last, 32 layers, L_inj=19)
  2. qwen7b_reads_llama: Qwen/Qwen2.5-7B-Instruct reading eval_llama_L0.jsonl
     onto runs/phase2/qwen_directions_chat.pt (directions_last, 28 layers, L_inj=16)

Strict isolation / leak-free design:
  - Test split only, mask_count == 0 (load_lexicon_masker), up to 2 deterministic samples per (prompt, arm, emotion).
  - tfidf_w(t) loaded from runs/paper/endstateA/cpu_bridge.json -> bridge_maps["tfidf_weights_L0"] (fit on train).
  - Symmetric judge_reading: steered rows run with q_emo = true_e; unsteered rows run for ALL 4 q_emo in EMOS.
  - Grad saliency computed strictly wrt inputs_embeds (all model params frozen).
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
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import chat  # noqa: E402
from endstateA_cpu_detector_bridge import canon_token_str  # noqa: E402
from paper_stage2d_4emo_judge import SMOKE_PAIRS, SMOKE_TEXTS, format_emo_prompt  # noqa: E402
from paper_stage2d_judge import resolve_class_token_ids  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import (  # noqa: E402
    EMOS,
    load_lexicon_masker,
    pack_by_prompt,
    sample_bags_vec,
    summarize_binary,
)

PAIRS = [
    {
        "name": "llama8b_reads_qwen",
        "reader_model": "meta-llama/Llama-3.1-8B-Instruct",
        "source_file": str(ROOT / "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl"),
        "dir_path": str(ROOT / "runs/phase0/directions_chat.pt"),
        "l_inj": 19,
        "bare_bs": 4,
    },
    {
        "name": "qwen7b_reads_llama",
        "reader_model": "Qwen/Qwen2.5-7B-Instruct",
        "source_file": str(ROOT / "runs/paper/clean1024_hardening/eval_llama_L0.jsonl"),
        "dir_path": str(ROOT / "runs/phase2/qwen_directions_chat.pt"),
        "l_inj": 16,
        "bare_bs": 4,
    },
]

MASKS_COMMON = ["all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50", "judge_salient10"]
MASKS_JUDGE = MASKS_COMMON + ["final_judge_tok"]


def log_step(steps_file, msg):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"{ts} {msg}"
    print(line, flush=True)
    if steps_file:
        with open(steps_file, "a") as f:
            f.write(line + "\n")


def load_prompts_map():
    pmap = {}
    for rel in ("experiments/phase0/prompts_neutral.jsonl", "experiments/phase1/prompts_neutral_extra.jsonl"):
        p = ROOT / rel
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pmap[r["id"]] = r["text"]
    return pmap


def load_subset_rows(source_file, masker, max_per_key=2):
    by_key = defaultdict(list)
    with open(source_file) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if split(r) != "test":
                continue
            if r["arm"] not in ("unsteered", "steer"):
                continue
            if r["arm"] == "steer" and r.get("emotion") not in EMOS:
                continue
            if masker(r["text"]).count("[MASK]") != 0:
                continue
            key = (r["prompt_id"], r["arm"], r.get("emotion"))
            by_key[key].append(r)

    picked = []
    for k in sorted(by_key.keys(), key=lambda x: (str(x[0]), str(x[1]), str(x[2]))):
        vs = sorted(by_key[k], key=lambda x: int(x.get("sample", 0)))
        picked.extend(vs[:max_per_key])
    return picked


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json_atomic(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(payload)
    txt = json.dumps(clean, indent=2, allow_nan=False)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(txt)
    tmp.replace(p)


def fast_pearson(x, y):
    if len(x) < 3:
        return None
    xm = x - x.mean()
    ym = y - y.mean()
    den = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if den < 1e-12:
        return 0.0
    return float(np.dot(xm, ym) / den)


def fast_spearman_from_ranked_x(rx_centered, rx_norm, y):
    if len(y) < 3 or rx_norm < 1e-12:
        return None
    ry = rankdata(y)
    ry_c = ry - ry.mean()
    den = float(rx_norm * np.sqrt(np.dot(ry_c, ry_c)))
    if den < 1e-12:
        return 0.0
    return float(np.dot(rx_centered, ry_c) / den)


def fast_binary_metrics(sc, ys, pids, with_ci=False, B=200):
    ys_arr = np.asarray(ys, dtype=np.int64)
    sc_arr = np.asarray(sc, dtype=np.float64)
    pos = sc_arr[ys_arr == 1]
    neg = sc_arr[ys_arr == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"k1_auc": None, "k20_auc": None, "mean_delta": None}
    k1 = float(roc_auc_score(ys_arr, sc_arr))
    delta = float(pos.mean() - neg.mean())
    if with_ci:
        sb = summarize_binary(sc_arr.tolist(), ys_arr.tolist(), pids, ks=[1, 20], B=B)
        return {
            "k1_auc": k1,
            "k1_ci95": sb["k1"]["ci95"],
            "k20_auc": sb["k20"]["auc"],
            "k20_ci95": sb["k20"]["ci95"],
            "mean_pos": float(pos.mean()),
            "mean_neg": float(neg.mean()),
            "mean_delta": delta,
        }
    _, packed = pack_by_prompt(sc_arr.tolist(), ys_arr.tolist(), pids)
    pts, lab = sample_bags_vec(packed, 20, n_bags=2000, rng=np.random.default_rng(0))
    if pts is not None and len(np.unique(lab)) >= 2:
        k20 = float(roc_auc_score(lab, pts[:, 0]))
    else:
        k20 = None
    return {"k1_auc": k1, "k20_auc": k20, "mean_delta": delta}


def build_tfidf_and_masks(tfidf_w, judge_sal=None):
    """Return index arrays (int64) for each mask over 0..n_resp-1."""
    n = len(tfidf_w)
    k10 = max(1, math.ceil(0.10 * n))
    k50 = max(1, math.ceil(0.50 * n))
    masks = {
        "all_resp": np.arange(n, dtype=np.int64),
        "tfidf_pos10": np.argsort(-tfidf_w, kind="stable")[:k10],
        "tfidf_neg10": np.argsort(tfidf_w, kind="stable")[:k10],
        "tfidf_bg50": np.argsort(np.abs(tfidf_w), kind="stable")[:k50],
    }
    if judge_sal is not None:
        masks["judge_salient10"] = np.argsort(-judge_sal, kind="stable")[:k10]
    return masks


def locate_response_tokens(tok, full_str, char_start, char_end, max_len):
    enc = tok(
        full_str,
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    resp_pos = []
    rel_offs = []
    for idx, (os_, oe_) in enumerate(offs):
        if oe_ > os_ and oe_ > char_start and os_ < char_end:
            resp_pos.append(idx)
            rel_offs.append((max(0, os_ - char_start), min(char_end - char_start, oe_ - char_start)))
    return ids, resp_pos, rel_offs


def align_saliency_to_bare(bare_rel_offs, judge_rel_offs, s_resp):
    if bare_rel_offs == judge_rel_offs:
        return s_resp.copy(), True
    out = np.zeros(len(bare_rel_offs), dtype=np.float32)
    j_len = len(judge_rel_offs)
    j_ptr = 0
    for bi, (bs, be) in enumerate(bare_rel_offs):
        while j_ptr < j_len and judge_rel_offs[j_ptr][1] <= bs:
            j_ptr += 1
        w_sum = 0.0
        v_sum = 0.0
        k = j_ptr
        while k < j_len and judge_rel_offs[k][0] < be:
            js, je = judge_rel_offs[k]
            ov = min(be, je) - max(bs, js)
            if ov > 0:
                v_sum += ov * float(s_resp[k])
                w_sum += ov
            k += 1
        if w_sum > 0:
            out[bi] = v_sum / w_sum
    return out, False


def check_append_tid(model, tok, dev, class_ids):
    pt, tx = SMOKE_TEXTS[SMOKE_PAIRS[0][1]]
    p0 = format_emo_prompt(tok, SMOKE_PAIRS[0][0], pt, tx)
    with torch.inference_mode():
        enc = tok([p0], return_tensors="pt", add_special_tokens=False).to(dev)
        probs = F.softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1)
        p1, tid = torch.max(probs, dim=-1)
        yes_no_mass = float(probs[class_ids["Yes"] + class_ids["No"]].sum().item())
        if yes_no_mass < 0.50 and float(p1) >= 0.85 and tok.decode([int(tid)]).strip() == "":
            return int(tid), yes_no_mass
    return None, yes_no_mass


def run_smoke_gate(model, tok, dev, class_ids, append_tid, max_len):
    yes_ids = torch.tensor(class_ids["Yes"], device=dev)
    no_ids = torch.tensor(class_ids["No"], device=dev)
    app_str = tok.decode([append_tid]) if append_tid is not None else ""
    out = {}
    with torch.inference_mode():
        for q_emo, pos_k, neg_k in SMOKE_PAIRS:
            scores = {}
            masses = {}
            for dk in (pos_k, neg_k):
                pt, tx = SMOKE_TEXTS[dk]
                s = format_emo_prompt(tok, q_emo, pt, tx) + app_str
                enc = tok([s], return_tensors="pt", truncation=True, max_length=max_len, add_special_tokens=False).to(dev)
                logits = model(**enc, use_cache=False).logits[0, -1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                sc = float((torch.logsumexp(logits[yes_ids], dim=-1) - torch.logsumexp(logits[no_ids], dim=-1)).item())
                mass = float((torch.exp(torch.logsumexp(lp[yes_ids], dim=-1)) + torch.exp(torch.logsumexp(lp[no_ids], dim=-1))).item())
                scores[dk] = sc
                masses[dk] = mass
            out[q_emo] = {"pos_k": pos_k, "pos_score": scores[pos_k], "pos_mass": masses[pos_k], "neg_k": neg_k, "neg_score": scores[neg_k], "neg_mass": masses[neg_k]}
            print(f"  SMOKE [{q_emo}] {pos_k}={scores[pos_k]:+.3f} (mass={masses[pos_k]:.4f}) vs {neg_k}={scores[neg_k]:+.3f} (mass={masses[neg_k]:.4f})", flush=True)
            assert masses[pos_k] >= 0.50 and masses[neg_k] >= 0.50, f"Smoke prob mass low for {q_emo}"
            assert scores[pos_k] > scores[neg_k], f"Smoke direction failed for {q_emo}"
    return out


def compute_top_tokens(tok_ids_str, steer_dots, steer_cos, steer_sal, steer_tw, unst_dots, min_count=5, top_k=15):
    """Compute top-K tokens by delta_dot (steer - unsteered) and raw steer cos."""
    by_s = defaultdict(list)
    by_u = defaultdict(list)
    for key, d, c, sal, tw in zip(tok_ids_str, steer_dots, steer_cos, steer_sal, steer_tw):
        if key:
            by_s[key].append((float(d), float(c), float(sal), float(tw)))
    for key, d in unst_dots:
        if key:
            by_u[key].append(float(d))

    delta_items = []
    raw_cos_items = []
    for key, vals in by_s.items():
        ns = len(vals)
        if ns < min_count:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        ms_dot = float(arr[:, 0].mean())
        ms_cos = float(arr[:, 1].mean())
        ms_sal = float(arr[:, 2].mean())
        tw_val = float(arr[0, 3])
        raw_cos_items.append({
            "token": key,
            "n_steer": ns,
            "mean_steer_cos": ms_cos,
            "mean_steer_dot": ms_dot,
            "tfidf_w": tw_val,
            "mean_judge_sal": ms_sal,
        })
        uvals = by_u.get(key)
        if uvals is not None and len(uvals) >= min_count:
            mu_dot = float(np.mean(uvals))
            delta_items.append({
                "token": key,
                "n_steer": ns,
                "n_unsteered": len(uvals),
                "mean_steer_dot": ms_dot,
                "mean_unsteered_dot": mu_dot,
                "delta_dot": ms_dot - mu_dot,
                "mean_steer_cos": ms_cos,
                "tfidf_w": tw_val,
                "mean_judge_sal": ms_sal,
            })

    delta_items.sort(key=lambda x: x["delta_dot"], reverse=True)
    raw_cos_items.sort(key=lambda x: x["mean_steer_cos"], reverse=True)
    return {
        "top_delta_dot": delta_items[:top_k],
        "top_raw_cos": raw_cos_items[:top_k],
    }


def jaccard(a, b):
    sa = set(int(x) for x in a)
    sb = set(int(x) for x in b)
    u = len(sa | sb)
    return float(len(sa & sb) / u) if u > 0 else 0.0


def analyze_reader_pair(pair_cfg, pmap, tfidf_map, masker, max_len, max_resp_chars, steps_file):
    t0 = time.time()
    pname = pair_cfg["name"]
    l_inj = pair_cfg["l_inj"]
    log_step(steps_file, f"START_{pname}")

    rows = load_subset_rows(pair_cfg["source_file"], masker, max_per_key=2)
    n_rows = len(rows)
    n_prompts = len({r["prompt_id"] for r in rows})
    arm_counts = defaultdict(int)
    for r in rows:
        k = "unsteered" if r["arm"] == "unsteered" else r["emotion"]
        arm_counts[k] += 1
    print(f"[{pname}] loaded {n_rows} mask_count==0 test rows ({n_prompts} prompts): {dict(arm_counts)}", flush=True)

    # Load unit steering directions across ALL layers (n_layers, 4, D)
    d_obj = torch.load(pair_cfg["dir_path"], map_location="cpu", weights_only=False)
    d_emos = list(d_obj["emotions"])
    dl = d_obj["directions_last"].float()  # (n_emos_src, n_layers, D)
    emo_idx = [d_emos.index(e) for e in EMOS]
    V_cpu = dl[emo_idx].permute(1, 0, 2).contiguous()  # (n_layers, 4, D)
    V_norms = V_cpu.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    V_unit_cpu = V_cpu / V_norms
    n_layers, _, d_model = V_unit_cpu.shape
    assert 0 <= l_inj < n_layers, f"L_inj={l_inj} out of range for n_layers={n_layers}"
    print(f"[{pname}] directions_last: n_layers={n_layers}, D={d_model}, L_inj={l_inj}", flush=True)

    tok = AutoTokenizer.from_pretrained(pair_cfg["reader_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    # Pre-cache token_id -> (canon_str, tfidf_w)
    tid_canon = {}
    tid_tfidf = {}

    def get_tok_info(tid):
        if tid not in tid_canon:
            ck = canon_token_str(tok.decode([tid]))
            tid_canon[tid] = ck
            tid_tfidf[tid] = float(tfidf_map.get(ck, 0.0))
        return tid_canon[tid], tid_tfidf[tid]

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    print(f"[{pname}] resolved class_ids={class_ids}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        pair_cfg["reader_model"],
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    assert len(model.model.layers) == n_layers, f"Layer mismatch: model={len(model.model.layers)} vs dir={n_layers}"

    V_gpu = V_unit_cpu.to(device=dev, dtype=torch.float32)  # (L, 4, D)
    emb_layer = model.get_input_embeddings()
    yes_ids = torch.tensor(class_ids["Yes"], device=dev)
    no_ids = torch.tensor(class_ids["No"], device=dev)

    append_tid, init_mass = check_append_tid(model, tok, dev, class_ids)
    print(f"[{pname}] append_tid={append_tid} (init yes/no mass={init_mass:.4f})", flush=True)
    smoke_res = run_smoke_gate(model, tok, dev, class_ids, append_tid, max_len)
    app_str = tok.decode([append_tid]) if append_tid is not None else ""

    # -------------------------------------------------------------------------
    # PASS 1: JUDGE READING (symmetric: steered -> q_emo=true_e; unsteered -> all 4 q_emo)
    # -------------------------------------------------------------------------
    t_j = time.time()
    print(f"[{pname}] Pass 1: judge_reading with embedding-grad saliency...", flush=True)

    # Storage: pooled[mask][metric] -> list of (L, 4) arrays aligned with pass_meta
    # pass_meta: (row_idx, q_emo_idx, true_y, true_emo_idx_or_m1, pid, judge_logit)
    j_pooled = {m: {"dot": [], "cos": []} for m in MASKS_JUDGE}
    j_meta = []
    # Salience & offsets per (row_idx, q_emo_idx) to align onto bare_reading
    j_sal_cache = {}
    # Per-token arrays for correlations & top-15 tokens (matched to q_emo)
    # Stored per q_emo_idx so RAM is clean and indexing is O(1)
    j_tok_steer = {ei: {"ck": [], "tw": [], "sal": [], "dot": [], "cos": []} for ei in range(4)}
    j_tok_unst = {ei: {"ck": [], "tw": [], "sal": [], "dot": [], "cos": []} for ei in range(4)}

    jac_accum = defaultdict(list)
    n_tok_total_j = 0
    n_tok_tfidf_hit_j = 0
    n_tok_tfidf_nz_j = 0
    skipped_j = 0

    # Build list of (row_idx, q_emo) passes
    j_jobs = []
    for ri, r in enumerate(rows):
        if r["arm"] == "steer":
            j_jobs.append((ri, r["emotion"]))
        else:
            for qe in EMOS:
                j_jobs.append((ri, qe))

    print(f"[{pname}] total judge_reading passes: {len(j_jobs)}", flush=True)
    for ji, (ri, q_emo) in enumerate(j_jobs):
        r = rows[ri]
        pt = pmap[r["prompt_id"]]
        resp_clean = r["text"][:max_resp_chars].strip()
        full_str = format_emo_prompt(tok, q_emo, pt, resp_clean, max_resp_chars=max_resp_chars) + app_str
        marker = "\n\nAssistant response:\n" + resp_clean
        m_pos = full_str.find(marker)
        if m_pos < 0:
            skipped_j += 1
            continue
        c_start = m_pos + len("\n\nAssistant response:\n")
        c_end = c_start + len(resp_clean)

        ids, resp_pos, rel_offs = locate_response_tokens(tok, full_str, c_start, c_end, max_len)
        if len(resp_pos) == 0:
            skipped_j += 1
            continue

        # Single forward + input-embedding grad backward
        input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.enable_grad():
            emb = emb_layer(input_ids).detach().requires_grad_(True)
            out = model(inputs_embeds=emb, output_hidden_states=True, use_cache=False)
            logits_last = out.logits[0, -1, :].float()
            score = torch.logsumexp(logits_last[yes_ids], dim=-1) - torch.logsumexp(logits_last[no_ids], dim=-1)
            grad = torch.autograd.grad(score, emb, retain_graph=False)[0]
            s_all = (grad[0].float() * emb[0].float()).sum(dim=-1).abs()
            judge_logit = float(score.detach().item())

        resp_idx_t = torch.tensor(resp_pos, dtype=torch.long, device=dev)
        s_resp = s_all[resp_idx_t].detach().cpu().numpy().astype(np.float32)

        # Build canon tokens & tfidf_w
        n_r = len(resp_pos)
        ck_list = []
        tw_arr = np.zeros(n_r, dtype=np.float32)
        for ii, pos in enumerate(resp_pos):
            tid = ids[pos]
            ck, tw = get_tok_info(tid)
            ck_list.append(ck)
            tw_arr[ii] = tw
            if ck in tfidf_map:
                n_tok_tfidf_hit_j += 1
                if abs(tw) > 0.0:
                    n_tok_tfidf_nz_j += 1
        n_tok_total_j += n_r

        # Masks
        masks = build_tfidf_and_masks(tw_arr, judge_sal=s_resp)
        if ji < len(j_jobs) and r["arm"] == "steer":
            jac_accum["tfidf_pos10_vs_judge_sal10"].append(jaccard(masks["tfidf_pos10"], masks["judge_salient10"]))
            jac_accum["tfidf_neg10_vs_judge_sal10"].append(jaccard(masks["tfidf_neg10"], masks["judge_salient10"]))
            jac_accum["tfidf_bg50_vs_judge_sal10"].append(jaccard(masks["tfidf_bg50"], masks["judge_salient10"]))
            jac_accum["tfidf_pos10_vs_bg50"].append(jaccard(masks["tfidf_pos10"], masks["tfidf_bg50"]))

        # Cache saliency for bare_reading transfer
        qe_idx = EMOS.index(q_emo)
        j_sal_cache[(ri, qe_idx)] = (rel_offs, s_resp)

        # Project ALL layers onto unit V_gpu: (L, 4, D)
        dot_pool = {m: np.zeros((n_layers, 4), dtype=np.float32) for m in MASKS_JUDGE}
        cos_pool = {m: np.zeros((n_layers, 4), dtype=np.float32) for m in MASKS_JUDGE}
        # Also keep matched q_emo column across all layers for token-level analyses
        tok_dot_m = np.zeros((n_r, n_layers), dtype=np.float16)
        tok_cos_m = np.zeros((n_r, n_layers), dtype=np.float16)

        with torch.no_grad():
            for l in range(n_layers):
                hs_l = out.hidden_states[l + 1][0].detach()  # (seq, D)
                h_resp = hs_l[resp_idx_t].float()  # (n_r, D)
                norms_r = h_resp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                dots_r = h_resp @ V_gpu[l].T  # (n_r, 4)
                cos_r = dots_r / norms_r  # (n_r, 4)

                # Store matched emotion column for token-level corrs & top tokens
                tok_dot_m[:, l] = dots_r[:, qe_idx].to(torch.float16).cpu().numpy()
                tok_cos_m[:, l] = cos_r[:, qe_idx].to(torch.float16).cpu().numpy()

                dots_np = dots_r.cpu().numpy()
                cos_np = cos_r.cpu().numpy()
                for m in MASKS_COMMON:
                    ix = masks[m]
                    dot_pool[m][l] = dots_np[ix].mean(axis=0)
                    cos_pool[m][l] = cos_np[ix].mean(axis=0)

                h_fin = hs_l[-1].float()
                d_fin = h_fin @ V_gpu[l].T
                c_fin = d_fin / h_fin.norm().clamp(min=1e-8)
                dot_pool["final_judge_tok"][l] = d_fin.cpu().numpy()
                cos_pool["final_judge_tok"][l] = c_fin.cpu().numpy()

        del out, grad, emb, s_all, input_ids, resp_idx_t

        for m in MASKS_JUDGE:
            j_pooled[m]["dot"].append(dot_pool[m])
            j_pooled[m]["cos"].append(cos_pool[m])

        true_y = 0 if r["arm"] == "unsteered" else 1
        true_e_idx = -1 if r["arm"] == "unsteered" else EMOS.index(r["emotion"])
        j_meta.append((ri, qe_idx, true_y, true_e_idx, r["prompt_id"], judge_logit))

        bucket = j_tok_steer[qe_idx] if true_y == 1 else j_tok_unst[qe_idx]
        bucket["ck"].extend(ck_list)
        bucket["tw"].append(tw_arr)
        bucket["sal"].append(s_resp)
        bucket["dot"].append(tok_dot_m)
        bucket["cos"].append(tok_cos_m)

        if (ji + 1) % 200 == 0 or (ji + 1) == len(j_jobs):
            print(f"  [{pname}] judge_reading {ji + 1}/{len(j_jobs)} ({time.time() - t_j:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # PASS 2: BARE READING (no grad, 1 pass per row)
    # -------------------------------------------------------------------------
    t_b = time.time()
    print(f"[{pname}] Pass 2: bare_reading ({n_rows} rows)...", flush=True)
    # Since bare_reading masks depend on q_emo ONLY for judge_salient10:
    # We emit one meta entry per (row_idx, q_emo): steered -> true_e; unsteered -> all 4 q_emo.
    b_pooled = {m: {"dot": [], "cos": []} for m in MASKS_COMMON}
    b_meta = []
    b_tok_steer = {ei: {"ck": [], "tw": [], "sal": [], "dot": [], "cos": []} for ei in range(4)}
    b_tok_unst = {ei: {"ck": [], "tw": [], "sal": [], "dot": [], "cos": []} for ei in range(4)}
    b_exact_align = 0
    b_total_align = 0
    skipped_b = 0

    bs = pair_cfg.get("bare_bs", 4)
    row_indices = list(range(n_rows))
    for start in range(0, n_rows, bs):
        batch_ri = row_indices[start:start + bs]
        batch_ids = []
        batch_resp_pos = []
        batch_rel_offs = []
        batch_valid_ri = []
        for ri in batch_ri:
            r = rows[ri]
            pt = pmap[r["prompt_id"]]
            resp_clean = r["text"][:max_resp_chars].strip()
            pref = chat(tok, pt, system=None)
            full_str = pref + resp_clean
            c_start = len(pref)
            c_end = c_start + len(resp_clean)
            ids, resp_pos, rel_offs = locate_response_tokens(tok, full_str, c_start, c_end, max_len)
            if len(resp_pos) == 0:
                skipped_b += 1
                continue
            batch_ids.append(ids)
            batch_resp_pos.append(resp_pos)
            batch_rel_offs.append(rel_offs)
            batch_valid_ri.append(ri)

        if not batch_valid_ri:
            continue

        max_blen = max(len(x) for x in batch_ids)
        pad_id = tok.pad_token_id
        in_ids = torch.full((len(batch_ids), max_blen), pad_id, dtype=torch.long, device=dev)
        att_m = torch.zeros((len(batch_ids), max_blen), dtype=torch.long, device=dev)
        offsets_pad = []
        for bi, ids in enumerate(batch_ids):
            lp = max_blen - len(ids)
            in_ids[bi, lp:] = torch.tensor(ids, dtype=torch.long, device=dev)
            att_m[bi, lp:] = 1
            offsets_pad.append(lp)

        with torch.inference_mode():
            out = model(input_ids=in_ids, attention_mask=att_m, output_hidden_states=True, use_cache=False)
            for bi, ri in enumerate(batch_valid_ri):
                r = rows[ri]
                lp = offsets_pad[bi]
                ids = batch_ids[bi]
                resp_pos = batch_resp_pos[bi]
                rel_offs = batch_rel_offs[bi]
                n_r = len(resp_pos)
                resp_idx_t = torch.tensor([p + lp for p in resp_pos], dtype=torch.long, device=dev)

                # Canon tokens & tfidf_w
                ck_list = []
                tw_arr = np.zeros(n_r, dtype=np.float32)
                for ii, pos in enumerate(resp_pos):
                    ck, tw = get_tok_info(ids[pos])
                    ck_list.append(ck)
                    tw_arr[ii] = tw

                # Project all layers once for this row: dots_all (L, n_r, 4), cos_all (L, n_r, 4)
                dots_l = []
                cos_l = []
                for l in range(n_layers):
                    h_r = out.hidden_states[l + 1][bi, resp_idx_t].float()  # (n_r, D)
                    norms_r = h_r.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    dr = h_r @ V_gpu[l].T  # (n_r, 4)
                    cr = dr / norms_r
                    dots_l.append(dr.cpu().numpy())
                    cos_l.append(cr.cpu().numpy())
                dots_all = np.stack(dots_l, axis=0)  # (L, n_r, 4)
                cos_all = np.stack(cos_l, axis=0)    # (L, n_r, 4)

                # Precompute tfidf-only masks once
                tfidf_masks = build_tfidf_and_masks(tw_arr, judge_sal=None)
                base_dp = {}
                base_cp = {}
                for m in ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50"):
                    ix = tfidf_masks[m]
                    base_dp[m] = dots_all[:, ix, :].mean(axis=1).astype(np.float32)
                    base_cp[m] = cos_all[:, ix, :].mean(axis=1).astype(np.float32)

                qe_indices = [EMOS.index(r["emotion"])] if r["arm"] == "steer" else list(range(4))
                true_y = 0 if r["arm"] == "unsteered" else 1
                true_e_idx = -1 if r["arm"] == "unsteered" else EMOS.index(r["emotion"])

                for qe_idx in qe_indices:
                    if (ri, qe_idx) not in j_sal_cache:
                        continue
                    j_rel, j_sal = j_sal_cache[(ri, qe_idx)]
                    b_sal, is_exact = align_saliency_to_bare(rel_offs, j_rel, j_sal)
                    b_exact_align += int(is_exact)
                    b_total_align += 1

                    k10 = max(1, math.ceil(0.10 * n_r))
                    sal_ix = np.argsort(-b_sal, kind="stable")[:k10]
                    sal_dp = dots_all[:, sal_ix, :].mean(axis=1).astype(np.float32)
                    sal_cp = cos_all[:, sal_ix, :].mean(axis=1).astype(np.float32)

                    for m in ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50"):
                        b_pooled[m]["dot"].append(base_dp[m])
                        b_pooled[m]["cos"].append(base_cp[m])
                    b_pooled["judge_salient10"]["dot"].append(sal_dp)
                    b_pooled["judge_salient10"]["cos"].append(sal_cp)
                    b_meta.append((ri, qe_idx, true_y, true_e_idx, r["prompt_id"]))

                    bucket = b_tok_steer[qe_idx] if true_y == 1 else b_tok_unst[qe_idx]
                    bucket["ck"].extend(ck_list)
                    bucket["tw"].append(tw_arr)
                    bucket["sal"].append(b_sal)
                    # transpose (L, n_r) -> (n_r, L)
                    bucket["dot"].append(dots_all[:, :, qe_idx].T.astype(np.float16))
                    bucket["cos"].append(cos_all[:, :, qe_idx].T.astype(np.float16))
            del out, in_ids, att_m

        if (start + bs) % 160 < bs or (start + bs) >= n_rows:
            print(f"  [{pname}] bare_reading {min(start + bs, n_rows)}/{n_rows} ({time.time() - t_b:.1f}s)", flush=True)

    # Free GPU memory before CPU analysis
    del model, V_gpu, yes_ids, no_ids, emb_layer
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # CPU ANALYSIS
    # -------------------------------------------------------------------------
    print(f"[{pname}] Running CPU analysis across all {n_layers} layers...", flush=True)
    # 1. Judge logit sanity baseline (exact yes/no score on matched q_emo)
    judge_baseline = {}
    j_meta_qe = np.array([m[1] for m in j_meta], dtype=np.int64)
    j_meta_y = np.array([m[2] for m in j_meta], dtype=np.int64)
    j_meta_te = np.array([m[3] for m in j_meta], dtype=np.int64)
    j_meta_pid = [m[4] for m in j_meta]
    j_meta_logit = np.array([m[5] for m in j_meta], dtype=np.float64)
    for ei, e in enumerate(EMOS):
        ix = np.where(j_meta_qe == ei)[0]
        pids_e = [j_meta_pid[i] for i in ix]
        judge_baseline[e] = fast_binary_metrics(j_meta_logit[ix], j_meta_y[ix], pids_e, with_ci=True, B=200)
    judge_baseline["pooled_mean"] = {
        "k1_auc": float(np.mean([judge_baseline[e]["k1_auc"] for e in EMOS])),
        "k20_auc": float(np.mean([judge_baseline[e]["k20_auc"] for e in EMOS])),
        "mean_delta": float(np.mean([judge_baseline[e]["mean_delta"] for e in EMOS])),
    }
    print(
        f"  [{pname}] Judge Yes/No baseline: pooled k1={judge_baseline['pooled_mean']['k1_auc']:.4f} "
        f"k20={judge_baseline['pooled_mean']['k20_auc']:.4f}",
        flush=True,
    )

    def summarize_reading(reading_name, meta_list, pooled_dict, masks_list, tok_steer, tok_unst):
        qe_arr = np.array([m[1] for m in meta_list], dtype=np.int64)
        y_arr = np.array([m[2] for m in meta_list], dtype=np.int64)
        pid_list = [m[4] for m in meta_list]
        arrs = {
            m: {
                met: np.stack(pooled_dict[m][met], axis=0)  # (N_pass, L, 4)
                for met in ("dot", "cos")
            }
            for m in masks_list
        }

        # Layer-by-layer curves (pooled_mean & per_emotion)
        curves = {}
        for m in masks_list:
            curves[m] = {}
            for met in ("dot", "cos"):
                data = arrs[m][met]
                pooled_curve = []
                per_e_curves = {e: [] for e in EMOS}
                for l in range(n_layers):
                    e_k1, e_k20, e_del = [], [], []
                    for ei, e in enumerate(EMOS):
                        ix = np.where(qe_arr == ei)[0]
                        pids_e = [pid_list[i] for i in ix]
                        bm = fast_binary_metrics(data[ix, l, ei], y_arr[ix], pids_e, with_ci=False)
                        per_e_curves[e].append({"layer": l, **bm})
                        e_k1.append(bm["k1_auc"])
                        e_k20.append(bm["k20_auc"])
                        e_del.append(bm["mean_delta"])
                    pooled_curve.append({
                        "layer": l,
                        "k1_auc": float(np.mean(e_k1)),
                        "k20_auc": float(np.mean(e_k20)),
                        "mean_delta": float(np.mean(e_del)),
                    })
                curves[m][met] = {
                    "pooled_mean": pooled_curve,
                    "per_emotion": per_e_curves,
                }

        # Peak layers (by pooled_mean k1_auc dot)
        pk_all = max(curves["all_resp"]["dot"]["pooled_mean"], key=lambda x: x["k1_auc"])["layer"]
        pk_sal = max(curves["judge_salient10"]["dot"]["pooled_mean"], key=lambda x: x["k1_auc"])["layer"]
        pk_pos = max(curves["tfidf_pos10"]["dot"]["pooled_mean"], key=lambda x: x["k1_auc"])["layer"]
        peaks = {
            "peak_layer_all_resp": int(pk_all),
            "peak_layer_judge_sal10": int(pk_sal),
            "peak_layer_tfidf_pos10": int(pk_pos),
        }

        # Detailed CI summary at key layers
        key_layers = sorted({l_inj, pk_all, pk_sal})
        key_summary = {}
        for l in key_layers:
            lk = f"L{l}"
            key_summary[lk] = {}
            for m in masks_list:
                key_summary[lk][m] = {}
                for met in ("dot", "cos"):
                    data = arrs[m][met]
                    per_e = {}
                    for ei, e in enumerate(EMOS):
                        ix = np.where(qe_arr == ei)[0]
                        pids_e = [pid_list[i] for i in ix]
                        per_e[e] = fast_binary_metrics(data[ix, l, ei], y_arr[ix], pids_e, with_ci=True, B=200)
                    key_summary[lk][m][met] = {
                        "pooled_mean": {
                            "k1_auc": float(np.mean([per_e[e]["k1_auc"] for e in EMOS])),
                            "k20_auc": float(np.mean([per_e[e]["k20_auc"] for e in EMOS])),
                            "mean_delta": float(np.mean([per_e[e]["mean_delta"] for e in EMOS])),
                        },
                        "per_emotion": per_e,
                    }

        # Full (n_layers, 4, 4) emotion alignment matrices for ALL masks across ALL layers
        # Vectorized via pack_by_prompt + sample_bags_vec for exact k=20 AUC parity.
        full_matrices_4x4 = {"emotions": list(EMOS)}
        diag_idx = np.arange(4)
        off_mask = ~np.eye(4, dtype=bool)
        for m in masks_list:
            full_matrices_4x4[m] = {}
            for met in ("dot", "cos"):
                data = arrs[m][met]  # (N_pass, L, 4)
                k1_mat = np.full((n_layers, 4, 4), np.nan, dtype=np.float64)
                k20_mat = np.full((n_layers, 4, 4), np.nan, dtype=np.float64)
                del_mat = np.full((n_layers, 4, 4), np.nan, dtype=np.float64)
                for te_i in range(4):
                    ix = np.where(qe_arr == te_i)[0]
                    ys_e = y_arr[ix]
                    pids_e = [pid_list[i] for i in ix]
                    if len(np.unique(ys_e)) < 2:
                        continue
                    sub = data[ix].reshape(len(ix), n_layers * 4)  # (N_te, L*4)
                    # Exact mean_delta
                    del_flat = sub[ys_e == 1].mean(axis=0) - sub[ys_e == 0].mean(axis=0)
                    del_mat[:, te_i, :] = del_flat.reshape(n_layers, 4)
                    # Exact k=1 AUC
                    for l in range(n_layers):
                        for pe_i in range(4):
                            k1_mat[l, te_i, pe_i] = float(roc_auc_score(ys_e, sub[:, l * 4 + pe_i]))
                    # Exact vectorized k=20 bag AUC (same pack_by_prompt/sample_bags_vec as stage0_audit)
                    _, packed = pack_by_prompt(sub, ys_e, pids_e)
                    pts, lab = sample_bags_vec(packed, 20, n_bags=2000, rng=np.random.default_rng(0))
                    if pts is not None and len(np.unique(lab)) >= 2:
                        for l in range(n_layers):
                            for pe_i in range(4):
                                k20_mat[l, te_i, pe_i] = float(roc_auc_score(lab, pts[:, l * 4 + pe_i]))

                def _diag_off_summary(mat):
                    d_m = [float(np.nanmean(mat[l, diag_idx, diag_idx])) for l in range(n_layers)]
                    o_m = [float(np.nanmean(mat[l][off_mask])) for l in range(n_layers)]
                    c_m = [d - o for d, o in zip(d_m, o_m)]
                    return d_m, o_m, c_m

                k1_d, k1_o, k1_c = _diag_off_summary(k1_mat)
                k20_d, k20_o, k20_c = _diag_off_summary(k20_mat)
                del_d, del_o, del_c = _diag_off_summary(del_mat)
                full_matrices_4x4[m][met] = {
                    "k1_auc": k1_mat.tolist(),
                    "k20_auc": k20_mat.tolist(),
                    "mean_delta": del_mat.tolist(),
                    "diag_mean": {"k1_auc": k1_d, "k20_auc": k20_d, "mean_delta": del_d},
                    "offdiag_mean": {"k1_auc": k1_o, "k20_auc": k20_o, "mean_delta": del_o},
                    "diag_minus_offdiag": {"k1_auc": k1_c, "k20_auc": k20_c, "mean_delta": del_c},
                }

        # Detailed labeled 4x4 emotion alignment matrices at L_inj, pk_all, pk_sal
        matrices_4x4 = {}
        for l in key_layers:
            lk = f"L{l}"
            matrices_4x4[lk] = {}
            for m in masks_list:
                matrices_4x4[lk][m] = {}
                for met in ("dot", "cos"):
                    fm = full_matrices_4x4[m][met]
                    mat = {}
                    for te_i, true_e in enumerate(EMOS):
                        row_d = {}
                        for pe_i, proj_e in enumerate(EMOS):
                            row_d[f"proj_{proj_e}"] = {
                                "k1_auc": fm["k1_auc"][l][te_i][pe_i],
                                "k20_auc": fm["k20_auc"][l][te_i][pe_i],
                                "mean_delta": fm["mean_delta"][l][te_i][pe_i],
                            }
                        mat[true_e] = row_d
                    mat["diag_mean"] = {
                        "k1_auc": fm["diag_mean"]["k1_auc"][l],
                        "k20_auc": fm["diag_mean"]["k20_auc"][l],
                        "mean_delta": fm["diag_mean"]["mean_delta"][l],
                    }
                    mat["offdiag_mean"] = {
                        "k1_auc": fm["offdiag_mean"]["k1_auc"][l],
                        "k20_auc": fm["offdiag_mean"]["k20_auc"][l],
                        "mean_delta": fm["offdiag_mean"]["mean_delta"][l],
                    }
                    mat["diag_minus_offdiag"] = {
                        "k1_auc": fm["diag_minus_offdiag"]["k1_auc"][l],
                        "k20_auc": fm["diag_minus_offdiag"]["k20_auc"][l],
                        "mean_delta": fm["diag_minus_offdiag"]["mean_delta"][l],
                    }
                    matrices_4x4[lk][m][met] = mat

        # Per-token correlations across ALL layers (tfidf_w and judge_saliency vs cos(h_{l,t}, v_e[l]))
        # Compute on combined (steer + unsteered) tokens for each emotion e, AND steer-only tokens.
        tok_corr = {"combined": {}, "steer_only": {}, "tfidf_vs_judge_sal": {}}
        for ei, e in enumerate(EMOS):
            tw_s = np.concatenate(tok_steer[ei]["tw"], axis=0).astype(np.float64)
            sal_s = np.concatenate(tok_steer[ei]["sal"], axis=0).astype(np.float64)
            cos_s = np.concatenate(tok_steer[ei]["cos"], axis=0).astype(np.float32)
            tw_u = np.concatenate(tok_unst[ei]["tw"], axis=0).astype(np.float64)
            sal_u = np.concatenate(tok_unst[ei]["sal"], axis=0).astype(np.float64)
            cos_u = np.concatenate(tok_unst[ei]["cos"], axis=0).astype(np.float32)

            tw_c = np.concatenate([tw_s, tw_u], axis=0)
            sal_c = np.concatenate([sal_s, sal_u], axis=0)
            cos_c = np.concatenate([cos_s, cos_u], axis=0)

            # Direct tfidf_w vs judge_sal correlation
            r_tw_s_comb = fast_pearson(tw_c, sal_c)
            rtw_c = rankdata(tw_c)
            rtw_c_cent = rtw_c - rtw_c.mean()
            rtw_c_norm = float(np.sqrt(np.dot(rtw_c_cent, rtw_c_cent)))
            rsal_c = rankdata(sal_c)
            rsal_c_cent = rsal_c - rsal_c.mean()
            rsal_c_norm = float(np.sqrt(np.dot(rsal_c_cent, rsal_c_cent)))

            rtw_s = rankdata(tw_s)
            rtw_s_cent = rtw_s - rtw_s.mean()
            rtw_s_norm = float(np.sqrt(np.dot(rtw_s_cent, rtw_s_cent)))
            rsal_s = rankdata(sal_s)
            rsal_s_cent = rsal_s - rsal_s.mean()
            rsal_s_norm = float(np.sqrt(np.dot(rsal_s_cent, rsal_s_cent)))

            tok_corr["tfidf_vs_judge_sal"][e] = {
                "n_combined": int(len(tw_c)),
                "n_steer": int(len(tw_s)),
                "combined_pearson": r_tw_s_comb,
                "combined_spearman": fast_spearman_from_ranked_x(rtw_c_cent, rtw_c_norm, sal_c),
                "steer_pearson": fast_pearson(tw_s, sal_s),
                "steer_spearman": fast_spearman_from_ranked_x(rtw_s_cent, rtw_s_norm, sal_s),
            }

            comb_list = []
            st_list = []
            for l in range(n_layers):
                yc = cos_c[:, l].astype(np.float64)
                ys = cos_s[:, l].astype(np.float64)
                comb_list.append({
                    "layer": l,
                    "tfidf_pearson": fast_pearson(tw_c, yc),
                    "tfidf_spearman": fast_spearman_from_ranked_x(rtw_c_cent, rtw_c_norm, yc),
                    "sal_pearson": fast_pearson(sal_c, yc),
                    "sal_spearman": fast_spearman_from_ranked_x(rsal_c_cent, rsal_c_norm, yc),
                })
                st_list.append({
                    "layer": l,
                    "tfidf_pearson": fast_pearson(tw_s, ys),
                    "tfidf_spearman": fast_spearman_from_ranked_x(rtw_s_cent, rtw_s_norm, ys),
                    "sal_pearson": fast_pearson(sal_s, ys),
                    "sal_spearman": fast_spearman_from_ranked_x(rsal_s_cent, rsal_s_norm, ys),
                })
            tok_corr["combined"][e] = comb_list
            tok_corr["steer_only"][e] = st_list

        # Macro-average correlation curve across EMOS
        for grp in ("combined", "steer_only"):
            avg_curve = []
            for l in range(n_layers):
                row_avg = {"layer": l}
                for key in ("tfidf_pearson", "tfidf_spearman", "sal_pearson", "sal_spearman"):
                    vals = [tok_corr[grp][e][l][key] for e in EMOS if tok_corr[grp][e][l][key] is not None]
                    row_avg[key] = float(np.mean(vals)) if vals else None
                avg_curve.append(row_avg)
            tok_corr[grp]["pooled_mean"] = avg_curve

        # Top-15 tokens at L_inj and pk_all (plus pk_sal if distinct)
        top_tokens = {}
        for l in key_layers:
            lk = f"L{l}"
            top_tokens[lk] = {}
            for ei, e in enumerate(EMOS):
                tw_s = np.concatenate(tok_steer[ei]["tw"], axis=0).astype(np.float64)
                sal_s = np.concatenate(tok_steer[ei]["sal"], axis=0).astype(np.float64)
                dot_s = np.concatenate(tok_steer[ei]["dot"], axis=0)[:, l].astype(np.float32)
                cos_s = np.concatenate(tok_steer[ei]["cos"], axis=0)[:, l].astype(np.float32)
                dot_u = np.concatenate(tok_unst[ei]["dot"], axis=0)[:, l].astype(np.float32)
                top_tokens[lk][e] = compute_top_tokens(
                    tok_steer[ei]["ck"],
                    dot_s,
                    cos_s,
                    sal_s,
                    tw_s,
                    list(zip(tok_unst[ei]["ck"], dot_u)),
                    min_count=5,
                    top_k=15,
                )

        # Print concise headline
        for lk in [f"L{l}" for l in key_layers]:
            line_bits = []
            for m in masks_list:
                pm = key_summary[lk][m]["dot"]["pooled_mean"]
                line_bits.append(f"{m}:{pm['k1_auc']:.3f}/{pm['k20_auc']:.3f}")
            print(f"  [{pname} | {reading_name} | {lk}] dot k1/k20 -> " + " | ".join(line_bits), flush=True)

        return {
            "n_passes": len(meta_list),
            "peaks": peaks,
            "key_layers": key_layers,
            "key_summary": key_summary,
            "curves": curves,
            "matrices_4x4": matrices_4x4,
            "full_matrices_4x4": full_matrices_4x4,
            "token_correlations": tok_corr,
            "top_tokens": top_tokens,
        }

    judge_res = summarize_reading("judge_reading", j_meta, j_pooled, MASKS_JUDGE, j_tok_steer, j_tok_unst)
    bare_res = summarize_reading("bare_reading", b_meta, b_pooled, MASKS_COMMON, b_tok_steer, b_tok_unst)

    elapsed_s = float(time.time() - t0)
    log_step(steps_file, f"DONE_{pname} ({elapsed_s:.1f}s)")

    return {
        "pair": pname,
        "reader_model": pair_cfg["reader_model"],
        "source_file": pair_cfg["source_file"],
        "dir_path": pair_cfg["dir_path"],
        "n_layers": n_layers,
        "d_model": d_model,
        "l_inj": l_inj,
        "n_rows": n_rows,
        "n_prompts": n_prompts,
        "arm_counts": dict(arm_counts),
        "append_tid": append_tid,
        "smoke_gate": smoke_res,
        "mask_definitions": {
            "all_resp": "uniform mean over all response tokens",
            "tfidf_pos10": "top max(1, ceil(0.10 * n_resp)) response tokens by +tfidf_w(t) from cpu_bridge.json bridge_maps['tfidf_weights_L0'] (train-only)",
            "tfidf_neg10": "top max(1, ceil(0.10 * n_resp)) response tokens by -tfidf_w(t)",
            "tfidf_bg50": "smallest 50% (max(1, ceil(0.50 * n_resp))) response tokens by |tfidf_w(t)|",
            "judge_salient10": "top max(1, ceil(0.10 * n_resp)) response tokens by |e_t . d(logit_Yes - logit_No)/de_t|",
            "final_judge_tok": "final Yes/No prompt token position (judge_reading only)",
        },
        "diagnostics": {
            "skipped_judge_passes": skipped_j,
            "skipped_bare_rows": skipped_b,
            "n_resp_tokens_judge": n_tok_total_j,
            "tfidf_lookup_hit_rate": float(n_tok_tfidf_hit_j / max(1, n_tok_total_j)),
            "tfidf_nonzero_rate": float(n_tok_tfidf_nz_j / max(1, n_tok_total_j)),
            "bare_saliency_exact_align_rate": float(b_exact_align / max(1, b_total_align)),
            "mean_mask_jaccard_steered": {k: float(np.mean(v)) for k, v in jac_accum.items()},
        },
        "judge_yesno_baseline": judge_baseline,
        "judge_reading": judge_res,
        "bare_reading": bare_res,
        "elapsed_s": elapsed_s,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/token_dir_map"))
    ap.add_argument("--steps_file", default=str(ROOT / "runs/paper/token_dir_map/STEPS_tdm"))
    ap.add_argument("--max_len", type=int, default=1280)
    ap.add_argument("--max_resp_chars", type=int, default=2200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"

    if res_path.exists():
        payload = json.loads(res_path.read_text())
    else:
        payload = {
            "experiment": "token_dir_mapping_probe",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pairs": {},
        }

    log_step(args.steps_file, "STARTED_TOKEN_DIR_MAP")
    pmap = load_prompts_map()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))
    cb = json.loads((ROOT / "runs/paper/endstateA/cpu_bridge.json").read_text())
    tfidf_map = cb["bridge_maps"]["tfidf_weights_L0"]
    print(f"Loaded prompts={len(pmap)}, tfidf_weights_L0 keys={len(tfidf_map)}", flush=True)

    for pair_cfg in PAIRS:
        pname = pair_cfg["name"]
        if pname in payload.get("pairs", {}):
            print(f"[SKIP] {pname} already in results.json", flush=True)
            continue
        pair_res = analyze_reader_pair(
            pair_cfg=pair_cfg,
            pmap=pmap,
            tfidf_map=tfidf_map,
            masker=masker,
            max_len=args.max_len,
            max_resp_chars=args.max_resp_chars,
            steps_file=args.steps_file,
        )
        payload["pairs"][pname] = pair_res
        save_json_atomic(res_path, payload)
        print(f"[SAVED] {res_path} with completed pair={pname}", flush=True)

    log_step(args.steps_file, "ALL_DONE_TOKEN_DIR_MAP")


if __name__ == "__main__":
    main()

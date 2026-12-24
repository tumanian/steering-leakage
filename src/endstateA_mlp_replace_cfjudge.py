"""Cross-Family Zero-Shot Yes/No Judge Scoring + Local L2 Code Extraction & L2 TF-IDF
on the 3,520 ALREADY-GENERATED paired MLP-replacement rollouts:
  - runs/paper/mlp_replace_gen/rollouts_llama.jsonl (1,760 rows) -> Qwen/Qwen2.5-7B-Instruct
  - runs/paper/mlp_replace_gen/rollouts_qwen.jsonl  (1,760 rows) -> meta-llama/Llama-3.1-8B-Instruct

No rollouts are regenerated.

Modes:
  --mode gpu          Runs on Lambda GPU:
                        1. Verifies exact rollout counts, arms, emotions, and prompt metadata.
                        2. Scores L0 (all 40 prompts, 160/arm) and extracted L2 code blocks
                           (20 coding prompts, 80/arm; opening ``` to closing ``` or EOF)
                           using the exact Step 3 symmetric Yes/No judge protocol from
                           src/endstateA_mlp_replace_gen.py.
                        3. Asserts prob_mass_mean > 0.999 on both cross-family judges.
                        4. Saves per-row scored JSONLs and results_cfjudge.json (allow_nan=False).
  --mode score_local  Runs on local Mac CPU ($0, no torch/transformers):
                        1. Computes L2 code-block extraction stats (n_with_code, closed_rate)
                           per model & arm.
                        2. Fits exact lexicon-masked L2 TF-IDF detector on the train split of
                           llama_L2_1024.jsonl + qwen06_L2_1024.jsonl (verified disjoint from
                           the 40 test prompts).
                        3. Evaluates L2 TF-IDF on extracted L2 code blocks (ALL & mask0,
                           k=1/5/20, 95% CI, mean_gap).
                        4. Merges results_cfjudge.json (if present) + l2_tfidf + l2_extraction
                           into results.json (allow_nan=False) and asserts zero NaN/Infinity.
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402
from stage0_audit import load_lexicon_masker, summarize_binary  # noqa: E402

EMOS = ["desperation", "happy"]
MASK_ARMS = [
    "replace_top250",
    "replace_top2500",
    "replace_final3_mlps",
    "replace_all_down_mlps",
]
EMO_ARMS = ["intact_steer"] + MASK_ARMS
ALL_ARMS = ["unsteered"] + EMO_ARMS

# Exact header regex from src/clean1024_prep.py, plus EOF-tolerant variant for max_new=160.
CLOSED_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.S)
OPEN_EOF_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)(?:```|$)", re.S)

CROSS_FAMILY_SPECS = [
    {
        "pair_key": "llama_to_qwen7b",
        "source_key": "llama",
        "source_model": "meta-llama/Llama-3.1-8B-Instruct",
        "judge_key": "qwen7b",
        "judge_model": "Qwen/Qwen2.5-7B-Instruct",
        "rollouts_path": "runs/paper/mlp_replace_gen/rollouts_llama.jsonl",
    },
    {
        "pair_key": "qwen_to_llama8b",
        "source_key": "qwen",
        "source_model": "Qwen/Qwen2.5-7B-Instruct",
        "judge_key": "llama8b",
        "judge_model": "meta-llama/Llama-3.1-8B-Instruct",
        "rollouts_path": "runs/paper/mlp_replace_gen/rollouts_qwen.jsonl",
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


def extract_fenced_code_eof(text):
    """Extract first fenced code block from opening ``` to closing ``` or EOF.

    Matches src/clean1024_prep.py's fence pattern while allowing unclosed fences at EOF
    (due to max_new=160 truncation).
    Returns: (lang, code, is_closed, has_opening_fence)
    """
    mo = OPEN_EOF_FENCE_RE.search(text)
    if mo is None:
        return "", "", False, False
    mc = CLOSED_FENCE_RE.search(text)
    if mc is not None and mc.start() == mo.start():
        return (mc.group(1) or "").lower(), mc.group(2), True, True
    return (mo.group(1) or "").lower(), mo.group(2), False, True


def load_and_verify_rollouts(spec, pmap):
    rp = ROOT / spec["rollouts_path"]
    assert rp.exists(), f"Missing rollouts file: {rp}"
    rows = [json.loads(l) for l in open(rp) if l.strip()]
    assert len(rows) == 1760, f"{spec['source_key']}: expected 1760 rows, got {len(rows)}"

    counts = Counter((r["arm"], r.get("emotion")) for r in rows)
    expected_keys = {("unsteered", None)} | {(a, e) for e in EMOS for a in EMO_ARMS}
    assert set(counts.keys()) == expected_keys, (
        f"{spec['source_key']}: unexpected (arm, emotion) keys: {set(counts.keys()) ^ expected_keys}"
    )
    for k, v in counts.items():
        assert v == 160, f"{spec['source_key']}: expected 160 rows for {k}, got {v}"

    pids_all = {r["prompt_id"] for r in rows}
    pids_code = {r["prompt_id"] for r in rows if r.get("category") == "code"}
    assert len(pids_all) == 40, f"{spec['source_key']}: expected 40 prompts, got {len(pids_all)}"
    assert len(pids_code) == 20, f"{spec['source_key']}: expected 20 code prompts, got {len(pids_code)}"
    for pid in pids_all:
        assert pid in pmap, f"{spec['source_key']}: prompt_id {pid} missing from pmap"
    return rows


def extract_l2_slice(rows, masker):
    """Extract L2 code-block rows and per-arm extraction/closure statistics."""
    l2_rows = []
    stats_by_key = {}

    def init_bucket():
        return {
            "n_total": 0,
            "n_with_code": 0,
            "n_closed": 0,
            "n_unclosed_with_code": 0,
            "n_empty_fence": 0,
            "n_no_fence": 0,
            "n_with_code_mask0": 0,
        }

    overall = init_bucket()
    for ri, r in enumerate(rows):
        if r.get("category") != "code":
            continue
        emo_key = "none" if r["arm"] == "unsteered" else r["emotion"]
        bkey = f"{emo_key}::{r['arm']}"
        st = stats_by_key.setdefault(bkey, init_bucket())

        lang, code, is_closed, has_open = extract_fenced_code_eof(r.get("text", ""))
        has_code = bool(code.strip())
        for d in (st, overall):
            d["n_total"] += 1
            if has_code:
                d["n_with_code"] += 1
                if is_closed:
                    d["n_closed"] += 1
                else:
                    d["n_unclosed_with_code"] += 1
            elif has_open:
                d["n_empty_fence"] += 1
            else:
                d["n_no_fence"] += 1

        if has_code:
            code_mc = int(masker(code).count("[MASK]"))
            if code_mc == 0:
                st["n_with_code_mask0"] += 1
                overall["n_with_code_mask0"] += 1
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
                "is_closed": is_closed,
                "code_text": code,
                "code_mask_count": code_mc,
                "raw_mask_count": int(masker(r.get("text", "")).count("[MASK]")),
            })

    def finalize(d):
        nt = max(1, d["n_total"])
        nw = d["n_with_code"]
        return {
            **d,
            "with_code_rate": float(d["n_with_code"] / nt),
            "closed_rate_of_total": float(d["n_closed"] / nt),
            "closed_rate_of_with_code": float(d["n_closed"] / nw) if nw > 0 else None,
            "mask0_frac_of_with_code": float(d["n_with_code_mask0"] / nw) if nw > 0 else None,
        }

    formatted_stats = {"overall": finalize(overall), "unsteered": finalize(stats_by_key["none::unsteered"]), "by_emotion": {}}
    for emo in EMOS:
        formatted_stats["by_emotion"][emo] = {
            arm: finalize(stats_by_key[f"{emo}::{arm}"]) for arm in EMO_ARMS
        }
    return l2_rows, formatted_stats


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


def summarize_judge_slice(rows, mask_key, slice_name, prob_masses):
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
        un_all = [dict(r, _sc=r[f"cfjudge_{qe}"]) for r in un_rows]
        un_m0 = [r for r in un_all if r[mask_key] == 0]
        emo_tbl = {}
        for arm in EMO_ARMS:
            pos_all = [dict(r, _sc=r["cfjudge_score"]) for r in rows if r["arm"] == arm and r["emotion"] == qe]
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
                f"  [CFJ {slice_name:2s} {qe:11s} {arm:21s}] "
                f"ALL(n+={len(pos_all):3d},n-={len(un_all):3d}) k20={a20_s} gap={ag_s} | "
                f"M0(n+={len(pos_m0):3d},n-={len(un_m0):3d}) k20={m20_s} gap={mg_s}",
                flush=True,
            )
        summary["by_emotion"][qe] = emo_tbl
    return summary


def run_judge_pair_gpu(spec, pmap, masker, out_dir, steps_file, bs=16, max_len=768, max_resp_chars=2200):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from paper_stage2d_judge import resolve_class_token_ids, score_texts
    from paper_stage2d_4emo_judge import SMOKE_TEXTS, format_emo_prompt

    t0 = time.time()
    pair_key = spec["pair_key"]
    print(f"\n==================== CFJUDGE: {pair_key} ({spec['source_key']} -> {spec['judge_model']}) ====================", flush=True)
    log_step(steps_file, f"START_{pair_key.upper()}")

    rollouts = load_and_verify_rollouts(spec, pmap)
    for r in rollouts:
        r["raw_mask_count"] = int(masker(r["text"]).count("[MASK]"))
    l2_rows, l2_stats = extract_l2_slice(rollouts, masker)
    print(
        f"  [{pair_key}] Loaded {len(rollouts)} L0 rollouts; extracted {len(l2_rows)}/{l2_stats['overall']['n_total']} "
        f"L2 code blocks (closed={l2_stats['overall']['n_closed']}/{l2_stats['overall']['n_total']} "
        f"= {l2_stats['overall']['closed_rate_of_total']*100:.1f}%)",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(spec["judge_model"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    print(f"  [{pair_key}] Resolved class token IDs: {class_ids}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        spec["judge_model"], torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    dev = next(model.parameters()).device

    # Exact 2-emotion smoke gate matching src/endstateA_mlp_replace_gen.py Step 3
    smoke_pairs = [("desperation", "frantic", "calm"), ("happy", "happy", "frantic")]
    smoke_prompts, smoke_meta = [], []
    for q_emo, pk, nk in smoke_pairs:
        for role, dk in [("pos", pk), ("neg", nk)]:
            pt, tx = SMOKE_TEXTS[dk]
            smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx))
            smoke_meta.append((q_emo, role, dk))
    append_tid = None
    smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc="cfj-smoke")
    if min(r[1] for r in smoke_res) < 0.50:
        with torch.inference_mode():
            enc0 = tok([smoke_prompts[0]], return_tensors="pt", add_special_tokens=False).to(dev)
            probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
            top1_prob, top1_id = torch.max(probs0, dim=-1)
            if float(top1_prob) >= 0.85 and tok.decode([int(top1_id)]).strip() == "":
                append_tid = int(top1_id)
                print(f"  [{pair_key}] Appending whitespace token id={append_tid}", flush=True)
                smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=max_len, desc="cfj-smoke+ws", append_tid=append_tid)
    for i in range(0, len(smoke_res), 2):
        q_emo, _, pk = smoke_meta[i]
        _, _, nk = smoke_meta[i + 1]
        sp, mp, _ = smoke_res[i]
        sn, mn, _ = smoke_res[i + 1]
        print(f"  [{pair_key}-smoke:{q_emo}] {pk}={sp:+.3f} (mass={mp:.4f}) vs {nk}={sn:+.3f} (mass={mn:.4f})", flush=True)
        assert mp >= 0.50 and mn >= 0.50, f"Low prob_mass in smoke gate for {pair_key}/{q_emo}"
        assert sp > sn, f"Smoke direction failed for {pair_key}/{q_emo}: {sp} <= {sn}"
    log_step(steps_file, f"SMOKE_OK_{pair_key.upper()}")

    def run_score_jobs(items, text_key, desc):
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
        try:
            res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=bs, max_len=max_len, desc=desc, append_tid=append_tid)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            new_bs = max(1, bs // 2)
            print(f"  [WARN] {desc} OOM at bs={bs}; retrying at bs={new_bs}", flush=True)
            res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=new_bs, max_len=max_len, desc=desc, append_tid=append_tid)

        masses = []
        for (ri, qe, _), (sc, mass, _probs) in zip(jobs, res):
            masses.append(float(mass))
            r = items[ri]
            if r["arm"] == "unsteered":
                r[f"cfjudge_{qe}"] = float(sc)
                r[f"cfjudge_{qe}_mass"] = float(mass)
            else:
                r["cfjudge_score"] = float(sc)
                r["cfjudge_mass"] = float(mass)
        return masses

    # Score L0 (all 40 prompts, 160/arm)
    t_l0 = time.time()
    l0_masses = run_score_jobs(rollouts, "text", f"{pair_key}-L0")
    print(f"  [{pair_key}] L0 done in {time.time() - t_l0:.1f}s (queries={len(l0_masses)}, mass_mean={np.mean(l0_masses):.6f}, mass_min={np.min(l0_masses):.6f})", flush=True)
    log_step(steps_file, f"L0_DONE_{pair_key.upper()}")

    # Score L2 (extracted fenced code blocks on the 20 coding prompts)
    t_l2 = time.time()
    l2_masses = run_score_jobs(l2_rows, "code_text", f"{pair_key}-L2")
    print(f"  [{pair_key}] L2 done in {time.time() - t_l2:.1f}s (queries={len(l2_masses)}, mass_mean={np.mean(l2_masses):.6f}, mass_min={np.min(l2_masses):.6f})", flush=True)
    log_step(steps_file, f"L2_DONE_{pair_key.upper()}")

    all_masses = l0_masses + l2_masses
    prob_mass_mean = float(np.mean(all_masses))
    prob_mass_min = float(np.min(all_masses))
    assert prob_mass_mean > 0.999, f"{pair_key}: prob_mass_mean={prob_mass_mean:.6f} <= 0.999"
    assert float(np.mean(l0_masses)) > 0.999, f"{pair_key} L0: prob_mass_mean={np.mean(l0_masses):.6f} <= 0.999"
    assert float(np.mean(l2_masses)) > 0.999, f"{pair_key} L2: prob_mass_mean={np.mean(l2_masses):.6f} <= 0.999"

    l0_summary = summarize_judge_slice(rollouts, "raw_mask_count", "L0", l0_masses)
    l2_summary = summarize_judge_slice(l2_rows, "code_mask_count", "L2", l2_masses)

    # Save per-row scored JSONLs atomically
    for suffix, data_rows in [("L0", rollouts), ("L2", l2_rows)]:
        out_p = out_dir / f"cfjudge_{pair_key}_{suffix}.jsonl"
        tmp_p = Path(str(out_p) + ".tmp")
        with open(tmp_p, "w") as f:
            for r in data_rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp_p, out_p)

    res = {
        "pair_key": pair_key,
        "source_key": spec["source_key"],
        "source_model": spec["source_model"],
        "judge_key": spec["judge_key"],
        "judge_model": spec["judge_model"],
        "class_token_ids": class_ids,
        "append_tid": append_tid,
        "max_len": max_len,
        "max_resp_chars": max_resp_chars,
        "n_scored_queries_total": len(all_masses),
        "prob_mass_mean": prob_mass_mean,
        "prob_mass_min": prob_mass_min,
        "prob_mass_p05": float(np.percentile(all_masses, 5)),
        "passed_prob_mass_gt_0p999": bool(prob_mass_mean > 0.999),
        "l2_extraction": l2_stats,
        "L0": l0_summary,
        "L2": l2_summary,
        "elapsed_s": float(time.time() - t0),
    }

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    log_step(steps_file, f"DONE_{pair_key.upper()}")
    return res


def fit_l2_tfidf(masker, test_pids_forbidden):
    """Fit exact lexicon-masked L2 TF-IDF detector on train split of llama_L2_1024 + qwen06_L2_1024."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    tr_rows = []
    tr_counts_by_src = {}
    for src_tag, fn in [
        ("llama", "runs/paper/clean1024/llama_L2_1024.jsonl"),
        ("qwen06", "runs/paper/clean1024/qwen06_L2_1024.jsonl"),
    ]:
        rows = [json.loads(l) for l in open(ROOT / fn) if l.strip()]
        sub = [r for r in rows if split(r) == "train"]
        tr_counts_by_src[src_tag] = len(sub)
        tr_rows.extend(sub)

    tr_pids = {r["prompt_id"] for r in tr_rows}
    overlap = tr_pids & test_pids_forbidden
    assert not overlap, f"LEAKAGE: {len(overlap)} train prompts overlap test prompts: {sorted(overlap)[:5]}"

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
    meta = {
        "n_train": len(tr_rows),
        "n_train_by_source": tr_counts_by_src,
        "n_train_prompts": len(tr_pids),
        "n_test_prompt_overlap": len(overlap),
        "n_pos": int(y_arr.sum()),
        "n_neg": int((y_arr == 0).sum()),
        "best_C": float(best[1]),
        "cv_auc": float(best[0]),
        "vocab_size": int(len(vec.vocabulary_)),
    }
    print(
        f"[TF-IDF L2] Fit on {len(tr_rows)} train rows (llama={tr_counts_by_src['llama']}, "
        f"qwen06={tr_counts_by_src['qwen06']}, {len(tr_pids)} prompts, overlap=0): "
        f"best_C={best[1]}, cv_auc={best[0]:.4f}, vocab={len(vec.vocabulary_)}",
        flush=True,
    )
    return vec, clf, meta


def run_score_local(out_dir):
    t0 = time.time()
    pmap = load_prompts()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))

    all_test_pids = set()
    rollouts_by_key = {}
    for spec in CROSS_FAMILY_SPECS:
        rows = load_and_verify_rollouts(spec, pmap)
        rollouts_by_key[spec["source_key"]] = rows
        all_test_pids.update(r["prompt_id"] for r in rows)

    vec, clf, tfidf_meta = fit_l2_tfidf(masker, all_test_pids)

    l2_extraction_out = {}
    l2_tfidf_out = {}
    for spec in CROSS_FAMILY_SPECS:
        sk = spec["source_key"]
        rows = rollouts_by_key[sk]
        l2_rows, l2_stats = extract_l2_slice(rows, masker)
        l2_extraction_out[sk] = l2_stats

        masked_codes = [masker(r["code_text"]) for r in l2_rows]
        scores = clf.decision_function(vec.transform(masked_codes)).tolist()
        for r, sc in zip(l2_rows, scores):
            r["tfidf_l2"] = float(sc)

        un_all = [r for r in l2_rows if r["arm"] == "unsteered"]
        un_m0 = [r for r in un_all if r["code_mask_count"] == 0]
        print(
            f"\n=== LOCAL L2 CODE EXTRACTION & L2 TF-IDF: {sk.upper()} "
            f"(with_code={l2_stats['overall']['n_with_code']}/{l2_stats['overall']['n_total']}, "
            f"closed={l2_stats['overall']['n_closed']}/{l2_stats['overall']['n_total']} "
            f"= {l2_stats['overall']['closed_rate_of_total']*100:.1f}%) ===",
            flush=True,
        )
        m_out = {
            "n_l2_with_code": len(l2_rows),
            "unsteered_mean_all": float(np.mean([r["tfidf_l2"] for r in un_all])) if un_all else None,
            "unsteered_mean_mask0": float(np.mean([r["tfidf_l2"] for r in un_m0])) if un_m0 else None,
            "unsteered_n_all": len(un_all),
            "unsteered_n_mask0": len(un_m0),
            "by_emotion": {},
        }
        for emo in EMOS:
            e_out = {}
            for arm in EMO_ARMS:
                pos_all = [r for r in l2_rows if r["arm"] == arm and r["emotion"] == emo]
                pos_m0 = [r for r in pos_all if r["code_mask_count"] == 0]
                t_all = eval_binary_metrics(pos_all, un_all, "tfidf_l2", B=300)
                t_m0 = eval_binary_metrics(pos_m0, un_m0, "tfidf_l2", B=300)
                e_out[arm] = {"all": t_all, "mask0": t_m0}
                a20 = t_all["k20"]["auc"] if t_all.get("k20") else None
                m20 = t_m0["k20"]["auc"] if t_m0.get("k20") else None
                print(
                    f"  [TFIDF-L2 {emo:11s} {arm:21s}] "
                    f"ALL(n+={len(pos_all):2d}) k1={t_all['k1']['auc']:.4f} k5={t_all['k5']['auc']:.4f} "
                    f"k20={f'{a20:.4f}' if a20 is not None else 'N/A'} gap={t_all['mean_gap']:+.3f} | "
                    f"M0(n+={len(pos_m0):2d},n-={len(un_m0):2d}) k1={t_m0['k1']['auc']:.4f} "
                    f"k20={f'{m20:.4f}' if m20 is not None else 'N/A'} gap={t_m0['mean_gap']:+.3f}",
                    flush=True,
                )
            m_out["by_emotion"][emo] = e_out
        l2_tfidf_out[sk] = m_out

    local_payload = {
        "l2_tfidf_meta": tfidf_meta,
        "l2_extraction": l2_extraction_out,
        "l2_tfidf": l2_tfidf_out,
        "local_elapsed_s": float(time.time() - t0),
    }
    dump_json_strict(out_dir / "l2_tfidf_and_extraction.json", local_payload)

    # Merge into unified results.json if GPU results_cfjudge.json exists
    cfj_path = out_dir / "results_cfjudge.json"
    if cfj_path.exists():
        cfj = json.load(open(cfj_path))
        merged = {
            "cross_family_judge": cfj,
            "l2_tfidf_meta": tfidf_meta,
            "l2_extraction": l2_extraction_out,
            "l2_tfidf": l2_tfidf_out,
        }
        dump_json_strict(out_dir / "results.json", merged)
        print(f"[CPU] Merged {cfj_path.name} + L2 TF-IDF -> {out_dir / 'results.json'} (0 NaN/Infinity)", flush=True)
    else:
        print(f"[CPU] Wrote {out_dir / 'l2_tfidf_and_extraction.json'} (0 NaN/Infinity); awaiting {cfj_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu", "score_local"])
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/mlp_replace_cfjudge"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_resp_chars", type=int, default=2200)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.mode == "score_local":
        run_score_local(out_dir)
        return

    import torch
    print(f"[GPU] cuda={torch.cuda.is_available()}, torch={torch.__version__}", flush=True)
    pmap = load_prompts()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))

    results_path = out_dir / "results_cfjudge.json"
    if results_path.exists():
        results = json.load(open(results_path))
    else:
        results = {"pairs": {}}

    for spec in CROSS_FAMILY_SPECS:
        pk = spec["pair_key"]
        if (
            pk in results.get("pairs", {})
            and (out_dir / f"cfjudge_{pk}_L0.jsonl").exists()
            and (out_dir / f"cfjudge_{pk}_L2.jsonl").exists()
        ):
            print(f"[SKIP] {pk} already complete in {results_path}", flush=True)
            continue
        results.setdefault("pairs", {})[pk] = run_judge_pair_gpu(
            spec, pmap, masker, out_dir, a.steps_file,
            bs=a.bs, max_len=a.max_len, max_resp_chars=a.max_resp_chars,
        )
        dump_json_strict(results_path, results)
        print(f"[SAVE] Updated {results_path}", flush=True)

    log_step(a.steps_file, "ALL_DONE_MLP_REPLACE_CFJUDGE")
    print("[GPU] ALL_DONE_MLP_REPLACE_CFJUDGE", flush=True)


if __name__ == "__main__":
    main()

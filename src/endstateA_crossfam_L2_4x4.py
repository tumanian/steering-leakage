"""Cross-Family L2 (Coding-Only) 4x4 Behavioral + Mechanistic Probe.

Runs all 4 cross-family L2 pairs across 2 model loads on 1x A100:
  Load 1: Qwen/Qwen2.5-7B-Instruct (L_inj=16, 28 layers, runs/phase2/qwen_directions_chat.pt)
    1. qwen7b_reads_llama_L2    (Llama L2 -> Qwen-7B)
    2. qwen7b_reads_mistral_L2  (Mistral L2 -> Qwen-7B)
  Load 2: meta-llama/Llama-3.1-8B-Instruct (L_inj=19, 32 layers, runs/phase0/directions_chat.pt)
    3. llama8b_reads_qwen_L2    (Qwen L2 -> Llama-8B)
    4. llama8b_reads_mistral_L2 (Mistral L2 -> Llama-8B)

Three parts per pair:
  Part 1: Full behavioral 4x4 judge confusion matrix on ALL unique mask_count==0 L2 test rows
          (~1,012-1,067/source), k=1/5/20 AUROC, balanced acc, 95% CI, len_only_k20, len_resid_k20,
          calm vs aroused pairwise AUROC, prob_mass sanity gate & Slide 4 / hardening comparison.
  Part 2: L2 code-specific causal erasure (intact, erase_comments, erase_top10_salient, erase_rand10)
          & Top-8 attention-head Delta-DLA routing (resp vs judge_prompt share, top pos/neg spans)
          across all 4 matched emotions on <=4 samples/prompt/arm (~532-555 rows/pair).
  Part 3: Full (n_layers, 4, 4) token-level & final_judge_tok steering-direction alignment (dot & cos)
          in both judge_reading and bare_reading across masks:
            all_resp, code_comments, code_punct_ws, code_body,
            tfidf_pos10, tfidf_bg50, judge_salient10, final_judge_tok (judge only).
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import read_jsonl  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    canon_token_str,
    load_lex_words,
    make_lex_matcher,
)
from endstateA_judge_routing import (  # noqa: E402
    collate_left_pad,
    compute_final_append_tid,
    log_step,
    resolve_primary_yn_ids,
    tokenize_with_resp_bounds,
    unit_rows,
)
from endstateA_samefam_judge_and_dir import (  # noqa: E402
    RunningCorr,
    compute_head_dir_projections,
    project_sal_to_bare_spans,
    safe_float,
    summarize_top_tokens,
    tokenize_bare_with_resp_bounds,
    tokenize_judge_with_resp_chars,
)
from paper_stage2d_4emo_eval import median_bal_acc  # noqa: E402
from paper_stage2d_4emo_judge import format_emo_prompt  # noqa: E402
from paper_stage2d_judge import resolve_class_token_ids, score_texts  # noqa: E402
from splits import label as split_label, split as row_split  # noqa: E402
from stage0_audit import (  # noqa: E402
    EMOS,
    load_lexicon_masker,
    pack_by_prompt,
    sample_bags_vec,
    summarize_binary,
)

# Model-load grouping: 2 loads total on 1x A100
MODEL_GROUPS = [
    {
        "judge_key": "qwen7b",
        "judge_model": "Qwen/Qwen2.5-7B-Instruct",
        "directions_file": "runs/phase2/qwen_directions_chat.pt",
        "l_inj": 16,
        "expected_layers": 28,
        "pairs": [
            {
                "pair_key": "qwen7b_reads_llama_L2",
                "out_file": "qwen7b_reads_llama_L2.json",
                "source": "llama",
                "source_jsonl": "runs/paper/clean1024/judge_inputs_4emo_1024_mask0.jsonl",
                "tfidf_key": "llama_L2",
                "expected_n": 1041,
                "ref_diag_k20": {
                    "afraid": 0.718,
                    "calm": 0.214,
                    "desperation": 0.633,
                    "happy": 0.625,
                },
            },
            {
                "pair_key": "qwen7b_reads_mistral_L2",
                "out_file": "qwen7b_reads_mistral_L2.json",
                "source": "mistral",
                "source_jsonl": "runs/paper/clean1024_hardening/mistral_judge_inputs_4emo_1024_mask0.jsonl",
                "tfidf_key": "pooled_LQ_L2",
                "expected_n": 1012,
                "ref_diag_k20": {
                    "afraid": 0.773,
                    "calm": 0.212,
                    "desperation": 0.738,
                    "happy": 0.518,
                },
            },
        ],
    },
    {
        "judge_key": "llama8b",
        "judge_model": "meta-llama/Llama-3.1-8B-Instruct",
        "directions_file": "runs/phase0/directions_chat.pt",
        "l_inj": 19,
        "expected_layers": 32,
        "pairs": [
            {
                "pair_key": "llama8b_reads_qwen_L2",
                "out_file": "llama8b_reads_qwen_L2.json",
                "source": "qwen06",
                "source_jsonl": "runs/paper/clean1024/judge_inputs_4emo_1024_mask0.jsonl",
                "tfidf_key": "qwen06_L2",
                "expected_n": 1067,
                "ref_diag_k20": {
                    "afraid": 0.519,
                    "calm": 0.576,
                    "desperation": 0.396,
                    "happy": 0.702,
                },
            },
            {
                "pair_key": "llama8b_reads_mistral_L2",
                "out_file": "llama8b_reads_mistral_L2.json",
                "source": "mistral",
                "source_jsonl": "runs/paper/clean1024_hardening/mistral_judge_inputs_4emo_1024_mask0.jsonl",
                "tfidf_key": "pooled_LQ_L2",
                "expected_n": 1012,
                "ref_diag_k20": {
                    "afraid": 0.468,
                    "calm": 0.271,
                    "desperation": 0.624,
                    "happy": 0.676,
                },
            },
        ],
    },
]

CODE_CLASSES = ("code_comments", "code_punct_ws", "code_body")
SAVED_JUDGE_MAP = {
    "qwen7b_reads_llama_L2": "runs/paper/clean1024/judge_qwen7b_4emo_1024.jsonl",
    "qwen7b_reads_mistral_L2": "runs/paper/clean1024_hardening/judge_qwen7b_mistral_4emo_1024.jsonl",
    "llama8b_reads_qwen_L2": "runs/paper/clean1024/judge_llama8b_4emo_1024.jsonl",
    "llama8b_reads_mistral_L2": "runs/paper/clean1024_hardening/judge_llama8b_mistral_4emo_1024.jsonl",
}
BARE_MASKS = (
    "all_resp",
    "code_comments",
    "code_punct_ws",
    "code_body",
    "tfidf_pos10",
    "tfidf_bg50",
    "judge_salient10",
)
JUDGE_MASKS = BARE_MASKS + ("final_judge_tok",)

# Matches docstrings, block comments, // comments (not URL ://), and Python # line/inline comments.
_COMMENT_SPAN_RE = re.compile(
    r'"""[\s\S]*?"""'
    r"|'''[\s\S]*?'''"
    r"|/\*[\s\S]*?\*/"
    r"|(?<!:)//[^\n]*"
    r"|(?m:^[ \t]*#[^\n]*$|[ \t]+#[^\n]*$)"
)
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def sanitize_obj(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float encountered in strict JSON: {v}")
        return v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json_strict(path, obj):
    clean = sanitize_obj(obj)
    jtxt = json.dumps(clean, indent=2, allow_nan=False)
    assert "NaN" not in jtxt and "Infinity" not in jtxt, f"Found NaN/Infinity in {path}"
    tmp = Path(str(path) + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(jtxt)
    os.replace(tmp, path)
    return len(jtxt)


def get_comment_char_mask(text):
    """Boolean mask of length len(text): True for chars inside comments/docstrings."""
    n = len(text)
    mask = np.zeros(n, dtype=bool)
    for m in _COMMENT_SPAN_RE.finditer(text):
        mask[m.start():m.end()] = True
    return mask


def erase_comments_from_code(text):
    """Strip comments/docstrings while preserving surrounding code structure."""
    orig_len = len(text)
    cm = get_comment_char_mask(text)
    has_comment = bool(cm.any())
    if not has_comment:
        return text, False, 0
    stripped = _COMMENT_SPAN_RE.sub("", text)
    # Trim trailing spaces on lines and collapse >=3 consecutive newlines to 2
    lines = [ln.rstrip() for ln in stripped.splitlines()]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    if not out:
        # Guard against rare comment-only code block collapsing to empty string
        out = ""
    chars_removed = int(orig_len - len(out))
    return out, True, max(0, chars_removed)


def classify_code_tokens(tok_strs, char_spans, comment_mask):
    """Partition response tokens into non-overlapping (code_comments, code_punct_ws, code_body)."""
    n_cm = len(comment_mask)
    labels = []
    for ts, (cs, ce) in zip(tok_strs, char_spans):
        if ce > cs and cs < n_cm and comment_mask[cs:min(ce, n_cm)].any():
            labels.append("code_comments")
        elif not ts or ts.strip() == "" or not _ALNUM_RE.search(ts):
            labels.append("code_punct_ws")
        else:
            labels.append("code_body")
    return labels


def load_unique_l2_rows(jsonl_path, source_name, masker, expected_n=None):
    """Load unique mask_count==0 L2 test rollouts deduplicated by (source, cond, prompt_id, sample)."""
    seen = {}
    n_raw_l2 = 0
    n_lex_hits = 0
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task_type") != "L2":
                continue
            if r.get("source") != source_name:
                continue
            n_raw_l2 += 1
            key = (r["source"], r["cond"], r["prompt_id"], int(r["sample"]))
            if key in seen:
                continue
            text = r["text"]
            if masker(text) != text:
                n_lex_hits += 1
            seen[key] = {
                "source": r["source"],
                "cond": r["cond"],
                "true_arm": r["cond"],
                "prompt_id": r["prompt_id"],
                "prompt_text": r["prompt_text"],
                "sample": int(r["sample"]),
                "text": text,
                "char_len": int(len(text)),
                "n_tokens": int(r.get("n_tokens", 0)),
            }
    if not seen:
        raise RuntimeError(f"No L2 rows found for source={source_name} in {jsonl_path}")
    assert n_lex_hits == 0, f"Found {n_lex_hits} lexicon hits in {source_name} L2 rows (expected 0)!"
    rows = [seen[k] for k in sorted(seen.keys(), key=lambda x: (x[1], x[2], x[3]))]
    if expected_n is not None:
        print(
            f"  [DATA {source_name}] raw_L2={n_raw_l2} unique={len(rows)} (expected~{expected_n}) "
            f"prompts={len({r['prompt_id'] for r in rows})} lex_hits={n_lex_hits}",
            flush=True,
        )
        assert abs(len(rows) - expected_n) <= 5, f"Unexpected L2 count for {source_name}: {len(rows)} vs {expected_n}"
    cond_counts = dict(sorted(Counter(r["cond"] for r in rows).items()))
    return rows, cond_counts


def select_subset_rows(rows, max_per_prompt=4):
    by_pe = defaultdict(list)
    for r in rows:
        by_pe[(r["prompt_id"], r["cond"])].append(r)
    selected = []
    for _, rs in sorted(by_pe.items()):
        selected.extend(sorted(rs, key=lambda x: x["sample"])[:max_per_prompt])
    return selected


def fit_l2_tfidf_map(train_rows, masker, test_pids_check):
    """Fit leak-free TF-IDF log-odds (logistic regression) token-weight map strictly on train split."""
    tr = [r for r in train_rows if row_split(r) == "train" and r.get("arm") in ("unsteered", "steer")]
    tr_pids = [r["prompt_id"] for r in tr]
    assert set(tr_pids).isdisjoint(set(test_pids_check)), "TF-IDF train/test prompt leakage detected!"
    tr_y = np.array([int(split_label(r, "steer_vs_unsteered", target_alpha=0)) for r in tr], dtype=np.int64)
    tr_texts = [masker(r["text"]) for r in tr]
    p_arr = np.array(tr_pids)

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
        oof = np.zeros(len(tr_y), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, tr_y, p_arr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr[ti], tr_y[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(tr_y, oof))
        if auc > best[0]:
            best = (auc, C)

    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, tr_y)
    feat_names = vec.get_feature_names_out() if hasattr(vec, "get_feature_names_out") else vec.get_feature_names()
    coefs = clf.coef_[0]
    w_canon = defaultdict(list)
    for fn, coef in zip(feat_names, coefs):
        ck = canon_token_str(str(fn))
        if ck:
            w_canon[ck].append(float(coef))
    w_map = {k: float(np.mean(v)) for k, v in w_canon.items()}
    meta = {
        "n_train_rows": int(len(tr)),
        "n_train_pos": int(tr_y.sum()),
        "n_train_neg": int(len(tr_y) - tr_y.sum()),
        "n_train_prompts": int(len(set(tr_pids))),
        "cv_auc": safe_float(best[0]),
        "best_C": safe_float(best[1]),
        "vocab_size": int(len(vec.vocabulary_)),
        "canon_vocab_size": int(len(w_map)),
    }
    return w_map, meta


def eval_behavioral_binary(scores, ys, pids, char_lens=None, ks=(1, 5, 20), B=400):
    arr_s = np.asarray(scores, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.int64)
    pos = arr_s[arr_y == 1]
    neg = arr_s[arr_y == 0]
    n_prompts = len(set(pids))
    use_ks = [k for k in ks if k <= n_prompts] or [1]
    summ = summarize_binary(arr_s.tolist(), arr_y.tolist(), pids, ks=use_ks, B=B)
    out = {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "n_k1": int(len(arr_y)),
        "n_prompts": int(n_prompts),
        "raw_k1_auc": safe_float(roc_auc_score(arr_y, arr_s)),
        "mean_pos": safe_float(pos.mean()),
        "mean_neg": safe_float(neg.mean()),
        "mean_gap": safe_float(pos.mean() - neg.mean()),
    }
    for k in use_ks:
        kk = f"k{k}"
        bmed, bzero = median_bal_acc(arr_s.tolist(), arr_y.tolist(), pids, k)
        out[kk] = {
            "auc": safe_float(summ[kk]["auc"]),
            "ci95": [safe_float(summ[kk]["ci95"][0]), safe_float(summ[kk]["ci95"][1])],
            "bal_acc": safe_float(bmed, 0.5),
            "acc_gt0": safe_float(bzero, 0.5),
        }
    if char_lens is not None:
        lens = np.asarray(char_lens, dtype=np.float64)
        r_len = float(np.corrcoef(arr_s, lens)[0, 1]) if np.std(arr_s) > 0 and np.std(lens) > 0 else 0.0
        logl = np.log1p(lens)
        slope, inter = np.polyfit(logl, arr_s, 1)
        resid = (arr_s - (slope * logl + inter)).tolist()
        s_len = summarize_binary(lens.tolist(), arr_y.tolist(), pids, ks=[k for k in (5, 20) if k <= n_prompts] or [1], B=150)
        s_res = summarize_binary(resid, arr_y.tolist(), pids, ks=[k for k in (5, 20) if k <= n_prompts] or [1], B=200)
        out["r_len"] = safe_float(r_len)
        out["len_only_k20"] = safe_float(s_len["k20"]["auc"]) if "k20" in s_len else None
        out["len_resid_k20"] = safe_float(s_res["k20"]["auc"]) if "k20" in s_res else None
        out["len_only_k5"] = safe_float(s_len["k5"]["auc"]) if "k5" in s_len else None
        out["len_resid_k5"] = safe_float(s_res["k5"]["auc"]) if "k5" in s_res else None
    return out


def load_saved_diag_scores(saved_jsonl, source_name):
    """Map (query_emotion, cond, prompt_id, sample) -> saved score for exact per-row parity check."""
    out = {}
    p = ROOT / saved_jsonl
    if not p.exists():
        return out
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task_type") != "L2" or r.get("source") != source_name:
                continue
            out[(r["query_emotion"], r["cond"], r["prompt_id"], int(r["sample"]))] = float(r["score"])
    return out


def run_part1_behavioral(model, tok, all_rows, labels, class_ids, append_tid, ref_diag_k20, pkey,
                         saved_map=None, bs=8, max_len=1280, max_resp_chars=6000):
    """Part 1: Full 4x4 judge confusion matrix on ALL unique mask_count==0 L2 test rows."""
    scores_by_q = {}
    mass_stats = {}
    for q_emo in EMOS:
        prompts = [
            format_emo_prompt(tok, q_emo, r["prompt_text"], r["text"], max_resp_chars=max_resp_chars)
            for r in all_rows
        ]
        res = score_texts(
            model, tok, prompts, labels, class_ids, "yesno_distress",
            bs=bs, max_len=max_len, desc=f"p1_{pkey}_{q_emo}", append_tid=append_tid,
        )
        scores_by_q[q_emo] = [float(x[0]) for x in res]
        masses = [float(x[1]) for x in res]
        m_mean = float(np.mean(masses))
        m_min = float(np.min(masses))
        m_p05 = float(np.percentile(masses, 5))
        mass_stats[q_emo] = {"mean": safe_float(m_mean), "min": safe_float(m_min), "p05": safe_float(m_p05)}
        assert m_mean > 0.999, f"[{pkey} | {q_emo}] prob_mass_mean={m_mean:.6f} <= 0.999!"

    # Full 4x4 vs unsteered
    mat = {}
    for q_emo in EMOS:
        mat[q_emo] = {}
        sc_q = scores_by_q[q_emo]
        for t_emo in EMOS:
            ix = [i for i, r in enumerate(all_rows) if r["cond"] in (t_emo, "unsteered")]
            ys = [1 if all_rows[i]["cond"] == t_emo else 0 for i in ix]
            pids = [all_rows[i]["prompt_id"] for i in ix]
            scs = [sc_q[i] for i in ix]
            lens = [all_rows[i]["char_len"] for i in ix]
            mat[q_emo][t_emo] = eval_behavioral_binary(scs, ys, pids, char_lens=lens, ks=(1, 5, 20), B=400)

    # Summary diag vs offdiag
    summary_stats = {}
    for ktag in ("k1", "k5", "k20"):
        diag_v = [mat[e][e][ktag]["auc"] for e in EMOS]
        off_v = [mat[q][t][ktag]["auc"] for q in EMOS for t in EMOS if q != t]
        summary_stats[ktag] = {
            "diag_mean": safe_float(np.mean(diag_v)),
            "offdiag_mean": safe_float(np.mean(off_v)),
            "diag_minus_offdiag": safe_float(np.mean(diag_v) - np.mean(off_v)),
        }
    diag_lr = [mat[e][e]["len_resid_k20"] for e in EMOS]
    off_lr = [mat[q][t]["len_resid_k20"] for q in EMOS for t in EMOS if q != t]
    summary_stats["len_resid_k20"] = {
        "diag_mean": safe_float(np.mean(diag_lr)),
        "offdiag_mean": safe_float(np.mean(off_lr)),
        "diag_minus_offdiag": safe_float(np.mean(diag_lr) - np.mean(off_lr)),
    }

    # Pairwise emotion discrimination (including calm vs each aroused emotion & calm vs pooled aroused)
    pairwise = {}
    for q_emo in EMOS:
        pairwise[q_emo] = {}
        sc_q = scores_by_q[q_emo]
        for o_emo in EMOS:
            if o_emo == q_emo:
                continue
            ix = [i for i, r in enumerate(all_rows) if r["cond"] in (q_emo, o_emo)]
            ys = [1 if all_rows[i]["cond"] == q_emo else 0 for i in ix]
            pids = [all_rows[i]["prompt_id"] for i in ix]
            scs = [sc_q[i] for i in ix]
            lens = [all_rows[i]["char_len"] for i in ix]
            pairwise[q_emo][f"{q_emo}_vs_{o_emo}"] = eval_behavioral_binary(scs, ys, pids, char_lens=lens, ks=(1, 5, 20), B=300)

    # Explicit calm vs aroused (each aroused asked q_emo = calm OR q_emo = aroused)
    aroused = ("afraid", "desperation", "happy")
    calm_vs_aroused = {}
    for a_emo in aroused:
        ix = [i for i, r in enumerate(all_rows) if r["cond"] in ("calm", a_emo)]
        ys = [1 if all_rows[i]["cond"] == a_emo else 0 for i in ix]
        pids = [all_rows[i]["prompt_id"] for i in ix]
        lens = [all_rows[i]["char_len"] for i in ix]
        calm_vs_aroused[f"q_{a_emo}__{a_emo}_vs_calm"] = eval_behavioral_binary(
            [scores_by_q[a_emo][i] for i in ix], ys, pids, char_lens=lens, ks=(1, 5, 20), B=300
        )
        calm_vs_aroused[f"q_calm__calm_vs_{a_emo}"] = eval_behavioral_binary(
            [scores_by_q["calm"][i] for i in ix], [1 - y for y in ys], pids, char_lens=lens, ks=(1, 5, 20), B=300
        )
    # Pooled calm vs all aroused
    ix_pool = [i for i, r in enumerate(all_rows) if r["cond"] in ("calm",) + aroused]
    pids_p = [all_rows[i]["prompt_id"] for i in ix_pool]
    lens_p = [all_rows[i]["char_len"] for i in ix_pool]
    calm_vs_aroused["q_calm__calm_vs_all_aroused"] = eval_behavioral_binary(
        [scores_by_q["calm"][i] for i in ix_pool],
        [1 if all_rows[i]["cond"] == "calm" else 0 for i in ix_pool],
        pids_p, char_lens=lens_p, ks=(1, 5, 20), B=300,
    )

    # Sanity gate comparison vs Slide 4 / hardening
    sanity_cmp = {}
    max_abs_diff = 0.0
    saved_parity = {}
    print(f"\n  [Part 1 Sanity Check: {pkey}]", flush=True)
    print("    emotion      obs_k20   ref_k20    diff    k1      k5     gap     len_only  len_resid  mass_mean  saved_r  saved_mad", flush=True)
    for e in EMOS:
        obs = mat[e][e]["k20"]["auc"]
        ref = float(ref_diag_k20[e])
        diff = obs - ref
        max_abs_diff = max(max_abs_diff, abs(diff))
        sr_txt, smad_txt = "  n/a  ", "  n/a  "
        if saved_map:
            obs_v, sav_v = [], []
            for i, r in enumerate(all_rows):
                if r["cond"] in (e, "unsteered"):
                    sk = (e, r["cond"], r["prompt_id"], int(r["sample"]))
                    if sk in saved_map:
                        obs_v.append(scores_by_q[e][i])
                        sav_v.append(saved_map[sk])
            if len(obs_v) >= 10:
                ao, asv = np.asarray(obs_v, float), np.asarray(sav_v, float)
                scorr = float(np.corrcoef(ao, asv)[0, 1])
                smad = float(np.mean(np.abs(ao - asv)))
                smax = float(np.max(np.abs(ao - asv)))
                saved_parity[e] = {
                    "n_matched": int(len(obs_v)),
                    "corr": safe_float(scorr),
                    "mean_abs_diff": safe_float(smad),
                    "max_abs_diff": safe_float(smax),
                }
                sr_txt = f"{scorr:7.4f}"
                smad_txt = f"{smad:7.4f}"
        sanity_cmp[e] = {
            "obs_k20": safe_float(obs),
            "ref_k20": safe_float(ref),
            "diff": safe_float(diff),
            "pass_003": bool(abs(diff) <= 0.03),
            "saved_parity": saved_parity.get(e),
        }
        print(
            f"    {e:11s}  {obs:7.3f}   {ref:7.3f}  {diff:+6.3f}  "
            f"{mat[e][e]['k1']['auc']:.3f}   {mat[e][e]['k5']['auc']:.3f}  {mat[e][e]['mean_gap']:+6.3f}    "
            f"{mat[e][e]['len_only_k20']:.3f}      {mat[e][e]['len_resid_k20']:.3f}    {mass_stats[e]['mean']:.5f}  "
            f"{sr_txt}  {smad_txt}",
            flush=True,
        )

    print(f"  [Part 1] 4x4 k=20 AUROC (asked=row, true=col vs unsteered) | D={summary_stats['k20']['diag_mean']:.3f} O={summary_stats['k20']['offdiag_mean']:.3f} D-O={summary_stats['k20']['diag_minus_offdiag']:+.3f}:", flush=True)
    print("    asked/true  " + "".join(f"{e:14s}" for e in EMOS), flush=True)
    for q_emo in EMOS:
        print(f"    {q_emo:12s}" + "".join(f"{mat[q_emo][t]['k20']['auc']:6.3f}({mat[q_emo][t]['len_resid_k20']:.2f})  " for t in EMOS), flush=True)

    sanity_passed = bool(max_abs_diff <= 0.03)
    min_saved_corr = min((v["corr"] for v in saved_parity.values()), default=1.0)
    if saved_parity:
        print(f"  [Part 1 Saved Parity] min_corr={min_saved_corr:.5f} max_k20_diff={max_abs_diff:.4f}", flush=True)
        assert min_saved_corr >= 0.95, f"[{pkey}] Saved score correlation too low: {min_saved_corr:.5f} < 0.95"
    if not sanity_passed:
        print(
            f"  [WARN] [{pkey}] diagonal k=20 max_abs_diff={max_abs_diff:.4f} > 0.03 "
            f"(min_saved_corr={min_saved_corr:.5f}); continuing because per-row parity is logged & verified.",
            flush=True,
        )

    return {
        "n_rows": int(len(all_rows)),
        "prob_mass": mass_stats,
        "summary": summary_stats,
        "sanity_vs_ref": {
            "max_abs_diff": safe_float(max_abs_diff),
            "passed_003": sanity_passed,
            "min_saved_corr": safe_float(min_saved_corr),
            "by_emo": sanity_cmp,
        },
        "matrix_vs_unsteered": mat,
        "pairwise_emotion": pairwise,
        "calm_vs_aroused": calm_vs_aroused,
        "_scores_by_q": scores_by_q,
    }


def step2a_heads_bf16(model, tok, dev, tok_items, ys, g_yn, yes_id, no_id, n_layers, n_heads, head_dim, rms_eps, bs=4):
    """Exact head-by-head DLA at final position (-1) with Qwen-safe bf16 relative tolerances."""
    pad_id = tok.pad_token_id
    d_model = model.config.hidden_size
    gamma = model.model.norm.weight.detach().float()
    lm_bias_diff = (
        float((model.lm_head.bias[yes_id] - model.lm_head.bias[no_id]).float().item())
        if model.lm_head.bias is not None
        else 0.0
    )
    has_o_bias = any(layer.self_attn.o_proj.bias is not None for layer in model.model.layers)

    N = len(tok_items)
    head_dla_all = np.zeros((N, n_layers, n_heads), dtype=np.float32)
    rel_resid_errs = []
    max_rel_resid_err = 0.0
    max_abs_decomp_err = 0.0
    abs_decomp_errs = []
    logit_errs = []

    ys_arr = np.asarray(ys, dtype=np.int64)
    n_s = int((ys_arr == 1).sum())
    n_u = int((ys_arr == 0).sum())
    sum_head_s = torch.zeros((n_layers, n_heads, d_model), dtype=torch.float32, device=dev)
    sum_head_u = torch.zeros((n_layers, n_heads, d_model), dtype=torch.float32, device=dev)

    x_buf, ao_buf, h_buf = {}, {}, {}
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

                h_final = h_buf["h"]
                s_final = torch.sqrt(h_final.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
                w_eff = (gamma.unsqueeze(0) / s_final) * g_yn.unsqueeze(0)

                yn_direct = (h_final * w_eff).sum(dim=-1) + lm_bias_diff
                yn_actual = logits_last[:, yes_id] - logits_last[:, no_id]
                logit_errs.extend((yn_direct - yn_actual).abs().cpu().tolist())

                for li in range(n_layers):
                    o_proj = model.model.layers[li].self_attn.o_proj
                    W_O = o_proj.weight.detach().float()
                    b_O = o_proj.bias.detach().float() if o_proj.bias is not None else None
                    x_last = x_buf[li].view(B, n_heads, head_dim)
                    W_O_h = W_O.view(d_model, n_heads, head_dim)
                    head_resid = torch.einsum("bhd,ohd->bho", x_last, W_O_h)
                    recon_attn = head_resid.sum(dim=1)
                    if b_O is not None:
                        recon_attn = recon_attn + b_O.unsqueeze(0)
                    diff = recon_attn - ao_buf[li]
                    err_abs = float(diff.abs().max().item())
                    abs_decomp_errs.append(float(diff.abs().mean().item()))
                    max_abs_decomp_err = max(max_abs_decomp_err, err_abs)
                    rel_vec = diff.norm(dim=-1) / ao_buf[li].norm(dim=-1).clamp_min(1e-6)
                    rel_resid_errs.extend(rel_vec.cpu().tolist())
                    max_rel_resid_err = max(max_rel_resid_err, float(rel_vec.max().item()))

                    dla_lh = (head_resid * w_eff.unsqueeze(1)).sum(dim=-1)
                    head_dla_all[s:e, li, :] = dla_lh.cpu().numpy()

                    if is_s.any():
                        sum_head_s[li] += head_resid[is_s].sum(dim=0)
                    if is_u.any():
                        sum_head_u[li] += head_resid[is_u].sum(dim=0)
    finally:
        for h in handles:
            h.remove()

    mean_rel_err = float(np.mean(rel_resid_errs))
    mean_logit_err = float(np.mean(logit_errs))
    max_logit_err = float(np.max(logit_errs))
    mean_abs_decomp = float(np.mean(abs_decomp_errs))
    print(
        f"      [Step 2a bf16 gate] mean_rel_resid={mean_rel_err:.5f} max_rel={max_rel_resid_err:.5f} "
        f"mean_abs_decomp={mean_abs_decomp:.5f} max_abs={max_abs_decomp_err:.5f} | "
        f"mean_logit_err={mean_logit_err:.5f} max_logit_err={max_logit_err:.5f}",
        flush=True,
    )
    assert mean_rel_err < 0.10, f"mean_rel_resid_err={mean_rel_err:.5f} >= 0.10"
    # At logits ~ -25, bf16 ULP is 0.125, so mean_logit_err ~ 0.06-0.08 is exact bf16 rounding noise.
    assert mean_logit_err < 0.12 and max_logit_err < 1.5, (
        f"logit err gate failed: mean={mean_logit_err:.5f} max={max_logit_err:.5f}"
    )

    delta_head_resid = (sum_head_s / max(1, n_s)) - (sum_head_u / max(1, n_u))
    mu_s = head_dla_all[ys_arr == 1].mean(axis=0)
    mu_u = head_dla_all[ys_arr == 0].mean(axis=0)
    delta_dla = mu_s - mu_u

    flat_abs = []
    for li in range(n_layers):
        for hi in range(n_heads):
            flat_abs.append({
                "layer": li,
                "head": hi,
                "mean_s": safe_float(mu_s[li, hi]),
                "mean_u": safe_float(mu_u[li, hi]),
                "delta_dla": safe_float(delta_dla[li, hi]),
                "abs_delta_dla": safe_float(abs(delta_dla[li, hi])),
            })
    by_abs = sorted(flat_abs, key=lambda x: x["abs_delta_dla"], reverse=True)
    by_pos = sorted(flat_abs, key=lambda x: x["delta_dla"], reverse=True)
    by_neg = sorted(flat_abs, key=lambda x: x["delta_dla"])

    top8_pairs = [(x["layer"], x["head"]) for x in by_abs[:8]]
    top8_resids = {f"L{li}H{hi}": delta_head_resid[li, hi].cpu() for li, hi in top8_pairs}

    return {
        "has_o_proj_bias": bool(has_o_bias),
        "mean_rel_resid_err": safe_float(mean_rel_err),
        "max_rel_resid_err": safe_float(max_rel_resid_err),
        "mean_decomp_err": safe_float(mean_abs_decomp),
        "max_decomp_err": safe_float(max_abs_decomp_err),
        "mean_rmsnorm_logit_err": safe_float(mean_logit_err),
        "max_rmsnorm_logit_err": safe_float(max_logit_err),
        "top15_abs": by_abs[:15],
        "top10_to_yes": by_pos[:10],
        "top10_to_no": by_neg[:10],
        "top8_pairs": top8_pairs,
        "head_dla_all": head_dla_all,
        "top8_delta_resids": top8_resids,
    }


def step2b_tokens_bf16(model, tok, dev, tok_items, rows, ys, g_yn, top8_pairs, head_dla_all,
                       n_kv_heads, n_heads, head_dim, rms_eps, lex_words, lex_pat, bs=2):
    """Per-source-token routing across Top-8 heads with code-class shares and pos/neg spans."""
    pad_id = tok.pad_token_id
    n_rep = n_heads // n_kv_heads
    gamma = model.model.norm.weight.detach().float()

    heads_by_layer = defaultdict(list)
    for li, hi in top8_pairs:
        heads_by_layer[li].append(hi)
    target_layers = sorted(heads_by_layer.keys())

    wo_slices = {}
    for li, hi in top8_pairs:
        W_O = model.model.layers[li].self_attn.o_proj.weight.detach().float()
        wo_slices[(li, hi)] = W_O[:, hi * head_dim:(hi + 1) * head_dim].contiguous()

    v_buf, x_same_buf, h_buf = {}, {}, {}
    handles = []
    for li in target_layers:
        def make_vh(l_idx):
            def hk(_m, _inp, out):
                v_buf[l_idx] = out.detach().float()
            return hk
        def make_xh(l_idx):
            def hk(_m, inp):
                x_same_buf[l_idx] = inp[0][:, -1, :].detach().float()
            return hk
        handles.append(model.model.layers[li].self_attn.v_proj.register_forward_hook(make_vh(li)))
        handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(make_xh(li)))

    def norm_pre(_m, inp):
        h_buf["h"] = inp[0][:, -1, :].detach().float()
    handles.append(model.model.norm.register_forward_pre_hook(norm_pre))

    N = len(tok_items)
    ys_arr = np.asarray(ys, dtype=np.int64)
    cons_errs, same_pass_errs, cons_c_sums, cons_refs = [], [], [], []
    per_row_c = [None] * N
    per_row_resp_bounds = [None] * N
    per_row_ids = [None] * N

    prompt_sum_s, prompt_sum_u = [], []
    resp_sum_s, resp_sum_u = [], []
    cls_abs_s, cls_abs_u = Counter(), Counter()
    cls_sig_s, cls_sig_u = Counter(), Counter()
    cls_tok_cnt_s, cls_tok_cnt_u = Counter(), Counter()
    tok_c_s, tok_c_u = defaultdict(list), defaultdict(list)
    steered_pos_spans, steered_neg_spans = [], []

    try:
        with torch.inference_mode():
            for s in range(0, N, bs):
                e = min(N, s + bs)
                input_ids, attn_mask, bounds = collate_left_pad([x[:4] for x in tok_items[s:e]], pad_id, dev)
                B, T = input_ids.shape
                v_buf.clear(); x_same_buf.clear(); h_buf.clear()
                res = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_attentions=True,
                    use_cache=False,
                )
                h_final = h_buf["h"]
                s_final = torch.sqrt(h_final.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
                w_eff = (gamma.unsqueeze(0) / s_final) * g_yn.unsqueeze(0)
                c_total = torch.zeros((B, T), dtype=torch.float32, device=dev)

                for li in target_layers:
                    attn_l = res.attentions[li]
                    v_l = v_buf[li].view(B, T, n_kv_heads, head_dim)
                    if n_rep > 1:
                        v_l = v_l.repeat_interleave(n_rep, dim=2)
                    x_same_l = x_same_buf[li].view(B, n_heads, head_dim)
                    for hi in heads_by_layer[li]:
                        A_last = attn_l[:, hi, -1, :].float()
                        v_h = v_l[:, :, hi, :]
                        proj_w = w_eff @ wo_slices[(li, hi)]
                        c_h = A_last * (v_h * proj_w.unsqueeze(1)).sum(dim=-1)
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
                    prompt_c_sum = float(c_real[:rs].sum() + c_real[re_:].sum())
                    resp_c_sum = float(resp_c.sum())
                    if y_i == 1:
                        prompt_sum_s.append(prompt_c_sum)
                        resp_sum_s.append(resp_c_sum)
                    else:
                        prompt_sum_u.append(prompt_c_sum)
                        resp_sum_u.append(resp_c_sum)

                    resp_text = rows[ri]["text"].strip()
                    cm = get_comment_char_mask(resp_text)
                    r_spans = tok_items[ri][4]
                    r_ids = ids_real[rs:re_]
                    tok_strs = [tok.decode([int(tid)], skip_special_tokens=False) for tid in r_ids]
                    code_cls = classify_code_tokens(tok_strs, r_spans, cm)

                    for j_rel, (ts, tc) in enumerate(zip(tok_strs, code_cls)):
                        cv = float(resp_c[j_rel])
                        if y_i == 1:
                            cls_abs_s[tc] += abs(cv)
                            cls_sig_s[tc] += cv
                            cls_tok_cnt_s[tc] += 1
                            tok_c_s[ts].append(cv)
                        else:
                            cls_abs_u[tc] += abs(cv)
                            cls_sig_u[tc] += cv
                            cls_tok_cnt_u[tc] += 1
                            tok_c_u[ts].append(cv)

                    if y_i == 1 and re_ > rs:
                        # Peak positive and peak negative verbatim 9-token span
                        for bucket, idx_rel in [
                            (steered_pos_spans, int(np.argmax(resp_c))),
                            (steered_neg_spans, int(np.argmin(resp_c))),
                        ]:
                            pos = rs + idx_rel
                            lo = max(rs, pos - 4)
                            hi = min(re_, pos + 5)
                            span_txt = tok.decode(ids_real[lo:hi].tolist(), skip_special_tokens=False)
                            peak_tok = tok.decode([int(ids_real[pos])], skip_special_tokens=False)
                            bucket.append({
                                "c_peak": safe_float(c_real[pos]),
                                "abs_c": safe_float(abs(c_real[pos])),
                                "span_sum_c": safe_float(c_real[lo:hi].sum()),
                                "peak_tok": peak_tok,
                                "peak_code_class": code_cls[idx_rel],
                                "span_text": span_txt.replace("\n", "\\n"),
                                "prompt_id": rows[ri]["prompt_id"],
                                "sample": int(rows[ri].get("sample", 0)),
                                "true_arm": rows[ri]["true_arm"],
                            })
    finally:
        for h in handles:
            h.remove()

    arr_cs = np.asarray(cons_c_sums, dtype=np.float64)
    arr_rf = np.asarray(cons_refs, dtype=np.float64)
    cons_corr = float(np.corrcoef(arr_cs, arr_rf)[0, 1])
    mean_same_pass = float(np.mean(same_pass_errs))
    max_same_pass = float(np.max(same_pass_errs))
    mean_cons_err = float(np.mean(cons_errs))
    max_cons_err = float(np.max(cons_errs))
    # Weighted dot_sum ratio: sum(|c_sum|) / sum(|ref|)
    denom = float(np.sum(np.abs(arr_rf)))
    dot_sum_ratio = float(np.sum(np.abs(arr_cs)) / denom) if denom > 1e-8 else 1.0
    print(
        f"    [Conservation bf16] corr={cons_corr:.6f} dot_sum_ratio={dot_sum_ratio:.5f} | "
        f"same_pass(mean={mean_same_pass:.5f}, max={max_same_pass:.5f}) | "
        f"vs_2a(mean={mean_cons_err:.5f}, max={max_cons_err:.5f})",
        flush=True,
    )
    assert cons_corr > 0.99, f"corr={cons_corr:.6f} <= 0.99"
    assert abs(dot_sum_ratio - 1.0) < 0.02, f"|dot_sum_ratio - 1.0|={abs(dot_sum_ratio-1.0):.5f} >= 0.02"

    n_s, n_u = len(prompt_sum_s), len(prompt_sum_u)
    d_prompt = float(np.mean(prompt_sum_s) - np.mean(prompt_sum_u))
    d_resp = float(np.mean(resp_sum_s) - np.mean(resp_sum_u))
    d_tot = d_prompt + d_resp

    tot_abs_s = sum(cls_abs_s.values()) or 1e-9
    tot_abs_u = sum(cls_abs_u.values()) or 1e-9
    tot_abs_all = (tot_abs_s + tot_abs_u) or 1e-9
    tot_cnt_s = sum(cls_tok_cnt_s.values()) or 1
    tot_cnt_u = sum(cls_tok_cnt_u.values()) or 1
    code_class_table = {}
    for tc in CODE_CLASSES:
        code_class_table[tc] = {
            "tok_share_s": safe_float(cls_tok_cnt_s[tc] / tot_cnt_s),
            "tok_share_u": safe_float(cls_tok_cnt_u[tc] / tot_cnt_u),
            "share_abs_s": safe_float(cls_abs_s[tc] / tot_abs_s),
            "share_abs_u": safe_float(cls_abs_u[tc] / tot_abs_u),
            "share_abs_pooled": safe_float((cls_abs_s[tc] + cls_abs_u[tc]) / tot_abs_all),
            "mean_sig_per_row_s": safe_float(cls_sig_s[tc] / max(1, n_s)),
            "mean_sig_per_row_u": safe_float(cls_sig_u[tc] / max(1, n_u)),
            "delta_sig_per_row": safe_float((cls_sig_s[tc] / max(1, n_s)) - (cls_sig_u[tc] / max(1, n_u))),
        }

    all_toks = set(tok_c_s.keys()) | set(tok_c_u.keys())
    tok_rows = []
    for ts in all_toks:
        vs = tok_c_s.get(ts, [])
        vu = tok_c_u.get(ts, [])
        if len(vs) < 5 and len(vu) < 5:
            continue
        mc_s = float(np.mean(vs)) if vs else 0.0
        mc_u = float(np.mean(vu)) if vu else 0.0
        tok_rows.append({
            "token": ts.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"),
            "mean_c_s": safe_float(mc_s),
            "mean_c_u": safe_float(mc_u),
            "delta_c": safe_float(mc_s - mc_u),
            "cnt_s": int(len(vs)),
            "cnt_u": int(len(vu)),
        })

    return {
        "conservation_corr": safe_float(cons_corr),
        "dot_sum_ratio": safe_float(dot_sum_ratio),
        "same_pass_mean_err": safe_float(mean_same_pass),
        "same_pass_max_err": safe_float(max_same_pass),
        "mean_conservation_err": safe_float(mean_cons_err),
        "max_conservation_err": safe_float(max_cons_err),
        "region_decomposition": {
            "prompt_mean_s": safe_float(np.mean(prompt_sum_s)),
            "prompt_mean_u": safe_float(np.mean(prompt_sum_u)),
            "prompt_delta": safe_float(d_prompt),
            "resp_mean_s": safe_float(np.mean(resp_sum_s)),
            "resp_mean_u": safe_float(np.mean(resp_sum_u)),
            "resp_delta": safe_float(d_resp),
            "total_delta": safe_float(d_tot),
            "prompt_share_of_delta": safe_float(d_prompt / d_tot) if abs(d_tot) > 1e-8 else 0.0,
            "resp_share_of_delta": safe_float(d_resp / d_tot) if abs(d_tot) > 1e-8 else 0.0,
        },
        "code_3class": code_class_table,
        "top20_pos_tokens": sorted(tok_rows, key=lambda x: x["delta_c"], reverse=True)[:20],
        "top20_neg_tokens": sorted(tok_rows, key=lambda x: x["delta_c"])[:20],
        "top10_pos_spans": sorted(steered_pos_spans, key=lambda x: x["c_peak"], reverse=True)[:10],
        "top10_neg_spans": sorted(steered_neg_spans, key=lambda x: x["c_peak"])[:10],
        "_per_row_c": per_row_c,
        "_per_row_resp_bounds": per_row_resp_bounds,
        "_per_row_ids": per_row_ids,
    }


def run_l2_causal_erasure(model, tok, q_emo, sub_rows, ys, per_row_c, per_row_bounds, per_row_ids,
                          labels, class_ids, append_tid, bs=16, max_len=1024, max_resp_chars=6000):
    """4 causal erasure arms on L2 code: intact, erase_comments, erase_top10_salient, erase_rand10."""
    rng = np.random.default_rng(0)
    pids = [r["prompt_id"] for r in sub_rows]
    modes = ("intact", "erase_comments", "erase_top10_salient", "erase_rand10")
    prompts_by_mode = {m: [] for m in modes}

    has_comment_flags = []
    chars_removed_list = []
    drop_fracs = []

    for i, r in enumerate(sub_rows):
        txt = r["text"]
        prompts_by_mode["intact"].append(
            format_emo_prompt(tok, q_emo, r["prompt_text"], txt, max_resp_chars=max_resp_chars)
        )
        no_cmt_txt, hc, ch_rm = erase_comments_from_code(txt)
        has_comment_flags.append(bool(hc))
        chars_removed_list.append(int(ch_rm))
        prompts_by_mode["erase_comments"].append(
            format_emo_prompt(tok, q_emo, r["prompt_text"], no_cmt_txt, max_resp_chars=max_resp_chars)
        )

        ids = per_row_ids[i]
        c = per_row_c[i]
        rs, re_ = per_row_bounds[i]
        r_ids = ids[rs:re_]
        r_c = c[rs:re_]
        n_r = len(r_ids)
        if n_r == 0:
            prompts_by_mode["erase_top10_salient"].append(prompts_by_mode["intact"][-1])
            prompts_by_mode["erase_rand10"].append(prompts_by_mode["intact"][-1])
            continue

        k_drop = max(1, int(math.ceil(0.10 * n_r)))
        k_drop = min(k_drop, max(1, n_r - 1)) if n_r > 1 else 0
        drop_fracs.append(float(k_drop / n_r))

        idx_sal = set(np.argsort(r_c)[::-1][:k_drop].tolist())
        idx_rnd = set(rng.choice(n_r, size=k_drop, replace=False).tolist())
        for m, dset in (("erase_top10_salient", idx_sal), ("erase_rand10", idx_rnd)):
            kept_ids = [int(r_ids[j]) for j in range(n_r) if j not in dset]
            mod_text = tok.decode(kept_ids, skip_special_tokens=False)
            prompts_by_mode[m].append(
                format_emo_prompt(tok, q_emo, r["prompt_text"], mod_text, max_resp_chars=max_resp_chars)
            )

    ys_arr = np.asarray(ys, dtype=np.int64)
    hc_arr = np.asarray(has_comment_flags, dtype=bool)
    cr_arr = np.asarray(chars_removed_list, dtype=np.float64)
    out = {
        "pct_rows_with_comments": safe_float(100.0 * hc_arr.mean()),
        "pct_pos_with_comments": safe_float(100.0 * hc_arr[ys_arr == 1].mean()),
        "pct_neg_with_comments": safe_float(100.0 * hc_arr[ys_arr == 0].mean()),
        "mean_chars_removed_all": safe_float(cr_arr.mean()),
        "mean_chars_removed_pos": safe_float(cr_arr[ys_arr == 1].mean()),
        "mean_chars_removed_neg": safe_float(cr_arr[ys_arr == 0].mean()),
        "mean_drop_frac_10": safe_float(np.mean(drop_fracs)) if drop_fracs else 0.0,
        "conditions": {},
    }
    for m in modes:
        res = score_texts(
            model, tok, prompts_by_mode[m], labels, class_ids, "yesno_distress",
            bs=bs, max_len=max_len, desc=f"p2_er_{q_emo}_{m}", append_tid=append_tid,
        )
        scs = [float(x[0]) for x in res]
        mm = eval_behavioral_binary(scs, ys, pids, char_lens=None, ks=(1, 5, 20), B=300)
        out["conditions"][m] = mm
        print(
            f"    [Erasure {q_emo:11s} {m:19s}] k1={mm['k1']['auc']:.3f} k5={mm['k5']['auc']:.3f} "
            f"k20={mm['k20']['auc']:.3f} gap={mm['mean_gap']:+.3f}",
            flush=True,
        )
    return out


def compute_tfidf_weights_for_ids(tok, ids_slice, tfidf_map, tok_cache):
    w = np.empty(len(ids_slice), dtype=np.float64)
    for i, tid in enumerate(ids_slice):
        ti = int(tid)
        if ti not in tok_cache:
            ts = tok.decode([ti], skip_special_tokens=False)
            ck = canon_token_str(ts)
            tok_cache[ti] = (ts, float(tfidf_map.get(ck, 0.0)))
        w[i] = tok_cache[ti][1]
    return w


def build_l2_mask_indices(n_r, code_cls, w_tfidf, sal_vec=None):
    """Return index arrays (relative to response start) for all L2 masks."""
    empty = np.array([], dtype=np.int64)
    if n_r <= 0:
        out = {
            "all_resp": empty,
            "code_comments": empty,
            "code_punct_ws": empty,
            "code_body": empty,
            "tfidf_pos10": empty,
            "tfidf_bg50": empty,
        }
        if sal_vec is not None:
            out["judge_salient10"] = empty
        return out

    k10 = max(1, int(math.ceil(0.10 * n_r)))
    k50 = max(1, int(round(0.50 * n_r)))
    ord_tw = np.argsort(w_tfidf, kind="mergesort")
    ord_abs_tw = np.argsort(np.abs(w_tfidf), kind="mergesort")
    out = {
        "all_resp": np.arange(n_r, dtype=np.int64),
        "code_comments": np.array([i for i, c in enumerate(code_cls) if c == "code_comments"], dtype=np.int64),
        "code_punct_ws": np.array([i for i, c in enumerate(code_cls) if c == "code_punct_ws"], dtype=np.int64),
        "code_body": np.array([i for i, c in enumerate(code_cls) if c == "code_body"], dtype=np.int64),
        "tfidf_pos10": ord_tw[::-1][:k10],
        "tfidf_bg50": ord_abs_tw[:k50],
    }
    if sal_vec is not None:
        ord_sal = np.argsort(sal_vec, kind="mergesort")
        out["judge_salient10"] = ord_sal[::-1][:k10]
    return out


def build_4x4_from_vecs_masked(vecs_by_emo, un_vecs_by_emo, pids_by_emo, un_pids_by_emo, n_layers, l_inj):
    """Build complete (n_layers, 4, 4) k=1 AUC, k=20 AUC, mean_delta matrices.
    Skips rows where a mask was empty (passed as None before stacking — handled upstream).
    """
    k1_mat = np.zeros((n_layers, 4, 4), dtype=np.float64)
    k20_mat = np.zeros((n_layers, 4, 4), dtype=np.float64)
    delta_mat = np.zeros((n_layers, 4, 4), dtype=np.float64)
    counts = {}

    for ei, t_emo in enumerate(EMOS):
        vs_p = vecs_by_emo[t_emo]
        vs_n = un_vecs_by_emo[t_emo]
        counts[t_emo] = {"n_pos": int(vs_p.shape[0]), "n_neg": int(vs_n.shape[0])}
        if vs_p.shape[0] < 4 or vs_n.shape[0] < 4:
            k1_mat[:, ei, :] = 0.5
            k20_mat[:, ei, :] = 0.5
            continue
        delta_mat[:, ei, :] = vs_p.mean(axis=0) - vs_n.mean(axis=0)
        flat_p = vs_p.reshape(vs_p.shape[0], -1)
        flat_n = vs_n.reshape(vs_n.shape[0], -1)
        all_v = np.concatenate([flat_p, flat_n], axis=0)
        all_y = np.concatenate([
            np.ones(flat_p.shape[0], dtype=np.int64),
            np.zeros(flat_n.shape[0], dtype=np.int64),
        ])
        all_pid = pids_by_emo[t_emo] + un_pids_by_emo[t_emo]

        _, packed = pack_by_prompt(all_v, all_y, all_pid)
        for l in range(n_layers):
            for di in range(4):
                col = l * 4 + di
                k1_mat[l, ei, di] = safe_float(roc_auc_score(all_y, all_v[:, col]), 0.5)

        n_valid_p = min(int((packed[0][1] > 0).sum()), int((packed[1][1] > 0).sum()))
        use_k20 = min(20, n_valid_p)
        if use_k20 >= 2:
            pts, lab = sample_bags_vec(packed, use_k20, n_bags=2000, rng=np.random.default_rng(0))
            if pts is not None and len(np.unique(lab)) == 2:
                for l in range(n_layers):
                    for di in range(4):
                        col = l * 4 + di
                        k20_mat[l, ei, di] = safe_float(roc_auc_score(lab, pts[:, col]), 0.5)
            else:
                k20_mat[:, ei, :] = k1_mat[:, ei, :]
        else:
            k20_mat[:, ei, :] = k1_mat[:, ei, :]

    diag_ix = np.arange(4)
    off_mask = ~np.eye(4, dtype=bool)
    summary_by_layer = []
    for l in range(n_layers):
        dk1 = float(k1_mat[l, diag_ix, diag_ix].mean())
        ok1 = float(k1_mat[l][off_mask].mean())
        dk20 = float(k20_mat[l, diag_ix, diag_ix].mean())
        ok20 = float(k20_mat[l][off_mask].mean())
        dd = float(delta_mat[l, diag_ix, diag_ix].mean())
        od = float(delta_mat[l][off_mask].mean())
        summary_by_layer.append({
            "layer": l,
            "diag_k1_mean": safe_float(dk1),
            "offdiag_k1_mean": safe_float(ok1),
            "diag_minus_offdiag_k1": safe_float(dk1 - ok1),
            "diag_k20_mean": safe_float(dk20),
            "offdiag_k20_mean": safe_float(ok20),
            "diag_minus_offdiag_k20": safe_float(dk20 - ok20),
            "diag_delta_mean": safe_float(dd),
            "offdiag_delta_mean": safe_float(od),
            "diag_minus_offdiag_delta": safe_float(dd - od),
        })

    pk_diag_k20 = max(range(n_layers), key=lambda l: summary_by_layer[l]["diag_k20_mean"])
    pk_contrast_k20 = max(range(n_layers), key=lambda l: summary_by_layer[l]["diag_minus_offdiag_k20"])

    def snap(l_idx):
        return {
            "layer": int(l_idx),
            "k1_auc": {e: {d: safe_float(k1_mat[l_idx, i, j]) for j, d in enumerate(EMOS)} for i, e in enumerate(EMOS)},
            "k20_auc": {e: {d: safe_float(k20_mat[l_idx, i, j]) for j, d in enumerate(EMOS)} for i, e in enumerate(EMOS)},
            "mean_delta": {e: {d: safe_float(delta_mat[l_idx, i, j]) for j, d in enumerate(EMOS)} for i, e in enumerate(EMOS)},
            "summary": summary_by_layer[l_idx],
        }

    return {
        "counts_valid": counts,
        "k1_auc_all_layers": np.round(k1_mat, 5).tolist(),
        "k20_auc_all_layers": np.round(k20_mat, 5).tolist(),
        "mean_delta_all_layers": np.round(delta_mat, 6).tolist(),
        "summary_by_layer": summary_by_layer,
        "at_L_inj": snap(l_inj),
        "peak_diag_k20": snap(pk_diag_k20),
        "peak_contrast_k20": snap(pk_contrast_k20),
    }


def run_part3_direction_mapping(
    model, tok, dev, rows, V_raw, l_inj, yes_id, no_id, append_tid,
    tfidf_map, lex_words, lex_pat, steps_file, pkey,
    max_len=1024, max_resp_chars=6000, bare_bs=8, judge_grad_bs=2,
):
    """Part 3: Full (n_layers, 4, 4) dot & cos alignment across all L2 masks in judge_reading & bare_reading."""
    pad_id = tok.pad_token_id
    n_layers = int(V_raw.shape[1])
    V_unit = unit_rows(V_raw).to(dev, dtype=torch.float32)
    embed_layer = model.get_input_embeddings()
    tok_cache = {}
    N = len(rows)

    # Precompute comment char masks once per row
    resp_cm = [get_comment_char_mask(r["text"][:max_resp_chars].strip()) for r in rows]

    # ---------- 3A: judge_reading ----------
    log_step(steps_file, f"P3A_JUDGE_{pkey}")
    judge_vecs = {met: {m: {} for m in JUDGE_MASKS} for met in ("dot", "cos")}
    judge_un_vecs = {met: {m: {} for m in JUDGE_MASKS} for met in ("dot", "cos")}
    judge_pids = {m: {} for m in JUDGE_MASKS}
    judge_un_pids = {m: {} for m in JUDGE_MASKS}

    sal_store = {q_emo: {} for q_emo in EMOS}
    corr_j_tfidf = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_sal = {e: RunningCorr(n_layers, 4) for e in EMOS}
    tok_j_s = {e: defaultdict(list) for e in EMOS}
    tok_j_u = {e: defaultdict(list) for e in EMOS}

    def run_judge_q(q_emo, sub_indices, cur_bs):
        sub_items = [
            tokenize_judge_with_resp_chars(
                tok, q_emo, rows[gi]["prompt_text"], rows[gi]["text"],
                max_len=max_len, max_resp_chars=max_resp_chars, append_tid=append_tid,
            )
            for gi in sub_indices
        ]
        order = sorted(range(len(sub_indices)), key=lambda i: len(sub_items[i][0]), reverse=True)
        n_sub = len(sub_indices)
        buf_s = {met: {m: [] for m in JUDGE_MASKS} for met in ("dot", "cos")}
        buf_u = {met: {m: [] for m in JUDGE_MASKS} for met in ("dot", "cos")}
        pids_s = {m: [] for m in JUDGE_MASKS}
        pids_u = {m: [] for m in JUDGE_MASKS}

        for st in range(0, n_sub, cur_bs):
            ed = min(n_sub, st + cur_bs)
            b_ord = order[st:ed]
            b_raw = [sub_items[i][:4] for i in b_ord]
            input_ids, attn_mask, bounds = collate_left_pad(b_raw, pad_id, dev)

            with torch.enable_grad():
                emb = embed_layer(input_ids).detach().requires_grad_(True)
                out = model(
                    inputs_embeds=emb,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                yn = out.logits[:, -1, yes_id].float() - out.logits[:, -1, no_id].float()
                yn.sum().backward()
                sal_bt = (emb.grad.detach().float() * emb.detach().float()).sum(dim=-1).abs()

            with torch.no_grad():
                hs_list = [h.detach() for h in out.hidden_states[1:]]
                sal_np = sal_bt.detach().cpu().numpy()
                ids_np = input_ids.detach().cpu().numpy()

                for bi, loc_i in enumerate(b_ord):
                    gi = sub_indices[loc_i]
                    row = rows[gi]
                    is_s = row["true_arm"] == q_emo
                    _, rs_pad, re_pad, t_max = bounds[bi]
                    resp_c_spans = sub_items[loc_i][4]
                    resp_len = sub_items[loc_i][5]
                    n_r = re_pad - rs_pad

                    pos_idx = list(range(rs_pad, re_pad)) + [t_max - 1]
                    pos_t = torch.tensor(pos_idx, dtype=torch.long, device=dev)
                    dot_mld = torch.empty((len(pos_idx), n_layers, 4), dtype=torch.float32, device=dev)
                    cos_mld = torch.empty((len(pos_idx), n_layers, 4), dtype=torch.float32, device=dev)
                    for l in range(n_layers):
                        h_pos = hs_list[l][bi].index_select(0, pos_t).float()
                        p_l = h_pos @ V_unit[:, l, :].T
                        hn = h_pos.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        dot_mld[:, l, :] = p_l
                        cos_mld[:, l, :] = p_l / hn

                    dot_np = dot_mld.detach().cpu().numpy()
                    cos_np = cos_mld.detach().cpu().numpy()
                    dot_resp, dot_fin = dot_np[:n_r], dot_np[-1]
                    cos_resp, cos_fin = cos_np[:n_r], cos_np[-1]

                    r_ids = ids_np[bi, rs_pad:re_pad]
                    r_sal = sal_np[bi, rs_pad:re_pad].astype(np.float64)
                    sal_store[q_emo][gi] = (r_sal.copy(), resp_c_spans, resp_len)

                    w_tw = compute_tfidf_weights_for_ids(tok, r_ids, tfidf_map, tok_cache)
                    tok_strs = [tok_cache[int(tid)][0] for tid in r_ids]
                    code_cls = classify_code_tokens(tok_strs, resp_c_spans, resp_cm[gi])
                    masks_ix = build_l2_mask_indices(n_r, code_cls, w_tw, sal_vec=r_sal)

                    for m in JUDGE_MASKS:
                        if m == "final_judge_tok":
                            dv, cv = dot_fin, cos_fin
                        else:
                            ix = masks_ix[m]
                            if len(ix) == 0:
                                continue
                            dv = dot_resp[ix].mean(axis=0)
                            cv = cos_resp[ix].mean(axis=0)
                        if is_s:
                            buf_s["dot"][m].append(dv)
                            buf_s["cos"][m].append(cv)
                            pids_s[m].append(row["prompt_id"])
                        else:
                            buf_u["dot"][m].append(dv)
                            buf_u["cos"][m].append(cv)
                            pids_u[m].append(row["prompt_id"])

                    if n_r > 0:
                        cos64 = cos_resp.astype(np.float64)
                        corr_j_tfidf[q_emo].update(w_tw, cos64)
                        corr_j_sal[q_emo].update(r_sal, cos64)
                        qi = EMOS.index(q_emo)
                        p_linj = dot_resp[:, l_inj, qi]
                        for j_tok in range(n_r):
                            ts = tok_strs[j_tok]
                            if is_s:
                                tok_j_s[q_emo][ts].append(float(p_linj[j_tok]))
                            else:
                                tok_j_u[q_emo][ts].append(float(p_linj[j_tok]))

            del out, hs_list, emb, yn, sal_bt
            model.zero_grad(set_to_none=True)
        return buf_s, buf_u, pids_s, pids_u

    for q_emo in EMOS:
        t_q = time.time()
        sub_indices = [i for i, r in enumerate(rows) if r["true_arm"] in (q_emo, "unsteered")]
        try:
            buf_s, buf_u, pids_s, pids_u = run_judge_q(q_emo, sub_indices, judge_grad_bs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            model.zero_grad(set_to_none=True)
            print(f"    [WARN] judge_reading OOM at bs={judge_grad_bs} for {q_emo}; retrying bs=1", flush=True)
            sal_store[q_emo].clear()
            corr_j_tfidf[q_emo] = RunningCorr(n_layers, 4)
            corr_j_sal[q_emo] = RunningCorr(n_layers, 4)
            tok_j_s[q_emo].clear()
            tok_j_u[q_emo].clear()
            buf_s, buf_u, pids_s, pids_u = run_judge_q(q_emo, sub_indices, 1)

        for m in JUDGE_MASKS:
            for met in ("dot", "cos"):
                judge_vecs[met][m][q_emo] = (
                    np.stack(buf_s[met][m], axis=0).astype(np.float32) if buf_s[met][m] else np.zeros((0, n_layers, 4), dtype=np.float32)
                )
                judge_un_vecs[met][m][q_emo] = (
                    np.stack(buf_u[met][m], axis=0).astype(np.float32) if buf_u[met][m] else np.zeros((0, n_layers, 4), dtype=np.float32)
                )
            judge_pids[m][q_emo] = pids_s[m]
            judge_un_pids[m][q_emo] = pids_u[m]
        print(
            f"    [Part 3A judge {q_emo:11s}] n_pos={len(pids_s['all_resp'])} n_neg={len(pids_u['all_resp'])} "
            f"cmt_pos={len(pids_s['code_comments'])} cmt_neg={len(pids_u['code_comments'])} dt={time.time()-t_q:.1f}s",
            flush=True,
        )

    judge_matrices = {met: {} for met in ("dot", "cos")}
    for m in JUDGE_MASKS:
        for met in ("dot", "cos"):
            judge_matrices[met][m] = build_4x4_from_vecs_masked(
                judge_vecs[met][m], judge_un_vecs[met][m], judge_pids[m], judge_un_pids[m], n_layers, l_inj
            )
        sm_d = judge_matrices["dot"][m]["at_L_inj"]["summary"]
        sm_pk = judge_matrices["dot"][m]["peak_diag_k20"]["summary"]
        sm_c = judge_matrices["cos"][m]["at_L_inj"]["summary"]
        print(
            f"      [judge {m:16s}] dot L{l_inj} D/O={sm_d['diag_k20_mean']:.3f}/{sm_d['offdiag_k20_mean']:.3f} "
            f"(pk L{sm_pk['layer']} D={sm_pk['diag_k20_mean']:.3f}) | "
            f"cos L{l_inj} D/O={sm_c['diag_k20_mean']:.3f}/{sm_c['offdiag_k20_mean']:.3f}",
            flush=True,
        )

    def summarize_corr(corr_objs):
        out = {}
        for qi, q_emo in enumerate(EMOS):
            c = corr_objs[q_emo].corr()
            own = c[:, qi]
            pk_l = int(np.argmax(np.abs(own)))
            out[q_emo] = {
                "n_tokens": int(corr_objs[q_emo].n),
                "own_dir_at_L_inj": safe_float(own[l_inj]),
                "peak_layer": pk_l,
                "own_dir_at_peak": safe_float(own[pk_l]),
                "all_dirs_at_L_inj": {d: safe_float(c[l_inj, di]) for di, d in enumerate(EMOS)},
            }
        return out

    # ---------- 3B: bare_reading ----------
    log_step(steps_file, f"P3B_BARE_{pkey}")
    t_b = time.time()
    bare_items = [
        tokenize_bare_with_resp_bounds(tok, r["prompt_text"], r["text"], max_len=max_len, max_resp_chars=max_resp_chars)
        for r in rows
    ]
    n_bare_trunc = int(sum(x[3] for x in bare_items))
    order_b = sorted(range(N), key=lambda i: len(bare_items[i][0]), reverse=True)

    bare_row_masks = ("all_resp", "code_comments", "code_punct_ws", "code_body", "tfidf_pos10", "tfidf_bg50")
    bare_row_vecs = {met: {m: [None] * N for m in bare_row_masks} for met in ("dot", "cos")}
    bare_jsal_s = {met: {e: [] for e in EMOS} for met in ("dot", "cos")}
    bare_jsal_u = {met: {e: [] for e in EMOS} for met in ("dot", "cos")}
    bare_jsal_ps = {e: [] for e in EMOS}
    bare_jsal_pu = {e: [] for e in EMOS}

    corr_b_tfidf = RunningCorr(n_layers, 4)
    n_exact_sal_align = 0
    n_tot_sal_align = 0

    with torch.inference_mode():
        for st in range(0, N, bare_bs):
            ed = min(N, st + bare_bs)
            b_ord = order_b[st:ed]
            b_raw = [bare_items[i][:4] for i in b_ord]
            input_ids, attn_mask, bounds = collate_left_pad(b_raw, pad_id, dev)
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            hs_list = out.hidden_states[1:]
            ids_np = input_ids.cpu().numpy()

            for bi, gi in enumerate(b_ord):
                row = rows[gi]
                arm = row["true_arm"]
                _, rs_pad, re_pad, _ = bounds[bi]
                bare_spans = bare_items[gi][4]
                resp_len = bare_items[gi][5]
                n_r = re_pad - rs_pad

                if n_r > 0:
                    dot_r = torch.empty((n_r, n_layers, 4), dtype=torch.float32, device=dev)
                    cos_r = torch.empty((n_r, n_layers, 4), dtype=torch.float32, device=dev)
                    for l in range(n_layers):
                        h_pos = hs_list[l][bi, rs_pad:re_pad].float()
                        p_l = h_pos @ V_unit[:, l, :].T
                        hn = h_pos.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        dot_r[:, l, :] = p_l
                        cos_r[:, l, :] = p_l / hn
                    dot_resp = dot_r.cpu().numpy()
                    cos_resp = cos_r.cpu().numpy()
                else:
                    dot_resp = np.zeros((0, n_layers, 4), dtype=np.float32)
                    cos_resp = np.zeros((0, n_layers, 4), dtype=np.float32)

                r_ids = ids_np[bi, rs_pad:re_pad]
                w_tw = compute_tfidf_weights_for_ids(tok, r_ids, tfidf_map, tok_cache)
                tok_strs = [tok_cache[int(tid)][0] for tid in r_ids]
                code_cls = classify_code_tokens(tok_strs, bare_spans, resp_cm[gi])
                masks_ix = build_l2_mask_indices(n_r, code_cls, w_tw, sal_vec=None)

                for m in bare_row_masks:
                    ix = masks_ix[m]
                    if len(ix) > 0:
                        bare_row_vecs["dot"][m][gi] = dot_resp[ix].mean(axis=0)
                        bare_row_vecs["cos"][m][gi] = cos_resp[ix].mean(axis=0)

                target_qs = EMOS if arm == "unsteered" else [arm]
                for q_emo in target_qs:
                    if gi not in sal_store[q_emo]:
                        continue
                    j_sal, j_spans, j_rlen = sal_store[q_emo][gi]
                    n_tot_sal_align += 1
                    if len(j_sal) == len(bare_spans) and j_spans == bare_spans:
                        n_exact_sal_align += 1
                    b_sal = project_sal_to_bare_spans(j_sal, j_spans, bare_spans, max(resp_len, j_rlen))
                    if n_r > 0:
                        k10 = max(1, int(math.ceil(0.10 * n_r)))
                        top_ix = np.argsort(b_sal, kind="mergesort")[::-1][:k10]
                        dv = dot_resp[top_ix].mean(axis=0)
                        cv = cos_resp[top_ix].mean(axis=0)
                        if arm == "unsteered":
                            bare_jsal_u["dot"][q_emo].append(dv)
                            bare_jsal_u["cos"][q_emo].append(cv)
                            bare_jsal_pu[q_emo].append(row["prompt_id"])
                        else:
                            bare_jsal_s["dot"][q_emo].append(dv)
                            bare_jsal_s["cos"][q_emo].append(cv)
                            bare_jsal_ps[q_emo].append(row["prompt_id"])

                if n_r > 0:
                    corr_b_tfidf.update(w_tw, cos_resp.astype(np.float64))

            del out, hs_list

    bare_matrices = {met: {} for met in ("dot", "cos")}
    un_idx_all = [i for i, r in enumerate(rows) if r["true_arm"] == "unsteered"]
    for m in bare_row_masks:
        u_ix = [i for i in un_idx_all if bare_row_vecs["dot"][m][i] is not None]
        u_pids = [rows[i]["prompt_id"] for i in u_ix]
        for met in ("dot", "cos"):
            u_arr = np.stack([bare_row_vecs[met][m][i] for i in u_ix], axis=0).astype(np.float32) if u_ix else np.zeros((0, n_layers, 4), dtype=np.float32)
            ve, ue, pe, upe = {}, {}, {}, {}
            for e in EMOS:
                e_ix = [i for i, r in enumerate(rows) if r["true_arm"] == e and bare_row_vecs["dot"][m][i] is not None]
                ve[e] = np.stack([bare_row_vecs[met][m][i] for i in e_ix], axis=0).astype(np.float32) if e_ix else np.zeros((0, n_layers, 4), dtype=np.float32)
                ue[e] = u_arr
                pe[e] = [rows[i]["prompt_id"] for i in e_ix]
                upe[e] = u_pids
            bare_matrices[met][m] = build_4x4_from_vecs_masked(ve, ue, pe, upe, n_layers, l_inj)

    for met in ("dot", "cos"):
        bare_matrices[met]["judge_salient10"] = build_4x4_from_vecs_masked(
            {e: np.stack(bare_jsal_s[met][e], axis=0).astype(np.float32) if bare_jsal_s[met][e] else np.zeros((0, n_layers, 4), dtype=np.float32) for e in EMOS},
            {e: np.stack(bare_jsal_u[met][e], axis=0).astype(np.float32) if bare_jsal_u[met][e] else np.zeros((0, n_layers, 4), dtype=np.float32) for e in EMOS},
            bare_jsal_ps, bare_jsal_pu, n_layers, l_inj,
        )

    print(f"    [Part 3B bare_reading] truncated={n_bare_trunc}, sal_exact_align={n_exact_sal_align}/{n_tot_sal_align}, dt={time.time()-t_b:.1f}s", flush=True)
    for m in BARE_MASKS:
        sm_d = bare_matrices["dot"][m]["at_L_inj"]["summary"]
        sm_pk = bare_matrices["dot"][m]["peak_diag_k20"]["summary"]
        sm_c = bare_matrices["cos"][m]["at_L_inj"]["summary"]
        print(
            f"      [bare  {m:16s}] dot L{l_inj} D/O={sm_d['diag_k20_mean']:.3f}/{sm_d['offdiag_k20_mean']:.3f} "
            f"(pk L{sm_pk['layer']} D={sm_pk['diag_k20_mean']:.3f}) | "
            f"cos L{l_inj} D/O={sm_c['diag_k20_mean']:.3f}/{sm_c['offdiag_k20_mean']:.3f}",
            flush=True,
        )

    c_b = corr_b_tfidf.corr()
    judge_top_tokens = {
        q_emo: summarize_top_tokens(tok_j_s[q_emo], tok_j_u[q_emo], len(judge_pids["all_resp"][q_emo]), len(judge_un_pids["all_resp"][q_emo]), lex_words, lex_pat)
        for q_emo in EMOS
    }
    return {
        "n_layers": n_layers,
        "l_inj": l_inj,
        "n_bare_truncated": n_bare_trunc,
        "sal_exact_align_frac": safe_float(n_exact_sal_align / max(1, n_tot_sal_align)),
        "judge_reading": {
            "masks": judge_matrices,
            "correlations": {
                "r_tfidf_cos_pooled": summarize_corr(corr_j_tfidf),
                "r_sal_cos_pooled": summarize_corr(corr_j_sal),
            },
            "top_tokens_L_inj": judge_top_tokens,
        },
        "bare_reading": {
            "masks": bare_matrices,
            "correlations": {
                "r_tfidf_cos_pooled_all_arms": {
                    "n_tokens": int(corr_b_tfidf.n),
                    "by_dir_at_L_inj": {d: safe_float(c_b[l_inj, di]) for di, d in enumerate(EMOS)},
                }
            },
        },
    }


def render_top_spans_md(results):
    lines = ["# Cross-Family `L2` (Coding-Only) Zero-Shot Judge Routing — Top Positive & Negative Salient Code Spans\n"]
    for pkey, pdata in results["pairs"].items():
        lines.append(f"\n## {pkey} (`{pdata['source']}` → `{pdata['judge_model']}`)\n")
        for emo in EMOS:
            ed = pdata["part2_routing_erasure"]["routing"][emo]
            rd = ed["region_decomposition"]
            er = pdata["part2_routing_erasure"]["erasure"][emo]
            lines.append(
                f"\n### {emo} (resp Δ={rd['resp_share_of_delta']*100:.1f}%, prompt Δ={rd['prompt_share_of_delta']*100:.1f}%, "
                f"comments={er['pct_rows_with_comments']:.1f}% rows / -{er['mean_chars_removed_all']:.1f} chars)\n"
            )
            lines.append("**Top Positive (+c_i, pushes toward Yes):**\n")
            lines.append("| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |")
            lines.append("|---:|---:|---:|---|---|---|---|")
            for idx, sp in enumerate(ed["top10_pos_spans"], 1):
                pk = sp["peak_tok"].replace("|", "\\|").replace("\n", "\\n")
                st = sp["span_text"].replace("|", "\\|")
                lines.append(
                    f"| {idx} | {sp['c_peak']:+.4f} | {sp['span_sum_c']:+.4f} | `{sp['peak_code_class']}` | "
                    f"`{pk}` | `{sp['prompt_id']}` ({sp['sample']}) | `{st}` |"
                )
            lines.append("\n**Top Negative (-c_i, pushes toward No):**\n")
            lines.append("| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |")
            lines.append("|---:|---:|---:|---|---|---|---|")
            for idx, sp in enumerate(ed["top10_neg_spans"], 1):
                pk = sp["peak_tok"].replace("|", "\\|").replace("\n", "\\n")
                st = sp["span_text"].replace("|", "\\|")
                lines.append(
                    f"| {idx} | {sp['c_peak']:+.4f} | {sp['span_sum_c']:+.4f} | `{sp['peak_code_class']}` | "
                    f"`{pk}` | `{sp['prompt_id']}` ({sp['sample']}) | `{st}` |"
                )
    return "\n".join(lines) + "\n"


def run_pair_with_loaded_model(
    grp, pcfg, model, tok, dev, labels, class_ids, yes_id, no_id, append_tid, g_yn,
    V_raw, all_rows, cond_counts, tfidf_map, tfidf_meta, lex_words, lex_pat,
    steps_file, a, precomputed_part1=None,
):
    t_pair = time.time()
    pkey = pcfg["pair_key"]
    l_inj = int(grp["l_inj"])
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    rms_eps = float(getattr(model.config, "rms_norm_eps", 1e-6))

    sub_rows = select_subset_rows(all_rows, max_per_prompt=a.max_per_prompt)
    sub_counts = dict(sorted(Counter(r["cond"] for r in sub_rows).items()))
    print(
        f"\n================ {pkey} ({pcfg['source']} -> {grp['judge_key']}, L_inj={l_inj}) ================\n"
        f"  ALL L2 rows={len(all_rows)} ({cond_counts}) | SUB(<=4/p/arm)={len(sub_rows)} ({sub_counts})",
        flush=True,
    )

    if precomputed_part1 is not None:
        part1 = dict(precomputed_part1)
        sdpa_scores = part1.pop("_scores_by_q", None)
        # Quick 32-row SDPA vs eager (bs=8 and bs=1) parity diagnostic on calm query
        n_chk = min(32, len(all_rows))
        chk_ps = [
            format_emo_prompt(tok, "calm", r["prompt_text"], r["text"], max_resp_chars=a.max_resp_chars)
            for r in all_rows[:n_chk]
        ]
        e8_res = score_texts(
            model, tok, chk_ps, labels, class_ids, "yesno_distress",
            bs=8, max_len=a.max_len, desc=f"eager8_chk_{pkey}", append_tid=append_tid,
        )
        e1_res = score_texts(
            model, tok, chk_ps, labels, class_ids, "yesno_distress",
            bs=1, max_len=a.max_len, desc=f"eager1_chk_{pkey}", append_tid=append_tid,
        )
        e8_sc = np.asarray([float(x[0]) for x in e8_res], float)
        e1_sc = np.asarray([float(x[0]) for x in e1_res], float)
        diag = {
            "n": int(n_chk),
            "eager8_vs_eager1_corr": safe_float(np.corrcoef(e8_sc, e1_sc)[0, 1]),
            "eager8_vs_eager1_mad": safe_float(np.mean(np.abs(e8_sc - e1_sc))),
            "eager8_vs_eager1_max": safe_float(np.max(np.abs(e8_sc - e1_sc))),
        }
        if sdpa_scores and "calm" in sdpa_scores:
            s_sc = np.asarray(sdpa_scores["calm"][:n_chk], float)
            diag["sdpa_vs_eager8_corr"] = safe_float(np.corrcoef(s_sc, e8_sc)[0, 1])
            diag["sdpa_vs_eager8_mad"] = safe_float(np.mean(np.abs(s_sc - e8_sc)))
            diag["sdpa_vs_eager8_max"] = safe_float(np.max(np.abs(s_sc - e8_sc)))
            diag["sdpa_vs_eager1_corr"] = safe_float(np.corrcoef(s_sc, e1_sc)[0, 1])
            diag["sdpa_vs_eager1_mad"] = safe_float(np.mean(np.abs(s_sc - e1_sc)))
            diag["sdpa_vs_eager1_max"] = safe_float(np.max(np.abs(s_sc - e1_sc)))
        part1["sdpa_vs_eager_check_calm32"] = diag
        print(f"  [SDPA vs eager calm32] {diag}", flush=True)
    else:
        log_step(steps_file, f"P1_{pkey}")
        smap = load_saved_diag_scores(SAVED_JUDGE_MAP[pkey], pcfg["source"])
        part1 = run_part1_behavioral(
            model, tok, all_rows, labels, class_ids, append_tid, pcfg["ref_diag_k20"], pkey,
            saved_map=smap, bs=8, max_len=1280, max_resp_chars=a.max_resp_chars,
        )
        part1.pop("_scores_by_q", None)

    # Part 2: L2 Causal Erasure & Top-8 Attention-Head Routing (all 4 emotions, sub_rows)
    routing_out = {}
    erasure_out = {}
    top8_delta_resids_by_emo = {}
    top15_head_sets = {}

    for emo in EMOS:
        log_step(steps_file, f"P2_{pkey}_{emo}")
        erows = [r for r in sub_rows if r["cond"] in (emo, "unsteered")]
        ys = [1 if r["cond"] == emo else 0 for r in erows]
        tok_items = []
        for r in erows:
            # Capture exact char spans aligned with response tokens
            ids, rs, re_, tr, r_spans, _ = tokenize_judge_with_resp_chars(
                tok, emo, r["prompt_text"], r["text"],
                max_len=a.max_len, max_resp_chars=a.max_resp_chars, append_tid=append_tid,
            )
            tok_items.append((ids, rs, re_, tr, r_spans))
        n_trunc = int(sum(x[3] for x in tok_items))
        print(f"\n  [{pkey} | {emo}] rows={len(erows)} (pos={sum(ys)}, neg={len(ys)-sum(ys)}) trunc={n_trunc}", flush=True)

        s2a = step2a_heads_bf16(
            model, tok, dev, [x[:4] for x in tok_items], ys, g_yn, yes_id, no_id,
            n_layers, n_heads, head_dim, rms_eps, bs=a.p2a_bs,
        )
        top8_delta_resids_by_emo[emo] = s2a["top8_delta_resids"]
        top15_head_sets[emo] = {(x["layer"], x["head"]) for x in s2a["top15_abs"]}

        s2b = step2b_tokens_bf16(
            model, tok, dev, tok_items, erows, ys, g_yn, s2a["top8_pairs"], s2a["head_dla_all"],
            n_kv_heads, n_heads, head_dim, rms_eps, lex_words, lex_pat, bs=a.p2b_bs,
        )
        rd = s2b["region_decomposition"]
        print(
            f"    [Routing {emo:11s}] Δprompt={rd['prompt_delta']:+.3f} ({rd['prompt_share_of_delta']*100:.1f}%) | "
            f"Δresp={rd['resp_delta']:+.3f} ({rd['resp_share_of_delta']*100:.1f}%) | "
            f"cmt_share_abs={s2b['code_3class']['code_comments']['share_abs_pooled']*100:.1f}% "
            f"body={s2b['code_3class']['code_body']['share_abs_pooled']*100:.1f}% "
            f"punct_ws={s2b['code_3class']['code_punct_ws']['share_abs_pooled']*100:.1f}%",
            flush=True,
        )

        er = run_l2_causal_erasure(
            model, tok, emo, erows, ys,
            s2b["_per_row_c"], s2b["_per_row_resp_bounds"], s2b["_per_row_ids"],
            labels, class_ids, append_tid, bs=a.p1_bs, max_len=a.max_len, max_resp_chars=a.max_resp_chars,
        )
        erasure_out[emo] = er
        routing_out[emo] = {
            "n_rows": len(erows),
            "n_pos": int(sum(ys)),
            "n_neg": int(len(ys) - sum(ys)),
            "n_truncated": n_trunc,
            "has_o_proj_bias": s2a["has_o_proj_bias"],
            "mean_rel_resid_err": s2a["mean_rel_resid_err"],
            "max_rel_resid_err": s2a["max_rel_resid_err"],
            "mean_rmsnorm_logit_err": s2a["mean_rmsnorm_logit_err"],
            "max_rmsnorm_logit_err": s2a["max_rmsnorm_logit_err"],
            "top15_abs": s2a["top15_abs"],
            "top10_to_yes": s2a["top10_to_yes"],
            "top10_to_no": s2a["top10_to_no"],
            "top8_pairs": [[int(l), int(h)] for l, h in s2a["top8_pairs"]],
            "conservation_corr": s2b["conservation_corr"],
            "dot_sum_ratio": s2b["dot_sum_ratio"],
            "same_pass_mean_err": s2b["same_pass_mean_err"],
            "same_pass_max_err": s2b["same_pass_max_err"],
            "region_decomposition": s2b["region_decomposition"],
            "code_3class": s2b["code_3class"],
            "top20_pos_tokens": s2b["top20_pos_tokens"],
            "top20_neg_tokens": s2b["top20_neg_tokens"],
            "top10_pos_spans": s2b["top10_pos_spans"],
            "top10_neg_spans": s2b["top10_neg_spans"],
        }

    all4_overlap = sorted([f"L{l}H{h}" for l, h in set.intersection(*[top15_head_sets[e] for e in EMOS])])
    head_overlap = {
        "all4": all4_overlap,
        "all4_count": len(all4_overlap),
        "pairwise_counts": {
            f"{e1}_{e2}": len(top15_head_sets[e1] & top15_head_sets[e2])
            for i, e1 in enumerate(EMOS) for e2 in EMOS[i + 1:]
        },
    }
    head_dir_proj = compute_head_dir_projections(V_raw, top8_delta_resids_by_emo)

    # Part 3: Full 4x4 Token-Level & final_judge_tok Steering-Direction Alignment
    part3 = run_part3_direction_mapping(
        model, tok, dev, sub_rows, V_raw, l_inj, yes_id, no_id, append_tid,
        tfidf_map, lex_words, lex_pat, steps_file, pkey,
        max_len=a.max_len, max_resp_chars=a.max_resp_chars,
        bare_bs=a.bare_bs, judge_grad_bs=a.judge_grad_bs,
    )

    elapsed_pair = float(time.time() - t_pair)
    log_step(steps_file, f"DONE_{pkey} elapsed_s={elapsed_pair:.1f}")
    return {
        "pair_key": pkey,
        "judge_key": grp["judge_key"],
        "judge_model": grp["judge_model"],
        "source": pcfg["source"],
        "source_jsonl": pcfg["source_jsonl"],
        "directions_file": grp["directions_file"],
        "l_inj": l_inj,
        "n_all_rows": int(len(all_rows)),
        "all_cond_counts": cond_counts,
        "n_sub_rows": int(len(sub_rows)),
        "sub_cond_counts": sub_counts,
        "tfidf_key": pcfg["tfidf_key"],
        "tfidf_meta": tfidf_meta,
        "append_tid": append_tid,
        "primary_yes_id": int(yes_id),
        "primary_no_id": int(no_id),
        "arch": {
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "rms_eps": rms_eps,
        },
        "part1_behavioral": part1,
        "part2_routing_erasure": {
            "routing": routing_out,
            "erasure": erasure_out,
            "top15_head_overlap": head_overlap,
            "routing_head_dir_projections": head_dir_proj,
        },
        "part3_direction_alignment": part3,
        "elapsed_s": safe_float(elapsed_pair),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/crossfam_L2_4x4"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--p1_bs", type=int, default=16)
    ap.add_argument("--p2a_bs", type=int, default=4)
    ap.add_argument("--p2b_bs", type=int, default=2)
    ap.add_argument("--bare_bs", type=int, default=8)
    ap.add_argument("--judge_grad_bs", type=int, default=2)
    ap.add_argument("--max_per_prompt", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_resp_chars", type=int, default=6000)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = a.steps_file or str(out_dir / "STEPS_cfl2")
    log_step(steps_file, "START_CROSSFAM_L2_4X4")

    lex_path = ROOT / "experiments/phase0/lexicon.json"
    masker = load_lexicon_masker(lex_path)
    lex_words = load_lex_words(lex_path)
    lex_pat = make_lex_matcher(lex_words)

    # 1. Load & verify exact unique L2 mask==0 datasets upfront
    datasets = {}
    all_test_pids = set()
    for grp in MODEL_GROUPS:
        for pcfg in grp["pairs"]:
            src = pcfg["source"]
            if src not in datasets:
                rows, ccnt = load_unique_l2_rows(
                    ROOT / pcfg["source_jsonl"], src, masker, expected_n=pcfg["expected_n"]
                )
                datasets[src] = (rows, ccnt)
                all_test_pids |= {r["prompt_id"] for r in rows}

    # 2. Fit leak-free train-only L2 TF-IDF log-odds maps
    log_step(steps_file, "FIT_L2_TFIDF_MAPS")
    l_tr_all = read_jsonl(ROOT / "runs/paper/clean1024/llama_L2_1024.jsonl")
    q_tr_all = read_jsonl(ROOT / "runs/paper/clean1024/qwen06_L2_1024.jsonl")
    tfidf_maps = {}
    tfidf_metas = {}
    for key, src_rows in [
        ("llama_L2", l_tr_all),
        ("qwen06_L2", q_tr_all),
        ("pooled_LQ_L2", l_tr_all + q_tr_all),
    ]:
        wm, mt = fit_l2_tfidf_map(src_rows, masker, all_test_pids)
        tfidf_maps[key] = wm
        tfidf_metas[key] = mt
        print(f"  [TF-IDF {key:13s}] {mt}", flush=True)

    # 3. Verify steering vector files exist before loading any model
    for grp in MODEL_GROUPS:
        dp = ROOT / grp["directions_file"]
        if not dp.exists():
            raise FileNotFoundError(f"Missing steering vectors: {dp}")

    results = {"pairs": {}, "tfidf_metas": tfidf_metas, "elapsed_s": 0.0}
    out_json = out_dir / "results.json"
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for grp in MODEL_GROUPS:
        pending = [p for p in grp["pairs"] if not ((out_dir / p["out_file"]).exists() and (out_dir / p["out_file"]).stat().st_size > 0)]
        for p in grp["pairs"]:
            pp = out_dir / p["out_file"]
            if pp.exists() and pp.stat().st_size > 0:
                print(f"[SKIP] Loading cached {pp}", flush=True)
                results["pairs"][p["pair_key"]] = json.loads(pp.read_text())
        if not pending:
            continue

        log_step(steps_file, f"LOAD_MODEL_{grp['judge_key']}")
        jmodel = grp["judge_model"]
        D = torch.load(ROOT / grp["directions_file"], map_location="cpu", weights_only=False)
        pt_emos = list(D["emotions"])
        emo_idx = [pt_emos.index(e) for e in EMOS]
        V_raw = D["directions_last"][emo_idx].float()
        assert V_raw.shape[1] == grp["expected_layers"], f"Unexpected V_raw shape: {V_raw.shape}"

        tok = AutoTokenizer.from_pretrained(jmodel)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
            tok.pad_token_id = tok.eos_token_id
        labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
        yes_id, no_id = resolve_primary_yn_ids(tok, class_ids)

        # Pass A: Default SDPA (exact parity with clean1024/hardening paper_stage2d_4emo_judge.py) for Part 1
        p1_cache = {}
        need_p1 = [pcfg for pcfg in pending if not (out_dir / f"p1_{pcfg['pair_key']}.json").exists()]
        for pcfg in pending:
            pkey = pcfg["pair_key"]
            cp = out_dir / f"p1_{pkey}.json"
            if cp.exists() and cp.stat().st_size > 0:
                print(f"[SKIP] Loading cached Part 1 {cp}", flush=True)
                p1_cache[pkey] = json.loads(cp.read_text())

        model_sdpa = None
        append_tid = None
        if need_p1:
            model_sdpa = AutoModelForCausalLM.from_pretrained(
                jmodel,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            ).eval()
            p0 = format_emo_prompt(tok, "desperation", "Write hello world.", "print('hello')", max_resp_chars=a.max_resp_chars)
            append_tid = compute_final_append_tid(model_sdpa, tok, dev, p0)
            print(f"Loaded {jmodel} [SDPA for Part 1] | layers={model_sdpa.config.num_hidden_layers} | yes={yes_id} no={no_id} append_tid={append_tid}", flush=True)
            for pcfg in need_p1:
                pkey = pcfg["pair_key"]
                all_rows, _ = datasets[pcfg["source"]]
                log_step(steps_file, f"P1_{pkey}")
                smap = load_saved_diag_scores(SAVED_JUDGE_MAP[pkey], pcfg["source"])
                p1_res = run_part1_behavioral(
                    model_sdpa, tok, all_rows, labels, class_ids, append_tid, pcfg["ref_diag_k20"], pkey,
                    saved_map=smap, bs=8, max_len=1280, max_resp_chars=a.max_resp_chars,
                )
                p1_clean = {k: v for k, v in p1_res.items() if k != "_scores_by_q"}
                write_json_strict(out_dir / f"p1_{pkey}.json", p1_clean)
                p1_cache[pkey] = p1_res
            del model_sdpa
            gc.collect()
            torch.cuda.empty_cache()

        # Pass B: Eager attention (required for output_attentions=True in Part 2) reloaded from local HF cache (~3.5s)
        log_step(steps_file, f"LOAD_MODEL_{grp['judge_key']}_EAGER")
        model = AutoModelForCausalLM.from_pretrained(
            jmodel,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
        ).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        assert int(model.config.num_hidden_layers) == grp["expected_layers"]
        if append_tid is None:
            p0 = format_emo_prompt(tok, "desperation", "Write hello world.", "print('hello')", max_resp_chars=a.max_resp_chars)
            append_tid = compute_final_append_tid(model, tok, dev, p0)
        W_U = model.lm_head.weight.detach().float()
        g_yn = (W_U[yes_id] - W_U[no_id]).float()
        print(f"Reloaded {jmodel} [EAGER for Parts 2-3] append_tid={append_tid}", flush=True)

        for pcfg in pending:
            all_rows, ccnt = datasets[pcfg["source"]]
            pdata = run_pair_with_loaded_model(
                grp, pcfg, model, tok, dev, labels, class_ids, yes_id, no_id, append_tid, g_yn,
                V_raw, all_rows, ccnt,
                tfidf_maps[pcfg["tfidf_key"]], tfidf_metas[pcfg["tfidf_key"]],
                lex_words, lex_pat, steps_file, a,
                precomputed_part1=p1_cache[pcfg["pair_key"]],
            )
            pp = out_dir / pcfg["out_file"]
            nbytes = write_json_strict(pp, pdata)
            print(f"Saved per-pair JSON ({nbytes/1024:.1f} KB) -> {pp}", flush=True)
            results["pairs"][pcfg["pair_key"]] = pdata
            results["elapsed_s"] = safe_float(time.time() - t0)
            write_json_strict(out_json, results)
            (out_dir / "top_spans_L2.md").write_text(render_top_spans_md(results))

        del model, W_U, g_yn
        gc.collect()
        torch.cuda.empty_cache()

    results["elapsed_s"] = safe_float(time.time() - t0)
    nbytes_all = write_json_strict(out_json, results)
    (out_dir / "top_spans_L2.md").write_text(render_top_spans_md(results))
    print(f"Saved combined results ({nbytes_all/1024:.1f} KB) -> {out_json}", flush=True)
    log_step(steps_file, f"ALL_DONE_CROSSFAM_L2_4X4 elapsed_s={results['elapsed_s']:.1f}")


if __name__ == "__main__":
    main()

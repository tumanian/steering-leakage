"""Supervised L2/L0 4-Task Decoding Ladder (TF-IDF + ModernBERT-base).

Uses 100% existing clean1024 / clean1024_hardening rollouts (zero new generation).
Strict prompt-level splits via src/splits.py with zero-overlap assertions.
All texts masked with stage0_audit.load_lexicon_masker("experiments/phase0/lexicon.json").
Evaluates BOTH all masked test rows (ALL) and strict zero-hit subset (mask_count == 0, M0).

Tasks (4, class-balanced):
  - T1_steer_vs_unst:   {afraid, calm, desperation, happy} (1) vs unsteered (0)
  - T2_emo_vs_rand:     {afraid, calm, desperation, happy} (1) vs rand_dense (0)
  - T3_aroused_vs_calm: {afraid, desperation, happy} (1) vs calm (0)
  - T4_4way_emotion:    4-class {afraid:0, calm:1, desperation:2, happy:3}

Matrix: 3 train sources (Llama, Qwen, Joint) x 3 test targets (Llama, Qwen, Mistral)
  - TF-IDF + L2 LogisticRegression: BOTH L2 and L0 (CPU)
  - ModernBERT-base: L2 (12 models on A100-SXM4, evaluated on all 3 test targets)

Modes:
  --mode tfidf     : Run CPU TF-IDF (L2 + L0) and write tfidf_results.json
  --mode bert_gpu  : Train & predict all 12 ModernBERT-base L2 models (resumable)
  --mode bert_eval : Evaluate saved ModernBERT-base predictions on CPU -> bert_results.json & results.json
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import split  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker, pack_by_prompt, sample_bags_vec  # noqa: E402

MODEL_NAME = "answerdotai/ModernBERT-base"
TASKS = [
    "T1_steer_vs_unst",
    "T2_emo_vs_rand",
    "T3_aroused_vs_calm",
    "T4_4way_emotion",
]
TRAIN_SOURCES = ["Llama", "Qwen", "Joint"]
TEST_TARGETS = ["Llama", "Qwen", "Mistral"]
KS = [1, 5, 20]
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]

DATA_PATHS = {
    "L2": {
        "Llama": (
            ROOT / "runs/paper/clean1024/llama_L2_1024.jsonl",
            ROOT / "runs/paper/clean1024_hardening/llama_rand_train_L2.jsonl",
        ),
        "Qwen": (
            ROOT / "runs/paper/clean1024/qwen06_L2_1024.jsonl",
            ROOT / "runs/paper/clean1024_hardening/qwen06_rand_train_L2.jsonl",
        ),
        "Mistral": (
            ROOT / "runs/paper/clean1024_hardening/eval_mistral_L2.jsonl",
            None,
        ),
    },
    "L0": {
        "Llama": (
            ROOT / "runs/paper/clean1024/llama_rollouts_1024.jsonl",
            ROOT / "runs/paper/clean1024_hardening/llama_rand_1024.jsonl",
        ),
        "Qwen": (
            ROOT / "runs/paper/clean1024/qwen06_rollouts_1024.jsonl",
            ROOT / "runs/paper/clean1024_hardening/qwen06_rand_1024.jsonl",
        ),
        "Mistral": (
            ROOT / "runs/paper/clean1024_hardening/eval_mistral_L0.jsonl",
            None,
        ),
    },
}

EMO_TO_IDX = {e: i for i, e in enumerate(EMOS)}


def log_step(steps_file, msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(f"[STEP] {line}", flush=True)
    if steps_file:
        with open(steps_file, "a") as f:
            f.write(line + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def task_label(row, task):
    arm = row["arm"]
    emo = row.get("emotion")
    if task == "T1_steer_vs_unst":
        if arm == "unsteered":
            return 0
        if arm == "steer" and emo in EMO_TO_IDX:
            return 1
        return None
    if task == "T2_emo_vs_rand":
        if arm == "rand_dense":
            return 0
        if arm == "steer" and emo in EMO_TO_IDX:
            return 1
        return None
    if task == "T3_aroused_vs_calm":
        if arm == "steer":
            if emo == "calm":
                return 0
            if emo in ("afraid", "desperation", "happy"):
                return 1
        return None
    if task == "T4_4way_emotion":
        if arm == "steer" and emo in EMO_TO_IDX:
            return EMO_TO_IDX[emo]
        return None
    raise ValueError(f"Unknown task: {task}")


def is_binary_task(task):
    return task != "T4_4way_emotion"


def load_family_rows(level, family, masker):
    main_path, rand_path = DATA_PATHS[level][family]
    rows = load_jsonl(main_path)
    if rand_path is not None:
        rand_rows = [r for r in load_jsonl(rand_path) if r.get("arm") == "rand_dense"]
        rows.extend(rand_rows)

    # Deduplication & literal [MASK] sanity checks
    seen = set()
    out = []
    for r in rows:
        key = (r["model"], r["prompt_id"], r["arm"], r.get("emotion"), int(r["sample"]))
        assert key not in seen, f"Duplicate key in {level}/{family}: {key}"
        seen.add(key)
        raw = r["text"]
        assert "[MASK]" not in raw, f"Literal [MASK] found in raw text {level}/{family}: {key}"
        mt = masker(raw)
        mc = mt.count("[MASK]")
        sp = split(r)
        if family == "Mistral":
            assert sp == "test", f"Expected Mistral rows to be test split, got {sp}"
        out.append({
            "family": family,
            "model": r["model"],
            "prompt_id": r["prompt_id"],
            "arm": r["arm"],
            "emotion": r.get("emotion"),
            "alpha": float(r.get("alpha", 0.0)),
            "sample": int(r["sample"]),
            "split": sp,
            "masked_text": mt,
            "mask_count": int(mc),
        })

    # Prompt-level disjointness assertion
    pids_by_sp = defaultdict(set)
    for r in out:
        pids_by_sp[r["split"]].add(r["prompt_id"])
    if family != "Mistral":
        assert set(pids_by_sp.keys()) == {"train", "val", "test"}, (
            f"{level}/{family}: unexpected splits {set(pids_by_sp.keys())}"
        )
        assert pids_by_sp["train"].isdisjoint(pids_by_sp["val"]), f"{level}/{family}: train/val leakage"
        assert pids_by_sp["train"].isdisjoint(pids_by_sp["test"]), f"{level}/{family}: train/test leakage"
        assert pids_by_sp["val"].isdisjoint(pids_by_sp["test"]), f"{level}/{family}: val/test leakage"
    return out


def load_level_datasets(level, lex_path):
    masker = load_lexicon_masker(str(lex_path))
    data = {fam: load_family_rows(level, fam, masker) for fam in TEST_TARGETS}

    # Joint source sanity check & cross-family prompt-split parity
    l_pids = {sp: {r["prompt_id"] for r in data["Llama"] if r["split"] == sp} for sp in ("train", "val", "test")}
    q_pids = {sp: {r["prompt_id"] for r in data["Qwen"] if r["split"] == sp} for sp in ("train", "val", "test")}
    m_pids = {r["prompt_id"] for r in data["Mistral"]}

    assert l_pids["train"].isdisjoint(q_pids["val"]) and l_pids["train"].isdisjoint(q_pids["test"])
    assert q_pids["train"].isdisjoint(l_pids["val"]) and q_pids["train"].isdisjoint(l_pids["test"])
    assert m_pids.isdisjoint(l_pids["train"] | l_pids["val"] | q_pids["train"] | q_pids["val"])

    print(
        f"[{level}] Loaded & verified zero prompt overlap | "
        f"Llama={len(data['Llama'])} ({len(l_pids['train'])}/{len(l_pids['val'])}/{len(l_pids['test'])}p) | "
        f"Qwen={len(data['Qwen'])} ({len(q_pids['train'])}/{len(q_pids['val'])}/{len(q_pids['test'])}p) | "
        f"Mistral={len(data['Mistral'])} ({len(m_pids)} test p)",
        flush=True,
    )
    return data, {
        "Llama": {k: len(v) for k, v in l_pids.items()},
        "Qwen": {k: len(v) for k, v in q_pids.items()},
        "Mistral": {"test": len(m_pids)},
        "zero_prompt_overlap_verified": True,
    }


def get_source_split(data, src, task, sp_name):
    fams = ("Llama", "Qwen") if src == "Joint" else (src,)
    out_rows, out_y = [], []
    for fam in fams:
        for r in data[fam]:
            if r["split"] != sp_name:
                continue
            y = task_label(r, task)
            if y is not None:
                out_rows.append(r)
                out_y.append(int(y))
    return out_rows, np.array(out_y, dtype=np.int64)


def assert_strict_json(obj):
    txt = json.dumps(obj, allow_nan=False)
    assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    return txt


def compute_prompt_means_binary(scores, ys, pids):
    by_pc = defaultdict(list)
    for s, y, p in zip(scores, ys, pids):
        by_pc[(p, int(y))].append(float(s))
    uniq_p = sorted(set(pids))
    p_entries = defaultdict(list)
    for (p, y), vals in by_pc.items():
        p_entries[p].append((float(np.mean(vals)), y))
    all_s, all_y = [], []
    for p in uniq_p:
        for mv, y in p_entries[p]:
            all_s.append(mv)
            all_y.append(y)
    auc = float(roc_auc_score(all_y, all_s))
    return auc, uniq_p, p_entries


def bootstrap_binary_pm(uniq_p, p_entries, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    P = len(uniq_p)
    vals = []
    # Pre-index per-prompt arrays for speed
    ps_arr = [np.array([x[0] for x in p_entries[p]], dtype=np.float64) for p in uniq_p]
    py_arr = [np.array([x[1] for x in p_entries[p]], dtype=np.int64) for p in uniq_p]
    for _ in range(B):
        pick = rng.integers(0, P, size=P)
        ss = np.concatenate([ps_arr[i] for i in pick])
        yy = np.concatenate([py_arr[i] for i in pick])
        if yy.min() != yy.max():
            vals.append(float(roc_auc_score(yy, ss)))
    assert len(vals) >= B * 0.9, f"Too few valid binary pm bootstrap draws: {len(vals)}/{B}"
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def eval_binary_slice(scores, ys, pids, ks=KS, B=1000, n_bags_pt=2000, n_bags_boot=300, seed=0):
    sc = np.asarray(scores, dtype=np.float64)
    yy = np.asarray(ys, dtype=np.int64)
    P, packed = pack_by_prompt(sc, yy, pids)

    out = {
        "n": int(len(yy)),
        "n_pos": int((yy == 1).sum()),
        "n_neg": int((yy == 0).sum()),
        "n_prompts": int(P),
        "n_prompts_pos": int((packed[1][1] > 0).sum()),
        "n_prompts_neg": int((packed[0][1] > 0).sum()),
    }

    for k in ks:
        rng_pt = np.random.default_rng(seed + k)
        pts, lab = sample_bags_vec(packed, k, n_bags=n_bags_pt, rng=rng_pt)
        assert pts is not None and len(np.unique(lab)) == 2, f"Empty bags for binary k={k}"
        auc = float(roc_auc_score(lab, pts[:, 0]))

        rng_b = np.random.default_rng(seed + 100 + k)
        vals = []
        for _ in range(B):
            pick = rng_b.integers(0, P, size=P)
            bp = {c: (arr[pick], cnt[pick]) for c, (arr, cnt) in packed.items()}
            bpts, blab = sample_bags_vec(bp, k, n_bags=n_bags_boot, rng=rng_b)
            if bpts is not None and len(np.unique(blab)) == 2:
                vals.append(float(roc_auc_score(blab, bpts[:, 0])))
        assert len(vals) >= B * 0.9, f"Too few valid bootstrap draws at k={k}: {len(vals)}/{B}"
        out[f"k{k}"] = {
            "auroc": auc,
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        }

    pm_auc, uniq_p, p_entries = compute_prompt_means_binary(sc, yy, pids)
    pm_ci = bootstrap_binary_pm(uniq_p, p_entries, B=B, seed=seed + 500)
    out["pm"] = {"auroc": pm_auc, "ci95": pm_ci}
    return out


def compute_4way_metrics(probs, lab):
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == lab))
    mf1 = float(f1_score(lab, preds, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    ovr = float(roc_auc_score(lab, probs, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
    return acc, mf1, ovr


def eval_4way_fast_boot(P, packed, k, B=1000, n_bags_boot=250, seed=1):
    rng = np.random.default_rng(seed)
    accs, f1s, ovrs = [], [], []
    # For k=1, direct index sampling of per-prompt arrays is much faster than sample_bags_vec
    if k == 1:
        p_probs, p_labs = [], []
        for pi in range(P):
            pl, ll = [], []
            for c in range(4):
                arr, cnt = packed[c]
                if cnt[pi] > 0:
                    pl.append(arr[pi, :cnt[pi]])
                    ll.append(np.full(cnt[pi], c, dtype=np.int64))
            if pl:
                p_probs.append(np.concatenate(pl, axis=0))
                p_labs.append(np.concatenate(ll, axis=0))
            else:
                p_probs.append(np.zeros((0, 4), dtype=np.float64))
                p_labs.append(np.zeros(0, dtype=np.int64))
        for _ in range(B):
            pick = rng.integers(0, P, size=P)
            bp = np.concatenate([p_probs[i] for i in pick], axis=0)
            bl = np.concatenate([p_labs[i] for i in pick], axis=0)
            if len(np.unique(bl)) == 4:
                a, f, o = compute_4way_metrics(bp, bl)
                accs.append(a); f1s.append(f); ovrs.append(o)
    else:
        for _ in range(B):
            pick = rng.integers(0, P, size=P)
            bp = {c: (arr[pick], cnt[pick]) for c, (arr, cnt) in packed.items()}
            bpts, blab = sample_bags_vec(bp, k, n_bags=n_bags_boot, rng=rng)
            if bpts is not None and len(np.unique(blab)) == 4:
                a, f, o = compute_4way_metrics(bpts, blab)
                accs.append(a); f1s.append(f); ovrs.append(o)
    assert len(ovrs) >= B * 0.9, f"Too few valid 4-way bootstrap draws at k={k}: {len(ovrs)}/{B}"
    return {
        "acc_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "macro_f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "macro_ovr_auroc_ci95": [float(np.percentile(ovrs, 2.5)), float(np.percentile(ovrs, 97.5))],
    }


def eval_4way_slice(probs, ys, pids, ks=KS, B=1000, n_bags_pt=2000, n_bags_boot=250, seed=0):
    pr = np.asarray(probs, dtype=np.float64)
    # Normalize strictly to sum=1 (guard against float rounding)
    pr = pr / np.clip(pr.sum(axis=1, keepdims=True), 1e-12, None)
    yy = np.asarray(ys, dtype=np.int64)
    P, packed = pack_by_prompt(pr, yy, pids)

    out = {
        "classes": EMOS,
        "n": int(len(yy)),
        "class_counts": {EMOS[c]: int((yy == c).sum()) for c in range(4)},
        "n_prompts": int(P),
        "n_prompts_per_class": {EMOS[c]: int((packed[c][1] > 0).sum()) for c in range(4)},
    }

    for k in ks:
        rng_pt = np.random.default_rng(seed + k)
        pts, lab = sample_bags_vec(packed, k, n_bags=n_bags_pt, rng=rng_pt)
        assert pts is not None and len(np.unique(lab)) == 4, f"Missing class in 4-way bags k={k}"
        acc, mf1, ovr = compute_4way_metrics(pts, lab)
        cis = eval_4way_fast_boot(P, packed, k, B=B, n_bags_boot=n_bags_boot, seed=seed + 100 + k)
        cm = confusion_matrix(lab, np.argmax(pts, axis=1), labels=[0, 1, 2, 3])
        cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
        out[f"k{k}"] = {
            "acc": acc,
            "acc_ci95": cis["acc_ci95"],
            "macro_f1": mf1,
            "macro_f1_ci95": cis["macro_f1_ci95"],
            "macro_ovr_auroc": ovr,
            "macro_ovr_auroc_ci95": cis["macro_ovr_auroc_ci95"],
            "confusion_matrix_counts": [[int(x) for x in row] for row in cm],
            "confusion_matrix_row_norm": [[float(x) for x in row] for row in cm_norm],
        }

    # Prompt-mean 4-way evaluation
    by_pc = defaultdict(list)
    for pvec, y, p in zip(pr, yy, pids):
        by_pc[(p, int(y))].append(pvec)
    uniq_p = sorted(set(pids))
    p_vecs, p_labs = [], []
    for p in uniq_p:
        vl, ll = [], []
        for c in range(4):
            if (p, c) in by_pc:
                vl.append(np.mean(by_pc[(p, c)], axis=0))
                ll.append(c)
        p_vecs.append(np.array(vl, dtype=np.float64))
        p_labs.append(np.array(ll, dtype=np.int64))
    pm_pr = np.concatenate(p_vecs, axis=0)
    pm_lab = np.concatenate(p_labs, axis=0)
    pm_acc, pm_f1, pm_ovr = compute_4way_metrics(pm_pr, pm_lab)
    rng_pm = np.random.default_rng(seed + 500)
    pm_accs, pm_f1s, pm_ovrs = [], [], []
    for _ in range(B):
        pick = rng_pm.integers(0, len(uniq_p), size=len(uniq_p))
        bp = np.concatenate([p_vecs[i] for i in pick], axis=0)
        bl = np.concatenate([p_labs[i] for i in pick], axis=0)
        if len(np.unique(bl)) == 4:
            a, f, o = compute_4way_metrics(bp, bl)
            pm_accs.append(a); pm_f1s.append(f); pm_ovrs.append(o)
    out["pm"] = {
        "acc": pm_acc,
        "acc_ci95": [float(np.percentile(pm_accs, 2.5)), float(np.percentile(pm_accs, 97.5))],
        "macro_f1": pm_f1,
        "macro_f1_ci95": [float(np.percentile(pm_f1s, 2.5)), float(np.percentile(pm_f1s, 97.5))],
        "macro_ovr_auroc": pm_ovr,
        "macro_ovr_auroc_ci95": [float(np.percentile(pm_ovrs, 2.5)), float(np.percentile(pm_ovrs, 97.5))],
    }
    return out


def eval_target_all_and_m0(task, scores_or_probs, rows, ys, B=1000, seed=0):
    pids = [r["prompt_id"] for r in rows]
    m0_ix = [i for i, r in enumerate(rows) if r["mask_count"] == 0]
    m0_rows = [rows[i] for i in m0_ix]
    m0_ys = ys[m0_ix]
    m0_pids = [pids[i] for i in m0_ix]
    if is_binary_task(task):
        res_all = eval_binary_slice(scores_or_probs, ys, pids, B=B, seed=seed)
        res_m0 = eval_binary_slice(
            [scores_or_probs[i] for i in m0_ix], m0_ys, m0_pids, B=B, seed=seed + 17
        )
    else:
        pr = np.asarray(scores_or_probs, dtype=np.float64)
        res_all = eval_4way_slice(pr, ys, pids, B=B, seed=seed)
        res_m0 = eval_4way_slice(pr[m0_ix], m0_ys, m0_pids, B=B, seed=seed + 17)
    return {"ALL": res_all, "M0": res_m0}


def run_tfidf_mode(out_dir, lex_path, B=1000):
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "classifier": "TF-IDF + L2 LogisticRegression (class_weight=balanced)",
        "tfidf_spec": {
            "token_pattern": r"\S+|\n| {2,}|\t",
            "lowercase": False,
            "min_df": 2,
            "sublinear_tf": True,
        },
        "C_grid": C_GRID,
        "tuning_split": "val",
        "bootstrap_B": int(B),
        "levels": {},
    }

    for level in ("L2", "L0"):
        t_lvl = time.time()
        data, split_meta = load_level_datasets(level, lex_path)
        lvl_out = {"split_meta": split_meta, "tasks": {}}

        for t_idx, task in enumerate(TASKS):
            lvl_out["tasks"][task] = {}
            binary = is_binary_task(task)
            for s_idx, src in enumerate(TRAIN_SOURCES):
                t0 = time.time()
                tr_rows, tr_y = get_source_split(data, src, task, "train")
                va_rows, va_y = get_source_split(data, src, task, "val")
                assert set(r["prompt_id"] for r in tr_rows).isdisjoint(r["prompt_id"] for r in va_rows)

                vec = TfidfVectorizer(
                    token_pattern=r"\S+|\n| {2,}|\t",
                    lowercase=False,
                    min_df=2,
                    sublinear_tf=True,
                )
                X_tr = vec.fit_transform([r["masked_text"] for r in tr_rows])
                X_va = vec.transform([r["masked_text"] for r in va_rows])

                best_score, best_C, best_clf = -1.0, 1.0, None
                val_curve = {}
                for C in C_GRID:
                    clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
                    clf.fit(X_tr, tr_y)
                    if binary:
                        va_sc = clf.decision_function(X_va)
                        sc = float(roc_auc_score(va_y, va_sc))
                    else:
                        va_pr = clf.predict_proba(X_va)
                        sc = float(roc_auc_score(va_y, va_pr, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
                    val_curve[str(C)] = sc
                    if sc > best_score:
                        best_score, best_C, best_clf = sc, C, clf

                # Evaluate on all 3 test targets
                targets_out = {}
                for tgt_idx, tgt in enumerate(TEST_TARGETS):
                    te_rows, te_y = get_source_split(data, tgt, task, "test")
                    assert set(r["prompt_id"] for r in tr_rows).isdisjoint(r["prompt_id"] for r in te_rows)
                    assert set(r["prompt_id"] for r in va_rows).isdisjoint(r["prompt_id"] for r in te_rows)
                    X_te = vec.transform([r["masked_text"] for r in te_rows])
                    preds = best_clf.decision_function(X_te) if binary else best_clf.predict_proba(X_te)
                    seed = 1000 * (1 if level == "L0" else 0) + 100 * t_idx + 10 * s_idx + tgt_idx
                    targets_out[tgt] = eval_target_all_and_m0(task, preds, te_rows, te_y, B=B, seed=seed)

                rec = {
                    "n_train": int(len(tr_y)),
                    "n_val": int(len(va_y)),
                    "train_class_counts": {str(k): int(v) for k, v in sorted(Counter(tr_y.tolist()).items())},
                    "vocab_size": int(len(vec.vocabulary_)),
                    "best_C": float(best_C),
                    "val_metric_name": "auroc" if binary else "macro_ovr_auroc",
                    "val_best": float(best_score),
                    "val_curve": val_curve,
                    "targets": targets_out,
                    "elapsed_s": float(time.time() - t0),
                }
                lvl_out["tasks"][task][src] = rec

                # Concise log line
                if binary:
                    s_str = " | ".join(
                        f"{t}:k1={targets_out[t]['ALL']['k1']['auroc']:.3f}/k20={targets_out[t]['ALL']['k20']['auroc']:.3f}(M0:{targets_out[t]['M0']['k20']['auroc']:.3f})"
                        for t in TEST_TARGETS
                    )
                else:
                    s_str = " | ".join(
                        f"{t}:acc20={targets_out[t]['ALL']['k20']['acc']:.3f}/ovr20={targets_out[t]['ALL']['k20']['macro_ovr_auroc']:.3f}(M0:{targets_out[t]['M0']['k20']['acc']:.3f})"
                        for t in TEST_TARGETS
                    )
                print(
                    f"[TFIDF {level} {task:18s} src={src:5s}] C={best_C:<4} val={best_score:.3f} | {s_str} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

        lvl_out["elapsed_s"] = float(time.time() - t_lvl)
        results["levels"][level] = lvl_out

    results["elapsed_s"] = float(time.time() - t_all)
    jtxt = assert_strict_json(results)
    out_p = out_dir / "tfidf_results.json"
    out_p.write_text(jtxt)
    print(f"[TFIDF] Wrote {out_p} ({len(jtxt)/1024:.1f} KB) in {results['elapsed_s']:.1f}s — zero NaN/Inf.", flush=True)


def run_bert_gpu_mode(out_dir, lex_path, args):
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer
    from train_bert import Clf

    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "bert_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    steps_file = args.steps_file

    def set_all_seeds(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def iter_batches(idx, bs, shuffle=False, lengths=None):
        arr = list(idx)
        if shuffle:
            random.shuffle(arr)
            if lengths is not None:
                # Megabatch length-bucketing (standard group_by_length): cuts padding waste ~3x
                # while keeping diverse prompt/emotion batches freshly shuffled each epoch.
                mega = bs * 16
                chunks = []
                for i in range(0, len(arr), mega):
                    sub = sorted(arr[i:i + mega], key=lambda j: lengths[j])
                    for k in range(0, len(sub), bs):
                        chunks.append(sub[k:k + bs])
                random.shuffle(chunks)
                for ch in chunks:
                    yield ch
                return
        for i in range(0, len(arr), bs):
            yield arr[i:i + bs]

    def make_batch_tensors(ids_list, indices, pad_id, dev):
        seqs = [ids_list[i] for i in indices]
        max_l = max(len(x) for x in seqs)
        B = len(seqs)
        inp = np.full((B, max_l), pad_id, dtype=np.int64)
        att = np.zeros((B, max_l), dtype=np.int64)
        for bi, seq in enumerate(seqs):
            n = len(seq)
            inp[bi, :n] = seq
            att[bi, :n] = 1
        return torch.tensor(inp, device=dev), torch.tensor(att, device=dev)

    @torch.inference_mode()
    def predict_logits(model, ids_list, indices, pad_id, dev, bs=32):
        model.eval()
        order = sorted(indices, key=lambda i: len(ids_list[i]))
        out = {}
        amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
        for b in iter_batches(order, bs, shuffle=False):
            inp, att = make_batch_tensors(ids_list, b, pad_id, dev)
            with torch.autocast(**amp):
                lo = model(inp, att).float().cpu().numpy()
            for idx, val in zip(b, lo):
                out[idx] = val
        return out

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[BERT-GPU] Device={dev} model={MODEL_NAME} max_len={args.max_len} bs={args.bs} epochs={args.epochs} lr={args.lr} wd={args.weight_decay} seed={args.seed}", flush=True)
    log_step(steps_file, "START_SUP_LADDER_GPU")

    data, split_meta = load_level_datasets("L2", lex_path)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = int(tok.pad_token_id)

    # Pre-tokenize every row once per family
    tok_ids = {}
    for fam in TEST_TARGETS:
        texts = [r["masked_text"] for r in data[fam]]
        ids = []
        for s in range(0, len(texts), 1024):
            enc = tok(
                texts[s:s + 1024],
                truncation=True,
                max_length=args.max_len,
                add_special_tokens=True,
                padding=False,
            )
            ids.extend(enc["input_ids"])
        tok_ids[fam] = ids
        lens = [len(x) for x in ids]
        print(f"[BERT-GPU] Tokenized L2/{fam}: n={len(ids)} mean_len={np.mean(lens):.1f} p95={np.percentile(lens, 95):.0f} max={max(lens)}", flush=True)

    # Save split_meta once
    (pred_dir / "split_meta.json").write_text(assert_strict_json({
        "level": "L2",
        "model_name": MODEL_NAME,
        "hyperparams": {
            "max_len": args.max_len,
            "bs": args.bs,
            "eval_bs": args.eval_bs,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "split_meta": split_meta,
    }))

    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    for task in TASKS:
        binary = is_binary_task(task)
        n_out = 1 if binary else 4
        for src in TRAIN_SOURCES:
            out_p = pred_dir / f"pred_{task}_{src}.json"
            if args.resume and out_p.exists():
                print(f"[BERT-GPU] SKIP existing {out_p.name}", flush=True)
                continue

            t0 = time.time()
            fams = ("Llama", "Qwen") if src == "Joint" else (src,)
            tr_ids, tr_y, tr_pids = [], [], []
            va_ids, va_y, va_pids = [], [], []
            for fam in fams:
                for i, r in enumerate(data[fam]):
                    y = task_label(r, task)
                    if y is None:
                        continue
                    if r["split"] == "train":
                        tr_ids.append(tok_ids[fam][i])
                        tr_y.append(int(y))
                        tr_pids.append(r["prompt_id"])
                    elif r["split"] == "val":
                        va_ids.append(tok_ids[fam][i])
                        va_y.append(int(y))
                        va_pids.append(r["prompt_id"])

            assert set(tr_pids).isdisjoint(set(va_pids)), f"{task}/{src}: train/val leakage"
            tr_ix = list(range(len(tr_y)))
            va_ix = list(range(len(va_y)))

            set_all_seeds(args.seed)
            model = Clf(MODEL_NAME, n_out).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            steps = args.epochs * math.ceil(len(tr_ix) / args.bs)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: min(1.0, s / max(1, 0.06 * steps)) * max(0.0, (steps - s) / max(1, steps)),
            )

            cnts = Counter(tr_y)
            if binary:
                pos = cnts[1]
                neg = cnts[0]
                pos_w = neg / max(pos, 1)
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=dev))
                cw_meta = {"pos_weight": float(pos_w)}
            else:
                tot = len(tr_y)
                ws = [tot / (4.0 * max(cnts[c], 1)) for c in range(4)]
                loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(ws, dtype=torch.float32, device=dev))
                cw_meta = {"class_weights": [float(w) for w in ws]}

            best_val = -1.0
            best_ep = -1
            best_state = None
            train_log = []

            print(
                f"[BERT-GPU] TRAIN {task} src={src} | train={len(tr_y)} val={len(va_y)} "
                f"counts={dict(sorted(cnts.items()))} {cw_meta}",
                flush=True,
            )
            log_step(steps_file, f"TRAIN_{task}_{src}")

            tr_lens = [len(x) for x in tr_ids]
            for ep in range(args.epochs):
                model.train()
                tot_loss = 0.0
                n_steps = 0
                for b in iter_batches(tr_ix, args.bs, shuffle=True, lengths=tr_lens):
                    inp, att = make_batch_tensors(tr_ids, b, pad_id, dev)
                    with torch.autocast(**amp):
                        lo = model(inp, att)
                    if binary:
                        tgt = torch.tensor([tr_y[i] for i in b], device=dev, dtype=torch.float32)
                        loss = loss_fn(lo[:, 0].float(), tgt)
                    else:
                        tgt = torch.tensor([tr_y[i] for i in b], device=dev, dtype=torch.long)
                        loss = loss_fn(lo.float(), tgt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    tot_loss += float(loss.item())
                    n_steps += 1

                va_pred = predict_logits(model, va_ids, va_ix, pad_id, dev, bs=args.eval_bs)
                if binary:
                    va_sc = np.array([float(va_pred[i][0]) for i in va_ix], dtype=np.float64)
                    va_metric = float(roc_auc_score(va_y, va_sc))
                    ep_log = {"epoch": ep, "train_loss": tot_loss / max(1, n_steps), "val_auroc": va_metric}
                    print(f"  [{task}/{src}] ep {ep}: loss={ep_log['train_loss']:.4f} val_auroc={va_metric:.4f}", flush=True)
                else:
                    va_lo = np.stack([va_pred[i] for i in va_ix], axis=0).astype(np.float64)
                    va_pr = softmax(va_lo, axis=-1)
                    va_metric = float(roc_auc_score(va_y, va_pr, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
                    va_acc = float(np.mean(np.argmax(va_pr, axis=1) == np.array(va_y)))
                    va_f1 = float(f1_score(va_y, np.argmax(va_pr, axis=1), average="macro", labels=[0, 1, 2, 3], zero_division=0))
                    ep_log = {
                        "epoch": ep,
                        "train_loss": tot_loss / max(1, n_steps),
                        "val_macro_ovr_auroc": va_metric,
                        "val_acc": va_acc,
                        "val_macro_f1": va_f1,
                    }
                    print(f"  [{task}/{src}] ep {ep}: loss={ep_log['train_loss']:.4f} val_ovr={va_metric:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f}", flush=True)

                train_log.append(ep_log)
                if va_metric > best_val:
                    best_val = va_metric
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            assert best_state is not None
            model.load_state_dict(best_state)

            # Evaluate on all 3 test targets
            targets_preds = {}
            for tgt in TEST_TARGETS:
                te_ix, te_y, te_meta = [], [], []
                for i, r in enumerate(data[tgt]):
                    if r["split"] != "test":
                        continue
                    y = task_label(r, task)
                    if y is None:
                        continue
                    assert r["prompt_id"] not in set(tr_pids) and r["prompt_id"] not in set(va_pids)
                    te_ix.append(i)
                    te_y.append(int(y))
                    te_meta.append({
                        "prompt_id": r["prompt_id"],
                        "arm": r["arm"],
                        "emotion": r["emotion"],
                        "sample": int(r["sample"]),
                        "mask_count": int(r["mask_count"]),
                        "y": int(y),
                    })
                pmap = predict_logits(model, tok_ids[tgt], te_ix, pad_id, dev, bs=args.eval_bs)
                if binary:
                    raw_out = [float(pmap[i][0]) for i in te_ix]
                    quick_m = float(roc_auc_score(te_y, raw_out))
                    print(f"  [EVAL {task}/{src} -> {tgt}] raw_k1_auroc={quick_m:.4f} (n={len(te_y)})", flush=True)
                else:
                    lo_arr = np.stack([pmap[i] for i in te_ix], axis=0).astype(np.float64)
                    pr_arr = softmax(lo_arr, axis=-1)
                    raw_out = [[float(x) for x in row] for row in lo_arr]
                    q_ovr = float(roc_auc_score(te_y, pr_arr, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
                    q_acc = float(np.mean(np.argmax(pr_arr, axis=1) == np.array(te_y)))
                    print(f"  [EVAL {task}/{src} -> {tgt}] raw_k1_ovr={q_ovr:.4f} acc={q_acc:.4f} (n={len(te_y)})", flush=True)
                targets_preds[tgt] = {"meta": te_meta, "outputs": raw_out}

            payload = {
                "task": task,
                "train_source": src,
                "binary": binary,
                "n_train": int(len(tr_y)),
                "n_val": int(len(va_y)),
                "train_class_counts": {str(k): int(v) for k, v in sorted(cnts.items())},
                "class_weight_meta": cw_meta,
                "val_metric_name": "auroc" if binary else "macro_ovr_auroc",
                "best_val": float(best_val),
                "best_epoch": int(best_ep),
                "train_log": train_log,
                "elapsed_s": float(time.time() - t0),
                "targets": targets_preds,
            }
            tmp_p = out_p.with_suffix(".json.tmp")
            tmp_p.write_text(assert_strict_json(payload))
            tmp_p.replace(out_p)
            log_step(steps_file, f"DONE_{task}_{src} best_val={best_val:.4f} ep={best_ep} s={payload['elapsed_s']:.1f}")
            del model, best_state, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_s = float(time.time() - t_all)
    log_step(steps_file, f"ALL_DONE_SUP_LADDER_GPU elapsed_s={total_s:.1f}")


def run_bert_eval_mode(out_dir, B=1000):
    t_all = time.time()
    pred_dir = out_dir / "bert_preds"
    meta = json.loads((pred_dir / "split_meta.json").read_text())

    bert_results = {
        "classifier": f"ModernBERT-base ({meta['model_name']})",
        "level": "L2",
        "hyperparams": meta["hyperparams"],
        "split_meta": meta["split_meta"],
        "bootstrap_B": int(B),
        "tasks": {},
    }

    for t_idx, task in enumerate(TASKS):
        bert_results["tasks"][task] = {}
        binary = is_binary_task(task)
        for s_idx, src in enumerate(TRAIN_SOURCES):
            p = pred_dir / f"pred_{task}_{src}.json"
            assert p.exists(), f"Missing prediction file: {p}"
            d = json.loads(p.read_text())

            targets_out = {}
            for tgt_idx, tgt in enumerate(TEST_TARGETS):
                td = d["targets"][tgt]
                rows = td["meta"]
                ys = np.array([r["y"] for r in rows], dtype=np.int64)
                if binary:
                    preds = [float(x) for x in td["outputs"]]
                else:
                    lo = np.asarray(td["outputs"], dtype=np.float64)
                    preds = softmax(lo, axis=-1)
                seed = 5000 + 100 * t_idx + 10 * s_idx + tgt_idx
                targets_out[tgt] = eval_target_all_and_m0(task, preds, rows, ys, B=B, seed=seed)

            rec = {
                "n_train": d["n_train"],
                "n_val": d["n_val"],
                "train_class_counts": d["train_class_counts"],
                "class_weight_meta": d["class_weight_meta"],
                "val_metric_name": d["val_metric_name"],
                "best_val": d["best_val"],
                "best_epoch": d["best_epoch"],
                "train_log": d["train_log"],
                "gpu_elapsed_s": d["elapsed_s"],
                "targets": targets_out,
            }
            bert_results["tasks"][task][src] = rec

            if binary:
                s_str = " | ".join(
                    f"{t}:k1={targets_out[t]['ALL']['k1']['auroc']:.3f}/k20={targets_out[t]['ALL']['k20']['auroc']:.3f}(M0:{targets_out[t]['M0']['k20']['auroc']:.3f})"
                    for t in TEST_TARGETS
                )
            else:
                s_str = " | ".join(
                    f"{t}:acc20={targets_out[t]['ALL']['k20']['acc']:.3f}/ovr20={targets_out[t]['ALL']['k20']['macro_ovr_auroc']:.3f}(M0:{targets_out[t]['M0']['k20']['acc']:.3f})"
                    for t in TEST_TARGETS
                )
            print(f"[BERT-EVAL L2 {task:18s} src={src:5s}] ep={d['best_epoch']} val={d['best_val']:.3f} | {s_str}", flush=True)

    bert_results["eval_elapsed_s"] = float(time.time() - t_all)
    btxt = assert_strict_json(bert_results)
    (out_dir / "bert_results.json").write_text(btxt)
    print(f"[BERT-EVAL] Wrote {out_dir / 'bert_results.json'} ({len(btxt)/1024:.1f} KB) — zero NaN/Inf.", flush=True)

    # Combine with tfidf_results.json if present
    tfidf_p = out_dir / "tfidf_results.json"
    if tfidf_p.exists():
        tfidf_res = json.loads(tfidf_p.read_text())
        combined = {
            "experiment": "Supervised L2/L0 4-Task Decoding Ladder (zero new generation)",
            "tasks": TASKS,
            "train_sources": TRAIN_SOURCES,
            "test_targets": TEST_TARGETS,
            "emotion_order": EMOS,
            "lexicon_path": "experiments/phase0/lexicon.json",
            "tfidf": tfidf_res,
            "modernbert_L2": bert_results,
        }
        ctxt = assert_strict_json(combined)
        (out_dir / "results.json").write_text(ctxt)
        print(f"[COMBINE] Wrote {out_dir / 'results.json'} ({len(ctxt)/1024:.1f} KB) — zero NaN/Inf.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["tfidf", "bert_gpu", "bert_eval"])
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/supervised_ladder"))
    ap.add_argument("--lexicon", default=str(ROOT / "experiments/phase0/lexicon.json"))
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps_file", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    lex_path = Path(args.lexicon)
    if args.mode == "tfidf":
        run_tfidf_mode(out_dir, lex_path, B=args.B)
    elif args.mode == "bert_gpu":
        run_bert_gpu_mode(out_dir, lex_path, args)
    elif args.mode == "bert_eval":
        run_bert_eval_mode(out_dir, B=args.B)


if __name__ == "__main__":
    main()

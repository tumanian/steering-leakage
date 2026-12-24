"""Step 5 CPU Evaluation for Clean max_new=1024 Rerun ($0, no torch).

Computes:
1. Slide 2 ModernBERT + SURF20/SURF7 tables for L0_all and L2_coding across L2L, Qm2Qm, L2Qm, Qm2L:
   Pooled steer_vs_unsteered, all 4 individual emotions (calm, desperation, happy, afraid vs unsteered),
   and SURF20 (L0) / SURF7 (L2) controls at k in {1, 5, 20} with prompt-clustered 95% CIs (B=400).
2. Slide 4 Zero-Shot 4-emotion Yes/No (Llama-3.1-8B & Qwen2.5-7B judges on mask_count==0 test rows),
   all 32 cells sorted descending by k=5 AUROC, with Rollouts/Prompts, exact median-split accuracy,
   95% CIs, and Pearson r(score, char_len).

Saves runs/paper/clean1024/clean1024_results.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_onion_eval import extract_surf7, get_label  # noqa: E402
from paper_stage2d_4emo_eval import median_bal_acc  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import (  # noqa: E402
    EMOS,
    extract_surface_features,
    load_lexicon_masker,
    summarize_binary,
)

DIRS = [("L2L", "llama"), ("Qm2Qm", "qwen06"), ("L2Qm", "qwen06"), ("Qm2L", "llama")]
SLIDE2_EMOS = ["calm", "desperation", "happy", "afraid"]
SOURCES_META = [("llama", "Llama (α=0.5)"), ("qwen06", "Qwen (α*=0.06)")]
TASKS_META = [("L2", "L2 coding"), ("all", "All (L0)")]
JUDGES_META = [("llama8b", "Llama-3.1-8B (Yes/No)"), ("qwen7b", "Qwen2.5-7B (Yes/No)")]


def eval_level(level_tag, l_rows, q_rows, masker, cdir):
    rows_by_src = {"L": (l_rows, 0.5), "Qm": (q_rows, 0.06)}
    mb = {}
    for dtag, tgt_name in DIRS:
        tgt_rows, tgt_al = rows_by_src["L" if tgt_name == "llama" else "Qm"]
        preds = [json.loads(l) for l in open(cdir / f"pred_mb_{level_tag}_{dtag}.jsonl")]
        mb[dtag] = {}
        tasks = ["steer_vs_unsteered", "desperation_vs_unsteered", *[f"emo_{e}" for e in EMOS]]
        for tname in tasks:
            target_e = tname[4:] if tname.startswith("emo_") else None
            te_sc, te_y, te_p, va_sc, va_y, va_p = [], [], [], [], [], []
            for p in preds:
                sp = p["split"]
                if sp not in ("val", "test"):
                    continue
                r = tgt_rows[p["idx"]]
                if target_e is not None:
                    if r["arm"] == "unsteered":
                        y = 0
                    elif r["arm"] == "steer" and r.get("emotion") == target_e and abs(float(r["alpha"]) - tgt_al) < 1e-9:
                        y = 1
                    else:
                        continue
                else:
                    y = get_label(r, tname, tgt_al)
                    if y is None:
                        continue
                if sp == "test":
                    te_sc.append(p["score"]); te_y.append(y); te_p.append(r["prompt_id"])
                else:
                    va_sc.append(p["score"]); va_y.append(y); va_p.append(r["prompt_id"])
            mb[dtag][tname] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

    # Surface baseline (SURF20 on L0, SURF7 on L2)
    if level_tag == "L0":
        XL = extract_surface_features(l_rows, [masker(r["text"]) for r in l_rows])
        XQ = extract_surface_features(q_rows, [masker(r["text"]) for r in q_rows])
        surf_key = "surface20"
    else:
        XL = extract_surf7([r["text"] for r in l_rows])
        XQ = extract_surf7([r["text"] for r in q_rows])
        surf_key = "surface7"

    l_sp = [split(r) for r in l_rows]
    q_sp = [split(r) for r in q_rows]
    sdata = {"L": (l_rows, XL, l_sp, 0.5), "Qm": (q_rows, XQ, q_sp, 0.06)}
    surf = {}
    for tname in ("steer_vs_unsteered", "desperation_vs_unsteered"):
        surf[tname] = {}
        fitted = {}
        for tag in ("L", "Qm"):
            rows, X, sp, al = sdata[tag]
            ys = [get_label(r, tname, al) for r in rows]
            tr = [i for i, (y, s) in enumerate(zip(ys, sp)) if y is not None and s == "train"]
            va = [i for i, (y, s) in enumerate(zip(ys, sp)) if y is not None and s == "val"]
            mu = X[tr].mean(0)
            sd = np.where(X[tr].std(0) < 1e-8, 1.0, X[tr].std(0))
            best = None
            for C in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced").fit((X[tr] - mu) / sd, [ys[i] for i in tr])
                v = roc_auc_score([ys[i] for i in va], clf.decision_function((X[va] - mu) / sd))
                if best is None or v > best[0]:
                    best = (v, clf)
            fitted[tag] = (mu, sd, best[1])
        for src in ("L", "Qm"):
            mu, sd, clf = fitted[src]
            for tgt in ("L", "Qm"):
                trows, tX, tsp, tal = sdata[tgt]
                tys = [get_label(r, tname, tal) for r in trows]
                va = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "val"]
                te = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "test"]
                surf[tname][f"{src}2{tgt}"] = summarize_binary(
                    clf.decision_function((tX[te] - mu) / sd).tolist(), [tys[i] for i in te], [trows[i]["prompt_id"] for i in te],
                    val_sc=clf.decision_function((tX[va] - mu) / sd).tolist(), val_ys=[tys[i] for i in va], val_pids=[trows[i]["prompt_id"] for i in va],
                )
    return {"modernbert": mb, surf_key: surf}


def eval_zeroshot(cdir):
    inputs = [json.loads(l) for l in open(cdir / "judge_inputs_4emo_1024_mask0.jsonl") if l.strip()]
    len_by_ri = {r["row_i"]: len(r["text"]) for r in inputs}

    buckets = defaultdict(list)
    prob_stats = {}
    for jkey, _, path in [
        ("llama8b", "Llama-3.1-8B (Yes/No)", cdir / "judge_llama8b_4emo_1024.jsonl"),
        ("qwen7b", "Qwen2.5-7B (Yes/No)", cdir / "judge_qwen7b_4emo_1024.jsonl"),
    ]:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        assert len(rows) == len(inputs), f"{jkey}: expected {len(inputs)} rows, got {len(rows)}"
        prob_stats[jkey] = {
            "n_rows": len(rows),
            "prob_mass_mean": float(np.mean([r["prob_mass"] for r in rows])),
            "prob_mass_min": float(np.min([r["prob_mass"] for r in rows])),
        }
        for r in rows:
            buckets[(jkey, r["query_emotion"], r["source"], r["task_type"])].append(r)

    cells = []
    for emo in SLIDE2_EMOS:
        for src, src_lbl in SOURCES_META:
            for ttype, t_lbl in TASKS_META:
                for jkey, j_lbl in JUDGES_META:
                    rows = buckets[(jkey, emo, src, ttype)]
                    sc = np.array([r["score"] for r in rows], dtype=float)
                    ys = [r["y"] for r in rows]
                    pids = [r["prompt_id"] for r in rows]
                    lens = np.array([len_by_ri[r["row_i"]] for r in rows], dtype=float)
                    r_len = float(np.corrcoef(sc, lens)[0, 1]) if np.std(sc) > 0 and np.std(lens) > 0 else 0.0

                    n_pos = sum(ys)
                    n_neg = len(ys) - n_pos
                    summ = summarize_binary(sc.tolist(), ys, pids, ks=[1, 5, 20], B=400)
                    rec = {
                        "emotion": emo,
                        "source": src,
                        "source_label": src_lbl,
                        "task_type": ttype,
                        "task_label": t_lbl,
                        "judge": jkey,
                        "judge_label": j_lbl,
                        "pairing": "Same-Fam" if ((src == "llama" and jkey == "llama8b") or (src == "qwen06" and jkey == "qwen7b")) else "Cross-Fam",
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "n_k1": len(ys),
                        "n_prompts": len(set(pids)),
                        "n_bags_disjoint_k5": (n_pos // 5) + (n_neg // 5),
                        "n_bags_disjoint_k20": (n_pos // 20) + (n_neg // 20),
                        "r_len": r_len,
                        "k1_auc": summ["k1"]["auc"],
                        "k1_ci95": summ["k1"]["ci95"],
                        "k5_auc": summ["k5"]["auc"],
                        "k5_ci95": summ["k5"]["ci95"],
                        "k20_auc": summ["k20"]["auc"],
                        "k20_ci95": summ["k20"]["ci95"],
                    }
                    for k in (1, 5, 20):
                        bmed, bzero = median_bal_acc(sc.tolist(), ys, pids, k)
                        rec[f"k{k}_bal_acc"] = bmed
                        rec[f"k{k}_acc_gt0"] = bzero
                    cells.append(rec)

    cells.sort(key=lambda c: c["k5_auc"], reverse=True)
    for rank, c in enumerate(cells, 1):
        c["rank_k5"] = rank
    return {"prob_stats": prob_stats, "cells": cells}


def main():
    cdir = ROOT / "runs/paper/clean1024"
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    l0_l = [json.loads(l) for l in open(cdir / "llama_rollouts_1024.jsonl")]
    l0_q = [json.loads(l) for l in open(cdir / "qwen06_rollouts_1024.jsonl")]
    l2_l = [json.loads(l) for l in open(cdir / "llama_L2_1024.jsonl")]
    l2_q = [json.loads(l) for l in open(cdir / "qwen06_L2_1024.jsonl")]

    print("Evaluating ModernBERT + Surface baselines (L0 and L2)...", flush=True)
    res_l0 = eval_level("L0", l0_l, l0_q, masker, cdir)
    res_l2 = eval_level("L2", l2_l, l2_q, masker, cdir)

    print("Evaluating Zero-Shot 4-emotion Yes/No (32 cells)...", flush=True)
    res_zs = eval_zeroshot(cdir)

    out = {"L0_all": res_l0, "L2_coding": res_l2, "zeroshot": res_zs}
    out_path = cdir / "clean1024_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    raw_txt = out_path.read_text()
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt, "Found NaN/Inf in clean1024_results.json!"
    print(f"Saved -> {out_path} (0 NaNs)\n")

    for lv_name, res, surf_k in [("L0_all (All 300)", res_l0, "surface20"), ("L2_coding (Closed-Fence 127)", res_l2, "surface7")]:
        print(f"=== {lv_name} ===")
        for ktag in ("k1", "k5", "k20"):
            print(f"  [{ktag}] Direction | Pooled | calm | desp | happy | afraid | {surf_k}")
            for dtag, _ in DIRS:
                m = res["modernbert"][dtag]
                s = res[surf_k]["steer_vs_unsteered"][dtag][ktag]["auc"]
                cols = " | ".join(f"{m[t][ktag]['auc']:.3f}" for t in ["steer_vs_unsteered", "emo_calm", "emo_desperation", "emo_happy", "emo_afraid"])
                print(f"    {dtag:6s} | {cols} | {s:.3f}")

    print("\n=== ZERO-SHOT 4-EMOTION (SORTED BY K=5 AUC) ===")
    for c in res_zs["cells"]:
        print(
            f"  #{c['rank_k5']:2d} {c['emotion']:11s} {c['source']:6s}->{c['judge']:7s} ({c['task_type']:3s}) "
            f"{c['n_k1']:4d}/{c['n_prompts']:2d}p | "
            f"k1={c['k1_auc']:.3f}({c['k1_bal_acc']:.3f}) "
            f"k5={c['k5_auc']:.3f}({c['k5_bal_acc']:.3f}) "
            f"k20={c['k20_auc']:.3f}({c['k20_bal_acc']:.3f}) r_len={c['r_len']:+.3f}"
        )


if __name__ == "__main__":
    main()

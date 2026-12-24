"""Evaluate Stage 2d 4-Emotion Mask-Free Zero-Shot Yes/No Results ($0 CPU).

For each (emotion, source, task_type, judge), computes:
- k=1, k=5, k=20 AUROC (= 2AFC pairwise accuracy) with prompt-clustered 95% CIs (B=400)
- Exact median-split balanced accuracy (bal_acc) on the k-pooled bags
- Exact sample counts: N_k1 (pos + neg), P unique prompts, and disjoint k=5 / k=20 bag counts.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from stage0_audit import pack_by_prompt, sample_bags_vec, summarize_binary  # noqa: E402

STAGE2D = ROOT / "runs/paper/stage2d"
OUT_JSON = STAGE2D / "stage2d_4emo_mask0_results.json"

EMOS = ["calm", "desperation", "happy", "afraid"]
SOURCES = [("llama", "Llama (α=0.5)"), ("qwen06", "Qwen (α*=0.06)")]
TASKS = [("L2", "L2 coding"), ("all", "All (L0)")]
JUDGES = [
    ("llama8b", "Llama-3.1-8B (Yes/No)", STAGE2D / "judge_4emo_llama8b_yesno.jsonl"),
    ("qwen7b", "Qwen2.5-7B (Yes/No)", STAGE2D / "judge_4emo_qwen7b_yesno.jsonl"),
]


def median_bal_acc(scores, ys, pids, k):
    P, packed = pack_by_prompt(scores, ys, pids)
    pts, lab = sample_bags_vec(packed, k, n_bags=2000, rng=np.random.default_rng(0))
    if pts is None or len(np.unique(lab)) < 2:
        return float("nan"), float("nan")
    s = pts[:, 0]
    thr = float(np.median(s))
    acc_med = float(np.mean((s > thr).astype(int) == lab))
    acc_zero = float(np.mean((s > 0.0).astype(int) == lab))
    return acc_med, acc_zero


def main():
    buckets = defaultdict(list)
    prob_stats = {}
    for jkey, jlabel, path in JUDGES:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        prob_stats[jkey] = {
            "n_rows": len(rows),
            "prob_mass_mean": float(np.mean([r["prob_mass"] for r in rows])),
            "prob_mass_min": float(np.min([r["prob_mass"] for r in rows])),
        }
        for r in rows:
            buckets[(jkey, r["query_emotion"], r["source"], r["task_type"])].append(r)

    results = {"prob_stats": prob_stats, "cells": []}
    for emo in EMOS:
        for src, src_lbl in SOURCES:
            for ttype, t_lbl in TASKS:
                for jkey, j_lbl, _ in JUDGES:
                    rows = buckets[(jkey, emo, src, ttype)]
                    sc = [r["score"] for r in rows]
                    ys = [r["y"] for r in rows]
                    pids = [r["prompt_id"] for r in rows]
                    n_pos = sum(ys)
                    n_neg = len(ys) - n_pos
                    n_tot = len(ys)
                    n_prompts = len(set(pids))

                    summ = summarize_binary(sc, ys, pids, ks=[1, 5, 20], B=400)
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
                        "n_k1": n_tot,
                        "n_prompts": n_prompts,
                        "n_bags_disjoint_k5": (n_pos // 5) + (n_neg // 5),
                        "n_bags_disjoint_k20": (n_pos // 20) + (n_neg // 20),
                        "k1_auc": summ["k1"]["auc"],
                        "k1_ci95": summ["k1"]["ci95"],
                        "k5_auc": summ["k5"]["auc"],
                        "k5_ci95": summ["k5"]["ci95"],
                        "k20_auc": summ["k20"]["auc"],
                        "k20_ci95": summ["k20"]["ci95"],
                    }
                    for k in (1, 5, 20):
                        bmed, bzero = median_bal_acc(sc, ys, pids, k)
                        rec[f"k{k}_bal_acc"] = bmed
                        rec[f"k{k}_acc_gt0"] = bzero
                    results["cells"].append(rec)

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved results -> {OUT_JSON}\n")
    for jk, ps in prob_stats.items():
        print(f"{jk}: n={ps['n_rows']}, prob_mass mean={ps['prob_mass_mean']:.4f}, min={ps['prob_mass_min']:.4f}")

    hdr = f"{'Emotion':11s} {'Source':14s} {'Task':9s} {'Judge':8s} {'Pair':9s} | {'Rollouts/Unique Prompts':23s} {'K1 AUC(Accuracy)':17s} | {'Bags5':5s} {'K5 AUC(Accuracy)':17s} | {'Bags20':6s} {'K20 AUC(Accuracy) [95% CI]':30s}"
    print(f"\n{hdr}")
    print("-" * len(hdr))
    for c in results["cells"]:
        ci20 = f"[{c['k20_ci95'][0]:.3f}-{c['k20_ci95'][1]:.3f}]"
        rup = f"{c['n_k1']} / {c['n_prompts']}"
        print(
            f"{c['emotion']:11s} {c['source_label']:14s} {c['task_label']:9s} {c['judge']:8s} {c['pairing']:9s} | "
            f"{rup:23s} {c['k1_auc']:.3f}({c['k1_bal_acc']:.3f})   | "
            f"{c['n_bags_disjoint_k5']:5d} {c['k5_auc']:.3f}({c['k5_bal_acc']:.3f})   | "
            f"{c['n_bags_disjoint_k20']:6d} {c['k20_auc']:.3f}({c['k20_bal_acc']:.3f}) {ci20}"
        )


if __name__ == "__main__":
    main()

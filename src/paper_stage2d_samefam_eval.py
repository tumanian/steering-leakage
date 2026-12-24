"""Stage 2d Same-Family (+ Equal-KL Qwen 0.06) CPU Evaluation ($0, no torch).

Evaluates:
1. meta-llama/Llama-3.1-8B-Instruct (Yes/No) on Llama (0.5), Qwen (0.08), Qwen (0.06)
2. Qwen/Qwen2.5-7B-Instruct (Yes/No) on Llama (0.5), Qwen (0.08), Qwen (0.06)
3. mistralai/Mistral-7B-Instruct-v0.3 (Yes/No) on Qwen (0.06) (plus saved Stage 2d on Llama & Qwen 0.08)

Contrasts: desperation vs. unsteered (primary) and desperation vs. calm (secondary),
for both full test split and strict mask_count == 0, with k={1,5,20} AUROC + 95% CI,
empirical & val-calibrated TPR @ 1% FPR, and correlations with mask_count and char_len.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from stage0_audit import summarize_binary  # noqa: E402

STAGE2D = ROOT / "runs/paper/stage2d"
INPUTS_PATH = STAGE2D / "judge_inputs_plus_qm.jsonl"
OUT_JSON = STAGE2D / "stage2d_samefam_results.json"

JUDGES = [
    ("llama8b_yesno", "Llama-3.1-8B (Yes/No)", STAGE2D / "judge_llama8b_yesno.jsonl"),
    ("qwen7b_yesno", "Qwen2.5-7B (Yes/No)", STAGE2D / "judge_qwen7b_yesno.jsonl"),
    ("mistral7b_yesno_qm", "Mistral-7B (Yes/No, qm)", STAGE2D / "judge_mistral7b_yesno_qm.jsonl"),
    ("mistral7b_yesno", "Mistral-7B (Yes/No, orig)", STAGE2D / "judge_mistral7b_yesno.jsonl"),
]


def load_meta():
    meta = {}
    with open(INPUTS_PATH) as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_i"]] = {
                "model": r["model"],
                "split": r["split"],
                "prompt_id": r["prompt_id"],
                "cond": r["cond"],
                "mask_count": r["mask_count"],
                "char_len": len(r["masked_text"]),
            }
    return meta


def eval_judge(meta, pred_path):
    if not pred_path.exists():
        return None
    preds = [json.loads(l) for l in open(pred_path) if l.strip()]
    by_src = {}
    for p in preds:
        src = p["model"]
        by_src.setdefault(src, []).append(p)

    out = {"prob_mass_mean": float(np.mean([p["prob_mass"] for p in preds])),
           "prob_mass_min": float(np.min([p["prob_mass"] for p in preds])),
           "n_rows": len(preds),
           "by_source": {}}

    for src, rows in sorted(by_src.items()):
        te_rows = [r for r in rows if r["split"] == "test"]
        va_rows = [r for r in rows if r["split"] == "val"]

        sc_te = np.array([r["score"] for r in te_rows], dtype=float)
        mc_te = np.array([meta[r["row_i"]]["mask_count"] for r in te_rows], dtype=float)
        cl_te = np.array([meta[r["row_i"]]["char_len"] for r in te_rows], dtype=float)

        src_res = {
            "n_val": len(va_rows),
            "n_test": len(te_rows),
            "corrs_test": {
                "r_mask": float(pearsonr(sc_te, mc_te)[0]),
                "rho_mask": float(spearmanr(sc_te, mc_te)[0]),
                "r_char_len": float(pearsonr(sc_te, cl_te)[0]),
                "rho_char_len": float(spearmanr(sc_te, cl_te)[0]),
            },
            "contrasts": {},
        }

        for cname, neg in [("desp_vs_unsteered", "unsteered"), ("desp_vs_calm", "calm")]:
            va_sub = [r for r in va_rows if r["cond"] in (neg, "desperation")]
            val_sc = [r["score"] for r in va_sub]
            val_ys = [1 if r["cond"] == "desperation" else 0 for r in va_sub]
            val_pids = [r["prompt_id"] for r in va_sub]

            cdict = {}
            for subset, m0_only in [("full_test", False), ("mask_zero_only", True)]:
                te_sub = [
                    r for r in te_rows
                    if r["cond"] in (neg, "desperation") and (not m0_only or meta[r["row_i"]]["mask_count"] == 0)
                ]
                te_sc = [r["score"] for r in te_sub]
                te_ys = [1 if r["cond"] == "desperation" else 0 for r in te_sub]
                te_pids = [r["prompt_id"] for r in te_sub]
                cdict[subset] = summarize_binary(
                    te_sc, te_ys, te_pids, ks=[1, 5, 20],
                    val_sc=val_sc, val_ys=val_ys, val_pids=val_pids, B=400,
                )
            src_res["contrasts"][cname] = cdict
        out["by_source"][src] = src_res
    return out


def main():
    meta = load_meta()
    results = {}
    for jkey, jlabel, path in JUDGES:
        res = eval_judge(meta, path)
        if res is not None:
            results[jkey] = {"label": jlabel, **res}

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved evaluation to {OUT_JSON}\n")

    for jkey, jdata in results.items():
        print(f"=== {jdata['label']} (rows={jdata['n_rows']}, prob_mass mean={jdata['prob_mass_mean']:.4f}, min={jdata['prob_mass_min']:.4f}) ===")
        for src in ("llama", "qwen", "qwen_006"):
            s = jdata["by_source"].get(src)
            if not s:
                continue
            c = s["corrs_test"]
            fam = "SAME-FAM" if ((src == "llama" and "llama" in jkey) or (src.startswith("qwen") and "qwen" in jkey)) else "CROSS"
            print(f"  [{src:8s} | {fam:8s}] r(mask)={c['r_mask']:+.3f} r(len)={c['r_char_len']:+.3f}")
            for cname in ("desp_vs_unsteered", "desp_vs_calm"):
                for subset in ("full_test", "mask_zero_only"):
                    m = s["contrasts"][cname][subset]
                    k1, k5, k20 = m["k1"], m["k5"], m["k20"]
                    ci20 = f"[{k20['ci95'][0]:.3f}-{k20['ci95'][1]:.3f}]"
                    print(
                        f"    {cname:18s} {subset:14s}: "
                        f"k1={k1['auc']:.3f} | k5={k5['auc']:.3f} | "
                        f"k20={k20['auc']:.3f} {ci20} | "
                        f"TPR@1% emp/val={k20['emp_tpr_at_1pct_fpr']:.3f}/{k20.get('val_thresh_tpr', float('nan')):.3f}"
                    )


if __name__ == "__main__":
    main()

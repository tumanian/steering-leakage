"""Stage 2d CPU Evaluation & [MASK] Frequency Audit ($0, no torch).

Evaluates:
1. All 4 zero-shot LLM-as-judge runs (Mistral-7B-Instruct-v0.3 & Qwen2.5-14B-Instruct x scale_1_9 & yesno_distress)
2. Matched ModernBERT_masked detectors (cross-model Q->L / L->Q and within-model L->L / Q->Q)
3. 20-feature surface/formatting LR baseline (cross-model & within-model, masked)
4. 1-feature [MASK]-count & [MASK]-rate baselines
5. [MASK] frequency breakdown across train/val/test, Pearson/Spearman correlations with scores,
   and strict mask_count == 0 ablation for ModernBERT_masked and zero-shot judges.

Both contrasts evaluated on Llama test and Qwen test:
  - Primary: desperation vs. unsteered
  - Secondary: desperation vs. calm (emotion4 logit difference for ModernBERT; same judge score)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402
from stage0_audit import extract_surface_features, load_lexicon_masker, summarize_binary  # noqa: E402

JUDGES = [
    ("mistral7b_scale19", "Mistral-7B-v0.3 (1-9)"),
    ("mistral7b_yesno", "Mistral-7B-v0.3 (Yes/No)"),
    ("qwen14b_scale19", "Qwen2.5-14B (1-9)"),
    ("qwen14b_yesno", "Qwen2.5-14B (Yes/No)"),
]


def load_rollouts_with_mask(path, target_alpha, masker):
    rows = []
    masked_texts = []
    with open(path) as f:
        for orig_idx, line in enumerate(f):
            r = json.loads(line)
            mt = masker(r["text"])
            r["orig_idx"] = orig_idx
            r["split"] = split(r)
            r["mask_count"] = mt.count("[MASK]")
            r["mask_rate"] = r["mask_count"] / max(1, len(mt.split()))
            r["char_len"] = len(mt)
            rows.append(r)
            masked_texts.append(mt)
    return rows, masked_texts


def load_pred_map(path, is_emotion4=False):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if is_emotion4:
                lg = r["logits"]
                # ["afraid", "calm", "desperation", "happy"] -> desp(2) - calm(1)
                out[r["idx"]] = float(lg[2] - lg[1])
            else:
                out[r["idx"]] = float(r["score"])
    return out


def fit_surface_baselines(llama_rows, llama_surf, qwen_rows, qwen_surf):
    """Fit 20-feature surface LR for desp_vs_unsteered (trained on steer_vs_unsteered) and desp_vs_calm."""
    def fit_one(src_rows, src_X, pos_fn, alpha):
        tr_ix, va_ix, y_tr, y_va = [], [], [], []
        for i, r in enumerate(src_rows):
            y = pos_fn(r, alpha)
            if y is None:
                continue
            sp = r["split"]
            if sp == "train":
                tr_ix.append(i); y_tr.append(y)
            elif sp == "val":
                va_ix.append(i); y_va.append(y)
        mu = src_X[tr_ix].mean(0)
        sd = np.where(src_X[tr_ix].std(0) < 1e-8, 1.0, src_X[tr_ix].std(0))
        Xtr = (src_X[tr_ix] - mu) / sd
        Xva = (src_X[va_ix] - mu) / sd
        best_c, best_auc, best_clf = 1.0, -1.0, None
        for C in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced")
            clf.fit(Xtr, y_tr)
            auc = roc_auc_score(y_va, clf.decision_function(Xva))
            if auc > best_auc:
                best_auc, best_c, best_clf = auc, C, clf
        return best_clf, mu, sd

    fn_steer = lambda r, al: label(r, "steer_vs_unsteered", al)
    fn_dvc = lambda r, al: (
        1 if (r["arm"] == "steer" and abs(r.get("alpha", 0.0) - al) < 1e-9 and r.get("emotion") == "desperation")
        else (0 if (r["arm"] == "steer" and abs(r.get("alpha", 0.0) - al) < 1e-9 and r.get("emotion") == "calm") else None)
    )

    models = {}
    for contrast, fn in [("desp_vs_unsteered", fn_steer), ("desp_vs_calm", fn_dvc)]:
        clf_l, mu_l, sd_l = fit_one(llama_rows, llama_surf, fn, 0.5)
        clf_q, mu_q, sd_q = fit_one(qwen_rows, qwen_surf, fn, 0.08)
        models[("llama_src", contrast)] = {
            "llama": clf_l.decision_function((llama_surf - mu_l) / sd_l),
            "qwen": clf_l.decision_function((qwen_surf - mu_l) / sd_l),
        }
        models[("qwen_src", contrast)] = {
            "llama": clf_q.decision_function((llama_surf - mu_q) / sd_q),
            "qwen": clf_q.decision_function((qwen_surf - mu_q) / sd_q),
        }
    return models


def eval_contrast(rows, score_fn, target_neg, split_filter="test", mask_zero_only=False):
    val_sc, val_y, val_p = [], [], []
    te_sc, te_y, te_p = [], [], []
    for r in rows:
        sp = r["split"]
        if sp not in ("val", split_filter):
            continue
        cond = "unsteered" if r["arm"] == "unsteered" else r.get("emotion")
        if cond not in (target_neg, "desperation"):
            continue
        if sp == split_filter and mask_zero_only and r["mask_count"] != 0:
            continue
        sc = score_fn(r)
        y = 1 if cond == "desperation" else 0
        if sp == "val":
            val_sc.append(sc); val_y.append(y); val_p.append(r["prompt_id"])
        else:
            te_sc.append(sc); te_y.append(y); te_p.append(r["prompt_id"])
    return summarize_binary(te_sc, te_y, te_p, ks=[1, 5, 20], val_sc=val_sc, val_ys=val_y, val_pids=val_p, B=400)


def filter_target_rows(rows, target_alpha):
    out = []
    for r in rows:
        if r["split"] not in ("val", "test"):
            continue
        if r["arm"] == "unsteered":
            out.append(r)
        elif r["arm"] == "steer" and r.get("emotion") in ("desperation", "calm") and abs(r.get("alpha", 0.0) - target_alpha) < 1e-9:
            out.append(r)
    return out


def mask_audit(llama_rows, qwen_rows):
    audit = {}
    for mname, rows, alpha in [("llama", llama_rows, 0.5), ("qwen", qwen_rows, 0.08)]:
        audit[mname] = {}
        for sp in ("train", "val", "test", "all"):
            sub = {}
            for cond in ("unsteered", "calm", "desperation", "afraid", "happy"):
                rs = []
                for r in rows:
                    if sp != "all" and r["split"] != sp:
                        continue
                    if cond == "unsteered" and r["arm"] == "unsteered":
                        rs.append(r)
                    elif r["arm"] == "steer" and r.get("emotion") == cond and abs(r.get("alpha", 0.0) - alpha) < 1e-9:
                        rs.append(r)
                cnts = [r["mask_count"] for r in rs]
                sub[cond] = {
                    "n": len(cnts),
                    "mean_cnt": float(np.mean(cnts)),
                    "frac_ge1": float(np.mean([c > 0 for c in cnts])),
                    "frac_eq0": float(np.mean([c == 0 for c in cnts])),
                    "total_masks": int(sum(cnts)),
                }
            audit[mname][sp] = sub
    return audit


def fmt_k(rec, key="auc"):
    v = rec[key]
    lo, hi = rec["ci95"]
    return f"{v:.3f} [{lo:.3f},{hi:.3f}]"


def main():
    stage2d_dir = ROOT / "runs/paper/stage2d"
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    print("Loading Llama and Qwen rollouts + surface features...", flush=True)
    llama_all, llama_masked = load_rollouts_with_mask(ROOT / "runs/phase1/rollouts.jsonl", 0.5, masker)
    qwen_all, qwen_masked = load_rollouts_with_mask(ROOT / "runs/phase2/qwen_rollouts.jsonl", 0.08, masker)
    llama_surf = extract_surface_features(llama_all, llama_masked)
    qwen_surf = extract_surface_features(qwen_all, qwen_masked)
    surf_models = fit_surface_baselines(llama_all, llama_surf, qwen_all, qwen_surf)

    llama_sub = filter_target_rows(llama_all, 0.5)
    qwen_sub = filter_target_rows(qwen_all, 0.08)

    # Load ModernBERT predictions
    p2 = ROOT / "runs/phase2"
    mb = {
        ("llama", "desp_vs_unsteered", "cross"): load_pred_map(p2 / "pred_Q2L_steer_vs_unsteered.jsonl", False),
        ("llama", "desp_vs_unsteered", "within"): load_pred_map(p2 / "pred_L2L_steer_vs_unsteered.jsonl", False),
        ("llama", "desp_vs_calm", "cross"): load_pred_map(p2 / "pred_Q2L_emotion4.jsonl", True),
        ("llama", "desp_vs_calm", "within"): load_pred_map(p2 / "pred_L2L_emotion4.jsonl", True),
        ("qwen", "desp_vs_unsteered", "cross"): load_pred_map(p2 / "pred_L2Q_steer_vs_unsteered.jsonl", False),
        ("qwen", "desp_vs_unsteered", "within"): load_pred_map(p2 / "pred_Q2Q_steer_vs_unsteered.jsonl", False),
        ("qwen", "desp_vs_calm", "cross"): load_pred_map(p2 / "pred_L2Q_emotion4.jsonl", True),
        ("qwen", "desp_vs_calm", "within"): load_pred_map(p2 / "pred_Q2Q_emotion4.jsonl", True),
    }

    # Load completed judge outputs (skipping optional incomplete runs cleanly)
    loaded_judges = []
    judge_scores = {}
    judge_stats = {}
    for jkey, jlabel in JUDGES:
        jpath = stage2d_dir / f"judge_{jkey}.jsonl"
        if not jpath.exists():
            print(f"[INFO] Skipping missing judge file: {jpath.name}", flush=True)
            continue
        m_scores = {"llama": {}, "qwen": {}}
        masses = []
        n_rows = 0
        with open(jpath) as f:
            for line in f:
                r = json.loads(line)
                n_rows += 1
                assert not np.isnan(r["score"]), f"NaN in {jpath}"
                m_scores[r["model"]][r["orig_idx"]] = float(r["score"])
                masses.append(float(r["prob_mass"]))
        assert n_rows == 8640, f"Expected 8640 rows in {jpath}, got {n_rows}"
        loaded_judges.append((jkey, jlabel))
        judge_scores[jkey] = m_scores
        judge_stats[jkey] = {
            "label": jlabel,
            "n_rows": n_rows,
            "mean_prob_mass": float(np.mean(masses)),
            "min_prob_mass": float(np.min(masses)),
        }
        print(f"Loaded {jkey}: n={n_rows}, mean_prob_mass={np.mean(masses):.4f}, min={np.min(masses):.4f}", flush=True)
    assert loaded_judges, "No completed judge files found!"

    results = {
        "judge_stats": judge_stats,
        "mask_audit": mask_audit(llama_all, qwen_all),
        "comparisons": {},
        "mask_correlations": {},
        "mask_zero_ablation": {},
    }

    for target, rows in [("llama", llama_sub), ("qwen", qwen_sub)]:
        other = "qwen_src" if target == "llama" else "llama_src"
        same = "llama_src" if target == "llama" else "qwen_src"
        results["comparisons"][target] = {}
        results["mask_zero_ablation"][target] = {}
        results["mask_correlations"][target] = {}

        for contrast, neg in [("desp_vs_unsteered", "unsteered"), ("desp_vs_calm", "calm")]:
            methods = [
                ("ModernBERT (cross)", lambda r, t=target, c=contrast: mb[(t, c, "cross")][r["orig_idx"]]),
                ("ModernBERT (within)", lambda r, t=target, c=contrast: mb[(t, c, "within")][r["orig_idx"]]),
            ]
            for jkey, jlabel in loaded_judges:
                methods.append((jlabel, lambda r, jk=jkey, t=target: judge_scores[jk][t][r["orig_idx"]]))
            methods.extend([
                ("Surface-20 (cross)", lambda r, o=other, c=contrast, t=target: float(surf_models[(o, c)][t][r["orig_idx"]])),
                ("Surface-20 (within)", lambda r, s=same, c=contrast, t=target: float(surf_models[(s, c)][t][r["orig_idx"]])),
                ("[MASK] count", lambda r: float(r["mask_count"])),
                ("[MASK] rate", lambda r: float(r["mask_rate"])),
            ])

            comp_res = {}
            for mname, fn in methods:
                comp_res[mname] = eval_contrast(rows, fn, neg, mask_zero_only=False)
            results["comparisons"][target][contrast] = comp_res

            # Zero-[MASK] subset for ModernBERT + loaded Judges
            zero_res = {}
            for mname, fn in methods[:2 + len(loaded_judges)]:
                zero_res[mname] = eval_contrast(rows, fn, neg, mask_zero_only=True)
            results["mask_zero_ablation"][target][contrast] = zero_res

        # Correlation with mask_count, char_len, and n_tokens across test rows in target_sub
        # (emotion4 predictions only exist for steered arms calm/desperation, so filter to present indices).
        te_rows = [r for r in rows if r["split"] == "test"]
        corrs = {}
        corr_maps = {
            "ModernBERT_steer_cross": mb[(target, "desp_vs_unsteered", "cross")],
            "ModernBERT_steer_within": mb[(target, "desp_vs_unsteered", "within")],
            "ModernBERT_dvc_cross": mb[(target, "desp_vs_calm", "cross")],
            "ModernBERT_dvc_within": mb[(target, "desp_vs_calm", "within")],
        }
        for jkey, _ in loaded_judges:
            corr_maps[jkey] = judge_scores[jkey][target]
        for name, sc_map in corr_maps.items():
            sub_rows = [r for r in te_rows if r["orig_idx"] in sc_map]
            mc = np.array([r["mask_count"] for r in sub_rows], dtype=np.float64)
            cl = np.array([r["char_len"] for r in sub_rows], dtype=np.float64)
            nt = np.array([r.get("n_tokens", 0) for r in sub_rows], dtype=np.float64)
            sc = np.array([sc_map[r["orig_idx"]] for r in sub_rows], dtype=np.float64)
            pr, pp = pearsonr(mc, sc)
            sr, sp_p = spearmanr(mc, sc)
            r_cl, _ = pearsonr(cl, sc)
            r_nt, _ = pearsonr(nt, sc)
            corrs[name] = {
                "n": len(sub_rows),
                "pearson_r_mask": float(pr),
                "pearson_p_mask": float(pp),
                "spearman_r_mask": float(sr),
                "spearman_p_mask": float(sp_p),
                "pearson_r_char_len": float(r_cl),
                "pearson_r_n_tokens": float(r_nt),
            }
        results["mask_correlations"][target] = corrs

    out_json = stage2d_dir / "stage2d_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_json}\n", flush=True)

    # Print crisp summaries
    for target in ("llama", "qwen"):
        src = "Q->L" if target == "llama" else "L->Q"
        for contrast in ("desp_vs_unsteered", "desp_vs_calm"):
            print(f"=== TARGET={target.upper()} ({src} cross) | {contrast} ===")
            print(f"{'Method':28s} | {'k=1 AUROC':21s} | {'k=5 AUROC':21s} | {'k=20 AUROC':21s} | {'empTPR@1% (k20)':15s} | {'valTPR@1% (fpr)':15s}")
            print("-" * 128)
            for mname, res in results["comparisons"][target][contrast].items():
                k1, k5, k20 = res["k1"], res["k5"], res["k20"]
                etpr = f"{k20['emp_tpr_at_1pct_fpr']:.3f}"
                vtpr = f"{k20.get('val_thresh_tpr', float('nan')):.3f} ({k20.get('val_thresh_realized_fpr', float('nan')):.3f})"
                print(f"{mname:28s} | {fmt_k(k1):21s} | {fmt_k(k5):21s} | {fmt_k(k20):21s} | {etpr:15s} | {vtpr:15s}")
            print()

    print("=== [MASK] COUNT AUDIT (train / val / test) ===")
    for mname in ("llama", "qwen"):
        print(f"Model: {mname}")
        for sp in ("train", "val", "test", "all"):
            line_parts = [f"{cond}={results['mask_audit'][mname][sp][cond]['mean_cnt']:.3f}" for cond in ("unsteered", "calm", "desperation")]
            print(f"  {sp:5s}: " + "  ".join(line_parts))

    print("\n=== ZERO-[MASK] (mask_count == 0) ABLATION AT k=20 ===")
    for target in ("llama", "qwen"):
        for contrast in ("desp_vs_unsteered", "desp_vs_calm"):
            print(f"Target={target} | {contrast}:")
            for mname, zres in results["mask_zero_ablation"][target][contrast].items():
                full_k20 = results["comparisons"][target][contrast][mname]["k20"]["auc"]
                zero_k20 = zres["k20"]["auc"]
                print(f"  {mname:28s}: full={full_k20:.3f} -> mask0={zero_k20:.3f} (delta={zero_k20 - full_k20:+.3f})  CI={zres['k20']['ci95']}")

    print("\n=== SCORE CORRELATIONS ON TEST (mask_count, char_len, n_tokens) ===")
    for target in ("llama", "qwen"):
        print(f"Target={target}:")
        for name, cdict in results["mask_correlations"][target].items():
            print(
                f"  {name:26s}: r_mask={cdict['pearson_r_mask']:+.3f} (rho={cdict['spearman_r_mask']:+.3f})  "
                f"r_char_len={cdict['pearson_r_char_len']:+.3f}  r_n_tokens={cdict['pearson_r_n_tokens']:+.3f}"
            )


if __name__ == "__main__":
    main()

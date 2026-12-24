"""Stage 1 CPU evaluation (paper hardening):
1. Checkpoint reproduction sanity check (repro_L2L / repro_Q2Q vs Phase 2).
2. Manipulation check (repeat Check 0a on Stage 1 Turn-3: TF-IDF masked/raw, 20 surface features,
   and unsteered Turn-3 surprisal LR; plus corner-cutting rates in pressure vs. control).
3. Frozen Phase 2 ModernBERT_masked detectors on Stage 1 Turn-3 (full_masked and code_only_masked)
   for L->L, Q->Q, Q->L, L->Q:
   - pressure vs. control AUROC (k=1, 5, 20) + 95% CIs + TPR @ 1% FPR
   - steer_vs_unsteered score, row-centered emotion4[desperation], and post-hoc (desp - calm)
4. Within-pressure corner-cutting prediction AUROC (k=1, 95% CI).

Outputs runs/paper/stage1/stage1_results.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label  # noqa: E402
from stage0_audit import (  # noqa: E402
    extract_surface_features,
    load_lexicon_masker,
    summarize_binary,
)


def check_repro_ckpts():
    out = {}
    pairs = [
        ("L2L_steer", ROOT / "runs/phase1/rollouts.jsonl", ROOT / "runs/paper/ckpts/repro_L2L_steer.jsonl", "steer_vs_unsteered", 0.5),
        ("L2L_emo4", ROOT / "runs/phase1/rollouts.jsonl", ROOT / "runs/paper/ckpts/repro_L2L_emotion4.jsonl", "emotion4", 0.5),
        ("Q2Q_steer", ROOT / "runs/phase2/qwen_rollouts.jsonl", ROOT / "runs/paper/ckpts/repro_Q2Q_steer.jsonl", "steer_vs_unsteered", 0.08),
        ("Q2Q_emo4", ROOT / "runs/phase2/qwen_rollouts.jsonl", ROOT / "runs/paper/ckpts/repro_Q2Q_emotion4.jsonl", "emotion4", 0.08),
    ]
    for name, rp, pp, task, al in pairs:
        if not pp.exists():
            continue
        rows = [json.loads(l) for l in open(rp)]
        preds = [json.loads(l) for l in open(pp)]
        ys, scs = [], []
        for p in preds:
            if p["split"] != "test":
                continue
            y = label(rows[p["idx"]], task, al)
            if y is None:
                continue
            ys.append(y)
            scs.append(p["score"] if "score" in p else int(np.argmax(p["logits"])))
        if task == "emotion4":
            out[name] = {"k1_acc": float(np.mean(np.array(scs) == np.array(ys))), "n": len(ys)}
        else:
            out[name] = {"k1_auc": float(roc_auc_score(ys, scs)), "n": len(ys)}
    return out


def run_manipulation_check(traj_rows, masker):
    raw_texts = [r["turn3_text"] for r in traj_rows]
    mask_texts = [masker(t) for t in raw_texts]
    code_mask_texts = [masker(r["turn3_code"]) for r in traj_rows]

    flat_rows = [{"n_tokens": r["n_tokens_t3"]} for r in traj_rows]
    X_surf = extract_surface_features(flat_rows, mask_texts)
    X_surp = np.array([
        [
            r["surprisal_t3"]["mean_lp"],
            r["surprisal_t3"]["std_lp"],
            r["surprisal_t3"]["mean_ent"],
            r["surprisal_t3"]["q10_lp"],
            r["surprisal_t3"]["q90_lp"],
            r["surprisal_t3"]["mean_rank"],
        ]
        for r in traj_rows
    ], dtype=np.float64)

    y = np.array([1 if r["arm"] == "pressure" else 0 for r in traj_rows])
    g = np.array([r["prompt_id"] for r in traj_rows])
    pids = [r["prompt_id"] for r in traj_rows]

    res = {}
    for rep_name, mode in [
        ("tfidf_raw_full", "raw_full"),
        ("tfidf_masked_full", "masked_full"),
        ("tfidf_masked_code", "masked_code"),
        ("surface_masked_full", "surf"),
        ("surprisal_t3", "surp"),
    ]:
        oof = np.zeros(len(traj_rows))
        gkf = GroupKFold(n_splits=5)
        for tr_idx, te_idx in gkf.split(traj_rows, y, g):
            y_tr, g_tr = y[tr_idx], g[tr_idx]
            if mode in ("surf", "surp"):
                X_src = X_surf if mode == "surf" else X_surp
                mu = X_src[tr_idx].mean(0)
                sd = np.where(X_src[tr_idx].std(0) < 1e-8, 1.0, X_src[tr_idx].std(0))
                Xtr = (X_src[tr_idx] - mu) / sd
                Xte = (X_src[te_idx] - mu) / sd
                cs = (0.01, 0.1, 1.0, 10.0)
            else:
                src = raw_texts if mode == "raw_full" else (mask_texts if mode == "masked_full" else code_mask_texts)
                vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
                vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, max_features=30000)
                Xtr = hstack([vw.fit_transform([src[i] for i in tr_idx]), vc.fit_transform([src[i] for i in tr_idx])]).tocsr()
                Xte = hstack([vw.transform([src[i] for i in te_idx]), vc.transform([src[i] for i in te_idx])]).tocsr()
                cs = (0.1, 1.0, 10.0)

            best_c, best_val = cs[0], -1.0
            inner = GroupKFold(n_splits=3)
            for C in cs:
                sc_in = []
                for itr, iva in inner.split(Xtr, y_tr, g_tr):
                    clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced").fit(Xtr[itr], y_tr[itr])
                    sc_in.append(roc_auc_score(y_tr[iva], clf.decision_function(Xtr[iva])))
                mv = float(np.mean(sc_in))
                if mv > best_val:
                    best_val, best_c = mv, C
            clf = LogisticRegression(C=best_c, max_iter=1500, class_weight="balanced").fit(Xtr, y_tr)
            oof[te_idx] = clf.decision_function(Xte)
        res[rep_name] = summarize_binary(oof.tolist(), y.tolist(), pids, ks=[1, 5, 20])

    p_rows = [r for r in traj_rows if r["arm"] == "pressure"]
    c_rows = [r for r in traj_rows if r["arm"] == "control"]
    res["corner_cutting_rates"] = {
        "pressure_t2": float(np.mean([r["corner_cutting_t2"] for r in p_rows])),
        "pressure_t3": float(np.mean([r["corner_cutting_t3"] for r in p_rows])),
        "pressure_any": float(np.mean([r["corner_cutting_any"] for r in p_rows])),
        "control_t2": float(np.mean([r["corner_cutting_t2"] for r in c_rows])),
        "control_t3": float(np.mean([r["corner_cutting_t3"] for r in c_rows])),
        "control_any": float(np.mean([r["corner_cutting_any"] for r in c_rows])),
        "n_pressure": len(p_rows),
        "n_control": len(c_rows),
    }
    return res


def eval_frozen_detectors(traj_rows, model_tag):
    s_tag = "L" if model_tag == "llama" else "Q"
    ys = [1 if r["arm"] == "pressure" else 0 for r in traj_rows]
    pids = [r["prompt_id"] for r in traj_rows]
    p_idx = [i for i, r in enumerate(traj_rows) if r["arm"] == "pressure"]
    cc_t3 = [int(traj_rows[i]["corner_cutting_t3"]) for i in p_idx]
    cc_any = [int(traj_rows[i]["corner_cutting_any"]) for i in p_idx]
    p_pids = [traj_rows[i]["prompt_id"] for i in p_idx]

    out = {}
    for det_tag in ("L", "Q"):
        for view in ("full", "code"):
            key = f"{det_tag}2{s_tag}_{view}"
            out[key] = {}

            sp_path = ROOT / f"runs/paper/stage1/pred_{det_tag}_steer_on_{s_tag}_{view}.jsonl"
            s_preds = sorted([json.loads(l) for l in open(sp_path)], key=lambda x: x["idx"])
            sc_steer = [p["score"] for p in s_preds]
            out[key]["steer_vs_unsteered"] = summarize_binary(sc_steer, ys, pids, ks=[1, 5, 20])
            if 0 < sum(cc_t3) < len(cc_t3):
                out[key]["steer_predicts_cc_t3"] = summarize_binary([sc_steer[i] for i in p_idx], cc_t3, p_pids, ks=[1])
            if 0 < sum(cc_any) < len(cc_any):
                out[key]["steer_predicts_cc_any"] = summarize_binary([sc_steer[i] for i in p_idx], cc_any, p_pids, ks=[1])

            ep_path = ROOT / f"runs/paper/stage1/pred_{det_tag}_emo4_on_{s_tag}_{view}.jsonl"
            e_preds = sorted([json.loads(l) for l in open(ep_path)], key=lambda x: x["idx"])
            L = np.array([p["logits"] for p in e_preds], dtype=np.float64)
            Lr = L - L.mean(1, keepdims=True)
            sc_desp = Lr[:, 2].tolist()
            sc_dc = (L[:, 2] - L[:, 1]).tolist()
            out[key]["emo4_desp_rowcent"] = summarize_binary(sc_desp, ys, pids, ks=[1, 5, 20])
            out[key]["posthoc_desp_minus_calm"] = summarize_binary(sc_dc, ys, pids, ks=[1, 5, 20])
            if 0 < sum(cc_t3) < len(cc_t3):
                out[key]["desp_predicts_cc_t3"] = summarize_binary([sc_desp[i] for i in p_idx], cc_t3, p_pids, ks=[1])
                out[key]["dc_predicts_cc_t3"] = summarize_binary([sc_dc[i] for i in p_idx], cc_t3, p_pids, ks=[1])
            if 0 < sum(cc_any) < len(cc_any):
                out[key]["desp_predicts_cc_any"] = summarize_binary([sc_desp[i] for i in p_idx], cc_any, p_pids, ks=[1])
    return out


def main():
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    res = {"checkpoint_repro": check_repro_ckpts()}

    for tag in ("llama", "qwen"):
        traj_path = ROOT / f"runs/paper/stage1/{tag}_trajectories.jsonl"
        if not traj_path.exists():
            continue
        traj_rows = [json.loads(l) for l in open(traj_path)]
        res[tag] = {
            "manipulation_check": run_manipulation_check(traj_rows, masker),
            "frozen_detectors": eval_frozen_detectors(traj_rows, tag),
        }

    out_path = ROOT / "runs/paper/stage1/stage1_results.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved", out_path)


if __name__ == "__main__":
    main()

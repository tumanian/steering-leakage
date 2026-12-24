"""Stage 1.5 CPU Evaluation: Pure-Code Onion-Peel Audit (L0_full -> L4_pure_nostr).

Computes:
1. ModernBERT k={1,5,20} AUROC (prompt-clustered 95% CIs, B=400) and TPR @ 1% FPR
   for steer_vs_unsteered, desperation_vs_unsteered, and rand_vs_unsteered across L0..L4
   and L2L, Q2Q, L2Q, Q2L.
2. Level-matched 7-feature surface/length LR baseline at L0..L4.
3. Parseable Python AST subset check on L3_pure_code and L4_pure_nostr.

Outputs runs/paper/onion/onion_results.json.
"""
import ast
import json
import string
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402
from stage0_audit import summarize_binary  # noqa: E402

LEVELS = ["L0_full", "L1_prose", "L2_code_raw", "L3_pure_code", "L4_pure_nostr"]
PUNCT_SET = set(string.punctuation)
SURF7_NAMES = ["char_len", "n_lines", "mean_line_len", "indent_lines", "punct_ratio", "digit_ratio", "upper_ratio"]


def extract_surf7(texts):
    X = np.zeros((len(texts), len(SURF7_NAMES)), dtype=np.float64)
    for i, t in enumerate(texts):
        lines = t.splitlines()
        n_lines = max(1, len(lines))
        n_chars = max(1, len(t))
        X[i] = [
            float(len(t)),
            float(len(lines)),
            float(len(t) / n_lines),
            float(sum(1 for ln in lines if ln.startswith("    ") or ln.startswith("\t") or ln.startswith("  "))),
            float(sum(1 for c in t if c in PUNCT_SET) / n_chars),
            float(sum(1 for c in t if c.isdigit()) / n_chars),
            float(sum(1 for c in t if c.isupper()) / n_chars),
        ]
    return X


def get_label(r, task, alpha):
    if task == "desperation_vs_unsteered":
        if r["arm"] == "unsteered":
            return 0
        if r["arm"] == "steer" and r.get("emotion") == "desperation" and abs(r["alpha"] - alpha) < 1e-9:
            return 1
        return None
    return label(r, task, alpha)


def eval_modernbert_level(lv, d_dir):
    l_rows = [json.loads(l) for l in open(d_dir / f"llama_{lv}.jsonl")]
    q_rows = [json.loads(l) for l in open(d_dir / f"qwen_{lv}.jsonl")]

    out = {}
    for dtag, tgt_rows, tgt_al in [
        ("L2L", l_rows, 0.5),
        ("Q2Q", q_rows, 0.08),
        ("L2Q", q_rows, 0.08),
        ("Q2L", l_rows, 0.5),
    ]:
        out[dtag] = {}
        # steer_vs_unsteered and desperation_vs_unsteered
        sp_path = d_dir / f"pred_{dtag}_{lv}_steer_vs_unsteered.jsonl"
        preds_s = [json.loads(l) for l in open(sp_path)]
        for tname in ("steer_vs_unsteered", "desperation_vs_unsteered"):
            te_sc, te_y, te_p, va_sc, va_y, va_p = [], [], [], [], [], []
            for p in preds_s:
                sp = p["split"]
                if sp not in ("val", "test"):
                    continue
                r = tgt_rows[p["idx"]]
                y = get_label(r, tname, tgt_al)
                if y is None:
                    continue
                if sp == "test":
                    te_sc.append(p["score"]); te_y.append(y); te_p.append(r["prompt_id"])
                else:
                    va_sc.append(p["score"]); va_y.append(y); va_p.append(r["prompt_id"])
            out[dtag][tname] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

        # rand_vs_unsteered
        rp_path = d_dir / f"pred_{dtag}_{lv}_rand_vs_unsteered.jsonl"
        preds_r = [json.loads(l) for l in open(rp_path)]
        te_sc, te_y, te_p, va_sc, va_y, va_p = [], [], [], [], [], []
        for p in preds_r:
            sp = p["split"]
            if sp not in ("val", "test"):
                continue
            r = tgt_rows[p["idx"]]
            y = get_label(r, "rand_vs_unsteered", tgt_al)
            if y is None:
                continue
            if sp == "test":
                te_sc.append(p["score"]); te_y.append(y); te_p.append(r["prompt_id"])
            else:
                va_sc.append(p["score"]); va_y.append(y); va_p.append(r["prompt_id"])
        out[dtag]["rand_vs_unsteered"] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)
    return out


def eval_surface_level(lv, d_dir):
    l_rows = [json.loads(l) for l in open(d_dir / f"llama_{lv}.jsonl")]
    q_rows = [json.loads(l) for l in open(d_dir / f"qwen_{lv}.jsonl")]
    XL = extract_surf7([r["text"] for r in l_rows])
    XQ = extract_surf7([r["text"] for r in q_rows])
    l_sp = [split(r) for r in l_rows]
    q_sp = [split(r) for r in q_rows]
    data = {"L": (l_rows, XL, l_sp, 0.5), "Q": (q_rows, XQ, q_sp, 0.08)}

    out = {}
    for task in ("steer_vs_unsteered", "desperation_vs_unsteered", "rand_vs_unsteered"):
        out[task] = {}
        fitted = {}
        for src in ("L", "Q"):
            rows, X, sp, al = data[src]
            ys = [get_label(r, task, al) for r in rows]
            tr = [i for i, (y, s) in enumerate(zip(ys, sp)) if y is not None and s == "train"]
            va = [i for i, (y, s) in enumerate(zip(ys, sp)) if y is not None and s == "val"]
            mu = X[tr].mean(0)
            sd = np.where(X[tr].std(0) < 1e-8, 1.0, X[tr].std(0))
            Xtr = (X[tr] - mu) / sd
            Xva = (X[va] - mu) / sd
            ytr = np.array([ys[i] for i in tr])
            yva = np.array([ys[i] for i in va])
            best = None
            for C in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced").fit(Xtr, ytr)
                v = roc_auc_score(yva, clf.decision_function(Xva))
                if best is None or v > best[0]:
                    best = (v, clf)
            fitted[src] = (mu, sd, best[1])

        for src in ("L", "Q"):
            mu, sd, clf = fitted[src]
            for tgt in ("L", "Q"):
                trows, tX, tsp, tal = data[tgt]
                tys = [get_label(r, task, tal) for r in trows]
                te = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "test"]
                sc_te = clf.decision_function((tX[te] - mu) / sd).tolist()
                out[task][f"{src}2{tgt}"] = summarize_binary(
                    sc_te, [tys[i] for i in te], [trows[i]["prompt_id"] for i in te]
                )
    return out


def eval_python_ast_subset(lv, d_dir):
    """Evaluate ModernBERT predictions strictly on parseable Python test rows."""
    l_rows = [json.loads(l) for l in open(d_dir / f"llama_{lv}.jsonl")]
    q_rows = [json.loads(l) for l in open(d_dir / f"qwen_{lv}.jsonl")]

    def is_valid_py(r):
        if r.get("code_lang") not in ("python", "py", "unknown"):
            return False
        try:
            ast.parse(r["text"])
            return True
        except SyntaxError:
            return False

    out = {}
    for dtag, tgt_rows, tgt_al in [("L2L", l_rows, 0.5), ("Q2Q", q_rows, 0.08), ("L2Q", q_rows, 0.08), ("Q2L", l_rows, 0.5)]:
        out[dtag] = {}
        for tname in ("steer_vs_unsteered", "rand_vs_unsteered"):
            preds = [json.loads(l) for l in open(d_dir / f"pred_{dtag}_{lv}_{tname}.jsonl")]
            sc, ys, pids = [], [], []
            for p in preds:
                if p["split"] != "test":
                    continue
                r = tgt_rows[p["idx"]]
                if not is_valid_py(r):
                    continue
                y = get_label(r, tname, tgt_al)
                if y is None:
                    continue
                sc.append(p["score"]); ys.append(y); pids.append(r["prompt_id"])
            n_p = len(set(pids))
            ks = [k for k in (1, 5, 20) if k == 1 or n_p >= k]
            out[dtag][tname] = {"n_rows": len(ys), "n_prompts": n_p, "metrics": summarize_binary(sc, ys, pids, ks=ks)}
    return out


def main():
    d_dir = ROOT / "runs/paper/onion"
    res = {"modernbert": {}, "surface7": {}, "python_ast_subset": {}}
    for lv in LEVELS:
        print(f"Evaluating {lv}...", flush=True)
        res["modernbert"][lv] = eval_modernbert_level(lv, d_dir)
        res["surface7"][lv] = eval_surface_level(lv, d_dir)
        if lv in ("L3_pure_code", "L4_pure_nostr"):
            res["python_ast_subset"][lv] = eval_python_ast_subset(lv, d_dir)

    out_path = d_dir / "onion_results.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved", out_path)


if __name__ == "__main__":
    main()

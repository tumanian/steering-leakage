"""Step 5 CPU Evaluation for Clean-1024 Hardening ($0, no torch).

Evaluates:
1. 1024-token test-split KL audits (Llama, Qwen, Gemma).
2. ModernBERT + SURF20/SURF7 across L0, L2, and L3_pure_code for:
   L->L, Qm->Qm, L->Qm, Qm->L, L->G, Qm->G, and Joint L+Qm -> L/Qm/G (mean + spread across 3 seeds on L2 & L3),
   reporting Pooled steer, all 4 individual emotions, rand_dense false-alarm, rand_vs_unsteered,
   and length+comment residualized AUROCs (test split only, k in {5, 20}, prompt-clustered 95% CIs).
3. Gemma zero-shot 4-emotion Yes/No judges (Llama-8B & Qwen-7B on All L0 and L2 coding)
   plus length-alone and length-residualized diagnostics.

Outputs runs/paper/clean1024_hardening/hardening_results.json.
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
from paper_onion_eval import extract_surf7  # noqa: E402
from paper_stage2d_4emo_eval import median_bal_acc  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import (  # noqa: E402
    EMOS,
    extract_surface_features,
    load_lexicon_masker,
    summarize_binary,
)

CMT_PREFIXES = ("#", "//", "/*", "*", "--")


def label_contrast(r, contrast):
    arm, emo = r["arm"], r.get("emotion")
    if contrast == "steer_vs_unsteered":
        return 0 if arm == "unsteered" else (1 if arm == "steer" else None)
    if contrast == "desperation_vs_unsteered":
        return 0 if arm == "unsteered" else (1 if arm == "steer" and emo == "desperation" else None)
    if contrast.startswith("emo_"):
        te = contrast[4:]
        return 0 if arm == "unsteered" else (1 if arm == "steer" and emo == te else None)
    if contrast == "rand_vs_unsteered":
        return 0 if arm == "unsteered" else (1 if arm == "rand_dense" else None)
    return None


def residualize_scores(sc, rows):
    lens = np.array([np.log1p(len(r["text"])) for r in rows], dtype=float)
    cmts = np.array([sum(1 for ln in r["text"].splitlines() if ln.strip().startswith(CMT_PREFIXES)) for r in rows], dtype=float)
    excl = np.array([r["text"].count("!") for r in rows], dtype=float)
    A = np.column_stack([np.ones(len(sc)), lens, cmts, excl])
    beta, *_ = np.linalg.lstsq(A, np.array(sc, dtype=float), rcond=None)
    return (np.array(sc, dtype=float) - A @ beta).tolist()


def score_eval_file(eval_rows, pred_path, contrast, val_contrast=None, do_resid=False):
    preds = [json.loads(l) for l in open(pred_path)]
    assert len(preds) == len(eval_rows), f"{pred_path}: {len(preds)} vs {len(eval_rows)}"
    te_sc, te_y, te_p, te_rows = [], [], [], []
    va_sc, va_y, va_p = [], [], []
    vc = val_contrast or contrast
    for p, r in zip(preds, eval_rows):
        sp = r["split"]
        if sp == "test":
            y = label_contrast(r, contrast)
            if y is not None:
                te_sc.append(p["score"]); te_y.append(y); te_p.append(r["prompt_id"]); te_rows.append(r)
        elif sp == "val":
            y = label_contrast(r, vc)
            if y is not None:
                va_sc.append(p["score"]); va_y.append(y); va_p.append(r["prompt_id"])
    res = summarize_binary(te_sc, te_y, te_p, ks=[1, 5, 20], val_sc=va_sc or None, val_ys=va_y or None, val_pids=va_p or None)
    if do_resid and len(set(te_y)) > 1:
        r_sc = residualize_scores(te_sc, te_rows)
        res["resid"] = summarize_binary(r_sc, te_y, te_p, ks=[5, 20], B=200)
    return res


def eval_surf_level(lv, tr_l_rows, tr_q_rows, eval_dict, masker):
    def feats(rows):
        if lv == "L0":
            return extract_surface_features(rows, [masker(r["text"]) for r in rows])
        return extract_surf7([r["text"] for r in rows])

    rows_tr = {"L": tr_l_rows, "Qm": tr_q_rows}
    X_tr = {src: feats(rows) for src, rows in rows_tr.items()}
    X_ev = {tgt: feats(trows) for tgt, trows in eval_dict.items()}

    out = {}
    for tname in ("steer_vs_unsteered", "desperation_vs_unsteered", "rand_vs_unsteered"):
        if tname == "rand_vs_unsteered":
            continue
        fitted = {}
        for src in ("L", "Qm"):
            rows = rows_tr[src]
            X = X_tr[src]
            ys = [label_contrast(r, tname) for r in rows]
            sp = [split(r) for r in rows]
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
            fitted[src] = (mu, sd, best[1])

        # Joint L+Qm scaler & fit (reuse cached feature matrices)
        j_parts_X, yj, spj = [], [], []
        for src in ("L", "Qm"):
            ix_s = [i for i, r in enumerate(rows_tr[src]) if split(r) in ("train", "val") and label_contrast(r, tname) is not None]
            j_parts_X.append(X_tr[src][ix_s])
            yj.extend(label_contrast(rows_tr[src][i], tname) for i in ix_s)
            spj.extend(split(rows_tr[src][i]) for i in ix_s)
        Xj = np.vstack(j_parts_X)
        trj = [i for i, s in enumerate(spj) if s == "train"]
        vaj = [i for i, s in enumerate(spj) if s == "val"]
        muj = Xj[trj].mean(0)
        sdj = np.where(Xj[trj].std(0) < 1e-8, 1.0, Xj[trj].std(0))
        bestj = None
        for C in (0.01, 0.1, 1.0, 10.0):
            cljf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced").fit((Xj[trj] - muj) / sdj, [yj[i] for i in trj])
            vj = roc_auc_score([yj[i] for i in vaj], cljf.decision_function((Xj[vaj] - muj) / sdj))
            if bestj is None or vj > bestj[0]:
                bestj = (vj, cljf)
        fitted["LQm"] = (muj, sdj, bestj[1])

        out[tname] = {}
        for src, (mu, sd, clf) in fitted.items():
            for tgt, trows in eval_dict.items():
                tX = X_ev[tgt]
                ix = [i for i, r in enumerate(trows) if r["split"] == "test" and label_contrast(r, tname) is not None]
                tys = [label_contrast(trows[i], tname) for i in ix]
                pids = [trows[i]["prompt_id"] for i in ix]
                sc = clf.decision_function((tX[ix] - mu) / sd).tolist()
                out[tname][f"{src}2{tgt}"] = summarize_binary(sc, tys, pids, ks=[5, 20], B=400)
    return out


def eval_mistral_zeroshot(hdir):
    inps = {r["row_i"]: r for r in (json.loads(l) for l in open(hdir / "mistral_judge_inputs_4emo_1024_mask0.jsonl"))}
    out = {}
    for jkey, fn in [("llama8b", "judge_llama8b_mistral_4emo_1024.jsonl"), ("qwen7b", "judge_qwen7b_mistral_4emo_1024.jsonl")]:
        rows = [json.loads(l) for l in open(hdir / fn) if l.strip()]
        buckets = defaultdict(list)
        for r in rows:
            buckets[(r["query_emotion"], r["task_type"])].append(r)
        out[jkey] = []
        for tt in ("all", "L2"):
            for emo in EMOS:
                rs = buckets[(emo, tt)]
                sc = np.array([r["score"] for r in rs], dtype=float)
                ys = [r["y"] for r in rs]
                pids = [r["prompt_id"] for r in rs]
                lens = np.array([len(inps[r["row_i"]]["text"]) for r in rs], dtype=float)
                logl = np.log1p(lens)
                slope, inter = np.polyfit(logl, sc, 1)
                resid = (sc - (slope * logl + inter)).tolist()
                summ = summarize_binary(sc.tolist(), ys, pids, ks=[1, 5, 20], B=400)
                s_len = summarize_binary(lens.tolist(), ys, pids, ks=[5, 20], B=100)
                s_res = summarize_binary(resid, ys, pids, ks=[5, 20], B=100)
                b5, _ = median_bal_acc(sc.tolist(), ys, pids, 5)
                b20, _ = median_bal_acc(sc.tolist(), ys, pids, 20)
                out[jkey].append({
                    "emotion": emo, "task_type": tt, "n_k1": len(ys), "n_prompts": len(set(pids)),
                    "k5_auc": summ["k5"]["auc"], "k5_ci95": summ["k5"]["ci95"], "k5_acc": b5,
                    "k20_auc": summ["k20"]["auc"], "k20_ci95": summ["k20"]["ci95"], "k20_acc": b20,
                    "len_only_k20": s_len["k20"]["auc"], "len_resid_k20": s_res["k20"]["auc"],
                })
    return out


def main():
    cdir = ROOT / "runs/paper/clean1024"
    hdir = ROOT / "runs/paper/clean1024_hardening"
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    kl = {}
    for m in ("llama", "qwen06", "mistral"):
        p = hdir / f"kl_audit_{m}_1024.json"
        if p.exists():
            kl[m] = json.loads(p.read_text())

    contrasts = ["steer_vs_unsteered", "desperation_vs_unsteered", "emo_calm", "emo_happy", "emo_afraid", "rand_vs_unsteered"]
    levels_cfg = [
        ("L0", cdir / "llama_rollouts_1024.jsonl", cdir / "qwen06_rollouts_1024.jsonl", [0]),
        ("L2", cdir / "llama_L2_1024.jsonl", cdir / "qwen06_L2_1024.jsonl", [0, 1, 2]),
        ("L3", hdir / "llama_L3_1024.jsonl", hdir / "qwen06_L3_1024.jsonl", [0, 1, 2]),
    ]

    results = {"kl_1024": kl, "levels": {}, "rand_clf": {}}
    for lv, tr_l_p, tr_q_p, jseeds in levels_cfg:
        tr_l = [json.loads(l) for l in open(tr_l_p)]
        tr_q = [json.loads(l) for l in open(tr_q_p)]
        ev = {
            "L": [json.loads(l) for l in open(hdir / f"eval_llama_{lv}.jsonl")],
            "Qm": [json.loads(l) for l in open(hdir / f"eval_qwen06_{lv}.jsonl")],
            "M": [json.loads(l) for l in open(hdir / f"eval_mistral_{lv}.jsonl")],
        }
        mb = {}
        # Single-source L and Qm (seed=0)
        for src in ("L", "Qm"):
            for tgt in ("L", "Qm", "M"):
                dtag = f"{src}2{tgt}"
                pf = hdir / f"pred_{lv}_{src}_to{tgt}_s0.jsonl"
                mb[dtag] = {}
                for c in contrasts:
                    vc = "steer_vs_unsteered" if c == "rand_vs_unsteered" else c
                    mb[dtag][c] = score_eval_file(ev[tgt], pf, c, val_contrast=vc, do_resid=(c == "steer_vs_unsteered" and src != tgt))

        # Joint L+Qm across seeds
        mb_j = {}
        for tgt in ("L", "Qm", "M"):
            dtag = f"LQm2{tgt}"
            by_seed = []
            for s in jseeds:
                pf = hdir / f"pred_{lv}_LQm_to{tgt}_s{s}.jsonl"
                if not pf.exists():
                    continue
                one = {}
                for c in contrasts:
                    vc = "steer_vs_unsteered" if c == "rand_vs_unsteered" else c
                    one[c] = score_eval_file(ev[tgt], pf, c, val_contrast=vc, do_resid=(c == "steer_vs_unsteered" and tgt == "M"))
                by_seed.append(one)
            agg = {"seeds": by_seed, "mean_k20": {}, "min_k20": {}, "max_k20": {}, "mean_k5": {}}
            for c in contrasts:
                v20 = [sd[c]["k20"]["auc"] for sd in by_seed]
                v5 = [sd[c]["k5"]["auc"] for sd in by_seed]
                agg["mean_k20"][c] = float(np.mean(v20))
                agg["min_k20"][c] = float(np.min(v20))
                agg["max_k20"][c] = float(np.max(v20))
                agg["mean_k5"][c] = float(np.mean(v5))
            mb_j[dtag] = agg

        # Standalone rand_vs_unsteered trained classifiers
        rc = {}
        for src in ("L", "Qm"):
            for tgt in ("L", "Qm", "M"):
                pf = hdir / f"pred_rand_{lv}_{src}_to{tgt}_s0.jsonl"
                if pf.exists():
                    rc[f"{src}2{tgt}"] = score_eval_file(ev[tgt], pf, "rand_vs_unsteered", val_contrast="rand_vs_unsteered")

        surf = eval_surf_level(lv, tr_l, tr_q, ev, masker)
        results["levels"][lv] = {"modernbert": mb, "joint": mb_j, "rand_vs_unsteered_clf": rc, "surf": surf}
        print(f"[progress] finished {lv}", flush=True)

    results["mistral_zeroshot"] = eval_mistral_zeroshot(hdir)
    print("[progress] finished mistral_zeroshot", flush=True)
    out_p = hdir / "hardening_results.json"
    out_p.write_text(json.dumps(results, indent=2))
    assert "NaN" not in out_p.read_text() and "Infinity" not in out_p.read_text()

    print("=== 1024-TOKEN KL AUDIT ===")
    for m, d in kl.items():
        print(f"  {m:7s} (a={d['alpha']}): pooled_tok_kl={d['pooled_steered_tok_kl']:.5f}")

    for lv in ("L0", "L2", "L3"):
        print(f"\n=== {lv} TEST SUMMARY (k=20 / k=5) ===")
        L = results["levels"][lv]
        for dtag in ("L2L", "Qm2Qm", "L2Qm", "Qm2L", "L2M", "Qm2M"):
            m = L["modernbert"][dtag]
            r_fa = m["rand_vs_unsteered"]["k20"]["auc"]
            r_cl = L["rand_vs_unsteered_clf"][dtag]["k20"]["auc"]
            sf = L["surf"]["steer_vs_unsteered"][dtag]["k20"]["auc"]
            res_str = f" resid={m['steer_vs_unsteered']['resid']['k20']['auc']:.3f}" if "resid" in m["steer_vs_unsteered"] else ""
            print(
                f"  {dtag:6s} | steer={m['steer_vs_unsteered']['k20']['auc']:.3f}({m['steer_vs_unsteered']['k5']['auc']:.3f}){res_str} "
                f"| desp={m['desperation_vs_unsteered']['k20']['auc']:.3f} calm={m['emo_calm']['k20']['auc']:.3f} "
                f"happy={m['emo_happy']['k20']['auc']:.3f} afraid={m['emo_afraid']['k20']['auc']:.3f} "
                f"| rand_FA={r_fa:.3f} rand_clf={r_cl:.3f} SURF={sf:.3f}"
            )
        jg = L["joint"]["LQm2M"]
        s0 = jg["seeds"][0]["steer_vs_unsteered"]
        s_res = s0["resid"]["k20"]["auc"] if "resid" in s0 else float("nan")
        sf_m = L["surf"]["steer_vs_unsteered"]["LQm2M"]["k20"]["auc"]
        print(
            f"  LQm->M | mean steer={jg['mean_k20']['steer_vs_unsteered']:.3f} [{jg['min_k20']['steer_vs_unsteered']:.3f}-{jg['max_k20']['steer_vs_unsteered']:.3f}] "
            f"(k5={jg['mean_k5']['steer_vs_unsteered']:.3f}, resid={s_res:.3f}) | "
            f"desp={jg['mean_k20']['desperation_vs_unsteered']:.3f} [{jg['min_k20']['desperation_vs_unsteered']:.3f}-{jg['max_k20']['desperation_vs_unsteered']:.3f}] | "
            f"calm={jg['mean_k20']['emo_calm']:.3f} rand_FA={jg['mean_k20']['rand_vs_unsteered']:.3f} SURF={sf_m:.3f}"
        )

    print("\n=== MISTRAL-7B-V0.3 ZERO-SHOT 4-EMOTION YES/NO ===")
    for jkey, rows in results["mistral_zeroshot"].items():
        print(f"  Judge: {jkey}")
        for x in rows:
            print(f"    {x['task_type']:3s} {x['emotion']:11s} {x['n_k1']:3d}/{x['n_prompts']}p | k5={x['k5_auc']:.3f}({x['k5_acc']:.3f}) k20={x['k20_auc']:.3f}({x['k20_acc']:.3f}) [len={x['len_only_k20']:.3f} resid={x['len_resid_k20']:.3f}]")


if __name__ == "__main__":
    main()

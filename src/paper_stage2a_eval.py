"""Stage 2a CPU Evaluation: KL-Matched Qwen Whisper Check ($0, no torch).

Evaluates:
1. Full-test KL dose audit on Qwen(alpha*) vs Llama(0.5) = 0.0751 nats/tok
2. Full-300 ModernBERT_masked (L->Qm, Qm->Qm, Qm->L, L->L): steer_vs_unsteered,
   desperation_vs_unsteered, rand_vs_unsteered, Surface-20 baseline, emotion4 (raw + val-cal),
   and post-hoc desperation vs calm
3. 127-Code L2_code_raw and L3_pure_code ModernBERT_masked: pooled steer, all 4 individual emotions
   (afraid, calm, desperation, happy vs unsteered), rand_vs_unsteered, and SURF7 baseline.

Saves runs/paper/stage2a/stage2a_results.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_onion_eval import extract_surf7, get_label  # noqa: E402
from splits import label, split  # noqa: E402
from stage0_audit import (  # noqa: E402
    EMOS,
    extract_surface_features,
    load_lexicon_masker,
    summarize_binary,
    summarize_multiclass,
)


def fmt(rec, key="auc"):
    lo, hi = rec["ci95"]
    return f"{rec[key]:.3f} [{lo:.3f},{hi:.3f}]"


def audit_kl_test(qm_rows, s2a_dir):
    per_e = {}
    st_resps, un_resps = [], []
    st_ts, st_tc, un_ts, un_tc = 0.0, 0, 0.0, 0
    for e in EMOS:
        z = np.load(s2a_dir / f"qwen_klmatched_oracle_{e}.npz")
        r_idx, offs, kl = z["rows"], z["offsets"], z["kl"]
        e_st, e_un = [], []
        e_sts, e_stc, e_uts, e_utc = 0.0, 0, 0.0, 0
        for j, ri in enumerate(r_idx):
            r = qm_rows[int(ri)]
            if split(r) != "test":
                continue
            seg = kl[offs[j]:offs[j + 1]]
            if len(seg) == 0:
                continue
            s, m = float(seg.sum()), float(seg.mean())
            if r["arm"] == "unsteered":
                e_un.append(m); e_uts += s; e_utc += len(seg)
                un_resps.append(m); un_ts += s; un_tc += len(seg)
            elif r["arm"] == "steer" and r.get("emotion") == e:
                e_st.append(m); e_sts += s; e_stc += len(seg)
                st_resps.append(m); st_ts += s; st_tc += len(seg)
        per_e[e] = {
            "n_unsteered": len(e_un),
            "n_steered": len(e_st),
            "unsteered_tok_kl": e_uts / max(1, e_utc),
            "steered_tok_kl": e_sts / max(1, e_stc),
            "steered_resp_kl_mean": float(np.mean(e_st)),
            "steered_resp_kl_sd": float(np.std(e_st)),
        }
    steered_tok = st_ts / max(1, st_tc)
    llama_ref = 0.0751
    return {
        "llama_ref_steered_tok_kl": llama_ref,
        "qwen_steered_tok_kl": steered_tok,
        "qwen_unsteered_tok_kl": un_ts / max(1, un_tc),
        "qwen_pooled_tok_kl": (st_ts + un_ts) / max(1, st_tc + un_tc),
        "qwen_steered_resp_kl_mean": float(np.mean(st_resps)),
        "qwen_steered_resp_kl_sd": float(np.std(st_resps)),
        "ratio_qwen_over_llama": steered_tok / llama_ref,
        "per_emotion": per_e,
    }


def eval_full300(l_rows, qm_rows, qalpha, masker, s2a_dir):
    l_mask = [masker(r["text"]) for r in l_rows]
    q_mask = [masker(r["text"]) for r in qm_rows]
    XL = extract_surface_features(l_rows, l_mask)
    XQ = extract_surface_features(qm_rows, q_mask)
    l_sp = [split(r) for r in l_rows]
    q_sp = [split(r) for r in qm_rows]
    data = {"L": (l_rows, XL, l_sp, 0.5), "Qm": (qm_rows, XQ, q_sp, qalpha)}

    # ModernBERT predictions
    mb = {}
    for dtag, tgt_rows, tgt_al in [("L2L", l_rows, 0.5), ("Qm2Qm", qm_rows, qalpha), ("L2Qm", qm_rows, qalpha), ("Qm2L", l_rows, 0.5)]:
        mb[dtag] = {}
        preds_s = [json.loads(l) for l in open(s2a_dir / f"pred_{dtag}_steer_vs_unsteered.jsonl")]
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
            mb[dtag][tname] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

        preds_r = [json.loads(l) for l in open(s2a_dir / f"pred_{dtag}_rand_vs_unsteered.jsonl")]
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
        mb[dtag]["rand_vs_unsteered"] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

        # emotion4 raw, val-cal, and post-hoc desperation vs calm
        preds_e = [json.loads(l) for l in open(s2a_dir / f"pred_{dtag}_emotion4.jsonl")]
        va_l, te_l, te_y, te_p = [], [], [], []
        dvc_sc, dvc_y, dvc_p, dvc_vsc, dvc_vy, dvc_vp = [], [], [], [], [], []
        for p in preds_e:
            sp = p["split"]
            if sp not in ("val", "test"):
                continue
            r = tgt_rows[p["idx"]]
            y = label(r, "emotion4", tgt_al)
            if y is None:
                continue
            lg = p["logits"]
            if sp == "val":
                va_l.append(lg)
                if y in (1, 2):
                    dvc_vsc.append(lg[2] - lg[1]); dvc_vy.append(1 if y == 2 else 0); dvc_vp.append(r["prompt_id"])
            else:
                te_l.append(lg); te_y.append(y); te_p.append(r["prompt_id"])
                if y in (1, 2):
                    dvc_sc.append(lg[2] - lg[1]); dvc_y.append(1 if y == 2 else 0); dvc_p.append(r["prompt_id"])
        Lv, Lt = np.array(va_l, dtype=float), np.array(te_l, dtype=float)
        Lvr = Lv - Lv.mean(1, keepdims=True)
        Ltr = Lt - Lt.mean(1, keepdims=True)
        Ltz = (Ltr - Lvr.mean(0, keepdims=True)) / (Lvr.std(0, keepdims=True) + 1e-8)
        mb[dtag]["emotion4_raw"] = summarize_multiclass(Lt.tolist(), te_y, te_p)
        mb[dtag]["emotion4_val_cal"] = summarize_multiclass(Ltz.tolist(), te_y, te_p)
        mb[dtag]["desperation_vs_calm"] = summarize_binary(dvc_sc, dvc_y, dvc_p, val_sc=dvc_vsc, val_ys=dvc_vy, val_pids=dvc_vp)

    # Surface-20 baseline
    surf20 = {}
    for tname in ("steer_vs_unsteered", "desperation_vs_unsteered", "rand_vs_unsteered"):
        surf20[tname] = {}
        fitted = {}
        for tag in ("L", "Qm"):
            rows, X, sp, al = data[tag]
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
                trows, tX, tsp, tal = data[tgt]
                tys = [get_label(r, tname, tal) for r in trows]
                va = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "val"]
                te = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "test"]
                surf20[tname][f"{src}2{tgt}"] = summarize_binary(
                    clf.decision_function((tX[te] - mu) / sd).tolist(), [tys[i] for i in te], [trows[i]["prompt_id"] for i in te],
                    val_sc=clf.decision_function((tX[va] - mu) / sd).tolist(), val_ys=[tys[i] for i in va], val_pids=[trows[i]["prompt_id"] for i in va],
                )
    return {"modernbert": mb, "surface20": surf20}


def eval_code_level(lv, qalpha, s2a_dir):
    onion_dir = ROOT / "runs/paper/onion"
    l_rows = [json.loads(l) for l in open(onion_dir / f"llama_{lv}.jsonl")]
    q_rows = [json.loads(l) for l in open(s2a_dir / f"qwen_klmatched_{lv}.jsonl")]

    mb = {}
    for dtag, tgt_rows, tgt_al in [("L2L", l_rows, 0.5), ("Qm2Qm", q_rows, qalpha), ("L2Qm", q_rows, qalpha), ("Qm2L", l_rows, 0.5)]:
        mb[dtag] = {}
        steer_path = s2a_dir / f"pred_{dtag}_{lv}_steer_vs_unsteered.jsonl"
        if lv == "L2_code_raw":
            assert steer_path.exists(), f"Missing required {steer_path}"
        if steer_path.exists():
            preds_s = [json.loads(l) for l in open(steer_path)]
            for tname in ["steer_vs_unsteered", "desperation_vs_unsteered", *[f"emo_{e}" for e in EMOS]]:
                te_sc, te_y, te_p, va_sc, va_y, va_p = [], [], [], [], [], []
                target_e = tname[4:] if tname.startswith("emo_") else None
                for p in preds_s:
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

        rand_path = s2a_dir / f"pred_{dtag}_{lv}_rand_vs_unsteered.jsonl"
        if lv == "L2_code_raw":
            assert rand_path.exists(), f"Missing required {rand_path}"
        if rand_path.exists():
            preds_r = [json.loads(l) for l in open(rand_path)]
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
            mb[dtag]["rand_vs_unsteered"] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

    # SURF7 baseline
    XL = extract_surf7([r["text"] for r in l_rows])
    XQ = extract_surf7([r["text"] for r in q_rows])
    l_sp = [split(r) for r in l_rows]
    q_sp = [split(r) for r in q_rows]
    data = {"L": (l_rows, XL, l_sp, 0.5), "Qm": (q_rows, XQ, q_sp, qalpha)}
    surf7 = {}
    for tname in ("steer_vs_unsteered", "desperation_vs_unsteered", "rand_vs_unsteered"):
        surf7[tname] = {}
        fitted = {}
        for tag in ("L", "Qm"):
            rows, X, sp, al = data[tag]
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
                trows, tX, tsp, tal = data[tgt]
                tys = [get_label(r, tname, tal) for r in trows]
                te = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "test"]
                surf7[tname][f"{src}2{tgt}"] = summarize_binary(
                    clf.decision_function((tX[te] - mu) / sd).tolist(), [tys[i] for i in te], [trows[i]["prompt_id"] for i in te]
                )
    return {"modernbert": mb, "surface7": surf7}


def main():
    s2a_dir = ROOT / "runs/paper/stage2a"
    qalpha = float((s2a_dir / "qwen_alpha_matched.txt").read_text().strip())
    cal_val = json.loads((s2a_dir / "cal_val_summary.json").read_text())
    qm_rows = [json.loads(l) for l in open(s2a_dir / "qwen_klmatched_rollouts.jsonl")]
    l_rows = [json.loads(l) for l in open(s2a_dir / "llama_rollouts_textonly.jsonl")]
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    print(f"Stage 2a CPU Eval (selected alpha* = {qalpha})...", flush=True)
    kl_audit = audit_kl_test(qm_rows, s2a_dir)
    print(f"Full-test steered tok KL: Qwen({qalpha})={kl_audit['qwen_steered_tok_kl']:.5f} vs Llama(0.5)={kl_audit['llama_ref_steered_tok_kl']:.5f} (ratio={kl_audit['ratio_qwen_over_llama']:.2f}x)", flush=True)

    full300 = eval_full300(l_rows, qm_rows, qalpha, masker, s2a_dir)
    code_res = {}
    for lv in ("L2_code_raw", "L3_pure_code"):
        print(f"Evaluating code level {lv}...", flush=True)
        code_res[lv] = eval_code_level(lv, qalpha, s2a_dir)

    out = {"alpha_star": qalpha, "cal_val": cal_val, "kl_test_audit": kl_audit, "full300": full300, "code": code_res}
    out_json = s2a_dir / "stage2a_results.json"
    out_json.write_text(json.dumps(out, indent=2))
    raw_txt = out_json.read_text()
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt, "Found NaN/Inf!"
    print(f"Saved {out_json} (0 NaNs)\n")

    print("=== FULL-300 (L0_full) TEST SUMMARY ===")
    for dtag in ("L2L", "Qm2Qm", "L2Qm", "Qm2L"):
        m = full300["modernbert"][dtag]
        print(f"  {dtag:6s} steer: k1={fmt(m['steer_vs_unsteered']['k1'])} k5={fmt(m['steer_vs_unsteered']['k5'])} k20={fmt(m['steer_vs_unsteered']['k20'])} tpr@1%={m['steer_vs_unsteered']['k20']['emp_tpr_at_1pct_fpr']:.3f} | "
              f"desp k20={fmt(m['desperation_vs_unsteered']['k20'])} tpr={m['desperation_vs_unsteered']['k20']['emp_tpr_at_1pct_fpr']:.3f} | "
              f"rand k20={fmt(m['rand_vs_unsteered']['k20'])} | "
              f"dvc k20={fmt(m['desperation_vs_calm']['k20'])} | "
              f"emo4(raw/val) k20={m['emotion4_raw']['k20']['acc']:.3f}/{m['emotion4_val_cal']['k20']['acc']:.3f}")
    for tname in ("steer_vs_unsteered", "desperation_vs_unsteered"):
        print(f"  SURF20 {tname}: L2Qm k20={fmt(full300['surface20'][tname]['L2Qm']['k20'])} | Qm2L k20={fmt(full300['surface20'][tname]['Qm2L']['k20'])}")

    for lv in ("L2_code_raw", "L3_pure_code"):
        print(f"\n=== CODE {lv} TEST SUMMARY ===")
        for dtag in ("L2L", "Qm2Qm", "L2Qm", "Qm2L"):
            m = code_res[lv]["modernbert"][dtag]
            s = code_res[lv]["surface7"]["steer_vs_unsteered"][dtag]
            steer_str = (
                f"k5={fmt(m['steer_vs_unsteered']['k5'])} k20={fmt(m['steer_vs_unsteered']['k20'])} tpr={m['steer_vs_unsteered']['k20']['emp_tpr_at_1pct_fpr']:.3f}"
                if "steer_vs_unsteered" in m else "N/A (clipped at 75m cap)"
            )
            rand_str = fmt(m["rand_vs_unsteered"]["k20"]) if "rand_vs_unsteered" in m else "N/A"
            print(f"  {dtag:6s} steer: {steer_str} | rand k20={rand_str} | SURF7 k5={s['k5']['auc']:.3f} k20={s['k20']['auc']:.3f}")
            if "steer_vs_unsteered" in m:
                emo_str = "  ".join(f"{e}:k5={m[f'emo_{e}']['k5']['auc']:.3f}/k20={m[f'emo_{e}']['k20']['auc']:.3f}(tpr={m[f'emo_{e}']['k20']['emp_tpr_at_1pct_fpr']:.3f})" for e in EMOS)
                print(f"         emos -> {emo_str}")


if __name__ == "__main__":
    main()

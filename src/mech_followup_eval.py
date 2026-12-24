"""CPU Aggregation & Evaluation for Mechanistic Follow-Up Suite ($0, no torch).

Aggregates all Track 0, Track A, Track B, and Track C outputs (plus bundled cleanup)
into runs/paper/mech_followup/mech_followup_summary.json with zero NaN/Infinity.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hardening_eval import label_contrast, residualize_scores, score_eval_file  # noqa: E402
from paper_stage2d_4emo_eval import median_bal_acc  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker, summarize_binary  # noqa: E402

MDIR = ROOT / "runs/paper/mech_followup"
HDIR = ROOT / "runs/paper/clean1024_hardening"

TGT_NAMES = {"L": "llama", "Qm": "qwen06", "M": "mistral"}


def eval_judge_rows(rows, B=300):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["source"], r["task_type"], r["query_emotion"])].append(r)
    cells = []
    for (src, tt, emo), grp in sorted(buckets.items()):
        sc = [r["score"] for r in grp]
        ys = [r["y"] for r in grp]
        pids = [r["prompt_id"] for r in grp]
        if len(set(ys)) < 2:
            continue
        summ = summarize_binary(sc, ys, pids, ks=[1, 5, 20], B=B)
        med5, z5 = median_bal_acc(sc, ys, pids, 5)
        med20, z20 = median_bal_acc(sc, ys, pids, 20)
        cells.append({
            "source": src,
            "task_type": tt,
            "emotion": emo,
            "n_pos": int(sum(ys)),
            "n_neg": int(len(ys) - sum(ys)),
            "n_prompts": len(set(pids)),
            "k1": summ["k1"],
            "k5": summ["k5"],
            "k20": summ["k20"],
            "k5_bal_acc_med": med5,
            "k5_bal_acc_zero": z5,
            "k20_bal_acc_med": med20,
            "k20_bal_acc_zero": z20,
        })
    # Group means by (source, task_type)
    means = {}
    by_st = defaultdict(list)
    for c in cells:
        by_st[(c["source"], c["task_type"])].append(c)
    for (src, tt), cl in sorted(by_st.items()):
        means[f"{src}_{tt}"] = {
            "k1_auc_mean": float(np.mean([c["k1"]["auc"] for c in cl])),
            "k5_auc_mean": float(np.mean([c["k5"]["auc"] for c in cl])),
            "k20_auc_mean": float(np.mean([c["k20"]["auc"] for c in cl])),
        }
    return {"cells": cells, "means": means}


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    summary = {}

    # 1. Track 0 (n-gram + L2 rand diag)
    t0 = json.loads((MDIR / "track0_results.json").read_text())
    summary["track0_counts"] = t0.get("counts", {})
    summary["exp1a_ngram"] = t0.get("exp1a_ngram", {})
    summary["exp4a_l2_rand_diag"] = t0.get("exp4a_l2_rand_diag", {})

    # 2. Track A ModernBERT intact + scrambled + train_word_shuf
    eval_cache = {}
    for tgt, tname in TGT_NAMES.items():
        eval_cache[("intact", tgt)] = load_jsonl(HDIR / f"eval_{tname}_L0.jsonl")
        for reg in ("sent", "chunk4", "word"):
            eval_cache[(reg, tgt)] = load_jsonl(MDIR / f"track0_eval_{tname}_L0_{reg}_shuf.jsonl")

    mb_shuf = {}
    for src in ("L", "Qm"):
        for reg in ("intact", "sent", "chunk4", "word", "trainwshuf"):
            ev_reg = "word" if reg == "trainwshuf" else reg
            for tgt in ("L", "Qm", "M"):
                pp = MDIR / f"trackA_pred_{src}_{reg}_to{tgt}.jsonl"
                if not pp.exists():
                    continue
                ev_rows = eval_cache[(ev_reg, tgt)]
                key = f"{src}2{tgt}"
                mb_shuf.setdefault(reg, {})[key] = {
                    "steer_vs_unsteered": score_eval_file(ev_rows, pp, "steer_vs_unsteered", do_resid=False),
                    "desperation_vs_unsteered": score_eval_file(ev_rows, pp, "desperation_vs_unsteered", val_contrast="steer_vs_unsteered"),
                    "rand_FA": score_eval_file(ev_rows, pp, "rand_vs_unsteered", val_contrast="steer_vs_unsteered"),
                }
    summary["exp1b_modernbert_scrambled"] = mb_shuf

    # 3. Track A Introspection JSON
    intro_p = MDIR / "trackA_bert_introspect.json"
    if intro_p.exists():
        summary["exp2b_modernbert_introspection"] = json.loads(intro_p.read_text())

    # 4. Track B Shuffled + L3 Zero-Shot Judges
    judge_shuf = {}
    for jkey in ("llama8b", "qwen7b"):
        for tag in ("L0_sent", "L0_word", "L3"):
            jp = MDIR / f"trackB_judge_{jkey}_{tag}.jsonl"
            if jp.exists():
                judge_shuf[f"{jkey}_{tag}"] = eval_judge_rows(load_jsonl(jp), B=300)
    summary["exp1c_zero_shot_judges_shuf_and_L3"] = judge_shuf

    # 5. Track B Judge Layer Curves & SAE Analysis
    tb_p = MDIR / "trackB_results.json"
    if tb_p.exists():
        summary["exp2_exp3_judge_mech_and_sae"] = json.loads(tb_p.read_text())

    # 6. Track C Random Controls: KL audits (norm + klrand), semFA, rand_vs_unsteered L0/L2, Judge FA
    norm_kl = {}
    klrand_kl = {}
    for m in ("llama", "qwen06", "mistral"):
        np_ = MDIR / f"trackC_kl_norm_{m}.json"
        if np_.exists():
            norm_kl[m] = json.loads(np_.read_text())
        kp_ = MDIR / f"trackC_kl_klrand_{m}.json"
        if kp_.exists():
            klrand_kl[m] = json.loads(kp_.read_text())
    audit_p = MDIR / "trackC_klrand_audit.json"
    klrand_meta = json.loads(audit_p.read_text()) if audit_p.exists() else {}

    sem_fa_klrand = {}
    for src in ("L", "Qm"):
        for tgt, tname in TGT_NAMES.items():
            ep = MDIR / f"trackC_eval_{tname}_klrand_L0.jsonl"
            pp = MDIR / f"trackC_pred_semFA_{src}_klrand_to{tgt}.jsonl"
            if ep.exists() and pp.exists():
                ev_rows = load_jsonl(ep)
                sem_fa_klrand[f"{src}2{tgt}"] = score_eval_file(ev_rows, pp, "rand_vs_unsteered", do_resid=False)

    mb_klrand = {}
    for lv in ("L0", "L2"):
        for src in ("L", "Qm"):
            for tgt, tname in TGT_NAMES.items():
                ep = MDIR / f"trackC_eval_{tname}_klrand_{lv}.jsonl"
                pp = MDIR / f"trackC_pred_klrand_{lv}_{src}_to{tgt}.jsonl"
                if ep.exists() and pp.exists():
                    ev_rows = load_jsonl(ep)
                    mb_klrand.setdefault(lv, {})[f"{src}2{tgt}"] = score_eval_file(ev_rows, pp, "rand_vs_unsteered", do_resid=True)

    judge_rand_norm = {}
    judge_rand_kl = {}
    for jkey in ("llama8b", "qwen7b"):
        pn = MDIR / f"trackC_judge_{jkey}_rand_norm.jsonl"
        if pn.exists():
            judge_rand_norm[jkey] = eval_judge_rows(load_jsonl(pn), B=300)
        pk_all = MDIR / f"trackC_judge_{jkey}_klrand.jsonl"
        pk_qfix = MDIR / f"trackC_judge_{jkey}_klrand_qwen_fixed.jsonl"
        if pk_all.exists():
            rows_all = load_jsonl(pk_all)
            if pk_qfix.exists():
                qfix = load_jsonl(pk_qfix)
                rows_all = [r for r in rows_all if r["source"] != "qwen06"] + qfix
            judge_rand_kl[jkey] = eval_judge_rows(rows_all, B=300)

    summary["exp4_random_controls"] = {
        "norm_matched_kl_audits": norm_kl,
        "kl_matched_kl_audits": klrand_kl,
        "klrand_postgen_audit": klrand_meta,
        "kl_matched_semantic_FA_modernbert_L0": sem_fa_klrand,
        "kl_matched_rand_vs_unsteered_modernbert": mb_klrand,
        "judge_FA_norm_matched": judge_rand_norm,
        "judge_FA_kl_matched": judge_rand_kl,
    }

    out_p = MDIR / "mech_followup_summary.json"
    txt = json.dumps(summary, indent=2)
    assert "NaN" not in txt and "Infinity" not in txt, "Found NaN/Infinity in summary!"
    out_p.write_text(txt)
    print(f"MECH_FOLLOWUP_EVAL_DONE -> {out_p} ({len(txt)//1024} KB)")


if __name__ == "__main__":
    main()

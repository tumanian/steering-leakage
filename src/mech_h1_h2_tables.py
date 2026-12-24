"""Local CPU evaluation ($0) producing the 4 clean H1 vs H2 tables (L0 & L2 coding-only, no sent_shuf, no L3).

Saves exact k=20 AUROCs + prompt-clustered 95% CIs to runs/paper/mech_followup/h1_h2_l0_l2_tables.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hardening_eval import score_eval_file  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker, summarize_binary  # noqa: E402

CDIR = ROOT / "runs/paper/clean1024"
HDIR = ROOT / "runs/paper/clean1024_hardening"
MDIR = ROOT / "runs/paper/mech_followup"
PAIRS = [("L->L", "L", "L"), ("Qm->Qm", "Qm", "Qm"), ("L->M", "L", "M"), ("Qm->L", "Qm", "L"), ("L->Qm", "L", "Qm"), ("Qm->M", "Qm", "M")]
SOURCES = [("llama", "Llama"), ("qwen06", "Qwen"), ("mistral", "Mistral")]
JUDGES = [("llama8b", "Llama-8B"), ("qwen7b", "Qwen-7B")]


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def fit_tfidf(tr_rows, ev_dict, masker, min_df=3, emo_train=None):
    def get_y(r):
        if r["arm"] == "unsteered":
            return 0
        if r["arm"] == "steer" and (emo_train is None or r.get("emotion") == emo_train):
            return 1
        return None

    tr = [(masker(r["text"]), get_y(r)) for r in tr_rows if split(r) == "train" and get_y(r) is not None]
    va = [(masker(r["text"]), get_y(r)) for r in tr_rows if split(r) == "val" and get_y(r) is not None]
    vec = TfidfVectorizer(ngram_range=(1, 1), min_df=min_df, max_features=30000, sublinear_tf=True)
    X_tr = vec.fit_transform([x[0] for x in tr])
    y_tr = [x[1] for x in tr]
    X_va = vec.transform([x[0] for x in va])
    y_va = [x[1] for x in va]
    best = None
    for C in (0.1, 0.5, 1.0, 3.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
        v = roc_auc_score(y_va, clf.decision_function(X_va))
        if best is None or v > best[0]:
            best = (v, clf)
    clf = best[1]
    out = {}
    for tgt, erows in ev_dict.items():
        te = [r for r in erows if r["split"] == "test"]
        sc_all = clf.decision_function(vec.transform([masker(r["text"]) for r in te]))
        out[tgt] = {}
        for c_name in ["steer_vs_unsteered"] + [f"emo_{e}" for e in EMOS]:
            ix, ys, pids = [], [], []
            for i, r in enumerate(te):
                if r["arm"] == "unsteered":
                    ix.append(i); ys.append(0); pids.append(r["prompt_id"])
                elif r["arm"] == "steer" and (c_name == "steer_vs_unsteered" or r.get("emotion") == c_name[4:]):
                    ix.append(i); ys.append(1); pids.append(r["prompt_id"])
            sb = summarize_binary(sc_all[ix].tolist(), ys, pids, ks=[20], B=300)
            out[tgt][c_name] = {"auc": sb["k20"]["auc"], "ci95": sb["k20"]["ci95"]}
    return out


def build_classifier_table(lv, tr_l, tr_q, ev_intact, ev_word, pred_fmt, masker, min_df):
    tf_pool = {"L": fit_tfidf(tr_l, ev_intact, masker, min_df=min_df), "Qm": fit_tfidf(tr_q, ev_intact, masker, min_df=min_df)}
    tf_emo = {
        e: {
            "L": fit_tfidf(tr_l, ev_intact, masker, min_df=min_df, emo_train=e),
            "Qm": fit_tfidf(tr_q, ev_intact, masker, min_df=min_df, emo_train=e),
        }
        for e in EMOS
    }
    rows = []
    for plbl, src, tgt in PAIRS:
        for c_name in ["steer_vs_unsteered"] + [f"emo_{e}" for e in EMOS]:
            elbl = "Pooled" if c_name == "steer_vs_unsteered" else c_name[4:]
            base_p = MDIR / pred_fmt.format(src=src, reg="intact", tgt=tgt)
            shuf_base_p = MDIR / pred_fmt.format(src=src, reg="word", tgt=tgt)
            shuf_tt_p = MDIR / pred_fmt.format(src=src, reg="trainwshuf", tgt=tgt)
            r_base = score_eval_file(ev_intact[tgt], base_p, c_name, val_contrast="steer_vs_unsteered")["k20"]
            r_sb = score_eval_file(ev_word[tgt], shuf_base_p, c_name, val_contrast="steer_vs_unsteered")["k20"]
            r_stt = score_eval_file(ev_word[tgt], shuf_tt_p, c_name, val_contrast="steer_vs_unsteered")["k20"]
            rows.append({
                "level": lv,
                "pair": plbl,
                "emotion": elbl,
                "tfidf_pool": tf_pool[src][tgt][c_name],
                "tfidf_emo": tf_emo[elbl][src][tgt][c_name] if elbl != "Pooled" else None,
                "base": {"auc": r_base["auc"], "ci95": r_base["ci95"]},
                "shuffled_from_base": {"auc": r_sb["auc"], "ci95": r_sb["ci95"]},
                "shuffled_train_test": {"auc": r_stt["auc"], "ci95": r_stt["ci95"]},
            })
    return rows


def build_judge_table(task_type, base_files, shuf_files):
    rows = []
    for jkey, jlbl in JUDGES:
        b_int = defaultdict(list)
        for p in base_files[jkey]:
            for r in load_jsonl(p):
                if r["task_type"] == task_type:
                    b_int[(r["source"], r["query_emotion"])].append(r)
        b_sh = defaultdict(list)
        for r in load_jsonl(shuf_files[jkey]):
            b_sh[(r["source"], r["query_emotion"])].append(r)
        for skey, slbl in SOURCES:
            for emo in EMOS:
                ri = b_int[(skey, emo)]
                rs = b_sh[(skey, emo)]
                assert ri and rs, f"Missing {jkey} {task_type} {skey} {emo}"
                si = summarize_binary([x["score"] for x in ri], [x["y"] for x in ri], [x["prompt_id"] for x in ri], ks=[20], B=300)["k20"]
                ss = summarize_binary([x["score"] for x in rs], [x["y"] for x in rs], [x["prompt_id"] for x in rs], ks=[20], B=300)["k20"]
                rows.append({
                    "judge": jlbl,
                    "source": slbl,
                    "emotion": emo,
                    "base": {"auc": si["auc"], "ci95": si["ci95"]},
                    "shuffled": {"auc": ss["auc"], "ci95": ss["ci95"]},
                    "n_base": len(ri),
                    "n_shuffled": len(rs),
                })
    return rows


def main():
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    ev_L0_int = {k: load_jsonl(HDIR / f"eval_{v}_L0.jsonl") for k, v in [("L", "llama"), ("Qm", "qwen06"), ("M", "mistral")]}
    ev_L0_wrd = {k: load_jsonl(MDIR / f"track0_eval_{v}_L0_word_shuf.jsonl") for k, v in [("L", "llama"), ("Qm", "qwen06"), ("M", "mistral")]}
    ev_L2_int = {k: load_jsonl(HDIR / f"eval_{v}_L2.jsonl") for k, v in [("L", "llama"), ("Qm", "qwen06"), ("M", "mistral")]}
    ev_L2_wrd = {k: load_jsonl(MDIR / f"track0_eval_{v}_L2_word_shuf.jsonl") for k, v in [("L", "llama"), ("Qm", "qwen06"), ("M", "mistral")]}

    t1 = build_classifier_table(
        "L0",
        load_jsonl(CDIR / "llama_rollouts_1024.jsonl"),
        load_jsonl(CDIR / "qwen06_rollouts_1024.jsonl"),
        ev_L0_int, ev_L0_wrd,
        "trackA_pred_{src}_{reg}_to{tgt}.jsonl",
        masker, min_df=3,
    )
    t2 = build_classifier_table(
        "L2",
        load_jsonl(CDIR / "llama_L2_1024.jsonl"),
        load_jsonl(CDIR / "qwen06_L2_1024.jsonl"),
        ev_L2_int, ev_L2_wrd,
        "trackA_pred_L2_{src}_{reg}_to{tgt}.jsonl",
        masker, min_df=2,
    )

    base_j = {
        "llama8b": [CDIR / "judge_llama8b_4emo_1024.jsonl", HDIR / "judge_llama8b_mistral_4emo_1024.jsonl"],
        "qwen7b": [CDIR / "judge_qwen7b_4emo_1024.jsonl", HDIR / "judge_qwen7b_mistral_4emo_1024.jsonl"],
    }
    t3 = build_judge_table("all", base_j, {"llama8b": MDIR / "trackB_judge_llama8b_L0_word.jsonl", "qwen7b": MDIR / "trackB_judge_qwen7b_L0_word.jsonl"})
    t4 = build_judge_table("L2", base_j, {"llama8b": MDIR / "trackB_judge_llama8b_L2_word.jsonl", "qwen7b": MDIR / "trackB_judge_qwen7b_L2_word.jsonl"})

    payload = {
        "table1_L0_classifiers": t1,
        "table2_L2_classifiers": t2,
        "table3_L0_judges": t3,
        "table4_L2_judges": t4,
    }
    out_p = MDIR / "h1_h2_l0_l2_tables.json"
    txt = json.dumps(payload, indent=2)
    assert "NaN" not in txt and "Infinity" not in txt, "Found NaN/Infinity!"
    out_p.write_text(txt)
    print(f"H1_H2_TABLES_DONE -> {out_p} ({len(txt)//1024} KB)")


if __name__ == "__main__":
    main()

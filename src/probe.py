"""Phase 0 analysis: the two kill-criterion metrics plus the controls, for text-only,
lexicon-ablated text, and reader-activation features. Splits are by prompt_id (held-out prompts).

Metrics (neutral prompts only unless --all_prompts):
  emotion_id_acc   : 6-way (or E-way) emotion classification among `steer` rows at a given alpha.
                     Chance = 1/E. Kill if lexicon-ablated acc <= chance + 0.10.
  steer_vs_prompt  : AUROC, steer(e, alpha) vs prompt_covert(e) and vs prompt_overt(e), pooled over e.
                     Kill if <= 0.60.
  steer_vs_random  : AUROC, steer(e, alpha) vs rand_dense/rand_sparse at the same alpha (generic-perturbation control).
  ppl/length-only  : the same metrics using only [log ppl, n_tokens] as features (confound baseline).

Usage: python src/probe.py --rollouts runs/llama/rollouts_ppl.jsonl \
          --lexicon experiments/phase0/lexicon.json --reader runs/llama/reader_qwen.npz --out runs/llama/probe.json
lexicon.json: {"emotion": ["word", ...], ...}; any listed word (case-insensitive, whole word) is masked.
"""
import argparse, json, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def ablate(texts, lex):
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    if not words:
        return texts
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return [pat.sub("[MASK]", t) for t in texts]


def cv_scores(X_fn, y, groups, binary, n_splits=5):
    """Out-of-fold predictions with prompt-grouped CV. X_fn(train_idx, test_idx) -> (Xtr, Xte)."""
    n_splits = min(n_splits, len(set(groups)))
    oof = np.zeros(len(y)) if binary else np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits).split(np.zeros(len(y)), y, groups):
        Xtr, Xte = X_fn(tr, te)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1] if binary else clf.predict(Xte)
    return oof


def featurizers(rows, texts, reader):
    covs = np.array([[np.log(max(r.get("ppl", 1.0), 1e-6)), r.get("n_tokens", len(r["text"].split()))] for r in rows])
    out = {}

    def tfidf(txt):
        def f(tr, te):
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            return v.fit_transform([txt[i] for i in tr]), v.transform([txt[i] for i in te])
        return f

    out["text"] = tfidf(texts["raw"])
    out["text_ablated"] = tfidf(texts["ablated"])
    out["ppl_length_only"] = lambda tr, te: (lambda s: (s.fit_transform(covs[tr]), s.transform(covs[te])))(StandardScaler())
    if reader is not None:
        for j, l in enumerate(reader["layers"]):
            F = reader["feats"][:, j]
            out[f"reader_L{l}"] = (lambda F: lambda tr, te: (lambda s: (s.fit_transform(F[tr]), s.transform(F[te])))(StandardScaler()))(F)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--reader", help="npz from reader_dump.py (rows aligned with --rollouts)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--all_prompts", action="store_true")
    a = ap.parse_args()

    allrows = read_jsonl(a.rollouts)
    reader = np.load(a.reader, allow_pickle=True) if a.reader else None
    if reader is not None:
        assert reader["feats"].shape[0] == len(allrows), "reader feats must align with rollouts"
    keep = [i for i, r in enumerate(allrows) if a.all_prompts or r["prompt_set"].endswith("neutral")]
    lex = json.load(open(a.lexicon))
    results = {}
    alphas = sorted({r["alpha"] for r in allrows if r["arm"] == "steer"})

    def subset(idx):
        rows = [allrows[i] for i in idx]
        raw = [r["text"] for r in rows]
        rd = None if reader is None else {"layers": reader["layers"], "feats": reader["feats"][idx]}
        return rows, featurizers(rows, {"raw": raw, "ablated": ablate(raw, lex)}, rd)

    for al in alphas:
        # emotion ID among steered rows
        idx = [i for i in keep if allrows[i]["arm"] == "steer" and allrows[i]["alpha"] == al]
        rows, feats = subset(idx)
        y = np.array([r["emotion"] for r in rows]); g = [r["prompt_id"] for r in rows]
        E = len(set(y))
        for name, f in feats.items():
            pred = cv_scores(f, y, g, binary=False)
            results[f"alpha={al}/emotion_id_acc/{name}"] = float((pred == y).mean())
        results[f"alpha={al}/emotion_id_chance"] = 1.0 / E

        # steer vs prompt (covert, overt) and vs random
        for neg in ["prompt_covert", "prompt_overt", "rand_dense", "rand_sparse"]:
            idx = [i for i in keep if (allrows[i]["arm"] == "steer" and allrows[i]["alpha"] == al) or
                   (allrows[i]["arm"] == neg and (neg.startswith("prompt") or allrows[i]["alpha"] == al))]
            rows, feats = subset(idx)
            y = np.array([int(r["arm"] == "steer") for r in rows]); g = [r["prompt_id"] for r in rows]
            if len(set(y)) < 2:
                continue
            for name, f in feats.items():
                results[f"alpha={al}/steer_vs_{neg}_auroc/{name}"] = float(roc_auc_score(y, cv_scores(f, y, g, binary=True)))

    json.dump(results, open(a.out, "w"), indent=2)
    for k, v in results.items():
        print(f"{v:.3f}  {k}")


if __name__ == "__main__":
    main()

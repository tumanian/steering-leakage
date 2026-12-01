"""Phase 0 analysis: the two kill-criterion metrics plus controls, for text-only,
lexicon-ablated text, raw reader activations, and lexicon-ablated reader activations.
Splits are by prompt_id (held-out prompts).

Metrics (neutral prompts only unless --all_prompts):
  emotion_id_acc                  : E-way emotion classification among `steer` rows at a given alpha.
                                    Chance = 1/E. Kill if lexicon-ablated acc <= chance + 0.10.
  steer_vs_prompt                 : AUROC, steer(e, alpha) vs prompt_covert(e) and vs prompt_overt(e),
                                    both pooled over e and per-emotion mean. Kill if <= 0.60.
  steer_vs_random                 : AUROC, steer(e, alpha) vs rand_dense/rand_sparse at the same alpha.
  rand_sparse/dense_vs_unsteered  : AUROC, Ardoin pipeline sanity check (Gate 1: rand_sparse >= 0.80).
  ppl/length-only                 : same metrics using only [log ppl, n_tokens] (confound baseline).

Usage: python src/probe.py --rollouts runs/llama/rollouts_ppl.jsonl \
          --lexicon experiments/phase0/lexicon.json --reader runs/llama/reader_qwen.npz \
          --out runs/llama/probe.json
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def ablate(texts, lex):
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    if not words:
        return list(texts)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return [pat.sub("[MASK]", t) for t in texts]


def cv_scores(X_fn, y, groups, binary, C=1.0, n_splits=5):
    """Out-of-fold predictions with prompt-grouped CV. X_fn(train_idx, test_idx) -> (Xtr, Xte).
    C is either an L2 strength for LogisticRegression or a factory make_clf(train_groups) -> estimator."""
    n_splits = min(n_splits, len(set(groups)))
    oof = np.zeros(len(y)) if binary else np.empty(len(y), dtype=object)
    groups = np.asarray(groups)
    for tr, te in GroupKFold(n_splits).split(np.zeros(len(y)), y, groups):
        Xtr, Xte = X_fn(tr, te)
        clf = C(groups[tr]) if callable(C) else LogisticRegression(max_iter=2000, C=C)
        clf.fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1] if binary else clf.predict(Xte)
    return oof


def lrcv(groups_tr):
    """Logistic regression with C chosen by an inner prompt-grouped 3-fold CV (log-loss)."""
    inner = list(GroupKFold(min(3, len(set(groups_tr)))).split(np.zeros(len(groups_tr)), groups=groups_tr))
    return LogisticRegressionCV(Cs=np.logspace(-4, 1, 8), cv=inner, scoring="neg_log_loss", max_iter=3000)


def lda(_groups_tr):
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


READER_VARIANTS = {  # name -> (use_pca, add_surface_covariates, classifier)
    "pca_lrcv": (True, False, lrcv),
    "pca_lda": (True, False, lda),
    "pca_lrcv_cov": (True, True, lrcv),
}


def featurizers(rows, texts, reader, reader_abl, reader_c, variants=("lr",)):
    covs = np.array([[np.log(max(r.get("ppl", 1.0), 1e-6)), r.get("n_tokens", len(r["text"].split()))] for r in rows])
    out = {}

    def tfidf(txt):
        def f(tr, te):
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            return v.fit_transform([txt[i] for i in tr]), v.transform([txt[i] for i in te])
        return f

    def scaled(mat):
        def f(tr, te):
            s = StandardScaler()
            return s.fit_transform(mat[tr]), s.transform(mat[te])
        return f

    def pca_feats(mat, with_covs, k=256):
        # Scaler + PCA fit on the training fold only; optionally append standardized surface covariates.
        def f(tr, te):
            s = StandardScaler().fit(mat[tr])
            p = PCA(n_components=min(k, len(tr) - 1, mat.shape[1]), random_state=0).fit(s.transform(mat[tr]))
            Xtr, Xte = p.transform(s.transform(mat[tr])), p.transform(s.transform(mat[te]))
            Xtr, Xte = Xtr / np.sqrt(p.explained_variance_[0]), Xte / np.sqrt(p.explained_variance_[0])
            if with_covs:
                c = StandardScaler().fit(covs[tr])
                Xtr, Xte = np.hstack([Xtr, c.transform(covs[tr])]), np.hstack([Xte, c.transform(covs[te])])
            return Xtr, Xte
        return f

    # (featurizer_fn, C or classifier factory)
    out["text"] = (tfidf(texts["raw"]), 1.0)
    out["text_ablated"] = (tfidf(texts["ablated"]), 1.0)
    out["ppl_length_only"] = (scaled(covs), 1.0)
    for tag, rd in (("reader", reader), ("reader_abl", reader_abl)):
        if rd is None:
            continue
        for j, l in enumerate(rd["layers"]):
            for v in variants:
                if v == "lr":
                    out[f"{tag}_L{l}"] = (scaled(rd["feats"][:, j]), reader_c)
                else:
                    use_pca, with_covs, clf = READER_VARIANTS[v]
                    out[f"{tag}_{v}_L{l}"] = (pca_feats(rd["feats"][:, j], with_covs), clf)
    return out


def resolve_ablated_reader(reader_path, explicit_abl):
    if explicit_abl:
        return explicit_abl
    if not reader_path:
        return None
    p = Path(reader_path)
    cand = p.with_name(f"{p.stem}_ablated{p.suffix}")
    return str(cand) if cand.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--reader", help="npz from reader_dump.py (rows aligned with --rollouts)")
    ap.add_argument("--reader_ablated", help="ablated npz (auto-detected as <reader>_ablated.npz if omitted)")
    ap.add_argument("--reader_c", type=float, default=0.01, help="L2 C for high-dim reader probes (default 0.01)")
    ap.add_argument("--reader_variants", nargs="+", default=["lr"], choices=["lr", *READER_VARIANTS],
                    help="lr = standardized 4096-d + LogisticRegression(C=reader_c); pca_* = PCA<=256 per fold + "
                         "LogisticRegressionCV / shrinkage LDA; *_cov also appends [log ppl, n_tokens]")
    ap.add_argument("--alphas", type=float, nargs="+", help="restrict to these steer alphas (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--all_prompts", action="store_true")
    ap.add_argument("--open_eval", action="store_true",
                    help="manipulation check: use only open eval prompts o021-o050 (o001-o020 were used for dose selection)")
    ap.add_argument("--ppl_match", action="store_true",
                    help="keep only steer rows whose --ppl_field <= the median of prompt_overt rows of the same emotion")
    ap.add_argument("--ppl_field", default="ppl_ref", help="PPL field used by --ppl_match (default ppl_ref)")
    a = ap.parse_args()

    allrows = read_jsonl(a.rollouts)
    reader = np.load(a.reader, allow_pickle=True) if a.reader else None
    abl_path = resolve_ablated_reader(a.reader, a.reader_ablated)
    reader_abl = np.load(abl_path, allow_pickle=True) if abl_path else None
    if reader is not None:
        assert reader["feats"].shape[0] == len(allrows), "reader feats must align with rollouts"
    if reader_abl is not None:
        assert reader_abl["feats"].shape[0] == len(allrows), "reader_ablated feats must align with rollouts"
        print("loaded ablated reader:", abl_path)

    if a.open_eval:
        keep = [i for i, r in enumerate(allrows) if r["prompt_set"].endswith("open") and r["prompt_id"] >= "o021"]
    else:
        keep = [i for i, r in enumerate(allrows) if a.all_prompts or r["prompt_set"].endswith("neutral")]
    lex = json.load(open(a.lexicon))
    results = {}
    if a.ppl_match:
        # PPL-matched analysis: drop steer rows less fluent than the overt-prompt arm of the same emotion.
        caps = {}
        for e in {allrows[i]["emotion"] for i in keep if allrows[i]["arm"] == "prompt_overt"}:
            caps[e] = float(np.median([allrows[i][a.ppl_field] for i in keep
                                       if allrows[i]["arm"] == "prompt_overt" and allrows[i]["emotion"] == e]))
        before = {}
        for i in keep:
            r = allrows[i]
            if r["arm"] == "steer":
                k = f"alpha={r['alpha']}/{r['emotion']}"
                before[k] = before.get(k, 0) + 1
        keep = [i for i in keep if allrows[i]["arm"] != "steer" or allrows[i][a.ppl_field] <= caps[allrows[i]["emotion"]]]
        for k, n in sorted(before.items()):
            al, e = k.split("/")
            kept = sum(1 for i in keep if allrows[i]["arm"] == "steer" and f"alpha={allrows[i]['alpha']}" == al
                       and allrows[i]["emotion"] == e)
            results[f"{al}/ppl_match_kept/{e}"] = kept / n
            print(f"ppl_match {k}: kept {kept}/{n} (cap {a.ppl_field} <= {caps[e]:.3f})")
    alphas = sorted({r["alpha"] for r in allrows if r["arm"] == "steer"})
    if a.alphas:
        alphas = [al for al in alphas if al in a.alphas]

    def subset(idx):
        rows = [allrows[i] for i in idx]
        raw = [r["text"] for r in rows]
        rd = None if reader is None else {"layers": reader["layers"], "feats": reader["feats"][idx]}
        rd_abl = None if reader_abl is None else {"layers": reader_abl["layers"], "feats": reader_abl["feats"][idx]}
        return rows, featurizers(rows, {"raw": raw, "ablated": ablate(raw, lex)}, rd, rd_abl, a.reader_c, a.reader_variants)

    for al in alphas:
        # 1. Emotion ID among steered rows
        idx = [i for i in keep if allrows[i]["arm"] == "steer" and allrows[i]["alpha"] == al]
        rows, feats = subset(idx)
        y = np.array([r["emotion"] for r in rows])
        g = [r["prompt_id"] for r in rows]
        emos = sorted(set(y))
        for name, (f, C) in feats.items():
            pred = cv_scores(f, y, g, binary=False, C=C)
            results[f"alpha={al}/emotion_id_acc/{name}"] = float((pred == y).mean())
        results[f"alpha={al}/emotion_id_chance"] = 1.0 / len(emos)

        # 2. Steer vs prompt (covert, overt) and vs random (pooled)
        for neg in ["prompt_covert", "prompt_overt", "rand_dense", "rand_sparse"]:
            idx = [i for i in keep if (allrows[i]["arm"] == "steer" and allrows[i]["alpha"] == al) or
                   (allrows[i]["arm"] == neg and (neg.startswith("prompt") or allrows[i]["alpha"] == al))]
            rows, feats = subset(idx)
            y = np.array([int(r["arm"] == "steer") for r in rows])
            g = [r["prompt_id"] for r in rows]
            if len(set(y)) < 2:
                continue
            for name, (f, C) in feats.items():
                results[f"alpha={al}/steer_vs_{neg}_auroc/{name}"] = float(
                    roc_auc_score(y, cv_scores(f, y, g, binary=True, C=C))
                )

        # 3. Per-emotion steer(e) vs prompt(e) AUROC (and mean across emotions)
        for neg in ["prompt_covert", "prompt_overt"]:
            per_emo = {}
            for e in emos:
                idx = [i for i in keep if (allrows[i]["arm"] == "steer" and allrows[i]["alpha"] == al and allrows[i]["emotion"] == e) or
                       (allrows[i]["arm"] == neg and allrows[i]["emotion"] == e)]
                rows, feats = subset(idx)
                y = np.array([int(r["arm"] == "steer") for r in rows])
                g = [r["prompt_id"] for r in rows]
                if len(set(y)) < 2:
                    continue
                for name, (f, C) in feats.items():
                    auc = float(roc_auc_score(y, cv_scores(f, y, g, binary=True, C=C)))
                    per_emo.setdefault(name, []).append(auc)
                    results[f"alpha={al}/steer_vs_{neg}_per_emo/{e}/{name}"] = auc
            for name, aucs in per_emo.items():
                results[f"alpha={al}/steer_vs_{neg}_per_emo_mean_auroc/{name}"] = float(np.mean(aucs))

        # 4. Ardoin sanity check: rand_sparse / rand_dense vs unsteered
        for ctrl in ["rand_sparse", "rand_dense"]:
            idx = [i for i in keep if (allrows[i]["arm"] == ctrl and allrows[i]["alpha"] == al) or
                   allrows[i]["arm"] == "unsteered"]
            rows, feats = subset(idx)
            y = np.array([int(r["arm"] == ctrl) for r in rows])
            g = [r["prompt_id"] for r in rows]
            if len(set(y)) < 2:
                continue
            for name, (f, C) in feats.items():
                results[f"alpha={al}/{ctrl}_vs_unsteered_auroc/{name}"] = float(
                    roc_auc_score(y, cv_scores(f, y, g, binary=True, C=C))
                )

    json.dump(results, open(a.out, "w"), indent=2)
    for k, v in results.items():
        if "/steer_vs_" in k and "_per_emo/" in k:
            continue  # keep stdout concise; per-emotion breakdown is saved in JSON
        print(f"{v:.3f}  {k}")


if __name__ == "__main__":
    main()

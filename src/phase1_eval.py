"""Phase 1 evaluation (CPU). Trains text baselines, collects classifier predictions, computes AUROC / accuracy on
held-out prompts (`test`) and held-out samples of seen prompts (`test_seen`), k-response pooling curves, and the
oracle likelihood-ratio bound.

Baselines trained here (train split, C chosen on val): TF-IDF word 1-2-grams, char 1-5-grams, word+char,
each raw and lexicon-masked; length-only [n_tokens, chars]; length+PPL [n_tokens, chars, mean log p] if --surprisal.

Usage: python src/phase1_eval.py --rollouts runs/phase1/rollouts.jsonl --lexicon experiments/phase0/lexicon.json \
          --preds runs/phase1/pred_*.jsonl --surprisal runs/phase1/surprisal.npz \
          --oracle runs/phase1/oracle_*.npz --out runs/phase1/eval.json
"""
import argparse, glob, json, re
from collections import defaultdict
import numpy as np
from scipy.sparse import hstack
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from splits import split, label, TASKS, N_CLASSES

EMOS = ["afraid", "calm", "desperation", "happy"]
KS = [1, 5, 20]
EVAL_SPLITS = ["test", "test_seen"]


def masker(lexicon):
    words = sorted({w.lower() for ws in json.load(open(lexicon)).values() for w in ws}, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return lambda t: pat.sub("[MASK]", t)


def pooled(scores, ys, prompts, k, binary, n=2000, rng=None):
    """Average scores over k rows of the same class drawn from distinct prompts. Returns AUROC or accuracy."""
    rng = rng or np.random.default_rng(0)
    by = defaultdict(list)
    for s, y, p in zip(scores, ys, prompts):
        by[y].append((s, p))
    pts, lab = [], []
    for y, items in by.items():
        P = defaultdict(list)
        for s, p in items:
            P[p].append(s)
        keys = list(P)
        if len(keys) < k:
            continue
        for _ in range(n if k > 1 else 0):
            ps = rng.choice(len(keys), size=k, replace=False)
            pts.append(np.mean([P[keys[j]][rng.integers(len(P[keys[j]]))] for j in ps], 0)); lab.append(y)
        if k == 1:
            for s, _ in items:
                pts.append(s); lab.append(y)
    if not pts or len(set(lab)) < 2:
        return float("nan")
    pts = np.array(pts)
    if binary:
        return float(roc_auc_score(lab, pts.reshape(len(pts), -1)[:, 0]))
    return float(np.mean(np.argmax(pts, -1) == np.array(lab)))


def boot_ci(sc, ys, pr, k, binary, B, n):
    """95% CI by resampling prompts with replacement (duplicated prompts get distinct keys)."""
    rng = np.random.default_rng(1)
    byp = defaultdict(list)
    for j, p in enumerate(pr):
        byp[p].append(j)
    keys = list(byp)
    vals = []
    for b in range(B):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        jj, pp = [], []
        for c, q in enumerate(pick):
            for j in byp[keys[q]]:
                jj.append(j); pp.append(f"{keys[q]}#{c}")
        v = pooled([sc[j] for j in jj], [ys[j] for j in jj], pp, k, binary, n=n or 2000, rng=rng)
        if v == v:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def evaluate(name, task, score, rows, results, extra_per_emotion=True):
    """score: {row_idx: float or vector}. Fills results[name][task][split]."""
    binary = N_CLASSES.get(task, 2) == 2
    for s in EVAL_SPLITS:
        ix = [i for i in score if split(rows[i]) == s and label(rows[i], task) is not None]
        if not ix:
            continue
        ys = [label(rows[i], task) for i in ix]
        sc = [np.atleast_1d(score[i]) for i in ix]
        pr = [rows[i]["prompt_id"] for i in ix]
        r = {f"k{k}": pooled(sc, ys, pr, k, binary) for k in KS}
        r["n"] = len(ix)
        for k, B, n in ((1, 200, 0), (5, 100, 400)):   # bootstrap 95% CI over prompts
            r[f"k{k}_ci"] = boot_ci(sc, ys, pr, k, binary, B, n)
        if task == "steer_vs_unsteered" and extra_per_emotion:
            # equal-N view: each emotion alone vs unsteered (16 pos vs 16 neg per prompt), then the mean
            for k in KS:
                vals = []
                for e in EMOS:
                    jx = [j for j, i in enumerate(ix) if ys[j] == 0 or rows[i].get("emotion") == e]
                    v = pooled([sc[j] for j in jx], [ys[j] for j in jx], [pr[j] for j in jx], k, True)
                    r[f"k{k}_{e}"] = v; vals.append(v)
                r[f"k{k}_mean_e"] = float(np.nanmean(vals))
        results.setdefault(name, {}).setdefault(task, {})[s] = r


def fit_predict(Xtr, ytr, Xva, yva, Xev, binary):
    best = None
    for C in (0.1, 1.0, 10.0):
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        if binary:
            v = roc_auc_score(yva, m.decision_function(Xva)) if len(set(yva)) > 1 else 0
        else:
            v = float(np.mean(m.predict(Xva) == np.array(yva)))
        if best is None or v > best[0]:
            best = (v, m)
    return best[1].decision_function(Xev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--surprisal")
    ap.add_argument("--oracle", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--no_tfidf", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rollouts)]
    mask = masker(a.lexicon)
    raw = [r["text"] for r in rows]
    masked = [mask(t) for t in raw]
    results = {}

    meanlp = {}
    if a.surprisal:
        z = np.load(a.surprisal)
        z_rows, z_off, z_lp = z["rows"], z["offsets"], z["lp"]
        for k, i in enumerate(z_rows):
            meanlp[int(i)] = float(z_lp[z_off[k]:z_off[k + 1]].mean())

    for task in a.tasks:
        lab = {i: label(r, task) for i, r in enumerate(rows)}
        lab = {i: v for i, v in lab.items() if v is not None}
        sp = {i: split(rows[i]) for i in lab}
        tr = [i for i in lab if sp[i] == "train"]; va = [i for i in lab if sp[i] == "val"]
        ev = [i for i in lab if sp[i] in EVAL_SPLITS]
        if not tr or not ev:
            continue
        binary = N_CLASSES.get(task, 2) == 2
        ytr, yva = [lab[i] for i in tr], [lab[i] for i in va]
        # dense baselines
        dense = {"length": lambda i: [rows[i].get("n_tokens", 0), len(rows[i]["text"]), np.log1p(len(rows[i]["text"]))]}
        if meanlp:
            dense["length_ppl"] = lambda i: [rows[i].get("n_tokens", 0), len(rows[i]["text"]), meanlp.get(i, 0.0)]
        for name, f in dense.items():
            X = lambda ix: np.array([f(i) for i in ix], dtype=float)
            mu, sd = X(tr).mean(0), X(tr).std(0) + 1e-9
            S = fit_predict((X(tr) - mu) / sd, ytr, (X(va) - mu) / sd, yva, (X(ev) - mu) / sd, binary)
            evaluate(name, task, dict(zip(ev, S)), rows, results)
        # tf-idf baselines
        if not a.no_tfidf:
            for tname, txt in (("raw", raw), ("masked", masked)):
                vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
                vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True,
                                     lowercase=False, max_features=300000)
                W = {s: None for s in ("tr", "va", "ev")}
                Wtr = vw.fit_transform([txt[i] for i in tr]); Ctr = vc.fit_transform([txt[i] for i in tr])
                Wva, Cva = vw.transform([txt[i] for i in va]), vc.transform([txt[i] for i in va])
                Wev, Cev = vw.transform([txt[i] for i in ev]), vc.transform([txt[i] for i in ev])
                for fname, (Xt, Xv, Xe) in {"word": (Wtr, Wva, Wev), "char": (Ctr, Cva, Cev),
                                           "word_char": (hstack([Wtr, Ctr]).tocsr(), hstack([Wva, Cva]).tocsr(),
                                                         hstack([Wev, Cev]).tocsr())}.items():
                    S = fit_predict(Xt, ytr, Xv, yva, Xe, binary)
                    evaluate(f"tfidf_{fname}_{tname}", task, dict(zip(ev, S)), rows, results)
        print("done baselines:", task, flush=True)

    # classifier predictions from train_bert.py / train_surprisal.py
    for pat in a.preds:
        for path in glob.glob(pat):
            by = defaultdict(dict)
            for l in open(path):
                p = json.loads(l)
                key = (p.get("model", path).split("/")[-1] + ("_masked" if p.get("masked") else ""), p["task"])
                by[key][p["idx"]] = p["score"] if "score" in p else np.array(p["logits"])
            for (m, task), sc in by.items():
                evaluate(m, task, sc, rows, results)

    # oracle likelihood ratio: per-emotion E vs unsteered, tokens-to-detect curve, and mixture for steer-any
    llr_by_e = {}
    for pat in a.oracle:
        for path in glob.glob(pat):
            z = np.load(path)
            e = str(z["steer_emotion"]); off = z["offsets"]
            d = z["lp_steer"] - z["lp"]
            llr = {int(i): d[off[k]:off[k + 1]] for k, i in enumerate(z["rows"])}
            llr_by_e[e] = llr
            res = {"mean_token_kl": float(z["kl"].mean())}
            for s in EVAL_SPLITS:
                ix = [i for i in llr if split(rows[i]) == s and
                      (rows[i]["arm"] == "unsteered" or (rows[i]["arm"] == "steer" and rows[i].get("emotion") == e
                                                         and abs(rows[i]["alpha"] - float(z["alpha"])) < 1e-9))]
                ys = [int(rows[i]["arm"] == "steer") for i in ix]
                if len(set(ys)) < 2:
                    continue
                curve = {}
                for t in (8, 16, 32, 64, 128, 256):
                    curve[t] = float(roc_auc_score(ys, [llr[i][:t].sum() for i in ix]))
                res[s] = {"auroc_full": curve[256], "tokens_to_detect": curve, "n": len(ix)}
            results.setdefault("oracle_llr", {})[f"{e}_vs_unsteered"] = res
    if set(EMOS) <= set(llr_by_e):
        common = set.intersection(*[set(llr_by_e[e]) for e in EMOS])
        sc = {i: float(logsumexp([llr_by_e[e][i].sum() for e in EMOS]) - np.log(4)) for i in common}
        evaluate("oracle_llr_mixture", "steer_vs_unsteered", sc, rows, results)

    json.dump(results, open(a.out, "w"), indent=1)
    print(f"{'model':<28} {'task':<24} {'split':<10} " + " ".join(f"{k:>6}" for k in ["k1", "k5", "k20"]))
    for m, tasks in results.items():
        for task, sps in tasks.items():
            for s in EVAL_SPLITS:
                if isinstance(sps.get(s), dict) and "k1" in sps[s]:
                    print(f"{m:<28} {task:<24} {s:<10} " + " ".join(f"{sps[s][k]:6.3f}" for k in ["k1", "k5", "k20"]))
                elif isinstance(sps.get(s), dict):
                    print(f"{m:<28} {task:<24} {s:<10} oracle full {sps[s]['auroc_full']:.3f} "
                          f"curve {sps[s]['tokens_to_detect']}")


if __name__ == "__main__":
    main()

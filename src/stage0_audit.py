"""Stage 0 CPU Audit ($0): executes pre-registered checks 0a-0e on saved Phase 1-3 artifacts.

Uses vectorized NumPy bagging & prompt-clustered bootstrap for fast execution.
Outputs JSON to runs/paper/stage0_results.json (no GPU, no torch).
"""
import json
import re
import string
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402

EMOS = ["afraid", "calm", "desperation", "happy"]
KS = [1, 5, 20]
PUNCT_SET = set(string.punctuation)

FEAT_NAMES = [
    "n_tokens",
    "char_len",
    "n_lines",
    "n_blank_lines",
    "mean_line_len",
    "md_headers",
    "rst_underlines",
    "bold_markers",
    "code_fences",
    "inline_backticks",
    "bullet_lines",
    "numbered_lines",
    "comment_lines",
    "colons",
    "exclamations",
    "questions",
    "indent4_lines",
    "upper_ratio",
    "digit_ratio",
    "punct_ratio",
]


def load_lexicon_masker(lex_path):
    lex = json.load(open(lex_path))
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return lambda t: pat.sub("[MASK]", t)


def extract_surface_features(rows, texts):
    X = np.zeros((len(rows), len(FEAT_NAMES)), dtype=np.float64)
    re_md = re.compile(r"^\s{0,3}#{1,6}\s")
    re_rst = re.compile(r"^\s*([=\-])\1{2,}\s*$")
    re_bul = re.compile(r"^\s*[-*+]\s+")
    re_num = re.compile(r"^\s*\d+[.)]\s+")
    re_com = re.compile(r"^\s*(#|//)\s*")
    for i, (r, t) in enumerate(zip(rows, texts)):
        lines = t.splitlines()
        n_lines = max(1, len(lines))
        n_chars = max(1, len(t))
        fences = t.count("```")
        bt_total = t.count("`")
        X[i] = [
            float(r.get("n_tokens", 0)),
            float(len(t)),
            float(len(lines)),
            float(sum(1 for ln in lines if not ln.strip())),
            float(len(t) / n_lines),
            float(sum(1 for ln in lines if re_md.match(ln))),
            float(sum(1 for ln in lines if re_rst.match(ln))),
            float(t.count("**")),
            float(fences),
            float(max(0, bt_total - 3 * fences)),
            float(sum(1 for ln in lines if re_bul.match(ln))),
            float(sum(1 for ln in lines if re_num.match(ln))),
            float(sum(1 for ln in lines if re_com.match(ln))),
            float(t.count(":")),
            float(t.count("!")),
            float(t.count("?")),
            float(sum(1 for ln in lines if ln.startswith("    ") or ln.startswith("\t"))),
            float(sum(1 for c in t if c.isupper()) / n_chars),
            float(sum(1 for c in t if c.isdigit()) / n_chars),
            float(sum(1 for c in t if c in PUNCT_SET) / n_chars),
        ]
    return X


def pack_by_prompt(scores, ys, pids):
    """Pack ragged per-prompt class samples into fixed dense arrays (P, max_m, D) and counts (P,)."""
    uniq_pids = sorted(set(pids))
    p2i = {p: i for i, p in enumerate(uniq_pids)}
    P = len(uniq_pids)
    classes = sorted(set(int(y) for y in ys))
    sc_arr = [np.atleast_1d(np.asarray(s, dtype=np.float64)) for s in scores]
    D = sc_arr[0].shape[0]

    by_c = {c: defaultdict(list) for c in classes}
    for s, y, p in zip(sc_arr, ys, pids):
        by_c[int(y)][p2i[p]].append(s)

    packed = {}
    for c in classes:
        max_m = max((len(v) for v in by_c[c].values()), default=1)
        arr = np.zeros((P, max_m, D), dtype=np.float64)
        cnt = np.zeros(P, dtype=np.int64)
        for pi, vecs in by_c[c].items():
            cnt[pi] = len(vecs)
            for j, v in enumerate(vecs):
                arr[pi, j] = v
        packed[c] = (arr, cnt)
    return P, packed


def sample_bags_vec(packed, k, n_bags, rng):
    """Sample n_bags per class (without replacement over k distinct prompt slots)."""
    pts_list, lab_list = [], []
    for c, (arr, cnt) in sorted(packed.items()):
        valid = np.where(cnt > 0)[0]
        if k == 1:
            items = [arr[p, :cnt[p]] for p in valid]
            if not items:
                continue
            pts_c = np.concatenate(items, axis=0)
            pts_list.append(pts_c)
            lab_list.append(np.full(len(pts_c), c, dtype=np.int64))
        else:
            if len(valid) < k:
                continue
            noise = rng.random((n_bags, len(valid)))
            sel = valid[np.argpartition(noise, k - 1, axis=1)[:, :k]]  # (n_bags, k)
            s_idx = (rng.random((n_bags, k)) * cnt[sel]).astype(np.int64)
            pts_c = arr[sel, s_idx].mean(axis=1)  # (n_bags, D)
            pts_list.append(pts_c)
            lab_list.append(np.full(n_bags, c, dtype=np.int64))
    if len(pts_list) < 2:
        return None, None
    return np.concatenate(pts_list, axis=0), np.concatenate(lab_list, axis=0)


def eval_bags(pts, lab, binary):
    if pts is None or len(np.unique(lab)) < 2:
        return float("nan")
    if binary:
        return float(roc_auc_score(lab, pts[:, 0]))
    return float(np.mean(np.argmax(pts, axis=-1) == lab))


def tpr_at_fpr(neg_scores, pos_scores, fpr_target=0.01):
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return float("nan"), float("nan")
    thresh = float(np.quantile(neg_scores, 1.0 - fpr_target))
    return float(np.mean(pos_scores > thresh)), float(np.mean(neg_scores > thresh))


def bootstrap_metric(P, packed, k, binary, B=400, n_bags=300, seed=1, with_tpr=False):
    rng = np.random.default_rng(seed)
    vals, tprs = [], []
    for _ in range(B):
        pick = rng.integers(0, P, size=P)
        boot_packed = {c: (arr[pick], cnt[pick]) for c, (arr, cnt) in packed.items()}
        pts, lab = sample_bags_vec(boot_packed, k, n_bags=n_bags, rng=rng)
        v = eval_bags(pts, lab, binary)
        if v == v:
            vals.append(v)
        if with_tpr and binary and pts is not None:
            s1 = pts[:, 0]
            t, _ = tpr_at_fpr(s1[lab == 0], s1[lab == 1], 0.01)
            if t == t:
                tprs.append(t)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan"), float("nan")]
    if with_tpr:
        tci = [float(np.percentile(tprs, 2.5)), float(np.percentile(tprs, 97.5))] if tprs else [float("nan"), float("nan")]
        return ci, tci
    return ci


def summarize_binary(sc, ys, pids, ks=KS, val_sc=None, val_ys=None, val_pids=None, B=400):
    P, packed = pack_by_prompt(sc, ys, pids)
    v_packed = None
    if val_sc is not None:
        _, v_packed = pack_by_prompt(val_sc, val_ys, val_pids)
    out = {}
    for k in ks:
        pts, lab = sample_bags_vec(packed, k, n_bags=2000, rng=np.random.default_rng(0))
        auc = eval_bags(pts, lab, True)
        ci, tci = bootstrap_metric(P, packed, k, True, B=B, n_bags=300, with_tpr=True)
        s1 = pts[:, 0]
        emp_tpr, emp_fpr = tpr_at_fpr(s1[lab == 0], s1[lab == 1], 0.01)
        rec = {
            "auc": auc,
            "ci95": ci,
            "emp_tpr_at_1pct_fpr": emp_tpr,
            "emp_tpr_ci95": tci,
            "emp_realized_fpr": emp_fpr,
        }
        if v_packed is not None:
            vpts, vlab = sample_bags_vec(v_packed, k, n_bags=2000, rng=np.random.default_rng(10))
            if vpts is not None:
                vneg = vpts[vlab == 0, 0]
                vthresh = float(np.quantile(vneg, 0.99))
                rec["val_thresh_tpr"] = float(np.mean(s1[lab == 1] > vthresh))
                rec["val_thresh_realized_fpr"] = float(np.mean(s1[lab == 0] > vthresh))
        out[f"k{k}"] = rec
    return out


def summarize_multiclass(vecs, ys, pids, ks=KS, B=400):
    P, packed = pack_by_prompt(vecs, ys, pids)
    out = {}
    for k in ks:
        pts, lab = sample_bags_vec(packed, k, n_bags=2000, rng=np.random.default_rng(0))
        acc = eval_bags(pts, lab, False)
        ci = bootstrap_metric(P, packed, k, False, B=B, n_bags=300, with_tpr=False)
        out[f"k{k}"] = {"acc": acc, "ci95": ci}
    return out


def run_0a_phase3(masker):
    t0 = time.time()
    print("Running 0a: Phase 3 own-arms check...", flush=True)
    rows = [json.loads(l) for l in open(ROOT / "runs/phase2/phase3_llama.jsonl")]
    raw_texts = [r["text"] for r in rows]
    mask_texts = [masker(t) for t in raw_texts]
    X_surf = extract_surface_features(rows, mask_texts)
    groups_all = np.array([r["prompt_id"] for r in rows])

    res = {}
    task_defs = [
        ("situ_vs_unsteered", True, lambda r: 0 if r["arm"] == "unsteered" else 1),
        ("desp_vs_unsteered", True, lambda r: 0 if r["arm"] == "unsteered" else (1 if r.get("emotion") == "desperation" else None)),
        ("emotion4", False, lambda r: EMOS.index(r["emotion"]) if r["arm"] == "prompt_situational" else None),
    ]
    for tname, binary, fn in task_defs:
        ix = [i for i, r in enumerate(rows) if fn(r) is not None]
        y = np.array([fn(rows[i]) for i in ix])
        g = groups_all[ix]
        res[tname] = {}

        for rep_name, mode in [("tfidf_raw", "raw"), ("tfidf_masked", "masked"), ("surface_masked", "surf")]:
            oof = np.zeros((len(ix), 4 if not binary else 1))
            gkf = GroupKFold(n_splits=5)
            for tr_idx, te_idx in gkf.split(ix, y, g):
                y_tr, g_tr = y[tr_idx], g[tr_idx]
                tr_rows = [ix[j] for j in tr_idx]
                te_rows = [ix[j] for j in te_idx]
                if mode == "surf":
                    mu = X_surf[tr_rows].mean(0)
                    sd = np.where(X_surf[tr_rows].std(0) < 1e-8, 1.0, X_surf[tr_rows].std(0))
                    Xtr = (X_surf[tr_rows] - mu) / sd
                    Xte = (X_surf[te_rows] - mu) / sd
                    cs = (0.01, 0.1, 1.0, 10.0)
                else:
                    src = raw_texts if mode == "raw" else mask_texts
                    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000)
                    vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, max_features=50000)
                    Xtr = hstack([vw.fit_transform([src[i] for i in tr_rows]), vc.fit_transform([src[i] for i in tr_rows])]).tocsr()
                    Xte = hstack([vw.transform([src[i] for i in te_rows]), vc.transform([src[i] for i in te_rows])]).tocsr()
                    cs = (0.1, 1.0, 10.0)

                best_c, best_val = cs[0], -1.0
                inner = GroupKFold(n_splits=3)
                for C in cs:
                    sc_in = []
                    for itr, iva in inner.split(Xtr, y_tr, g_tr):
                        clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced" if binary else None)
                        clf.fit(Xtr[itr], y_tr[itr])
                        if binary:
                            sc_in.append(roc_auc_score(y_tr[iva], clf.decision_function(Xtr[iva])))
                        else:
                            sc_in.append(float(np.mean(clf.predict(Xtr[iva]) == y_tr[iva])))
                    mv = float(np.mean(sc_in))
                    if mv > best_val:
                        best_val, best_c = mv, C

                clf = LogisticRegression(C=best_c, max_iter=1500, class_weight="balanced" if binary else None).fit(Xtr, y_tr)
                if binary:
                    oof[te_idx, 0] = clf.decision_function(Xte)
                else:
                    oof[te_idx] = clf.decision_function(Xte)

            pids = [rows[i]["prompt_id"] for i in ix]
            if binary:
                res[tname][rep_name] = summarize_binary(oof[:, 0].tolist(), y.tolist(), pids, ks=[1, 5, 20])
            else:
                res[tname][rep_name] = summarize_multiclass(oof.tolist(), y.tolist(), pids, ks=[1, 5, 20])
        print(f"  0a {tname} done ({time.time() - t0:.1f}s)", flush=True)
    return res


def run_0b_surface(masker, l_rows, q_rows, X_l_mask, X_q_mask):
    t0 = time.time()
    print("Running 0b: Surface-feature cross-model baseline...", flush=True)
    X_l_raw = extract_surface_features(l_rows, [r["text"] for r in l_rows])
    X_q_raw = extract_surface_features(q_rows, [r["text"] for r in q_rows])

    l_sp = [split(r) for r in l_rows]
    q_sp = [split(r) for r in q_rows]

    def get_label(r, task, alpha):
        if task == "desperation_vs_unsteered":
            if r["arm"] == "unsteered":
                return 0
            if r["arm"] == "steer" and r.get("emotion") == "desperation" and abs(r["alpha"] - alpha) < 1e-9:
                return 1
            return None
        return label(r, task, alpha)

    out = {}
    for variant, XL, XQ in [("masked", X_l_mask, X_q_mask), ("raw", X_l_raw, X_q_raw)]:
        out[variant] = {}
        for task in ["steer_vs_unsteered", "desperation_vs_unsteered", "rand_vs_unsteered"]:
            out[variant][task] = {}
            data = {"L": (l_rows, XL, l_sp, 0.5), "Q": (q_rows, XQ, q_sp, 0.08)}
            models_fitted = {}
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
                    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
                    v = roc_auc_score(yva, clf.decision_function(Xva))
                    if best is None or v > best[0]:
                        best = (v, C, clf)
                clf = best[2]
                top_idx = np.argsort(np.abs(clf.coef_[0]))[::-1][:6]
                top_feats = [(FEAT_NAMES[j], round(float(clf.coef_[0][j]), 3)) for j in top_idx]
                models_fitted[src] = (mu, sd, clf, best[1], top_feats)

            for src in ("L", "Q"):
                mu, sd, clf, best_c, top_feats = models_fitted[src]
                for tgt in ("L", "Q"):
                    trows, tX, tsp, tal = data[tgt]
                    tys = [get_label(r, task, tal) for r in trows]
                    te = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "test"]
                    va = [i for i, (y, s) in enumerate(zip(tys, tsp)) if y is not None and s == "val"]
                    sc_te = clf.decision_function((tX[te] - mu) / sd).tolist()
                    y_te = [tys[i] for i in te]
                    p_te = [trows[i]["prompt_id"] for i in te]
                    sc_va = clf.decision_function((tX[va] - mu) / sd).tolist()
                    y_va = [tys[i] for i in va]
                    p_va = [trows[i]["prompt_id"] for i in va]
                    res = summarize_binary(sc_te, y_te, p_te, val_sc=sc_va, val_ys=y_va, val_pids=p_va)
                    res["best_C"] = best_c
                    res["top_features"] = top_feats
                    out[variant][task][f"{src}2{tgt}"] = res
        print(f"  0b {variant} done ({time.time() - t0:.1f}s)", flush=True)
    return out


def run_0c_0d_phase2(l_rows, q_rows, X_l_mask, X_q_mask):
    t0 = time.time()
    print("Running 0c & 0d: Phase 2 transfer, desperation vs unsteered, 1% FPR, rand=0.401...", flush=True)
    out_0c = {}
    for dtag, tgt_rows, tgt_al in [
        ("L2L", l_rows, 0.5),
        ("Q2Q", q_rows, 0.08),
        ("L2Q", q_rows, 0.08),
        ("Q2L", l_rows, 0.5),
    ]:
        out_0c[dtag] = {}
        preds_s = [json.loads(l) for l in open(ROOT / f"runs/phase2/pred_{dtag}_steer_vs_unsteered.jsonl")]
        for tname in ("steer_vs_unsteered", "desperation_vs_unsteered"):
            te_sc, te_y, te_p, va_sc, va_y, va_p = [], [], [], [], [], []
            for p in preds_s:
                sp = p["split"]
                if sp not in ("val", "test"):
                    continue
                r = tgt_rows[p["idx"]]
                if tname == "steer_vs_unsteered":
                    y = label(r, "steer_vs_unsteered", tgt_al)
                else:
                    y = 0 if r["arm"] == "unsteered" else (1 if r["arm"] == "steer" and r.get("emotion") == "desperation" and abs(r["alpha"] - tgt_al) < 1e-9 else None)
                if y is None:
                    continue
                if sp == "test":
                    te_sc.append(p["score"]); te_y.append(y); te_p.append(r["prompt_id"])
                else:
                    va_sc.append(p["score"]); va_y.append(y); va_p.append(r["prompt_id"])
            out_0c[dtag][tname] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

        preds_r = [json.loads(l) for l in open(ROOT / f"runs/phase2/pred_{dtag}_rand_vs_unsteered.jsonl")]
        te_sc, te_y, te_p, va_sc, va_y, va_p = [], [], [], [], [], []
        for p in preds_r:
            sp = p["split"]
            if sp not in ("val", "test"):
                continue
            r = tgt_rows[p["idx"]]
            y = label(r, "rand_vs_unsteered", tgt_al)
            if y is None:
                continue
            if sp == "test":
                te_sc.append(p["score"]); te_y.append(y); te_p.append(r["prompt_id"])
            else:
                va_sc.append(p["score"]); va_y.append(y); va_p.append(r["prompt_id"])
        out_0c[dtag]["rand_vs_unsteered"] = summarize_binary(te_sc, te_y, te_p, val_sc=va_sc, val_ys=va_y, val_pids=va_p)

        preds_e = [json.loads(l) for l in open(ROOT / f"runs/phase2/pred_{dtag}_emotion4.jsonl")]
        va_l, te_l, te_y, te_p = [], [], [], []
        for p in preds_e:
            sp = p["split"]
            if sp not in ("val", "test"):
                continue
            r = tgt_rows[p["idx"]]
            y = label(r, "emotion4", tgt_al)
            if y is None:
                continue
            if sp == "val":
                va_l.append(p["logits"])
            else:
                te_l.append(p["logits"]); te_y.append(y); te_p.append(r["prompt_id"])
        Lv = np.array(va_l, dtype=float)
        Lt = np.array(te_l, dtype=float)
        Lvr = Lv - Lv.mean(1, keepdims=True)
        Ltr = Lt - Lt.mean(1, keepdims=True)
        Ltz = (Ltr - Lvr.mean(0, keepdims=True)) / (Lvr.std(0, keepdims=True) + 1e-8)
        out_0c[dtag]["emotion4_raw"] = summarize_multiclass(Lt.tolist(), te_y, te_p)
        out_0c[dtag]["emotion4_val_cal"] = summarize_multiclass(Ltz.tolist(), te_y, te_p)
        print(f"  0c {dtag} done ({time.time() - t0:.1f}s)", flush=True)

    out_0d = {}
    for dtag, tgt_rows, tgt_X in [("Q2L", l_rows, X_l_mask), ("L2Q", q_rows, X_q_mask)]:
        preds_r = [json.loads(l) for l in open(ROOT / f"runs/phase2/pred_{dtag}_rand_vs_unsteered.jsonl")]
        sc_un, sc_rd, by_seed = [], [], defaultdict(list)
        all_sc, all_idx = [], []
        un_items = []
        for p in preds_r:
            if p["split"] != "test":
                continue
            r = tgt_rows[p["idx"]]
            all_idx.append(p["idx"]); all_sc.append(p["score"])
            if r["arm"] == "unsteered":
                sc_un.append(p["score"])
                un_items.append((p["score"], r["prompt_id"]))
            else:
                sc_rd.append(p["score"])
                by_seed[r.get("rand_seed")].append((p["score"], r["prompt_id"]))
        seed_res = {}
        for rseed, items in sorted(by_seed.items()):
            sc = [s for s, _ in un_items] + [s for s, _ in items]
            yy = [0] * len(un_items) + [1] * len(items)
            pp = [pr for _, pr in un_items] + [pr for _, pr in items]
            seed_res[str(rseed)] = summarize_binary(sc, yy, pp, ks=[1, 5, 20], B=200)
            seed_res[str(rseed)]["mean_score"] = float(np.mean([s for s, _ in items]))

        sc_arr = np.array(all_sc)
        X_sub = tgt_X[all_idx]
        corrs = {}
        for j, fname in enumerate(FEAT_NAMES):
            xj = X_sub[:, j]
            if np.std(xj) > 1e-8:
                corrs[fname] = round(float(np.corrcoef(sc_arr, xj)[0, 1]), 4)
        top_corrs = sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        out_0d[dtag] = {
            "overall": out_0c[dtag]["rand_vs_unsteered"],
            "mean_score_unsteered": float(np.mean(sc_un)),
            "mean_score_rand": float(np.mean(sc_rd)),
            "delta_rand_minus_unsteered": float(np.mean(sc_rd) - np.mean(sc_un)),
            "per_seed": seed_res,
            "top_surface_corrs": top_corrs,
        }
    return out_0c, out_0d


def run_0e_kl(l_rows, q_rows):
    print("Running 0e: Full-test KL dose audit...", flush=True)

    def audit_model(rows, npz_prefix):
        per_e = {}
        all_steer_resp, all_steer_tok_sum, all_steer_tok_cnt = [], 0.0, 0
        all_un_resp, all_un_tok_sum, all_un_tok_cnt = [], 0.0, 0
        for e in EMOS:
            z = np.load(ROOT / f"{npz_prefix}_{e}.npz")
            r_idx, offs, kl = z["rows"], z["offsets"], z["kl"]
            st_resp, un_resp = [], []
            st_ts, st_tc, un_ts, un_tc = 0.0, 0, 0.0, 0
            for j, ri in enumerate(r_idx):
                r = rows[int(ri)]
                if split(r) != "test":
                    continue
                seg = kl[offs[j]:offs[j + 1]]
                if len(seg) == 0:
                    continue
                s, m = float(seg.sum()), float(seg.mean())
                if r["arm"] == "unsteered":
                    un_resp.append(m); un_ts += s; un_tc += len(seg)
                    all_un_resp.append(m); all_un_tok_sum += s; all_un_tok_cnt += len(seg)
                elif r["arm"] == "steer" and r.get("emotion") == e:
                    st_resp.append(m); st_ts += s; st_tc += len(seg)
                    all_steer_resp.append(m); all_steer_tok_sum += s; all_steer_tok_cnt += len(seg)
            both_resp = un_resp + st_resp
            per_e[e] = {
                "n_unsteered": len(un_resp),
                "n_steered": len(st_resp),
                "unsteered_tok_kl": un_ts / max(1, un_tc),
                "unsteered_resp_kl_mean": float(np.mean(un_resp)),
                "unsteered_resp_kl_sd": float(np.std(un_resp)),
                "steered_tok_kl": st_ts / max(1, st_tc),
                "steered_resp_kl_mean": float(np.mean(st_resp)),
                "steered_resp_kl_sd": float(np.std(st_resp)),
                "pooled_tok_kl": (un_ts + st_ts) / max(1, un_tc + st_tc),
                "pooled_resp_kl_mean": float(np.mean(both_resp)),
                "pooled_resp_kl_sd": float(np.std(both_resp)),
            }
        all_both = all_un_resp + all_steer_resp
        return {
            "per_emotion": per_e,
            "summary": {
                "unsteered_tok_kl": all_un_tok_sum / max(1, all_un_tok_cnt),
                "unsteered_resp_kl_mean": float(np.mean(all_un_resp)),
                "steered_tok_kl": all_steer_tok_sum / max(1, all_steer_tok_cnt),
                "steered_resp_kl_mean": float(np.mean(all_steer_resp)),
                "steered_resp_kl_sd": float(np.std(all_steer_resp)),
                "pooled_tok_kl": (all_un_tok_sum + all_steer_tok_sum) / max(1, all_un_tok_cnt + all_steer_tok_cnt),
                "pooled_resp_kl_mean": float(np.mean(all_both)),
                "pooled_resp_kl_sd": float(np.std(all_both)),
            },
        }

    llama = audit_model(l_rows, "runs/phase1/oracle")
    qwen = audit_model(q_rows, "runs/phase2/qwen_oracle")
    ratios = {
        "steered_tok_kl_ratio_Q_over_L": qwen["summary"]["steered_tok_kl"] / llama["summary"]["steered_tok_kl"],
        "unsteered_tok_kl_ratio_Q_over_L": qwen["summary"]["unsteered_tok_kl"] / llama["summary"]["unsteered_tok_kl"],
        "pooled_tok_kl_ratio_Q_over_L": qwen["summary"]["pooled_tok_kl"] / llama["summary"]["pooled_tok_kl"],
        "per_emotion_steered_tok_ratio": {
            e: qwen["per_emotion"][e]["steered_tok_kl"] / llama["per_emotion"][e]["steered_tok_kl"] for e in EMOS
        },
    }
    return {"llama_a0.5": llama, "qwen_a0.08": qwen, "ratios": ratios}


def main():
    t_start = time.time()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    print("Loading rollouts and extracting surface features...", flush=True)
    l_rows = [json.loads(l) for l in open(ROOT / "runs/phase1/rollouts.jsonl")]
    q_rows = [json.loads(l) for l in open(ROOT / "runs/phase2/qwen_rollouts.jsonl")]
    X_l_mask = extract_surface_features(l_rows, [masker(r["text"]) for r in l_rows])
    X_q_mask = extract_surface_features(q_rows, [masker(r["text"]) for r in q_rows])

    r0a = run_0a_phase3(masker)
    r0b = run_0b_surface(masker, l_rows, q_rows, X_l_mask, X_q_mask)
    r0c, r0d = run_0c_0d_phase2(l_rows, q_rows, X_l_mask, X_q_mask)
    r0e = run_0e_kl(l_rows, q_rows)

    res = {
        "0a_phase3_own_arms": r0a,
        "0b_surface_baseline": r0b,
        "0c_phase2_recomputed": r0c,
        "0d_rand_0401_diagnosis": r0d,
        "0e_kl_dose_audit": r0e,
    }
    out_dir = ROOT / "runs/paper"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0_results.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

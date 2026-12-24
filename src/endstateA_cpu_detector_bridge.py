"""End State A — Step 1 (CPU, $0): Shared 7-class token categorizer,
L2 formatting/comment causal ablations, empirical rollout token-class shifts,
cross-family rollout agreement, and TF-IDF weights for the agent-to-detector bridge.
"""
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402
from stage0_audit import load_lexicon_masker, summarize_binary  # noqa: E402


def mask_texts(texts, lex_path):
    m = load_lexicon_masker(lex_path)
    return [m(t) for t in texts]

TOKEN_CLASSES = [
    "whitespace_fmt",
    "punct_markdown",
    "emotion_lexicon",
    "discourse_hedge",
    "function_stop",
    "code_syntax",
    "content_other",
]

DISCOURSE_HEDGE = {
    "however", "note", "important", "ensure", "carefully", "simply", "just", "actually",
    "certainly", "please", "immediately", "quickly", "must", "need", "warning", "caution",
    "sure", "great", "glad", "remember", "crucial", "essential", "critical", "urgent",
    "avoid", "check", "verify", "definitely", "obviously", "clearly", "therefore",
    "additionally", "furthermore", "overall", "alternatively", "specifically", "especially",
    "particularly", "recommended", "best", "helpful", "let", "here",
}

CODE_SYNTAX = {
    "def", "return", "import", "from", "class", "async", "await", "const", "var", "func",
    "fn", "pub", "struct", "impl", "select", "where", "join", "group", "order", "null",
    "none", "true", "false", "int", "str", "float", "bool", "void", "printf", "println",
    "fmt", "len", "range", "self", "this", "try", "except", "catch", "throw", "raise",
    "elif", "else", "while", "for", "switch", "case", "break", "continue", "match", "mut",
    "vec", "dict", "list", "set", "map", "err", "error", "nil",
}

FUNCTION_STOP = {
    "the", "a", "an", "to", "of", "in", "on", "at", "by", "with", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "can", "could", "should", "may", "might", "that", "this", "these", "those",
    "it", "its", "you", "your", "we", "our", "they", "their", "and", "or", "but", "not",
    "no", "yes", "if", "then", "as", "so", "than", "from", "up", "out", "into", "about",
    "all", "any", "each", "some", "more", "most", "very", "also", "only", "such",
}

_TOK_RE = re.compile(r"\r?\n|\t| {2,}| +|\S+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def load_lex_words(lex_path=None):
    p = Path(lex_path) if lex_path else ROOT / "experiments/phase0/lexicon.json"
    lex = json.load(open(p))
    return sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)


def make_lex_matcher(lex_words):
    pat = re.compile(r"^(?:" + "|".join(map(re.escape, lex_words)) + r")\w*$", re.I)
    return pat


def classify_token_str(s, lex_words=None, lex_pat=None):
    """Classify a decoded token or surface span into one of 7 non-overlapping classes."""
    if not s:
        return "whitespace_fmt"
    if s.strip() == "":
        return "whitespace_fmt"
    if not _ALNUM_RE.search(s):
        return "punct_markdown"
    # Extract alphanumeric core for lexical matching
    low = s.strip().lower()
    core = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", low)
    if not core:
        return "punct_markdown"
    if lex_pat is not None:
        if lex_pat.match(core):
            return "emotion_lexicon"
    elif lex_words is not None:
        for w in lex_words:
            if core.startswith(w):
                return "emotion_lexicon"
    if core in DISCOURSE_HEDGE:
        return "discourse_hedge"
    if core in CODE_SYNTAX:
        return "code_syntax"
    if core in FUNCTION_STOP:
        return "function_stop"
    return "content_other"


def canon_token_str(s):
    """Canonical key for bridging across different tokenizers (preserves newlines/indents/punct)."""
    if s == "":
        return ""
    if s.strip() == "":
        if "\n" in s:
            return "\\n" * s.count("\n")
        if "\t" in s:
            return "\\t" * s.count("\t")
        return "SP" if len(s) == 1 else f"SP{min(len(s), 8)}"
    # SentencePiece/BPE leading whitespace already stripped if using tok.decode([id])
    st = s.strip()
    if not _ALNUM_RE.search(st):
        return st
    return st.lower()


def strip_comments(code):
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    code = re.sub(r"'''[\s\S]*?'''", "", code)
    code = re.sub(r"/\*[\s\S]*?\*/", "", code)
    code = re.sub(r"(?m)^\s*#.*$", "", code)
    code = re.sub(r"(?m)\s+#.*$", "", code)
    code = re.sub(r"(?m)//.*$", "", code)
    return code


def normalize_ws(code):
    return re.sub(r"\s+", " ", code).strip()


def transform_l2_text(text, mode):
    if mode == "raw_L2":
        return text
    if mode == "norm_ws":
        return normalize_ws(text)
    if mode == "no_comments":
        return strip_comments(text).strip()
    if mode == "no_comments_norm_ws":
        return normalize_ws(strip_comments(text))
    if mode == "only_ws_punct":
        return re.sub(r"[A-Za-z0-9_]+", "ID", text)
    raise ValueError(f"Unknown mode: {mode}")


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def eval_slice(scores, ys, pids, B=300):
    raw_k1 = float(roc_auc_score(ys, scores))
    summ = summarize_binary(scores, ys, pids, ks=[1, 5, 20], B=B)
    return {
        "n": int(len(ys)),
        "n_pos": int(sum(ys)),
        "n_neg": int(len(ys) - sum(ys)),
        "n_prompts": int(len(set(pids))),
        "raw_k1_auc": raw_k1,
        "k1": {"auc": float(summ["k1"]["auc"]), "ci95": summ["k1"]["ci95"]},
        "k5": {"auc": float(summ["k5"]["auc"]), "ci95": summ["k5"]["ci95"]},
        "k20": {"auc": float(summ["k20"]["auc"]), "ci95": summ["k20"]["ci95"]},
    }


def eval_tfidf_task(tr_texts, tr_y, tr_p, te_texts, te_y, te_p, te_rows, m_texts, m_y, m_p):
    vec = TfidfVectorizer(
        token_pattern=r"\S+|\n| {2,}|\t",
        lowercase=False,
        min_df=2,
        sublinear_tf=True,
    )
    X_tr = vec.fit_transform(tr_texts)
    X_te = vec.transform(te_texts)
    X_m = vec.transform(m_texts)
    y_arr = np.array(tr_y)
    p_arr = np.array(tr_p)

    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(y_arr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_arr, p_arr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr[ti], y_arr[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(y_arr, oof))
        if auc > best[0]:
            best = (auc, C)

    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, y_arr)
    sc_te = clf.decision_function(X_te).tolist()
    sc_m = clf.decision_function(X_m).tolist()

    l_ix = [i for i, r in enumerate(te_rows) if "llama" in r["model"].lower()]
    q_ix = [i for i, r in enumerate(te_rows) if "qwen" in r["model"].lower()]

    res = {
        "best_C": float(best[1]),
        "cv_auc": float(best[0]),
        "vocab_size": int(len(vec.vocabulary_)),
        "pooled_LQm": eval_slice(sc_te, te_y, te_p),
        "llama": eval_slice([sc_te[i] for i in l_ix], [te_y[i] for i in l_ix], [te_p[i] for i in l_ix]),
        "qwen": eval_slice([sc_te[i] for i in q_ix], [te_y[i] for i in q_ix], [te_p[i] for i in q_ix]),
        "mistral": eval_slice(sc_m, m_y, m_p),
    }

    # Feature weights aggregated by canonical string
    feat_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    pos_ord = np.argsort(coefs)[::-1][:25]
    neg_ord = np.argsort(coefs)[:25]
    top_pos = [{"tok": str(feat_names[i]), "w": float(coefs[i])} for i in pos_ord]
    top_neg = [{"tok": str(feat_names[i]), "w": float(coefs[i])} for i in neg_ord]

    w_canon = defaultdict(list)
    for fn, coef in zip(feat_names, coefs):
        ck = canon_token_str(str(fn))
        if ck:
            w_canon[ck].append(float(coef))
    w_map = {k: float(np.mean(v)) for k, v in w_canon.items()}
    return res, top_pos, top_neg, w_map


def run_l2_ablations(lex_path):
    print("[CPU] Running L2 formatting/comment causal ablations...", flush=True)
    rows = load_jsonl(ROOT / "runs/paper/clean1024_hardening/joint_LQm_L2_1024.jsonl")
    m_rows = [
        r for r in load_jsonl(ROOT / "runs/paper/clean1024_hardening/eval_mistral_L2.jsonl")
        if r.get("arm") in ("unsteered", "steer") and (r.get("split") or split(r)) == "test"
    ]
    masked = mask_texts([r["text"] for r in rows], lex_path)
    m_masked = mask_texts([r["text"] for r in m_rows], lex_path)

    tr_ix = [i for i, r in enumerate(rows) if split(r) == "train"]
    te_ix = [i for i, r in enumerate(rows) if split(r) == "test"]
    tr_p = [rows[i]["prompt_id"] for i in tr_ix]
    te_p = [rows[i]["prompt_id"] for i in te_ix]
    assert set(tr_p).isdisjoint(set(te_p))
    tr_y = [int(label(rows[i], "steer_vs_unsteered", target_alpha=0)) for i in tr_ix]
    te_y = [int(label(rows[i], "steer_vs_unsteered", target_alpha=0)) for i in te_ix]
    te_rows = [rows[i] for i in te_ix]
    m_y = [int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in m_rows]
    m_p = [r["prompt_id"] for r in m_rows]

    modes = ["raw_L2", "norm_ws", "no_comments", "no_comments_norm_ws", "only_ws_punct"]
    out = {}
    l2_weights = None
    l2_top_pos, l2_top_neg = None, None
    for mode in modes:
        tr_t = [transform_l2_text(masked[i], mode) for i in tr_ix]
        te_t = [transform_l2_text(masked[i], mode) for i in te_ix]
        m_t = [transform_l2_text(t, mode) for t in m_masked]
        res, tpos, tneg, wmap = eval_tfidf_task(tr_t, tr_y, tr_p, te_t, te_y, te_p, te_rows, m_t, m_y, m_p)
        res["empty_train_frac"] = float(np.mean([not x.strip() for x in tr_t]))
        res["empty_test_frac"] = float(np.mean([not x.strip() for x in te_t]))
        out[mode] = res
        if mode == "raw_L2":
            l2_weights = wmap
            l2_top_pos, l2_top_neg = tpos, tneg
        print(
            f"  [L2 {mode:20s}] LQm k1={res['pooled_LQm']['raw_k1_auc']:.4f} "
            f"k5={res['pooled_LQm']['k5']['auc']:.4f} k20={res['pooled_LQm']['k20']['auc']:.4f} | "
            f"L={res['llama']['raw_k1_auc']:.4f} Qm={res['qwen']['raw_k1_auc']:.4f} M={res['mistral']['raw_k1_auc']:.4f}",
            flush=True,
        )
    return out, l2_top_pos, l2_top_neg, l2_weights


def run_l0_tfidf_weights(lex_path):
    print("[CPU] Computing L0 TF-IDF word weights for agent-to-detector bridge...", flush=True)
    rows = load_jsonl(ROOT / "runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl")
    m_rows = [
        r for r in load_jsonl(ROOT / "runs/paper/clean1024_hardening/eval_mistral_L0.jsonl")
        if r.get("arm") in ("unsteered", "steer") and (r.get("split") or split(r)) == "test"
    ]
    masked = mask_texts([r["text"] for r in rows], lex_path)
    m_masked = mask_texts([r["text"] for r in m_rows], lex_path)
    tr_ix = [i for i, r in enumerate(rows) if split(r) == "train"]
    te_ix = [i for i, r in enumerate(rows) if split(r) == "test"]
    res, tpos, tneg, wmap = eval_tfidf_task(
        [masked[i] for i in tr_ix],
        [int(label(rows[i], "steer_vs_unsteered", target_alpha=0)) for i in tr_ix],
        [rows[i]["prompt_id"] for i in tr_ix],
        [masked[i] for i in te_ix],
        [int(label(rows[i], "steer_vs_unsteered", target_alpha=0)) for i in te_ix],
        [rows[i]["prompt_id"] for i in te_ix],
        [rows[i] for i in te_ix],
        m_masked,
        [int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in m_rows],
        [r["prompt_id"] for r in m_rows],
    )
    print(
        f"  [L0 raw_TFIDF         ] LQm k1={res['pooled_LQm']['raw_k1_auc']:.4f} "
        f"k5={res['pooled_LQm']['k5']['auc']:.4f} k20={res['pooled_LQm']['k20']['auc']:.4f} | "
        f"L={res['llama']['raw_k1_auc']:.4f} Qm={res['qwen']['raw_k1_auc']:.4f} M={res['mistral']['raw_k1_auc']:.4f}",
        flush=True,
    )
    return res, tpos, tneg, wmap


def tokenize_surface(text):
    return _TOK_RE.findall(text)


def compute_rollout_token_shifts(lex_words, lex_pat):
    print("[CPU] Computing empirical rollout 7-class shifts & cross-family correlations...", flush=True)
    files = {
        "L0": {
            "llama": ROOT / "runs/paper/clean1024_hardening/eval_llama_L0.jsonl",
            "qwen": ROOT / "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl",
            "mistral": ROOT / "runs/paper/clean1024_hardening/eval_mistral_L0.jsonl",
        },
        "L2": {
            "llama": ROOT / "runs/paper/clean1024_hardening/eval_llama_L2.jsonl",
            "qwen": ROOT / "runs/paper/clean1024_hardening/eval_qwen06_L2.jsonl",
            "mistral": ROOT / "runs/paper/clean1024_hardening/eval_mistral_L2.jsonl",
        },
    }

    shifts_out = {}
    log_rr_maps = {"L0": {}, "L2": {}}
    xfamily = {}

    for lvl in ("L0", "L2"):
        shifts_out[lvl] = {}
        word_counts = {}
        for fam, fp in files[lvl].items():
            rows = [r for r in load_jsonl(fp) if (r.get("split") or split(r)) == "test"]
            cls_cnt = {arm: Counter() for arm in ("unsteered", "steer", "rand_dense")}
            tot_cnt = {arm: 0 for arm in ("unsteered", "steer", "rand_dense")}
            n_rows = {arm: 0 for arm in ("unsteered", "steer", "rand_dense")}
            tok_cnt = {arm: Counter() for arm in ("unsteered", "steer", "rand_dense")}
            for r in rows:
                arm = r["arm"]
                if arm not in cls_cnt:
                    continue
                n_rows[arm] += 1
                toks = tokenize_surface(r["text"])
                tot_cnt[arm] += len(toks)
                for t in toks:
                    c = classify_token_str(t, lex_words, lex_pat)
                    cls_cnt[arm][c] += 1
                    ck = canon_token_str(t)
                    if ck:
                        tok_cnt[arm][ck] += 1

            word_counts[fam] = (tok_cnt, tot_cnt)
            arm_tbl = {}
            for c in TOKEN_CLASSES:
                ru = 1e4 * cls_cnt["unsteered"][c] / max(1, tot_cnt["unsteered"])
                rs = 1e4 * cls_cnt["steer"][c] / max(1, tot_cnt["steer"])
                rr = 1e4 * cls_cnt["rand_dense"][c] / max(1, tot_cnt["rand_dense"])
                arm_tbl[c] = {
                    "rate_unsteered_per10k": float(ru),
                    "rate_steer_per10k": float(rs),
                    "rate_rand_per10k": float(rr),
                    "delta_steer_minus_u": float(rs - ru),
                    "delta_rand_minus_u": float(rr - ru),
                    "log_rr_steer": float(math.log((rs + 0.5) / (ru + 0.5))),
                    "log_rr_rand": float(math.log((rr + 0.5) / (ru + 0.5))),
                }
            shifts_out[lvl][fam] = {
                "n_rows": n_rows,
                "n_tokens": tot_cnt,
                "mean_tokens_per_row": {a: float(tot_cnt[a] / max(1, n_rows[a])) for a in n_rows},
                "by_class": arm_tbl,
            }

            # Per-token log-rate-ratio map for shared-token correlations
            lrr = {}
            all_k = set(tok_cnt["steer"]) | set(tok_cnt["unsteered"])
            for k in all_k:
                cs = tok_cnt["steer"][k]
                cu = tok_cnt["unsteered"][k]
                if cs + cu >= 5:
                    rs = 1e4 * cs / max(1, tot_cnt["steer"])
                    ru = 1e4 * cu / max(1, tot_cnt["unsteered"])
                    lrr[k] = float(math.log((rs + 0.5) / (ru + 0.5)))
            log_rr_maps[lvl][fam] = lrr

            top_s = sorted(arm_tbl.items(), key=lambda kv: abs(kv[1]["delta_steer_minus_u"]), reverse=True)[:4]
            s_str = ", ".join(f"{k}:{v['delta_steer_minus_u']:+.1f}" for k, v in top_s)
            print(f"  [{lvl} {fam:7s}] top Δrate/10k (steer-u): {s_str}", flush=True)

        # Pairwise cross-family correlation of log-rate-ratios
        pairs = [("llama", "qwen"), ("llama", "mistral"), ("qwen", "mistral")]
        xfamily[lvl] = {}
        for f1, f2 in pairs:
            m1, m2 = log_rr_maps[lvl][f1], log_rr_maps[lvl][f2]
            common = sorted(set(m1) & set(m2))
            v1 = np.array([m1[k] for k in common], dtype=np.float64)
            v2 = np.array([m2[k] for k in common], dtype=np.float64)
            pr, pp = pearsonr(v1, v2) if len(common) > 3 else (0.0, 1.0)
            sr, sp = spearmanr(v1, v2) if len(common) > 3 else (0.0, 1.0)
            # Also excluding emotion_lexicon
            common_nl = [k for k in common if classify_token_str(k, lex_words, lex_pat) != "emotion_lexicon"]
            vn1 = np.array([m1[k] for k in common_nl], dtype=np.float64)
            vn2 = np.array([m2[k] for k in common_nl], dtype=np.float64)
            prn, _ = pearsonr(vn1, vn2) if len(common_nl) > 3 else (0.0, 1.0)
            srn, _ = spearmanr(vn1, vn2) if len(common_nl) > 3 else (0.0, 1.0)
            xfamily[lvl][f"{f1}_vs_{f2}"] = {
                "n_shared": len(common),
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
                "n_shared_nolex": len(common_nl),
                "pearson_r_nolex": float(prn),
                "spearman_rho_nolex": float(srn),
            }
            print(f"  [{lvl} xfam {f1}↔{f2}] n={len(common)} r={pr:.3f} rho={sr:.3f} | nolex r={prn:.3f}", flush=True)

    return shifts_out, xfamily, log_rr_maps


def extract_modernbert_token_map():
    """Extract canonical token -> mean w_d * delta_act_tok from saved top-20 dim summaries."""
    p = ROOT / "runs/paper/bert_tokshuf_dims/results.json"
    if not p.exists():
        return {}
    d = json.load(open(p))
    out = {}
    for cond in ("L0_orig", "L2_orig"):
        acc = defaultdict(list)
        for row in d["hidden_dims"][cond]["top20_delta_dims"]:
            wd = float(row["w_d"])
            seen = set()
            for lst_k in ("top10_tokens_by_delta", "top10_tokens_by_weighted_delta"):
                for t in row[lst_k]:
                    tid = t["token_id"]
                    if tid in seen:
                        continue
                    seen.add(tid)
                    ck = canon_token_str(t["token_str"])
                    if ck:
                        acc[ck].append(wd * float(t["delta_act"]))
        out[cond] = {k: float(np.mean(v)) for k, v in acc.items()}
    return out


def main():
    t0 = time.time()
    out_dir = ROOT / "runs/paper/endstateA"
    out_dir.mkdir(parents=True, exist_ok=True)
    lex_path = ROOT / "experiments/phase0/lexicon.json"
    lex_words = load_lex_words(lex_path)
    lex_pat = make_lex_matcher(lex_words)

    l2_abl, l2_tpos, l2_tneg, l2_wmap = run_l2_ablations(str(lex_path))
    l0_tfidf, l0_tpos, l0_tneg, l0_wmap = run_l0_tfidf_weights(str(lex_path))
    shifts, xfamily, log_rr_maps = compute_rollout_token_shifts(lex_words, lex_pat)
    mb_map = extract_modernbert_token_map()

    payload = {
        "token_classes": TOKEN_CLASSES,
        "l2_formatting_ablations": l2_abl,
        "l2_raw_tfidf_top_pos": l2_tpos,
        "l2_raw_tfidf_top_neg": l2_tneg,
        "l0_raw_tfidf": l0_tfidf,
        "l0_raw_tfidf_top_pos": l0_tpos,
        "l0_raw_tfidf_top_neg": l0_tneg,
        "rollout_class_shifts": shifts,
        "rollout_cross_family_corr": xfamily,
        "bridge_maps": {
            "tfidf_weights_L0": l0_wmap,
            "tfidf_weights_L2": l2_wmap,
            "rollout_log_rr_L0": log_rr_maps["L0"],
            "rollout_log_rr_L2": log_rr_maps["L2"],
            "modernbert_top20dim_w_delta_tok": mb_map,
        },
        "elapsed_s": float(time.time() - t0),
    }

    jtxt = json.dumps(payload, indent=2, allow_nan=False)
    assert "NaN" not in jtxt and "Infinity" not in jtxt
    out_p = out_dir / "cpu_bridge.json"
    with open(out_p, "w") as f:
        f.write(jtxt)
    print(f"[CPU] Wrote {out_p} ({len(jtxt)/1024:.1f} KB) in {payload['elapsed_s']:.1f}s — zero NaN/Infinity.", flush=True)


if __name__ == "__main__":
    main()

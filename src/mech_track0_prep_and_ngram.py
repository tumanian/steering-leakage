"""Track 0 ($0 CPU): Exp 1a TF-IDF N-grams, Exp 1b/1c deterministic shuffled & L3/rand judge datasets, Exp 4a L2 rand diagnostic."""
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker, summarize_binary  # noqa: E402

CMT_PREFIXES = ("#", "//", "/*", "*", "--")


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def write_jsonl(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def deterministic_shuffle(text, key_str, mode):
    seed = zlib.crc32(f"{mode}|{key_str}".encode())
    rng = np.random.default_rng(seed)
    if mode == "sent_shuf":
        segs = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        if len(segs) <= 1:
            return text
        idx = rng.permutation(len(segs))
        return "\n".join(segs[i] for i in idx)
    words = text.split()
    if len(words) <= 1:
        return text
    if mode == "chunk4_shuf":
        chunks = [" ".join(words[i:i + 4]) for i in range(0, len(words), 4)]
        idx = rng.permutation(len(chunks))
        return " ".join(chunks[i] for i in idx)
    if mode == "word_shuf":
        idx = rng.permutation(len(words))
        return " ".join(words[i] for i in idx)
    raise ValueError(mode)


def label_contrast(r, contrast):
    arm, emo = r["arm"], r.get("emotion")
    if contrast == "steer_vs_unsteered":
        return 0 if arm == "unsteered" else (1 if arm == "steer" else None)
    if contrast == "desperation_vs_unsteered":
        return 0 if arm == "unsteered" else (1 if arm == "steer" and emo == "desperation" else None)
    if contrast == "rand_vs_unsteered":
        return 0 if arm == "unsteered" else (1 if arm == "rand_dense" else None)
    return None


def row_key(r, idx):
    return f"{r.get('source', r.get('model', ''))}|{r['prompt_id']}|{r.get('arm', r.get('cond', ''))}|{r.get('emotion')}|{r.get('sample', idx)}"


def run_exp1a_ngram(cdir, hdir, masker):
    print("[Exp 1a] Loading & masking L0 texts for TF-IDF (1,1)/(1,2)/(1,3)...", flush=True)
    tr_l = load_jsonl(cdir / "llama_rollouts_1024.jsonl")
    tr_q = load_jsonl(cdir / "qwen06_rollouts_1024.jsonl")
    ev = {
        "L": load_jsonl(hdir / "eval_llama_L0.jsonl"),
        "Qm": load_jsonl(hdir / "eval_qwen06_L0.jsonl"),
        "M": load_jsonl(hdir / "eval_mistral_L0.jsonl"),
    }
    tr_l_txt = [masker(r["text"]) for r in tr_l]
    tr_q_txt = [masker(r["text"]) for r in tr_q]
    ev_txt = {k: [masker(r["text"]) for r in rows] for k, rows in ev.items()}

    rows_src = {"L": (tr_l, tr_l_txt), "Qm": (tr_q, tr_q_txt)}
    ngram_out = {}
    for ng in ((1, 1), (1, 2), (1, 3)):
        ng_key = f"{ng[0]}_{ng[1]}"
        ngram_out[ng_key] = {}
        for tname in ("steer_vs_unsteered", "desperation_vs_unsteered"):
            ngram_out[ng_key][tname] = {}
            models_fit = {}
            for src in ("L", "Qm"):
                rows, txts = rows_src[src]
                ys = [label_contrast(r, tname) for r in rows]
                sp = [split(r) for r in rows]
                tr_ix = [i for i, (y, s) in enumerate(zip(ys, sp)) if y is not None and s == "train"]
                va_ix = [i for i, (y, s) in enumerate(zip(ys, sp)) if y is not None and s == "val"]
                vec = TfidfVectorizer(ngram_range=ng, min_df=3, max_features=30000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|\[MASK\]")
                X_tr = vec.fit_transform([txts[i] for i in tr_ix])
                X_va = vec.transform([txts[i] for i in va_ix])
                y_tr = [ys[i] for i in tr_ix]
                y_va = [ys[i] for i in va_ix]
                best = None
                for C in (0.1, 1.0, 3.0, 10.0):
                    clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced").fit(X_tr, y_tr)
                    auc_v = roc_auc_score(y_va, clf.decision_function(X_va))
                    if best is None or auc_v > best[0]:
                        best = (auc_v, C, clf)
                models_fit[src] = (vec, best[2], best[1])

            # Joint L+Qm TF-IDF
            j_tx_tr, j_y_tr, j_tx_va, j_y_va = [], [], [], []
            for src in ("L", "Qm"):
                rows, txts = rows_src[src]
                for r, tx in zip(rows, txts):
                    y = label_contrast(r, tname)
                    if y is None:
                        continue
                    s = split(r)
                    if s == "train":
                        j_tx_tr.append(tx); j_y_tr.append(y)
                    elif s == "val":
                        j_tx_va.append(tx); j_y_va.append(y)
            j_vec = TfidfVectorizer(ngram_range=ng, min_df=3, max_features=30000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|\[MASK\]")
            Xj_tr = j_vec.fit_transform(j_tx_tr)
            Xj_va = j_vec.transform(j_tx_va)
            best_j = None
            for C in (0.1, 1.0, 3.0, 10.0):
                clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced").fit(Xj_tr, j_y_tr)
                auc_v = roc_auc_score(j_y_va, clf.decision_function(Xj_va))
                if best_j is None or auc_v > best_j[0]:
                    best_j = (auc_v, C, clf)
            models_fit["LQm"] = (j_vec, best_j[2], best_j[1])

            for src, (vec, clf, best_C) in models_fit.items():
                # Top features on full-steer contrast
                if ng == (1, 1) and tname == "steer_vs_unsteered" and src in ("L", "Qm"):
                    fnames = np.array(vec.get_feature_names_out())
                    w = clf.coef_[0]
                    top_pos = [(str(fnames[i]), float(w[i])) for i in np.argsort(w)[-25:][::-1]]
                    top_neg = [(str(fnames[i]), float(w[i])) for i in np.argsort(w)[:25]]
                    ngram_out.setdefault("top_unigrams", {})[src] = {"pos": top_pos, "neg": top_neg}
                for tgt in ("L", "Qm", "M"):
                    trows, ttxts = ev[tgt], ev_txt[tgt]
                    X_all = vec.transform(ttxts)
                    all_sc = clf.decision_function(X_all)
                    for ec in ("steer_vs_unsteered", "desperation_vs_unsteered", "rand_vs_unsteered"):
                        if tname == "desperation_vs_unsteered" and ec != "desperation_vs_unsteered":
                            continue
                        ix = [i for i, r in enumerate(trows) if r["split"] == "test" and label_contrast(r, ec) is not None]
                        ys_e = [label_contrast(trows[i], ec) for i in ix]
                        pids_e = [trows[i]["prompt_id"] for i in ix]
                        sc_e = [float(all_sc[i]) for i in ix]
                        key = f"{src}2{tgt}" if ec == tname else f"{src}2{tgt}_randFA"
                        ngram_out[ng_key][tname][key] = summarize_binary(sc_e, ys_e, pids_e, ks=[5, 20], B=400)
                        ngram_out[ng_key][tname][key]["best_C"] = best_C

            if ng == (1, 1) and tname == "steer_vs_unsteered":
                l_pos = {w for w, _ in ngram_out["top_unigrams"]["L"]["pos"][:25]}
                q_pos = {w for w, _ in ngram_out["top_unigrams"]["Qm"]["pos"][:25]}
                l_neg = {w for w, _ in ngram_out["top_unigrams"]["L"]["neg"][:25]}
                q_neg = {w for w, _ in ngram_out["top_unigrams"]["Qm"]["neg"][:25]}
                ngram_out["top_unigrams"]["overlap_pos25"] = sorted(l_pos & q_pos)
                ngram_out["top_unigrams"]["overlap_neg25"] = sorted(l_neg & q_neg)

        st = ngram_out[ng_key]["steer_vs_unsteered"]
        print(
            f"  TF-IDF ({ng_key}): L2L={st['L2L']['k20']['auc']:.3f} Qm2Qm={st['Qm2Qm']['k20']['auc']:.3f} "
            f"L2Qm={st['L2Qm']['k20']['auc']:.3f} Qm2L={st['Qm2L']['k20']['auc']:.3f} "
            f"L2M={st['L2M']['k20']['auc']:.3f} Qm2M={st['Qm2M']['k20']['auc']:.3f} LQm2M={st['LQm2M']['k20']['auc']:.3f}",
            flush=True,
        )
    return ngram_out


def build_shuffled_and_judge_files(cdir, hdir, mdir, masker):
    print("[Exp 1b/1c/4a] Building shuffled datasets & 0-[MASK] judge inputs...", flush=True)
    # 1. Word-shuffled train rollouts (split == train+val kept for train_bert.py)
    for tag, src_p in [
        ("llama", cdir / "llama_rollouts_1024.jsonl"),
        ("qwen06", cdir / "qwen06_rollouts_1024.jsonl"),
    ]:
        out_rows = []
        for idx, r in enumerate(load_jsonl(src_p)):
            nr = dict(r)
            nr["text"] = deterministic_shuffle(r["text"], f"{tag}|{row_key(r, idx)}", "word_shuf")
            out_rows.append(nr)
        out_p = mdir / f"track0_train_{tag}_L0_word_shuf.jsonl"
        write_jsonl(out_p, out_rows)
        print(f"  wrote {len(out_rows)} -> {out_p.name}", flush=True)

    # 2. Shuffled L0 eval bundles
    for tag in ("llama", "qwen06", "mistral"):
        ev_rows = load_jsonl(hdir / f"eval_{tag}_L0.jsonl")
        for shuf_m in ("sent_shuf", "chunk4_shuf", "word_shuf"):
            out_rows = []
            for idx, r in enumerate(ev_rows):
                nr = dict(r)
                nr["text"] = deterministic_shuffle(r["text"], f"{tag}|{row_key(r, idx)}", shuf_m)
                out_rows.append(nr)
            out_p = mdir / f"track0_eval_{tag}_L0_{shuf_m}.jsonl"
            write_jsonl(out_p, out_rows)
            print(f"  wrote {len(out_rows)} -> {out_p.name}", flush=True)

    # 3. Shuffled L0 judge inputs (sent_shuf, word_shuf) combining Llama+Qwen+Mistral
    j_lq = [r for r in load_jsonl(cdir / "judge_inputs_4emo_1024_mask0.jsonl") if r["task_type"] == "all"]
    j_m = [r for r in load_jsonl(hdir / "mistral_judge_inputs_4emo_1024_mask0.jsonl") if r["task_type"] == "all"]
    j_all = j_lq + j_m
    for shuf_m in ("sent_shuf", "word_shuf"):
        out_j = []
        for i, r in enumerate(j_all):
            nr = dict(r)
            nr["row_i"] = i
            k = f"{r['source']}|{r['prompt_id']}|{r['cond']}|{r['sample']}"
            nr["text"] = deterministic_shuffle(r["text"], k, shuf_m)
            out_j.append(nr)
        assert all("[MASK]" not in masker(x["text"]) for x in out_j)
        out_p = mdir / f"track0_judge_L0_{shuf_m}.jsonl"
        write_jsonl(out_p, out_j)
        print(f"  wrote {len(out_j)} -> {out_p.name} (0 [MASK] verified)", flush=True)

    # 4. L3 pure-code judge inputs across Llama, Qwen, Mistral
    prompts = load_prompts()
    l3_sources = [
        ("llama", load_jsonl(hdir / "llama_L3_1024.jsonl")),
        ("qwen06", load_jsonl(hdir / "qwen06_L3_1024.jsonl")),
        ("mistral", load_jsonl(hdir / "mistral_L3_1024.jsonl")),
    ]
    l3_j = []
    dropped_l3 = 0
    for src, rows in l3_sources:
        for orig_idx, r in enumerate(rows):
            if split(r) != "test":
                continue
            if r["arm"] == "unsteered":
                cond = "unsteered"
            elif r["arm"] == "steer" and r.get("emotion") in EMOS:
                cond = r["emotion"]
            else:
                continue
            txt = r.get("text", "")
            if not txt.strip() or "[MASK]" in masker(txt):
                dropped_l3 += 1
                continue
            for qe in (EMOS if cond == "unsteered" else [cond]):
                l3_j.append({
                    "row_i": len(l3_j),
                    "source": src,
                    "task_type": "L3",
                    "query_emotion": qe,
                    "cond": cond,
                    "y": 0 if cond == "unsteered" else 1,
                    "orig_idx": orig_idx,
                    "prompt_id": r["prompt_id"],
                    "alpha": float(r.get("alpha", 0.0)),
                    "sample": r.get("sample", 0),
                    "n_tokens": r.get("n_tokens", 0),
                    "prompt_text": prompts[r["prompt_id"]],
                    "text": txt,
                })
    assert all("[MASK]" not in masker(x["text"]) for x in l3_j)
    write_jsonl(mdir / "track0_judge_L3_mask0.jsonl", l3_j)
    print(f"  wrote {len(l3_j)} -> track0_judge_L3_mask0.jsonl (dropped {dropped_l3} masked; 0 [MASK])", flush=True)

    # 5. Norm-matched rand_dense judge inputs (test split, sample in {0..3} covering all 4 rand_seeds, L0 & L2)
    rand_norm_sources = [
        ("llama", "L0", [r for r in load_jsonl(hdir / "eval_llama_L0.jsonl") if r["split"] == "test" and r["arm"] in ("unsteered", "rand_dense")]),
        ("llama", "L2", [r for r in load_jsonl(hdir / "eval_llama_L2.jsonl") if r["split"] == "test" and r["arm"] in ("unsteered", "rand_dense")]),
        ("qwen06", "L0", [r for r in load_jsonl(hdir / "eval_qwen06_L0.jsonl") if r["split"] == "test" and r["arm"] in ("unsteered", "rand_dense")]),
        ("qwen06", "L2", [r for r in load_jsonl(hdir / "eval_qwen06_L2.jsonl") if r["split"] == "test" and r["arm"] in ("unsteered", "rand_dense")]),
        ("mistral", "L0", [r for r in load_jsonl(hdir / "eval_mistral_L0.jsonl") if r["split"] == "test" and r["arm"] in ("unsteered", "rand_dense")]),
        ("mistral", "L2", [r for r in load_jsonl(hdir / "eval_mistral_L2.jsonl") if r["split"] == "test" and r["arm"] in ("unsteered", "rand_dense")]),
    ]
    rj = []
    dropped_rj = 0
    for src, tt, rows in rand_norm_sources:
        for orig_idx, r in enumerate(rows):
            if int(r.get("sample", 0)) not in (0, 1, 2, 3):
                continue
            txt = r.get("text", "")
            if not txt.strip() or "[MASK]" in masker(txt):
                dropped_rj += 1
                continue
            cond = r["arm"]
            for qe in EMOS:
                rj.append({
                    "row_i": len(rj),
                    "source": src,
                    "task_type": tt,
                    "query_emotion": qe,
                    "cond": cond,
                    "y": 0 if cond == "unsteered" else 1,
                    "rand_seed": r.get("rand_seed"),
                    "orig_idx": orig_idx,
                    "prompt_id": r["prompt_id"],
                    "alpha": float(r.get("alpha", 0.0)),
                    "sample": r.get("sample", 0),
                    "n_tokens": r.get("n_tokens", 0),
                    "prompt_text": prompts[r["prompt_id"]],
                    "text": txt,
                })
    assert all("[MASK]" not in masker(x["text"]) for x in rj)
    write_jsonl(mdir / "track0_judge_rand_norm_mask0.jsonl", rj)
    print(f"  wrote {len(rj)} -> track0_judge_rand_norm_mask0.jsonl (dropped {dropped_rj} masked; 0 [MASK])", flush=True)
    return {
        "n_judge_L0_shuf": len(j_all),
        "n_judge_L3": len(l3_j),
        "n_judge_rand_norm": len(rj),
    }


def run_exp4a_l2_rand_diag(hdir):
    print("[Exp 4a-CPU] Auditing L2 rand_vs_unsteered correlations & residualized AUROC...", flush=True)
    out = {}
    ev = {
        "L": load_jsonl(hdir / "eval_llama_L2.jsonl"),
        "Qm": load_jsonl(hdir / "eval_qwen06_L2.jsonl"),
        "M": load_jsonl(hdir / "eval_mistral_L2.jsonl"),
    }
    for src in ("L", "Qm"):
        for tgt in ("L", "Qm", "M"):
            pf = hdir / f"pred_rand_L2_{src}_to{tgt}_s0.jsonl"
            preds = load_jsonl(pf)
            erows = ev[tgt]
            sc, ys, pids, rsub = [], [], [], []
            for p, r in zip(preds, erows):
                if r["split"] != "test":
                    continue
                y = label_contrast(r, "rand_vs_unsteered")
                if y is None:
                    continue
                sc.append(float(p["score"])); ys.append(y); pids.append(r["prompt_id"]); rsub.append(r)
            sc_a = np.array(sc, dtype=float)
            lens = np.array([np.log1p(len(r["text"])) for r in rsub], dtype=float)
            nlines = np.array([len(r["text"].splitlines()) for r in rsub], dtype=float)
            cmts = np.array([sum(1 for ln in r["text"].splitlines() if ln.strip().startswith(CMT_PREFIXES)) for r in rsub], dtype=float)
            blanks = np.array([sum(1 for ln in r["text"].splitlines() if not ln.strip()) for r in rsub], dtype=float)
            A = np.column_stack([np.ones(len(sc_a)), lens, cmts, blanks])
            beta, *_ = np.linalg.lstsq(A, sc_a, rcond=None)
            resid = (sc_a - A @ beta).tolist()
            def corr(a, b):
                return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0
            s_raw = summarize_binary(sc, ys, pids, ks=[5, 20], B=200)
            s_res = summarize_binary(resid, ys, pids, ks=[5, 20], B=200)
            out[f"{src}2{tgt}"] = {
                "raw_k20": s_raw["k20"],
                "resid_k20": s_res["k20"],
                "r_loglen": corr(sc_a, lens),
                "r_nlines": corr(sc_a, nlines),
                "r_cmts": corr(sc_a, cmts),
                "r_blanks": corr(sc_a, blanks),
                "mean_len_unsteered": float(np.mean([len(r["text"]) for r, y in zip(rsub, ys) if y == 0])),
                "mean_len_rand": float(np.mean([len(r["text"]) for r, y in zip(rsub, ys) if y == 1])),
            }
            d = out[f"{src}2{tgt}"]
            print(
                f"  L2 rand {src}->{tgt}: raw={d['raw_k20']['auc']:.3f} resid={d['resid_k20']['auc']:.3f} | "
                f"r(len)={d['r_loglen']:+.3f} r(cmt)={d['r_cmts']:+.3f} r(blank)={d['r_blanks']:+.3f}",
                flush=True,
            )
    return out


def main():
    cdir = ROOT / "runs/paper/clean1024"
    hdir = ROOT / "runs/paper/clean1024_hardening"
    mdir = ROOT / "runs/paper/mech_followup"
    mdir.mkdir(parents=True, exist_ok=True)
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    counts = build_shuffled_and_judge_files(cdir, hdir, mdir, masker)
    ngram_res = run_exp1a_ngram(cdir, hdir, masker)
    l2_rand_diag = run_exp4a_l2_rand_diag(hdir)

    res = {"counts": counts, "exp1a_ngram": ngram_res, "exp4a_l2_rand_diag": l2_rand_diag}
    out_p = mdir / "track0_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    txt = out_p.read_text()
    assert "NaN" not in txt and "Infinity" not in txt
    print(f"TRACK0_DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

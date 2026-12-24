#!/usr/bin/env python3
"""Prepare T_mix (emotion vs 50% unsteered + 50% Track C KL-adjusted random) L2 dataset,
tokenize with ModernBERT tokenizer, audit KL & extraction failures, and run local CPU models
(unigram TF-IDF intact & shuffled + 16-feature length/format control) across all 8 rotations.
"""
import csv
import gzip
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import subprocess
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOCALDEPS = Path("/Users/tumanian/Documents/Codex/2026-12-23/independent-scientific-audit-activation-steering-leakage/work/localdeps")
ARM_PYTHON = "/opt/homebrew/bin/python3"

REPO = Path("/Users/tumanian/steering_leakage")
OUT = REPO / "runs/paper/emotion_vs_mixed_control"
P = REPO / "runs/paper"
C = P / "clean1024"
H = P / "clean1024_hardening"
MC = P / "mech_followup"
TOK_PATH = Path("/Users/tumanian/Documents/Codex/2026-12-23/independent-scientific-audit-activation-steering-leakage/work/tokenizer/tokenizer.json")

EMOS = ["afraid", "calm", "desperation", "happy"]
TAGS = {"Llama": "llama", "Qwen": "qwen06"}
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
TOKEN_PATTERN = r"\S+|\n| {2,}|\t"


def read_json(p: Path):
    return json.loads(p.read_text())


def read_jsonl(p: Path):
    return [json.loads(line) for line in p.open() if line.strip()]


def cond(r):
    return r["emotion"] if r["arm"] == "steer" else r["arm"]


def rkey(r):
    return (r["prompt_id"], cond(r), r["sample"])


def surface16(t: str):
    """Exact 16 length & formatting features from Codex audit controls.py."""
    lines = t.splitlines()
    return [
        float(np.log1p(len(t))),
        float(len(lines)),
        float(len(t) / max(1, len(lines))),
        float(sum(not x.strip() for x in lines)),
        float(sum(x.strip().startswith(("#", "//", "/*", "*", "--")) for x in lines)),
        float(sum(x.startswith("    ") for x in lines)),
        float(sum(c.isupper() for c in t)),
        float(sum(c.isdigit() for c in t)),
        float(sum(not c.isalnum() and not c.isspace() for c in t)),
        float(t.count("!")),
        float(t.count("?")),
        float(t.count(":")),
        float(t.count("\t")),
        float(t.count('"')),
        float(t.count("'")),
        float(t.count(" ")),
    ]


SURFACE_NAMES = [
    "log1p_chars",
    "n_lines",
    "chars_per_line",
    "n_blank_lines",
    "n_comment_lines",
    "n_indent4_lines",
    "n_upper",
    "n_digit",
    "n_punct",
    "n_excl",
    "n_quest",
    "n_colon",
    "n_tab",
    "n_dquote",
    "n_squote",
    "n_space",
]


def main():
    t0 = time.time()
    for sub in ("scripts", "raw_predictions/modernbert", "checkpoints", "tables"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    split_map = read_json(REPO / "experiments/phase1/prompt_splits.json")
    canon = set(read_json(REPO / "experiments/paper/onion_code_pids.json")["prompts"])
    lex = read_json(REPO / "experiments/phase0/lexicon.json")
    lex_words = sorted(set(sum(lex.values(), [])), key=len, reverse=True)
    lex_pat = re.compile(r"\b(?:" + "|".join(map(re.escape, lex_words)) + r")\w*\b", re.I)

    # 1. Load datasets + audit KL and differential extraction failures
    data_map = {}
    pids_by_fam = {}
    kl_audit = []
    extract_audit = []

    for fam, tag in TAGS.items():
        l0_main = read_jsonl(C / f"{tag}_rollouts_1024.jsonl")
        l2_main = read_jsonl(C / f"{tag}_L2_1024.jsonl")
        l0_klr = read_jsonl(MC / f"trackC_{tag}_klrand_1024.jsonl")
        l2_klr = read_jsonl(MC / f"trackC_{tag}_klrand_L2_1024.jsonl")

        # Keep non-rand_dense from clean1024 L2 + Track C klrand L2
        d = {}
        for x in l2_main:
            if x["arm"] == "rand_dense":
                continue
            assert "[MASK]" not in x["text"], f"Unexpected [MASK] in {fam} main"
            x = dict(x)
            x["masked"], x["mc"] = lex_pat.subn("[MASK]", x["text"])
            x["sp"] = split_map[x["prompt_id"]]
            x["neg_type"] = "emo" if x["arm"] == "steer" else "unst"
            k = rkey(x)
            assert k not in d
            d[k] = x

        for x in l2_klr:
            assert x["arm"] == "rand_dense"
            assert "[MASK]" not in x["text"], f"Unexpected [MASK] in {fam} klrand"
            x = dict(x)
            x["masked"], x["mc"] = lex_pat.subn("[MASK]", x["text"])
            x["sp"] = split_map[x["prompt_id"]]
            x["neg_type"] = "rand"
            k = rkey(x)
            assert k not in d
            d[k] = x

        data_map[fam] = d
        pids_by_fam[fam] = sorted(set(k[0] for k in d))

        # Audit KL values
        for typ in ("steer", "norm", "klrand"):
            fp = (H / f"kl_audit_{tag}_1024.json") if typ == "steer" else (MC / f"trackC_kl_{typ}_{tag}.json")
            r = read_json(fp)
            vals = r["per_emotion"] if typ == "steer" else r["per_seed"]
            tok_kl = sum(x["sum_kl"] for x in vals.values()) / sum(x["n_tokens"] for x in vals.values())
            kl_audit.append({
                "family": fam,
                "type": typ,
                "alpha": float(r["alpha"]),
                "tok_kl": float(tok_kl),
                "n_rows": int(sum(x["n_rows"] for x in vals.values())),
                "total_tokens": int(sum(x["n_tokens"] for x in vals.values())),
                "directions": ",".join(vals.keys()),
            })

        # Differential L0 -> L2 closed-fence extraction failure audit (canonical coding prompts)
        l0_canon_by_arm = {
            "emo": [r for r in l0_main if r["prompt_id"] in canon and r["arm"] == "steer"],
            "unst": [r for r in l0_main if r["prompt_id"] in canon and r["arm"] == "unsteered"],
            "klrand": [r for r in l0_klr if r["prompt_id"] in canon],
        }
        l2_by_arm = {
            "emo": [r for r in l2_main if r["arm"] == "steer"],
            "unst": [r for r in l2_main if r["arm"] == "unsteered"],
            "klrand": l2_klr,
        }
        for arm_name in ("emo", "unst", "klrand"):
            for sp in ("all", "train", "val", "test"):
                a0 = [r for r in l0_canon_by_arm[arm_name] if sp == "all" or split_map[r["prompt_id"]] == sp]
                a2 = [r for r in l2_by_arm[arm_name] if sp == "all" or split_map[r["prompt_id"]] == sp]
                n0, n2 = len(a0), len(a2)
                extract_audit.append({
                    "family": fam,
                    "arm": arm_name,
                    "split": sp,
                    "l0_canon_n": n0,
                    "l2_closed_n": n2,
                    "fail_n": n0 - n2,
                    "fail_rate": float((n0 - n2) / max(1, n0)),
                })

    # Verify strict prompt-level split separation
    for fam in ("Llama", "Qwen"):
        tr_p = {u for u in pids_by_fam[fam] if split_map[u] == "train"}
        va_p = {u for u in pids_by_fam[fam] if split_map[u] == "val"}
        te_p = {u for u in pids_by_fam[fam] if split_map[u] == "test"}
        assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p)

    # 2. Build 8 balanced sample rotations matching Codex balance.py
    textdata = {"Llama": [], "Qwen": []}
    rotation_audit = []
    unique_texts = {}
    items_gpu = {"Llama": [], "Qwen": []}
    meta_test = {"Llama": [], "Qwen": []}  # aligned metadata per (fam, j)

    for fam in ("Llama", "Qwen"):
        d = data_map[fam]
        all_pids = pids_by_fam[fam]
        for j in range(8):
            rot_rows = {}
            rot_items = {}
            for sp in ("train", "val", "test"):
                sp_all = [u for u in all_pids if split_map[u] == sp]
                kept, dropped = [], []
                rlist = []
                glist = []
                for u in sp_all:
                    g_emo = [(u, v, j) for v in EMOS]
                    g_unst = [(u, "unsteered", s) for s in range(4)]
                    g_rand = [(u, "rand_dense", s) for s in range(4)]
                    if not all(k in d for k in g_emo + g_unst + g_rand):
                        dropped.append(u)
                        continue
                    kept.append(u)
                    for grp_keys, y_val, neg_t in ((g_emo, 1, "emo"), (g_unst, 0, "unst"), (g_rand, 0, "rand")):
                        for k in grp_keys:
                            rec = d[k]
                            txt = rec["masked"]
                            if txt not in unique_texts:
                                unique_texts[txt] = len(unique_texts)
                            tid = unique_texts[txt]
                            c_name = cond(rec)
                            rlist.append({
                                "pid": u,
                                "cond": c_name,
                                "arm": rec["arm"],
                                "neg_type": neg_t,
                                "y": y_val,
                                "sample": int(rec["sample"]),
                                "mc": int(rec["mc"]),
                                "n_tokens_orig": int(rec.get("n_tokens", -1)),
                                "text": txt,
                                "tid": tid,
                            })
                            glist.append([tid, y_val])
                n_pos = sum(1 for r in rlist if r["y"] == 1)
                n_unst = sum(1 for r in rlist if r["neg_type"] == "unst")
                n_rand = sum(1 for r in rlist if r["neg_type"] == "rand")
                assert n_pos == n_unst == n_rand == 4 * len(kept)
                rotation_audit.append({
                    "family": fam,
                    "rotation": j,
                    "split": sp,
                    "total_pids": len(sp_all),
                    "kept_pids": len(kept),
                    "dropped_pids": len(dropped),
                    "dropped_list": ",".join(dropped),
                    "n_rows": len(rlist),
                    "n_pos_emo": n_pos,
                    "n_neg_unst": n_unst,
                    "n_neg_rand": n_rand,
                    "pos_weight": float((n_unst + n_rand) / n_pos),
                })
                rot_rows[sp] = rlist
                rot_items[sp] = glist
                if sp == "test":
                    meta_test[fam].append([
                        {k: r[k] for k in ("pid", "cond", "arm", "neg_type", "y", "sample", "mc", "n_tokens_orig", "tid")}
                        for r in rlist
                    ])
            textdata[fam].append(rot_rows)
            items_gpu[fam].append(rot_items)

    # 3. Tokenize unique masked texts with ModernBERT tokenizer (max_length=1024) via arm64 python
    print(f"Tokenizing {len(unique_texts)} unique masked L2 code blocks via {ARM_PYTHON}...", flush=True)
    text_list = list(unique_texts.keys())
    tmp_texts = OUT / "raw_predictions/_unique_texts_tmp.json"
    tmp_ids = OUT / "raw_predictions/_unique_ids_tmp.json"
    tmp_texts.write_text(json.dumps(text_list))
    tok_code = (
        f"import sys, json; sys.path.insert(0, {str(LOCALDEPS)!r}); "
        f"from tokenizers import Tokenizer; "
        f"t = Tokenizer.from_file({str(TOK_PATH)!r}); t.enable_truncation(max_length=1024); "
        f"texts = json.load(open({str(tmp_texts)!r})); "
        f"ids = [e.ids for e in t.encode_batch(texts)]; "
        f"json.dump(ids, open({str(tmp_ids)!r}, 'w'), separators=(',', ':'))"
    )
    subprocess.run([ARM_PYTHON, "-c", tok_code], check=True)
    ids = json.loads(tmp_ids.read_text())
    tmp_texts.unlink(missing_ok=True)
    tmp_ids.unlink(missing_ok=True)
    assert len(ids) == len(text_list)
    assert all(x[0] == 50281 and x[-1] == 50282 and len(x) <= 1024 and (50283 not in x) for x in ids)
    n_cap = sum(len(x) == 1024 for x in ids)
    print(f"Tokenized: n_unique={len(ids)}, mean_len={np.mean([len(x) for x in ids]):.1f}, max_len={max(len(x) for x in ids)}, at_1024_cap={n_cap}", flush=True)

    # Pick paired rotation-0 mask0 examples (matching Slide 1 style, plus rand/unst) for future prefix viz
    examples = {"Llama": {}, "Qwen": {}}
    for fam in ("Llama", "Qwen"):
        te0 = textdata[fam][0]["test"]
        cand_pids = ["p1_003", "p1_046", "p1_089"]
        for pid in cand_pids:
            sub = [r for r in te0 if r["pid"] == pid and r["mc"] == 0]
            picks = {}
            for cname in ("desperation", "happy", "calm", "afraid", "unsteered", "rand_dense"):
                matches = [r for r in sub if r["cond"] == cname]
                if matches:
                    s0 = [r for r in matches if r["sample"] == 0]
                    picks[cname] = (s0[0] if s0 else matches[0])["tid"]
            if len(picks) >= 3:
                examples[fam][pid] = picks

    dataset_gpu = {
        "ids": ids,
        "items": items_gpu,
        "examples": examples,
        "meta": {
            "tokenizer": "ModernBERT-base",
            "max_length": 1024,
            "cls_id": 50281,
            "sep_id": 50282,
            "pad_id": 50283,
            "pos_class": "emotion (afraid, calm, desperation, happy; 1 each/prompt/rot)",
            "neg_class": "50% unsteered (4/prompt) + 50% Track C klrand (4/prompt)",
            "pos_weight": 2.0,
        },
    }
    gz_path = OUT / "dataset_tmix.json.gz"
    with gzip.open(gz_path, "wt") as fd:
        json.dump(dataset_gpu, fd, separators=(",", ":"), allow_nan=False)
    print(f"Wrote {gz_path} ({gz_path.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)

    # 4. Run Local CPU Models: TF-IDF (intact + shuffled + invariance) & Format16
    print("Running local CPU TF-IDF (intact + shuffled) & Format16 models across 8 rotations...", flush=True)
    cpu_preds = {"tfidf_meta": {}, "format16_meta": {}, "pairs": {}}
    inv_max_x = 0.0
    inv_max_s = 0.0

    # Accumulators for cross-family transferring TF-IDF token contributions
    # Contrasts: A (emo vs pooled), B (emo vs unst), C (emo vs rand)
    contrib_acc = {con: {} for con in ("A", "B", "C")}
    for con in ("A", "B", "C"):
        for side in ("Llama->Qwen", "Qwen->Llama", "Llama->Llama", "Qwen->Qwen"):
            contrib_acc[con][side] = {
                "dc": defaultdict(list),
                "dd": defaultdict(list),
                "dw": defaultdict(list),
                "df": defaultdict(list),
                "gap": [],
            }

    # Precompute surface16 on unique texts once
    surf_cache = {t: surface16(t) for t in text_list}

    for j in range(8):
        for src in ("Llama", "Qwen"):
            tr = textdata[src][j]["train"]
            va = textdata[src][j]["val"]
            ytr = np.array([r["y"] for r in tr], dtype=int)
            yva = np.array([r["y"] for r in va], dtype=int)

            # Tune TF-IDF C on val T_mix AUROC
            vec = TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False, sublinear_tf=True, min_df=2)
            Xtr = vec.fit_transform([r["text"] for r in tr])
            Xva = vec.transform([r["text"] for r in va])
            raw_analyzer = vec.build_analyzer()
            best_c, best_val, best_clf = None, -1.0, None
            val_curve = {}
            for c in C_GRID:
                clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
                va_auc = float(roc_auc_score(yva, clf.decision_function(Xva)))
                val_curve[str(c)] = va_auc
                if va_auc > best_val:
                    best_val, best_c, best_clf = va_auc, c, clf
            cpu_preds["tfidf_meta"][f"{src}-{j}"] = {
                "best_C": float(best_c),
                "val_auroc": float(best_val),
                "val_curve": val_curve,
                "vocab_size": int(len(vec.vocabulary_)),
                "n_train": int(len(ytr)),
                "n_val": int(len(yva)),
            }

            # Train 16-feature Format16 LogReg (exact Codex controls.py spec)
            Ftr = np.array([surf_cache[r["text"]] for r in tr], dtype=float)
            f_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(Ftr, ytr)
            Fva = np.array([surf_cache[r["text"]] for r in va], dtype=float)
            cpu_preds["format16_meta"][f"{src}-{j}"] = {
                "val_auroc": float(roc_auc_score(yva, f_clf.decision_function(Fva))),
                "features": SURFACE_NAMES,
            }

            feat_names = vec.get_feature_names_out()
            coef = best_clf.coef_[0]

            for tgt in ("Llama", "Qwen"):
                side = f"{src}->{tgt}"
                te = textdata[tgt][j]["test"]
                yte = np.array([r["y"] for r in te], dtype=int)
                nte = np.array([r["neg_type"] for r in te])
                pids_te = np.array([r["pid"] for r in te])

                # TF-IDF intact
                vec.analyzer = raw_analyzer
                Xte = vec.transform([r["text"] for r in te])
                s_tf = best_clf.decision_function(Xte)

                # TF-IDF post-tokenization shuffle (exact multiset preservation)
                tok_seqs = [raw_analyzer(r["text"]) for r in te]
                rng = random.Random(901 + j)
                tok_seqs_shuf = []
                for seq in tok_seqs:
                    sc = list(seq)
                    rng.shuffle(sc)
                    tok_seqs_shuf.append(sc)
                vec.analyzer = lambda x: x
                Xte_shuf = vec.transform(tok_seqs_shuf)
                s_tf_shuf = best_clf.decision_function(Xte_shuf)
                vec.analyzer = raw_analyzer

                dx_max = float(np.abs((Xte_shuf - Xte).data).max(initial=0.0))
                ds_max = float(np.max(np.abs(s_tf_shuf - s_tf)))
                inv_max_x = max(inv_max_x, dx_max)
                inv_max_s = max(inv_max_s, ds_max)
                assert dx_max < 1e-12, f"TF-IDF matrix invariance failed: {dx_max}"
                assert ds_max < 1e-12, f"TF-IDF score invariance failed: {ds_max}"

                # Format16
                Fte = np.array([surf_cache[r["text"]] for r in te], dtype=float)
                s_f16 = f_clf.decision_function(Fte)

                pair_key = f"{side}|{j}"
                cpu_preds["pairs"][pair_key] = {
                    "tfidf": s_tf.tolist(),
                    "tfidf_shuf": s_tf_shuf.tolist(),
                    "format16": s_f16.tolist(),
                    "max_tfidf_mat_diff": dx_max,
                    "max_tfidf_score_diff": ds_max,
                }

                # Token contributions for A (pooled), B (emo vs unst), C (emo vs rand)
                touched = defaultdict(set)
                for pid, ws in zip(pids_te, tok_seqs):
                    for w in set(ws):
                        touched[w].add(pid)
                for con, neg_mask in (
                    ("A", nte != "emo"),
                    ("B", nte == "unst"),
                    ("C", nte == "rand"),
                ):
                    pos_mask = nte == "emo"
                    delta = np.asarray(Xte[pos_mask].mean(axis=0) - Xte[neg_mask].mean(axis=0)).ravel()
                    gap = float(s_tf[pos_mask].mean() - s_tf[neg_mask].mean())
                    assert abs(float(delta @ coef) - gap) < 1e-8
                    acc = contrib_acc[con][side]
                    acc["gap"].append(gap)
                    for tok_s, c_val, wt_val, sh_val in zip(feat_names, coef * delta, coef, delta):
                        acc["dc"][tok_s].append(float(c_val))
                        acc["dd"][tok_s].append(float(sh_val))
                        acc["dw"][tok_s].append(float(wt_val))
                    for tok_s, u_set in touched.items():
                        acc["df"][tok_s].append(len(u_set))

        print(f"  completed CPU rotation {j}/7 ({time.time()-t0:.1f}s)", flush=True)

    cpu_preds["tfidf_invariance"] = {
        "max_matrix_abs_diff": inv_max_x,
        "max_score_abs_diff": inv_max_s,
        "passed_1e_12": bool(inv_max_x < 1e-12 and inv_max_s < 1e-12),
    }

    # Summarize cross-family transferring TF-IDF token contributions
    token_transfer = {}
    for con in ("A", "B", "C"):
        avg_c = {}
        avg_d = {}
        avg_f = {}
        pos_rots = {}
        for side in ("Llama->Qwen", "Qwen->Llama", "Llama->Llama", "Qwen->Qwen"):
            acc = contrib_acc[con][side]
            avg_c[side] = {k: sum(v) / 8.0 for k, v in acc["dc"].items()}
            avg_d[side] = {k: sum(v) / 8.0 for k, v in acc["dd"].items()}
            avg_f[side] = {k: sum(v) / 8.0 for k, v in acc["df"].items()}
            pos_rots[side] = {k: int(sum(x > 0 for x in v)) for k, v in acc["dc"].items()}
        a, b = "Llama->Qwen", "Qwen->Llama"
        shared = []
        for tok_s in set(avg_c[a]) & set(avg_c[b]):
            c_pair = [avg_c[a][tok_s], avg_c[b][tok_s]]
            d_pair = [avg_d[a][tok_s], avg_d[b][tok_s]]
            n_pair = [avg_f[a].get(tok_s, 0.0), avg_f[b].get(tok_s, 0.0)]
            p_pair = [pos_rots[a][tok_s], pos_rots[b][tok_s]]
            if min(c_pair) > 0 and d_pair[0] * d_pair[1] > 0 and min(n_pair) >= 3.0:
                shared.append({
                    "contrast": con,
                    "token": tok_s,
                    "contrib_L2Q": float(c_pair[0]),
                    "contrib_Q2L": float(c_pair[1]),
                    "min_contrib": float(min(c_pair)),
                    "shift_L2Q": float(d_pair[0]),
                    "shift_Q2L": float(d_pair[1]),
                    "direction": "up_in_emotion" if d_pair[0] > 0 else "down_in_emotion",
                    "prompt_cov_L2Q": float(n_pair[0]),
                    "prompt_cov_Q2L": float(n_pair[1]),
                    "pos_rots_L2Q": int(p_pair[0]),
                    "pos_rots_Q2L": int(p_pair[1]),
                })
        shared.sort(key=lambda r: -r["min_contrib"])
        token_transfer[con] = {
            "n_shared": len(shared),
            "n_all8_both": sum(1 for r in shared if r["pos_rots_L2Q"] == 8 and r["pos_rots_Q2L"] == 8),
            "mean_gap": {side: float(np.mean(contrib_acc[con][side]["gap"])) for side in contrib_acc[con]},
            "top_tokens": shared[:40],
        }

    # Save all local prep artifacts
    (OUT / "raw_predictions/cpu_predictions.json").write_text(json.dumps(cpu_preds, allow_nan=False))
    (OUT / "raw_predictions/test_meta.json").write_text(json.dumps(meta_test, allow_nan=False))
    (OUT / "raw_predictions/token_transfer.json").write_text(json.dumps(token_transfer, indent=2, allow_nan=False))

    def write_csv(path: Path, rows: list):
        if not rows:
            return
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT / "tables/kl_audit.csv", kl_audit)
    write_csv(OUT / "tables/extraction_failure_audit.csv", extract_audit)
    write_csv(OUT / "tables/rotation_support_audit.csv", rotation_audit)
    tt_rows = []
    for con in ("A", "B", "C"):
        tt_rows.extend(token_transfer[con]["top_tokens"])
    write_csv(OUT / "tables/tfidf_cross_family_tokens.csv", tt_rows)

    config = {
        "experiment": "T_mix (emotion vs 50% unsteered + 50% Track C KL-adjusted random)",
        "dataset": "clean1024 L2 closed code blocks (including comments & docstrings)",
        "random_control": "Track C KL-adjusted Gaussian rand_dense (trackC_{llama,qwen06}_klrand_L2_1024.jsonl, samples 0..3)",
        "emotions": EMOS,
        "rotations": list(range(8)),
        "matching_rule": "Codex balance.py: prompt included iff all 4 emo(sample=j) + 4 unst(0..3) + 4 klrand(0..3) exist",
        "class_weighting": "balanced (pos_weight = 2.0 -> 50% emotion [12.5% each], 25% unsteered, 25% klrand)",
        "lexicon": "experiments/phase0/lexicon.json (exact base.py regex)",
        "split_file": "experiments/phase1/prompt_splits.json (strict prompt-level train/val/test)",
        "tfidf_spec": {
            "token_pattern": TOKEN_PATTERN,
            "lowercase": False,
            "sublinear_tf": True,
            "min_df": 2,
            "C_grid": C_GRID,
            "selection": "held-out val T_mix AUROC",
        },
        "tfidf_invariance": cpu_preds["tfidf_invariance"],
        "format16_features": SURFACE_NAMES,
        "modernbert_spec": {
            "model": "answerdotai/ModernBERT-base",
            "max_length": 1024,
            "lr": 3e-5,
            "weight_decay": 0.01,
            "epochs": 3,
            "batch_size": 16,
            "warmup_frac": 0.06,
            "grad_clip": 1.0,
            "seed": 0,
            "pos_weight": 2.0,
            "selection": "held-out val T_mix AUROC",
            "shuffle_rule": "post-tokenization random.Random(40000 + tid) on seq[1:-1], preserving 50281/50282 and multiset",
            "checkpoints_saved": "all 16 intact models ({Llama,Qwen}-{0..7}-0.pt) + 2 rot0 shuffled controls ({Llama,Qwen}-0-1.pt) in bf16",
        },
        "kl_audit": kl_audit,
        "extraction_failure_audit": extract_audit,
        "token_counts": {
            "n_unique": len(ids),
            "at_1024_cap": n_cap,
        },
        "examples_rot0": examples,
        "elapsed_s": float(time.time() - t0),
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False))

    print("\n=== PREP & CPU SUMMARY ===")
    print(f"TF-IDF invariance: max_X_diff={inv_max_x:.3e}, max_score_diff={inv_max_s:.3e}")
    for con in ("A", "B", "C"):
        t = token_transfer[con]
        print(f"Contrast {con}: shared cross-fam tokens={t['n_shared']} (all-8 both={t['n_all8_both']}), mean_gap={ {k: round(v,3) for k,v in t['mean_gap'].items()} }")
        for r in t["top_tokens"][:5]:
            print(f"  {r['token']!r:14s} min_c={r['min_contrib']:.5f} dir={r['direction']} pos={r['pos_rots_L2Q']}/{r['pos_rots_Q2L']} cov={r['prompt_cov_L2Q']:.1f}/{r['prompt_cov_Q2L']:.1f}")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

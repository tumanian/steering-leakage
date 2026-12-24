"""Step 1: Freeze T4_4way_emotion protocol, audit data, build shared k=20 draw manifests,
export minimal masked GPU inputs, and run deterministic TF-IDF baseline (inner 60->15 C selection,
refit on all 75 train prompts, save raw decision_function logits on cal and both test families).

Writes strictly inside runs/paper/t4_calibration_v1/. Leaves all repo/historical files untouched.
"""
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO = Path("/Users/tumanian/steering_leakage")
OUT = REPO / "runs/paper/t4_calibration_v1"
sys.path.insert(0, str(REPO / "src"))
from splits import split as get_split  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker  # noqa: E402

assert EMOS == ["afraid", "calm", "desperation", "happy"], f"Unexpected EMOS order: {EMOS}"
EMO_TO_IDX = {e: i for i, e in enumerate(EMOS)}

DATA_FILES = {
    "Llama": REPO / "runs/paper/clean1024/llama_L2_1024.jsonl",
    "Qwen": REPO / "runs/paper/clean1024/qwen06_L2_1024.jsonl",
}
LEX_PATH = REPO / "experiments/phase0/lexicon.json"
SPLIT_PATH = REPO / "experiments/phase1/prompt_splits.json"
REF_FILES = [
    REPO / "src/endstateA_supervised_decoding_ladder.py",
    REPO / "src/train_bert.py",
    REPO / "src/stage0_audit.py",
    REPO / "src/splits.py",
]

EXPECTED_COUNTS = {
    "Llama": {"train": 2393, "val": 766, "test": 894},
    "Qwen": {"train": 2394, "val": 765, "test": 892},
}
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
SPLIT_SEED = 42
DRAW_SEED = 42
BOOT_SEED = 12345
BERT_SEEDS = [0, 1, 2]
N_GROUPS_PER_CLASS = 2000
K_GROUP = 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_json_dumps(obj, indent=None, check_text_tokens=True) -> str:
    txt = json.dumps(obj, allow_nan=False, indent=indent)
    if check_text_tokens:
        assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    return txt


def git_info():
    rev = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(REPO), "status", "--short"], text=True).strip()
    return rev, status


def audit_masked_duplicates(rows):
    by_sp = defaultdict(list)
    for r in rows:
        by_sp[r["split"]].append(r)

    report = {}
    for sp in ("train", "val", "test"):
        rs = by_sp[sp]
        texts = [r["masked_text"] for r in rs]
        uniq = len(set(texts))

        # Within (prompt_id, emotion)
        within_pe = 0
        grp_pe = defaultdict(Counter)
        for r in rs:
            grp_pe[(r["prompt_id"], r["emotion"])][r["masked_text"]] += 1
        for ctr in grp_pe.values():
            within_pe += sum(v - 1 for v in ctr.values() if v > 1)

        # Across emotions within same prompt
        across_emo_same_p = 0
        grp_p = defaultdict(lambda: defaultdict(set))
        for r in rs:
            grp_p[r["prompt_id"]][r["masked_text"]].add(r["emotion"])
        for tmap in grp_p.values():
            for emos in tmap.values():
                if len(emos) > 1:
                    across_emo_same_p += 1

        # Across prompts within same split
        across_p = 0
        grp_t = defaultdict(set)
        for r in rs:
            grp_t[r["masked_text"]].add(r["prompt_id"])
        for pids in grp_t.values():
            if len(pids) > 1:
                across_p += 1

        report[sp] = {
            "n_rows": len(rs),
            "n_unique_masked_texts": uniq,
            "n_excess_duplicate_rows": len(rs) - uniq,
            "n_excess_within_prompt_emotion": within_pe,
            "n_unique_texts_shared_across_emotions_same_prompt": across_emo_same_p,
            "n_unique_texts_shared_across_prompts_within_split": across_p,
        }

    sets = {sp: {r["masked_text"] for r in by_sp[sp]} for sp in ("train", "val", "test")}
    report["cross_split_overlap"] = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    return report


def main():
    t0 = time.time()
    for sub in ("scripts", "manifests", "raw_logits", "tables", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    masker = load_lexicon_masker(str(LEX_PATH))
    rev, status = git_info()

    # Load, filter T4_4way_emotion, mask, assert uniqueness & counts
    data_by_fam = {}
    dup_audit = {}
    for fam in ("Llama", "Qwen"):
        raw_path = DATA_FILES[fam]
        seen_full = set()
        seen_short = set()
        by_sp = defaultdict(list)
        with open(raw_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("arm") != "steer":
                    continue
                emo = r.get("emotion")
                if emo not in EMO_TO_IDX:
                    continue
                kf = (r["model"], r["prompt_id"], r["arm"], emo, int(r["sample"]))
                ks = (r["prompt_id"], emo, int(r["sample"]))
                assert kf not in seen_full, f"Duplicate full key in {fam}: {kf}"
                assert ks not in seen_short, f"Duplicate (pid,emo,sample) in {fam}: {ks}"
                seen_full.add(kf)
                seen_short.add(ks)

                raw_text = r["text"]
                assert "[MASK]" not in raw_text, f"Literal [MASK] in raw text {fam}: {kf}"
                mt = masker(raw_text)
                mc = mt.count("[MASK]")
                sp = get_split(r)
                assert sp in ("train", "val", "test"), f"Unexpected split {sp} in {fam}: {kf}"
                by_sp[sp].append({
                    "family": fam,
                    "model": r["model"],
                    "split": sp,
                    "prompt_id": r["prompt_id"],
                    "emotion": emo,
                    "y": int(EMO_TO_IDX[emo]),
                    "sample": int(r["sample"]),
                    "alpha": float(r.get("alpha", 0.0)),
                    "mask_count": int(mc),
                    "masked_text": mt,
                })

        # Deterministic ordering & row_idx per (family, split)
        fam_rows = []
        for sp in ("train", "val", "test"):
            rs = sorted(by_sp[sp], key=lambda x: (x["prompt_id"], x["y"], x["sample"]))
            assert len(rs) == EXPECTED_COUNTS[fam][sp], (
                f"Count mismatch {fam}/{sp}: got {len(rs)}, expected {EXPECTED_COUNTS[fam][sp]}"
            )
            for idx, r in enumerate(rs):
                r["row_idx"] = idx
            fam_rows.extend(rs)

        # Within-family prompt disjointness
        pids_sp = {sp: {r["prompt_id"] for r in fam_rows if r["split"] == sp} for sp in ("train", "val", "test")}
        assert pids_sp["train"].isdisjoint(pids_sp["val"])
        assert pids_sp["train"].isdisjoint(pids_sp["test"])
        assert pids_sp["val"].isdisjoint(pids_sp["test"])

        dup_audit[fam] = audit_masked_duplicates(fam_rows)
        data_by_fam[fam] = fam_rows
        print(
            f"[LOAD] {fam}: train={EXPECTED_COUNTS[fam]['train']} ({len(pids_sp['train'])}p) "
            f"val={EXPECTED_COUNTS[fam]['val']} ({len(pids_sp['val'])}p) "
            f"test={EXPECTED_COUNTS[fam]['test']} ({len(pids_sp['test'])}p) | "
            f"cross_split_text_overlap={dup_audit[fam]['cross_split_overlap']}",
            flush=True,
        )

    # Cross-family prompt equality & disjointness assertions
    l_pids = {sp: sorted({r["prompt_id"] for r in data_by_fam["Llama"] if r["split"] == sp}) for sp in ("train", "val", "test")}
    q_pids = {sp: sorted({r["prompt_id"] for r in data_by_fam["Qwen"] if r["split"] == sp}) for sp in ("train", "val", "test")}
    for sp in ("train", "val", "test"):
        assert l_pids[sp] == q_pids[sp], f"Prompt mismatch between Llama and Qwen in {sp}"
    assert set(l_pids["train"]).isdisjoint(q_pids["val"])
    assert set(l_pids["train"]).isdisjoint(q_pids["test"])
    assert set(l_pids["val"]).isdisjoint(q_pids["test"])
    assert len(l_pids["train"]) == 75 and len(l_pids["val"]) == 24 and len(l_pids["test"]) == 28

    # Inner model-selection split from the 75 training prompts using default_rng(42)
    train_pids_sorted = list(l_pids["train"])
    perm = np.random.default_rng(SPLIT_SEED).permutation(train_pids_sorted).tolist()
    inner_val_pids_perm = perm[:15]
    inner_train_pids_perm = perm[15:]
    inner_val_pids = sorted(inner_val_pids_perm)
    inner_train_pids = sorted(inner_train_pids_perm)
    cal_pids = list(l_pids["val"])
    test_pids = list(l_pids["test"])

    iv_set, it_set = set(inner_val_pids), set(inner_train_pids)
    assert len(iv_set) == 15 and len(it_set) == 60
    assert iv_set.isdisjoint(it_set)
    assert iv_set | it_set == set(train_pids_sorted)
    assert iv_set.isdisjoint(cal_pids) and it_set.isdisjoint(cal_pids)
    assert iv_set.isdisjoint(test_pids) and it_set.isdisjoint(test_pids)
    assert set(cal_pids).isdisjoint(test_pids)

    # Annotate inner_split on rows
    for fam in ("Llama", "Qwen"):
        for r in data_by_fam[fam]:
            if r["split"] == "train":
                r["inner_split"] = "inner_val" if r["prompt_id"] in iv_set else "inner_train"
            elif r["split"] == "val":
                r["inner_split"] = "cal"
            else:
                r["inner_split"] = "test"

    # Per-class counts per split
    class_counts = {}
    for fam in ("Llama", "Qwen"):
        rs = data_by_fam[fam]
        class_counts[fam] = {
            "inner_train": {EMOS[c]: sum(1 for r in rs if r["inner_split"] == "inner_train" and r["y"] == c) for c in range(4)},
            "inner_val": {EMOS[c]: sum(1 for r in rs if r["inner_split"] == "inner_val" and r["y"] == c) for c in range(4)},
            "full_train": {EMOS[c]: sum(1 for r in rs if r["split"] == "train" and r["y"] == c) for c in range(4)},
            "cal": {EMOS[c]: sum(1 for r in rs if r["split"] == "val" and r["y"] == c) for c in range(4)},
            "test": {EMOS[c]: sum(1 for r in rs if r["split"] == "test" and r["y"] == c) for c in range(4)},
        }

    # Checksums of all input & reference files
    input_hashes = {
        str(p.relative_to(REPO)): sha256_file(p)
        for p in [DATA_FILES["Llama"], DATA_FILES["Qwen"], LEX_PATH, SPLIT_PATH] + REF_FILES
    }

    manifest_protocol = {
        "experiment": "t4_calibration_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": rev,
        "git_status_short": status,
        "task": "T4_4way_emotion",
        "level": "L2",
        "label_order": EMOS,
        "label_to_idx": EMO_TO_IDX,
        "seeds": {
            "inner_split_seed": SPLIT_SEED,
            "k20_draw_seed": DRAW_SEED,
            "bootstrap_seed": BOOT_SEED,
            "modernbert_seeds": BERT_SEEDS,
        },
        "expected_counts": EXPECTED_COUNTS,
        "class_counts": class_counts,
        "prompt_ids": {
            "inner_train_60": inner_train_pids,
            "inner_val_15": inner_val_pids,
            "inner_val_15_perm_order": inner_val_pids_perm,
            "inner_train_60_perm_order": inner_train_pids_perm,
            "full_train_75": train_pids_sorted,
            "cal_24": cal_pids,
            "test_28": test_pids,
        },
        "split_integrity": {
            "llama_equals_qwen_all_splits": True,
            "pairwise_disjoint_all_splits": True,
            "unique_keys_verified": True,
            "zero_literal_mask_in_raw_verified": True,
        },
        "duplicate_audit_masked_text": dup_audit,
        "tfidf_spec": {
            "token_pattern": r"\S+|\n| {2,}|\t",
            "lowercase": False,
            "min_df": 2,
            "sublinear_tf": True,
            "clf": "LogisticRegression(max_iter=1000, class_weight='balanced')",
            "C_grid": C_GRID,
            "selection_metric": "inner_val macro_ovr_auroc (first maximum breaks ties)",
            "refit": "fresh vectorizer + LogisticRegression on all 75 train prompts",
        },
        "modernbert_spec": {
            "model_name": "answerdotai/ModernBERT-base",
            "pooling": "masked mean pooling",
            "max_len": 1024,
            "bs": 16,
            "eval_bs": 32,
            "epochs_inner": 3,
            "lr": 3e-5,
            "weight_decay": 0.01,
            "warmup_frac": 0.06,
            "grad_clip": 1.0,
            "loss": "CrossEntropyLoss(weight = tot / (4 * count_c))",
            "selection_metric": "inner_val macro_ovr_auroc (first maximum breaks ties)",
            "refit": "fresh model/opt/sched on all 75 train prompts, preserving 3-epoch LR schedule, stopping after best_ep + 1 epochs",
            "seeds": BERT_SEEDS,
        },
        "calibration_spec": {
            "source_only_cal_prompts": 24,
            "A_raw": "zero offsets [0, 0, 0, 0]",
            "B_centered": "subtract prompt-balanced mean calibration logit vector per class with common scalar removed (sum=0)",
            "C_fitted_intercept": "additive 4-class intercept with sum=0 minimizing prompt-balanced multiclass cross-entropy on individual calibration answers",
            "softmax_order": "per-answer softmax after logit adjustment, then average probabilities across group for k=20",
        },
        "evaluation_spec": {
            "primary_k": K_GROUP,
            "diagnostic_k": 1,
            "n_groups_per_class": N_GROUPS_PER_CLASS,
            "total_groups": 4 * N_GROUPS_PER_CLASS,
            "bootstrap_replicates_min": 1000,
            "test_prompts_previously_inspected": True,
        },
        "input_sha256": input_hashes,
    }
    (OUT / "manifests/manifest_protocol.json").write_text(strict_json_dumps(manifest_protocol, indent=2))
    print("[MANIFEST] Wrote manifests/manifest_protocol.json", flush=True)

    # Export strictly minimal masked GPU dataset
    export_rows = []
    for fam in ("Llama", "Qwen"):
        for r in data_by_fam[fam]:
            export_rows.append({
                "row_idx": r["row_idx"],
                "family": r["family"],
                "split": r["split"],
                "inner_split": r["inner_split"],
                "prompt_id": r["prompt_id"],
                "emotion": r["emotion"],
                "y": r["y"],
                "sample": r["sample"],
                "mask_count": r["mask_count"],
                "masked_text": r["masked_text"],
            })
    gz_path = OUT / "manifests/t4_masked_inputs.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
        gz.write(strict_json_dumps({"label_order": EMOS, "rows": export_rows}, check_text_tokens=False))
    print(f"[EXPORT] Wrote {gz_path.name} ({gz_path.stat().st_size / 1024:.1f} KB, {len(export_rows)} masked rows)", flush=True)

    # Build one saved k=20 draw manifest per test family (seed=42)
    for fam in ("Llama", "Qwen"):
        te_rows = [r for r in data_by_fam[fam] if r["split"] == "test"]
        assert len(te_rows) == EXPECTED_COUNTS[fam]["test"]
        for i, r in enumerate(te_rows):
            assert r["row_idx"] == i
        pid_list = sorted({r["prompt_id"] for r in te_rows})
        assert len(pid_list) == 28 and pid_list == test_pids
        p2i = {p: i for i, p in enumerate(pid_list)}

        pool = defaultdict(list)
        for r in te_rows:
            pool[(r["y"], p2i[r["prompt_id"]])].append(r["row_idx"])
        for c in range(4):
            for pi in range(28):
                assert len(pool[(c, pi)]) >= 1, f"Empty pool ({fam}, c={c}, p={pid_list[pi]})"

        rng = np.random.default_rng(DRAW_SEED)
        groups = []  # shape (4, 2000, 20)
        covered_prompts = set()
        for c in range(4):
            g_c = []
            for _ in range(N_GROUPS_PER_CLASS):
                chosen_slots = rng.choice(28, size=K_GROUP, replace=False)
                chosen_rows = []
                for pi in chosen_slots:
                    plist = pool[(c, int(pi))]
                    ri = plist[int(rng.integers(0, len(plist)))]
                    chosen_rows.append(int(ri))
                    covered_prompts.add(int(pi))
                # Verify constant label & 20 distinct prompts
                assert len({te_rows[ri]["prompt_id"] for ri in chosen_rows}) == K_GROUP
                assert all(te_rows[ri]["y"] == c for ri in chosen_rows)
                g_c.append(chosen_rows)
            groups.append(g_c)

        assert len(covered_prompts) == 28
        dm = {
            "family": fam,
            "seed": DRAW_SEED,
            "label_order": EMOS,
            "n_test_prompts": 28,
            "n_test_rows": len(te_rows),
            "test_pids_sorted": pid_list,
            "k": K_GROUP,
            "n_groups_per_class": N_GROUPS_PER_CLASS,
            "total_groups": 4 * N_GROUPS_PER_CLASS,
            "all_28_prompts_covered": True,
            "groups_row_idx": groups,
        }
        dm_path = OUT / f"manifests/draw_manifest_{fam}_seed{DRAW_SEED}.json"
        dm_path.write_text(strict_json_dumps(dm))
        print(f"[DRAW] Wrote {dm_path.name} ({dm_path.stat().st_size / 1024:.1f} KB, 4x2000x20 verified)", flush=True)

    # Deterministic TF-IDF fit & raw logit saving
    for src in ("Llama", "Qwen"):
        t_s = time.time()
        rs_src = data_by_fam[src]
        tr_in = [r for r in rs_src if r["inner_split"] == "inner_train"]
        va_in = [r for r in rs_src if r["inner_split"] == "inner_val"]
        tr_full = [r for r in rs_src if r["split"] == "train"]
        cal_rows = [r for r in rs_src if r["split"] == "val"]
        te_llama = [r for r in data_by_fam["Llama"] if r["split"] == "test"]
        te_qwen = [r for r in data_by_fam["Qwen"] if r["split"] == "test"]

        assert {r["prompt_id"] for r in tr_in}.isdisjoint({r["prompt_id"] for r in va_in})
        assert {r["prompt_id"] for r in tr_full}.isdisjoint({r["prompt_id"] for r in cal_rows})
        assert {r["prompt_id"] for r in tr_full}.isdisjoint({r["prompt_id"] for r in te_llama})
        assert {r["prompt_id"] for r in tr_full}.isdisjoint({r["prompt_id"] for r in te_qwen})

        y_tr_in = np.array([r["y"] for r in tr_in], dtype=np.int64)
        y_va_in = np.array([r["y"] for r in va_in], dtype=np.int64)
        y_tr_full = np.array([r["y"] for r in tr_full], dtype=np.int64)

        vec_in = TfidfVectorizer(
            token_pattern=r"\S+|\n| {2,}|\t",
            lowercase=False,
            min_df=2,
            sublinear_tf=True,
        )
        X_tr_in = vec_in.fit_transform([r["masked_text"] for r in tr_in])
        X_va_in = vec_in.transform([r["masked_text"] for r in va_in])

        best_sc = -1.0
        best_C = None
        val_curve = {}
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr_in, y_tr_in)
            assert list(clf.classes_) == [0, 1, 2, 3]
            pr = clf.predict_proba(X_va_in)
            sc = float(roc_auc_score(y_va_in, pr, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
            val_curve[str(C)] = sc
            if sc > best_sc:  # strict > => first maximum breaks ties
                best_sc = sc
                best_C = C

        # Refit from scratch on all 75 train prompts
        vec_full = TfidfVectorizer(
            token_pattern=r"\S+|\n| {2,}|\t",
            lowercase=False,
            min_df=2,
            sublinear_tf=True,
        )
        X_tr_full = vec_full.fit_transform([r["masked_text"] for r in tr_full])
        clf_full = LogisticRegression(C=best_C, max_iter=1000, class_weight="balanced")
        clf_full.fit(X_tr_full, y_tr_full)
        assert list(clf_full.classes_) == [0, 1, 2, 3]

        splits_out = {}
        max_sm_diff = 0.0
        for sname, srows in [(f"cal_{src}", cal_rows), ("test_Llama", te_llama), ("test_Qwen", te_qwen)]:
            X_s = vec_full.transform([r["masked_text"] for r in srows])
            df_logits = np.asarray(clf_full.decision_function(X_s), dtype=np.float64)
            pp = np.asarray(clf_full.predict_proba(X_s), dtype=np.float64)
            sm = softmax(df_logits, axis=-1)
            diff = float(np.max(np.abs(sm - pp)))
            max_sm_diff = max(max_sm_diff, diff)
            assert diff < 1e-6, (
                f"TF-IDF softmax(decision_function) != predict_proba for {src}/{sname}: max_diff={diff}"
            )
            assert df_logits.shape == (len(srows), 4)
            assert np.isfinite(df_logits).all()
            splits_out[sname] = [
                {
                    "row_idx": r["row_idx"],
                    "prompt_id": r["prompt_id"],
                    "sample": r["sample"],
                    "y": r["y"],
                    "mask_count": r["mask_count"],
                    "logits": [float(x) for x in df_logits[i]],
                }
                for i, r in enumerate(srows)
            ]

        payload = {
            "detector": "tfidf",
            "train_source": src,
            "seed": None,
            "class_order": EMOS,
            "n_train_inner": len(tr_in),
            "n_val_inner": len(va_in),
            "n_train_full": len(tr_full),
            "vocab_size_inner": len(vec_in.vocabulary_),
            "vocab_size_full": len(vec_full.vocabulary_),
            "best_C": float(best_C),
            "inner_val_best_macro_ovr_auroc": float(best_sc),
            "inner_val_curve": val_curve,
            "clf_classes": [int(x) for x in clf_full.classes_],
            "clf_n_iter": [int(x) for x in clf_full.n_iter_],
            "clf_intercept": [float(x) for x in clf_full.intercept_],
            "max_abs_diff_softmax_df_vs_predict_proba": float(max_sm_diff),
            "elapsed_s": float(time.time() - t_s),
            "splits": splits_out,
        }
        out_p = OUT / f"raw_logits/tfidf_{src}.json"
        out_p.write_text(strict_json_dumps(payload))
        print(
            f"[TFIDF] {src}: best_C={best_C} inner_val_ovr={best_sc:.4f} curve={val_curve} "
            f"max|sm-pp|={max_sm_diff:.2e} ({payload['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Record local environment
    env_txt = "\n".join([
        f"date_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"python: {sys.version.replace(chr(10), ' ')}",
        f"platform: {platform.platform()}",
        f"numpy: {np.__version__}",
        f"scipy: {scipy.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"git_commit: {rev}",
    ]) + "\n"
    (OUT / "logs/env_local.txt").write_text(env_txt)
    print(f"[DONE] Step 1 complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

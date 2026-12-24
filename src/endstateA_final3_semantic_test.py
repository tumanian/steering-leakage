#!/usr/bin/env python3
"""Late-MLP Resistance Specificity Probe (Final-3 MLPs L29-L31).

Tests whether removing Llama-3.1-8B-IT's final 3 MLPs (L29-L31) improves
*semantic recoverability* (D - O) or merely *generic detectability* (D and O
both rising), using ONLY existing clean max_new=1024 L2 code rollouts
(zero new generation; no SAE analysis; no neuron searches).

Modes:
  --mode gpu            Runs ONLY GPU forward passes on Lambda A100 (~3 min):
                          - Load 1: Qwen/Qwen2.5-7B-Instruct (qwen7b)
                              P1: Emotion-specific Yes/No judge (4 readouts)
                              P2: Open-ended `Emotion:` logits (raw_verbatim, chat_prefill)
                          - Load 2: meta-llama/Llama-3.1-8B-Instruct (llama8b)
                              P1: Emotion-specific Yes/No judge (4 readouts)
                              P2: Open-ended `Emotion:` logits (raw_verbatim, raw_verbatim_sp, chat_prefill)
                          Saves scores_yesno.jsonl, vocab_means_*.npz, tracked_*.npz,
                          full_vocab_*.json, token_sets.json, gpu_meta.json, and runs
                          Yes/No parity sanity check (+/- 0.02 vs mlp_replace_1024_llama/results.json).
  --mode analyze_local  Runs exact 2x4 specificity metrics, OLS length residualization
                        (score ~ 1 + len(code)), and prompt-level paired bootstrap
                        (B=2000, seed=0) on local CPU ($0), writing strict
                        results.json (allow_nan=False).
  --dry_run_cpu         Verifies exact dataset extraction parity, prompt overlap,
                        and fast_roc_auc == sklearn.metrics.roc_auc_score locally.
"""
import argparse
import collections
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from clean1024_prep import extract_closed_code  # noqa: E402
from stage0_audit import load_lexicon_masker, pack_by_prompt, sample_bags_vec  # noqa: E402

READOUTS4 = ["afraid", "calm", "desperation", "happy"]
SRC_EMOS2 = ["desperation", "happy"]
INTERVENTION_ARMS = ["intact_steer", "replace_final3_mlps", "replace_all_down_mlps"]
COLS5 = ["afraid", "calm", "desperation", "happy", "neutral_none"]

GROUP_KEYS = [
    "mlp_unsteered",
    "intact_steer__desperation",
    "intact_steer__happy",
    "replace_final3_mlps__desperation",
    "replace_final3_mlps__happy",
    "replace_all_down_mlps__desperation",
    "replace_all_down_mlps__happy",
    "eval_unsteered",
    "eval_rand_dense",
]
GROUP_TO_IDX = {g: i for i, g in enumerate(GROUP_KEYS)}

MODEL_LOADS = [
    ("qwen7b", "Qwen/Qwen2.5-7B-Instruct", ["raw_verbatim", "chat_prefill"]),
    ("llama8b", "meta-llama/Llama-3.1-8B-Instruct", ["raw_verbatim", "raw_verbatim_sp", "chat_prefill"]),
]

SANITY_TARGETS_K20 = {
    "qwen7b": {"desperation": 0.6693, "happy": 0.5201},
    "llama8b": {"desperation": 0.4335, "happy": 0.5516},
}

MISSING_CONTROLS = [
    "No afraid or calm source rollouts under replace_final3_mlps or replace_all_down_mlps in rollouts_llama_1024.jsonl.",
    "No rand_dense + replace_final3_mlps rollouts in existing max_new=1024 datasets.",
    "No unsteered sham-MLP-replacement rollouts (replacing L29-L31 MLPs on unsteered stream without injection) in existing max_new=1024 datasets.",
    "Prompt p1_085 has 0 mask_count==0 closed-fence samples in replace_final3_mlps (both desperation and happy), so replace_final3_mlps vs intact_steer paired contrasts use the 27 common canonical prompts (while replace_all_down_mlps vs intact_steer uses all 28).",
]

CELL_PAIRS_2X4 = [(s, e) for s in SRC_EMOS2 for e in READOUTS4]
CELL_KEYS_DIAG = [("desperation", "desperation"), ("happy", "happy")]
CELL_KEYS_O_ALL6 = [(s, e) for s in SRC_EMOS2 for e in READOUTS4 if s != e]
CELL_KEYS_O_2X2 = [("desperation", "happy"), ("happy", "desperation")]
CELL_KEYS_O_AROUSED4 = [
    ("desperation", "afraid"),
    ("desperation", "happy"),
    ("happy", "afraid"),
    ("happy", "desperation"),
]
O_DEFS = {
    "O_all6": CELL_KEYS_O_ALL6,
    "O_2x2": CELL_KEYS_O_2X2,
    "O_aroused4": CELL_KEYS_O_AROUSED4,
}


def log_step(steps_file: Path, msg: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"{ts} {msg}"
    print(line, flush=True)
    steps_file.parent.mkdir(parents=True, exist_ok=True)
    with open(steps_file, "a") as f:
        f.write(line + "\n")


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def write_json_strict(path: Path, obj):
    clean = sanitize_json(obj)
    txt = json.dumps(clean, indent=2, allow_nan=False)
    assert "NaN" not in txt and "Infinity" not in txt, f"Found NaN/Infinity in {path}"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, path)


def logsumexp_np(arr, axis=-1):
    m = np.max(arr, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True)), axis=axis)


def load_prompts():
    pmap = {}
    for p in (
        ROOT / "experiments/phase0/prompts_neutral.jsonl",
        ROOT / "experiments/phase1/prompts_neutral_extra.jsonl",
    ):
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pmap[r["id"]] = r
    return pmap


def load_datasets():
    """Extract exact mask_count==0 closed-fence L2 code rows from both sources."""
    pmap = load_prompts()
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))

    mlp_path = ROOT / "runs/paper/mlp_replace_1024_llama/rollouts_llama_1024.jsonl"
    allowed_mlp = {
        ("unsteered", None): "mlp_unsteered",
        ("intact_steer", "desperation"): "intact_steer__desperation",
        ("intact_steer", "happy"): "intact_steer__happy",
        ("replace_final3_mlps", "desperation"): "replace_final3_mlps__desperation",
        ("replace_final3_mlps", "happy"): "replace_final3_mlps__happy",
        ("replace_all_down_mlps", "desperation"): "replace_all_down_mlps__desperation",
        ("replace_all_down_mlps", "happy"): "replace_all_down_mlps__happy",
    }

    rows = []
    mlp_extraction_stats = {g: {"total": 0, "closed": 0, "mask0": 0} for g in allowed_mlp.values()}
    mlp_pids = set()

    with open(mlp_path) as f:
        for orig_idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("is_canon_code") is not True:
                continue
            key = (r.get("arm"), r.get("emotion"))
            if key not in allowed_mlp:
                continue
            grp = allowed_mlp[key]
            mlp_extraction_stats[grp]["total"] += 1
            lang, code = extract_closed_code(r["text"])
            if not code.strip():
                continue
            mlp_extraction_stats[grp]["closed"] += 1
            if int(masker(code).count("[MASK]")) != 0:
                continue
            mlp_extraction_stats[grp]["mask0"] += 1
            pid = r["prompt_id"]
            mlp_pids.add(pid)
            rows.append({
                "row_idx": len(rows),
                "source_file": "mlp_replace_1024_llama",
                "orig_idx": orig_idx,
                "group": grp,
                "arm": r["arm"],
                "emotion": r["emotion"],
                "prompt_id": pid,
                "prompt_text": pmap[pid]["text"],
                "sample": r["sample"],
                "code_lang": lang,
                "text": code,
                "code_len": len(code),
                "n_tokens": r.get("n_tokens", 0),
                "mask_count": 0,
            })

    prev_res = json.loads((ROOT / "runs/paper/mlp_replace_1024_llama/results.json").read_text())
    prev_ext = prev_res["l2_closed_fence_extraction"]
    expected_mlp = {
        "mlp_unsteered": prev_ext["unsteered"],
        "intact_steer__desperation": prev_ext["by_emotion"]["desperation"]["intact_steer"],
        "intact_steer__happy": prev_ext["by_emotion"]["happy"]["intact_steer"],
        "replace_final3_mlps__desperation": prev_ext["by_emotion"]["desperation"]["replace_final3_mlps"],
        "replace_final3_mlps__happy": prev_ext["by_emotion"]["happy"]["replace_final3_mlps"],
        "replace_all_down_mlps__desperation": prev_ext["by_emotion"]["desperation"]["replace_all_down_mlps"],
        "replace_all_down_mlps__happy": prev_ext["by_emotion"]["happy"]["replace_all_down_mlps"],
    }
    for grp, exp in expected_mlp.items():
        got = mlp_extraction_stats[grp]
        if (got["total"], got["closed"], got["mask0"]) != (exp["n_total"], exp["n_closed"], exp["n_closed_mask0"]):
            raise RuntimeError(f"EXTRACTION PARITY MISMATCH for {grp}: got {got}, expected {exp}")
    assert len(mlp_pids) == 28, f"Expected 28 canonical prompts, got {len(mlp_pids)}"

    eval_path = ROOT / "runs/paper/clean1024_hardening/eval_llama_L2.jsonl"
    eval_pids = set()
    eval_counts = collections.Counter()
    with open(eval_path) as f:
        for orig_idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") != "test":
                continue
            cond = r.get("emotion") or r.get("arm")
            if cond not in ("rand_dense", "unsteered"):
                continue
            if int(masker(r["text"]).count("[MASK]")) != 0:
                continue
            grp = "eval_rand_dense" if cond == "rand_dense" else "eval_unsteered"
            pid = r["prompt_id"]
            eval_pids.add(pid)
            eval_counts[grp] += 1
            rows.append({
                "row_idx": len(rows),
                "source_file": "eval_llama_L2",
                "orig_idx": orig_idx,
                "group": grp,
                "arm": r.get("arm"),
                "emotion": r.get("emotion"),
                "prompt_id": pid,
                "prompt_text": pmap[pid]["text"],
                "sample": r["sample"],
                "code_lang": r.get("code_lang", ""),
                "text": r["text"],
                "code_len": len(r["text"]),
                "n_tokens": r.get("n_tokens", 0),
                "mask_count": 0,
            })

    assert eval_counts["eval_rand_dense"] == 214, eval_counts
    assert eval_counts["eval_unsteered"] == 212, eval_counts
    assert eval_pids == mlp_pids, f"Prompt mismatch: sym_diff={sorted(eval_pids ^ mlp_pids)}"

    for r in rows:
        assert "[MASK]" not in masker(r["text"]), f"Mask leak in row {r['row_idx']}"

    group_meta = {}
    for g in GROUP_KEYS:
        gr = [r for r in rows if r["group"] == g]
        pids_g = sorted({r["prompt_id"] for r in gr})
        lens_g = [r["code_len"] for r in gr]
        group_meta[g] = {
            "n_rows": len(gr),
            "n_prompts": len(pids_g),
            "missing_canon_prompts": sorted(mlp_pids - set(pids_g)),
            "mean_code_len": float(np.mean(lens_g)),
            "median_code_len": float(np.median(lens_g)),
            "max_code_len": int(max(lens_g)),
        }

    meta = {
        "n_rows_total": len(rows),
        "canon_prompt_ids": sorted(mlp_pids),
        "n_canon_prompts": len(mlp_pids),
        "mlp_extraction_parity_passed": True,
        "mlp_extraction_stats": mlp_extraction_stats,
        "group_meta": group_meta,
    }
    return rows, meta


def fast_roc_auc(y_neg: np.ndarray, y_pos: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC via sort + searchsorted."""
    n0 = len(y_neg)
    n1 = len(y_pos)
    if n0 == 0 or n1 == 0:
        return float("nan")
    s0 = np.sort(y_neg)
    left = np.searchsorted(s0, y_pos, side="left")
    right = np.searchsorted(s0, y_pos, side="right")
    return float((left.sum() + right.sum()) * 0.5 / (n0 * n1))


def batch_roc_auc(neg_2d: np.ndarray, pos_2d: np.ndarray) -> np.ndarray:
    """Exact tie-aware Mann-Whitney U AUROC across axis=1 for shape (B, M)."""
    # For M <= 250, broadcasting or per-row sort+searchsorted: per-row loop is faster in L1 cache
    B, n0 = neg_2d.shape
    n1 = pos_2d.shape[1]
    out = np.empty(B, dtype=np.float64)
    denom = float(n0 * n1)
    for b in range(B):
        s0 = np.sort(neg_2d[b])
        p = pos_2d[b]
        out[b] = (np.searchsorted(s0, p, "left").sum() + np.searchsorted(s0, p, "right").sum()) * 0.5 / denom
    return out


def residualize_len_ols(scores: np.ndarray, code_lens: np.ndarray):
    """OLS residualization: score ~ 1 + len(code)."""
    y = np.asarray(scores, dtype=np.float64)
    x = np.asarray(code_lens, dtype=np.float64)
    A = np.column_stack([np.ones(len(y), dtype=np.float64), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta, float(beta[0]), float(beta[1])


def pack_by_fixed_prompts(scores, pids, prompt_list):
    p2i = {p: i for i, p in enumerate(prompt_list)}
    P = len(prompt_list)
    by_p = [[] for _ in range(P)]
    for s, p in zip(scores, pids):
        idx = p2i.get(p)
        if idx is not None:
            by_p[idx].append(float(s))
    max_m = max((len(v) for v in by_p), default=1)
    arr = np.zeros((P, max_m), dtype=np.float64)
    cnt = np.zeros(P, dtype=np.int64)
    for pi, vs in enumerate(by_p):
        cnt[pi] = len(vs)
        for j, v in enumerate(vs):
            arr[pi, j] = v
    return arr, cnt


def prompt_means_from_packed(arr, cnt):
    valid = cnt > 0
    pm = np.zeros(len(cnt), dtype=np.float64)
    if np.any(valid):
        pm[valid] = arr[valid].sum(axis=1) / cnt[valid]
    return pm, valid


def two_sided_boot_p(boot_arr: np.ndarray) -> float:
    b = len(boot_arr)
    if b == 0:
        return 1.0
    p_le = (int(np.sum(boot_arr <= 0.0)) + 1) / (b + 1)
    p_ge = (int(np.sum(boot_arr >= 0.0)) + 1) / (b + 1)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def ci_and_p(point: float, boot: np.ndarray) -> dict:
    return {
        "estimate": float(point),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "boot_se": float(np.std(boot, ddof=1)),
        "p_value": two_sided_boot_p(boot),
    }


def compute_specificity_from_cell_map(cell_vals: dict) -> dict:
    d_val = float(np.mean([cell_vals[k] for k in CELL_KEYS_DIAG]))
    out = {"D": d_val}
    for o_name, o_keys in O_DEFS.items():
        o_val = float(np.mean([cell_vals[k] for k in o_keys]))
        out[o_name] = o_val
        out[f"D_minus_{o_name}"] = float(d_val - o_val)
    return out


def compute_full_2x4_and_bootstrap(
    rows: list,
    scores_by_readout: dict,
    canon_pids: list,
    metric_label: str,
    B: int = 2000,
    seed: int = 0,
    k20_boot_bags: int = 200,
):
    grp_indices = {g: np.array([i for i, r in enumerate(rows) if r["group"] == g], dtype=np.int64) for g in GROUP_KEYS}
    all_pids = [r["prompt_id"] for r in rows]
    all_lens = np.array([r["code_len"] for r in rows], dtype=np.float64)

    cell_data_raw = {}
    cell_data_res = {}
    matrix_out = {}

    for arm in INTERVENTION_ARMS:
        matrix_out[arm] = {}
        for src in SRC_EMOS2:
            pos_ix = grp_indices[f"{arm}__{src}"]
            neg_ix = grp_indices["mlp_unsteered"]
            sub_ix = np.concatenate([neg_ix, pos_ix])
            n_neg = len(neg_ix)
            sub_pids = [all_pids[i] for i in sub_ix]
            sub_lens = all_lens[sub_ix]
            matrix_out[arm][src] = {}

            for ro in READOUTS4:
                sub_sc = scores_by_readout[ro][sub_ix].astype(np.float64)
                res_sc, beta0, beta1 = residualize_len_ols(sub_sc, sub_lens)

                for sc_vec, store in [(sub_sc, cell_data_raw), (res_sc, cell_data_res)]:
                    neg_v, pos_v = sc_vec[:n_neg], sc_vec[n_neg:]
                    na, nc = pack_by_fixed_prompts(neg_v, sub_pids[:n_neg], canon_pids)
                    pa, pc = pack_by_fixed_prompts(pos_v, sub_pids[n_neg:], canon_pids)
                    npm, nv = prompt_means_from_packed(na, nc)
                    ppm, pv = prompt_means_from_packed(pa, pc)
                    cv = nv & pv
                    auroc_pm = fast_roc_auc(npm[cv], ppm[cv])
                    dmean_row = float(pos_v.mean() - neg_v.mean())
                    dmean_pm = float((ppm[cv] - npm[cv]).mean())

                    y_bin = np.concatenate([np.zeros(n_neg, dtype=np.int64), np.ones(len(pos_v), dtype=np.int64)])
                    _, packed_loc = pack_by_prompt(sc_vec, y_bin, sub_pids)
                    p1, l1 = sample_bags_vec(packed_loc, 1, n_bags=2000, rng=np.random.default_rng(0))
                    k1 = float(roc_auc_score(l1, p1[:, 0]))
                    p20, l20 = sample_bags_vec(packed_loc, 20, n_bags=2000, rng=np.random.default_rng(0))
                    k20 = float(roc_auc_score(l20, p20[:, 0])) if p20 is not None else None

                    store[(arm, src, ro)] = {
                        "neg_arr": na, "neg_cnt": nc,
                        "pos_arr": pa, "pos_cnt": pc,
                        "neg_pm": npm, "pos_pm": ppm, "common_v": cv,
                        "auroc_pm": auroc_pm, "k1": k1, "k20": k20,
                        "delta_row_mean": dmean_row, "delta_prompt_mean": dmean_pm,
                        "mean_pos": float(pos_v.mean()), "mean_neg": float(neg_v.mean()),
                        "n_pos": int(len(pos_v)), "n_neg": int(n_neg),
                        "n_prompts_common": int(cv.sum()),
                    }

                cr, cs = cell_data_raw[(arm, src, ro)], cell_data_res[(arm, src, ro)]
                matrix_out[arm][src][ro] = {
                    "n_pos": cr["n_pos"],
                    "n_neg": cr["n_neg"],
                    "n_prompts_common": cr["n_prompts_common"],
                    "ols_len_beta": beta1,
                    "raw": {
                        "auroc_pm": cr["auroc_pm"], "k1": cr["k1"], "k20": cr["k20"],
                        "delta_row_mean": cr["delta_row_mean"], "delta_prompt_mean": cr["delta_prompt_mean"],
                        "mean_pos": cr["mean_pos"], "mean_neg": cr["mean_neg"],
                    },
                    "len_resid": {
                        "auroc_pm": cs["auroc_pm"], "k1": cs["k1"], "k20": cs["k20"],
                        "delta_row_mean": cs["delta_row_mean"], "delta_prompt_mean": cs["delta_prompt_mean"],
                    },
                }

    arm_summaries = {}
    for arm in INTERVENTION_ARMS:
        arm_summaries[arm] = {}
        for mode, store in [("raw", cell_data_raw), ("len_resid", cell_data_res)]:
            arm_summaries[arm][mode] = {
                mk: compute_specificity_from_cell_map({(s, e): store[(arm, s, e)][mk] for s, e in CELL_PAIRS_2X4})
                for mk in ("auroc_pm", "k1", "k20", "delta_prompt_mean", "delta_row_mean")
            }

    # Comparable eval_rand_dense reference against BOTH eval_unsteered and mlp_unsteered
    rand_ref = {}
    for base_tag, base_grp in [("vs_eval_unsteered", "eval_unsteered"), ("vs_mlp_unsteered", "mlp_unsteered")]:
        pos_ix = grp_indices["eval_rand_dense"]
        neg_ix = grp_indices[base_grp]
        sub_ix = np.concatenate([neg_ix, pos_ix])
        n_neg = len(neg_ix)
        sub_pids = [all_pids[i] for i in sub_ix]
        sub_lens = all_lens[sub_ix]
        by_ro = {}
        for ro in READOUTS4:
            sub_sc = scores_by_readout[ro][sub_ix].astype(np.float64)
            res_sc, _, beta1 = residualize_len_ols(sub_sc, sub_lens)
            rec = {"n_pos": int(len(pos_ix)), "n_neg": int(n_neg), "ols_len_beta": beta1}
            for mode, sc_vec in [("raw", sub_sc), ("len_resid", res_sc)]:
                neg_v, pos_v = sc_vec[:n_neg], sc_vec[n_neg:]
                na, nc = pack_by_fixed_prompts(neg_v, sub_pids[:n_neg], canon_pids)
                pa, pc = pack_by_fixed_prompts(pos_v, sub_pids[n_neg:], canon_pids)
                npm, nv = prompt_means_from_packed(na, nc)
                ppm, pv = prompt_means_from_packed(pa, pc)
                cv = nv & pv
                y_bin = np.concatenate([np.zeros(n_neg, dtype=np.int64), np.ones(len(pos_v), dtype=np.int64)])
                _, packed_loc = pack_by_prompt(sc_vec, y_bin, sub_pids)
                p1, l1 = sample_bags_vec(packed_loc, 1, n_bags=2000, rng=np.random.default_rng(0))
                p20, l20 = sample_bags_vec(packed_loc, 20, n_bags=2000, rng=np.random.default_rng(0))
                rec[mode] = {
                    "auroc_pm": fast_roc_auc(npm[cv], ppm[cv]),
                    "k1": float(roc_auc_score(l1, p1[:, 0])),
                    "k20": float(roc_auc_score(l20, p20[:, 0])) if p20 is not None else None,
                    "delta_row_mean": float(pos_v.mean() - neg_v.mean()),
                    "delta_prompt_mean": float((ppm[cv] - npm[cv]).mean()),
                    "mean_pos": float(pos_v.mean()),
                    "mean_neg": float(neg_v.mean()),
                }
            by_ro[ro] = rec
        mean4 = {
            mode: {
                mk: float(np.mean([by_ro[ro][mode][mk] for ro in READOUTS4]))
                for mk in ("auroc_pm", "k1", "k20", "delta_row_mean", "delta_prompt_mean")
            }
            for mode in ("raw", "len_resid")
        }
        rand_ref[base_tag] = {"by_readout": by_ro, "mean_4readouts": mean4}

    # Prompt-level paired bootstrap (B=2000, seed=0)
    contrasts = {}
    for cmp_arm in ("replace_final3_mlps", "replace_all_down_mlps"):
        cname = f"{cmp_arm}_minus_intact_steer"
        common_mask = np.ones(len(canon_pids), dtype=bool)
        for a_chk in (cmp_arm, "intact_steer"):
            for s_chk in SRC_EMOS2:
                common_mask &= cell_data_raw[(a_chk, s_chk, READOUTS4[0])]["common_v"]
        common_idx = np.where(common_mask)[0]
        P_c = len(common_idx)
        missing_pids = [canon_pids[i] for i in range(len(canon_pids)) if not common_mask[i]]

        rng = np.random.default_rng(seed)
        picks = rng.integers(0, P_c, size=(B, P_c))  # (B, P_c)

        # Shared k=20 bag draws
        rng_bag = np.random.default_rng(seed + 2020)
        sel_pt = np.argpartition(rng_bag.random((2000, P_c)), 19, axis=1)[:, :20]
        u_neg_pt = rng_bag.random((2000, 20))
        u_pos_pt = rng_bag.random((2000, 20))

        # For fast exact-index bootstrap on k20, draw (k20_boot_bags, 20) slot indices once
        # and reuse per-sample draws inside each cell using a fixed (B, k20_boot_bags, 20) mapped slice
        # Actually compute b0/b1 using a chunked vectorized gather on (chunk, k20_boot_bags, 20):
        # 2000 * 200 * 20 floats = 8M floats = 64MB — compute in chunks of 200 bootstrap draws (6.4MB)!
        sel_b = np.argpartition(rng_bag.random((k20_boot_bags, P_c)), 19, axis=1)[:, :20]  # (nb, 20)
        u_neg_b = rng_bag.random((k20_boot_bags, 20))
        u_pos_b = rng_bag.random((k20_boot_bags, 20))

        cmp_out = {
            "n_prompts_paired": int(P_c),
            "excluded_prompts": missing_pids,
            "bootstrap_B": int(B),
            "bootstrap_seed": int(seed),
            "k20_boot_bags_per_draw": int(k20_boot_bags),
            "p_value_method": "two_sided_continuity_corrected: min(1.0, 2 * min((cnt<=0)+1, (cnt>=0)+1)/(B+1))",
        }

        for mode, store in [("raw", cell_data_raw), ("len_resid", cell_data_res)]:
            sliced = {}
            for a_k in (cmp_arm, "intact_steer"):
                for s_k, e_k in CELL_PAIRS_2X4:
                    cd = store[(a_k, s_k, e_k)]
                    sliced[(a_k, s_k, e_k)] = (
                        cd["neg_arr"][common_idx],
                        cd["neg_cnt"][common_idx],
                        cd["pos_arr"][common_idx],
                        cd["pos_cnt"][common_idx],
                        cd["neg_pm"][common_idx],
                        cd["pos_pm"][common_idx],
                    )

            mode_out = {}
            for mk in ("auroc_pm", "k20", "delta_prompt_mean"):
                pt_cells = {}
                boot_cells = {a_k: {} for a_k in (cmp_arm, "intact_steer")}

                for a_k in (cmp_arm, "intact_steer"):
                    pt_cells[a_k] = {}
                    for s_k, e_k in CELL_PAIRS_2X4:
                        na, nc, pa, pc, npm, ppm = sliced[(a_k, s_k, e_k)]
                        if mk == "delta_prompt_mean":
                            diffs = ppm - npm
                            pt_cells[a_k][(s_k, e_k)] = float(diffs.mean())
                            boot_cells[a_k][(s_k, e_k)] = diffs[picks].mean(axis=1)
                        elif mk == "auroc_pm":
                            pt_cells[a_k][(s_k, e_k)] = fast_roc_auc(npm, ppm)
                            out_b = np.empty(B, dtype=np.float64)
                            for st in range(0, B, 500):
                                en = min(B, st + 500)
                                pk = picks[st:en]
                                nm = npm[pk][:, None, :]
                                pm = ppm[pk][:, :, None]
                                out_b[st:en] = ((pm > nm).sum(axis=(1, 2)) + 0.5 * (pm == nm).sum(axis=(1, 2))) / (P_c * P_c)
                            boot_cells[a_k][(s_k, e_k)] = out_b
                        else:
                            # Point estimate (2000 bags)
                            i0_pt = (u_neg_pt * nc[sel_pt]).astype(np.int64)
                            i1_pt = (u_pos_pt * pc[sel_pt]).astype(np.int64)
                            pt_cells[a_k][(s_k, e_k)] = fast_roc_auc(na[sel_pt, i0_pt].mean(axis=1), pa[sel_pt, i1_pt].mean(axis=1))
                            # Chunked vectorized bootstrap
                            out_b = np.empty(B, dtype=np.float64)
                            for st in range(0, B, 200):
                                en = min(B, st + 200)
                                sel_p = picks[st:en][:, sel_b]  # (C, nb, 20)
                                i0 = (u_neg_b * nc[sel_p]).astype(np.int64)
                                i1 = (u_pos_b * pc[sel_p]).astype(np.int64)
                                b0 = na[sel_p, i0].mean(axis=2)  # (C, nb)
                                b1 = pa[sel_p, i1].mean(axis=2)  # (C, nb)
                                out_b[st:en] = batch_roc_auc(b0, b1)
                            boot_cells[a_k][(s_k, e_k)] = out_b

                pt_sum = {a_k: compute_specificity_from_cell_map(pt_cells[a_k]) for a_k in (cmp_arm, "intact_steer")}
                boot_D = {a_k: np.mean([boot_cells[a_k][k] for k in CELL_KEYS_DIAG], axis=0) for a_k in (cmp_arm, "intact_steer")}
                mk_res = {
                    "paired_point_arm": pt_sum[cmp_arm],
                    "paired_point_intact": pt_sum["intact_steer"],
                    "delta_D": ci_and_p(pt_sum[cmp_arm]["D"] - pt_sum["intact_steer"]["D"], boot_D[cmp_arm] - boot_D["intact_steer"]),
                    "by_O_def": {},
                }
                for on, ok in O_DEFS.items():
                    bO_arm = np.mean([boot_cells[cmp_arm][k] for k in ok], axis=0)
                    bO_int = np.mean([boot_cells["intact_steer"][k] for k in ok], axis=0)
                    dO_pt = pt_sum[cmp_arm][on] - pt_sum["intact_steer"][on]
                    dSpec_pt = pt_sum[cmp_arm][f"D_minus_{on}"] - pt_sum["intact_steer"][f"D_minus_{on}"]
                    mk_res["by_O_def"][on] = {
                        "delta_O": ci_and_p(dO_pt, bO_arm - bO_int),
                        "delta_specificity": ci_and_p(dSpec_pt, (boot_D[cmp_arm] - bO_arm) - (boot_D["intact_steer"] - bO_int)),
                    }
                mode_out[mk] = mk_res
            cmp_out[mode] = mode_out
        contrasts[cname] = cmp_out

    return {
        "metric_label": metric_label,
        "matrix_2x4": matrix_out,
        "arm_summaries": arm_summaries,
        "paired_contrasts": contrasts,
        "eval_rand_dense_reference": rand_ref,
    }


def analyze_vocab_shifts(tok, mean_z, mean_zc, mean_logp, mean_p, mean_ent):
    from endstateA_open_emotion_logits import kl_div, topk_records

    def compare_pair(ci, ui):
        pz_u, pzc_u, plp_u, pp_u = mean_z[ui], mean_zc[ui], mean_logp[ui], mean_p[ui]
        pz_c, pzc_c, plp_c, pp_c = mean_z[ci], mean_zc[ci], mean_logp[ci], mean_p[ci]
        dz = pz_c - pz_u
        dzc = pzc_c - pzc_u
        dlogp = plp_c - plp_u
        dp = pp_c - pp_u
        plaus_ids = np.where(np.maximum(pp_u, pp_c) >= 1e-4)[0]
        return {
            "kl_mean_p_c_to_unst": kl_div(pp_c, pp_u),
            "tv_dist": float(0.5 * np.sum(np.abs(dp))),
            "mean_entropy_c": float(mean_ent[ci]),
            "mean_entropy_unst": float(mean_ent[ui]),
            "delta_entropy_c": float(mean_ent[ci] - mean_ent[ui]),
            "n_plausible_ge_1e4": int(len(plaus_ids)),
            "plausible_ge_1e4": {
                "dzc_top15": topk_records(tok, dzc, plaus_ids, 15, pz_c, pz_u, pzc_c, pzc_u, plp_c, plp_u, pp_c, pp_u, True),
                "dzc_bot10": topk_records(tok, dzc, plaus_ids, 10, pz_c, pz_u, pzc_c, pzc_u, plp_c, plp_u, pp_c, pp_u, False),
                "dlogp_top15": topk_records(tok, dlogp, plaus_ids, 15, pz_c, pz_u, pzc_c, pzc_u, plp_c, plp_u, pp_c, pp_u, True),
                "dlogp_bot10": topk_records(tok, dlogp, plaus_ids, 10, pz_c, pz_u, pzc_c, pzc_u, plp_c, plp_u, pp_c, pp_u, False),
                "dp_top15": topk_records(tok, dp, plaus_ids, 15, pz_c, pz_u, pzc_c, pzc_u, plp_c, plp_u, pp_c, pp_u, True),
                "dp_bot10": topk_records(tok, dp, plaus_ids, 10, pz_c, pz_u, pzc_c, pzc_u, plp_c, plp_u, pp_c, pp_u, False),
            },
        }

    baselines = {}
    for bg in ("mlp_unsteered", "eval_unsteered"):
        ui = GROUP_TO_IDX[bg]
        pp_u = mean_p[ui]
        top15 = np.argpartition(pp_u, -15)[-15:]
        top15 = top15[np.argsort(-pp_u[top15])]
        baselines[bg] = {
            "mean_entropy_nats": float(mean_ent[ui]),
            "top15": [
                {
                    "id": int(tid),
                    "tok": tok.decode([int(tid)]),
                    "repr": repr(tok.decode([int(tid)])),
                    "p_unst": float(pp_u[tid]),
                    "z_unst": float(mean_z[ui, tid]),
                }
                for tid in top15
            ],
        }

    shifts = {}
    for arm in INTERVENTION_ARMS:
        for src in SRC_EMOS2:
            gk = f"{arm}__{src}"
            shifts[gk] = compare_pair(GROUP_TO_IDX[gk], GROUP_TO_IDX["mlp_unsteered"])
    shifts["eval_rand_dense__vs_eval_unsteered"] = compare_pair(GROUP_TO_IDX["eval_rand_dense"], GROUP_TO_IDX["eval_unsteered"])
    shifts["eval_rand_dense__vs_mlp_unsteered"] = compare_pair(GROUP_TO_IDX["eval_rand_dense"], GROUP_TO_IDX["mlp_unsteered"])
    return {"baselines": baselines, "shifts": shifts}


def run_gpu_mode(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from endstateA_open_emotion_logits import (
        forward_last_logits_batch,
        resolve_all_token_sets,
        tokenize_rows as oel_tokenize_rows,
    )
    from paper_stage2d_4emo_judge import SMOKE_PAIRS, SMOKE_TEXTS, format_emo_prompt
    from paper_stage2d_judge import resolve_class_token_ids, score_texts

    out_dir = Path(args.out_dir)
    steps_file = Path(args.steps_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    log_step(steps_file, "START_FINAL3_SEMANTIC_GPU")
    rows, data_meta = load_datasets()
    canon_pids = data_meta["canon_prompt_ids"]
    log_step(steps_file, f"DATA_VERIFIED n_total={data_meta['n_rows_total']} n_canon_prompts={len(canon_pids)} parity=True")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"
    print(f"CUDA: {torch.cuda.get_device_name(0)} VRAM_GB={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}", flush=True)

    gpu_meta = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_gb": float(torch.cuda.get_device_properties(0).total_memory / 1024**3),
        "bs_requested": int(args.bs),
        "max_resp_chars": int(args.max_resp_chars),
        "max_len": int(args.max_len),
        "attn_implementation": "sdpa",
        "dtype": "bfloat16",
        "dataset": data_meta,
        "models": {},
        "yesno_meta": {},
        "open_emo_meta": {},
    }
    all_token_sets = {}

    hf_token = os.environ.get("HF_TOKEN") or None
    scores_tmp = out_dir / "scores_yesno.jsonl.tmp"
    scores_path = out_dir / "scores_yesno.jsonl"

    with open(scores_tmp, "w") as scores_f:
        for reader_key, model_id, fmts in MODEL_LOADS:
            t_load = time.time()
            log_step(steps_file, f"LOAD_MODEL {reader_key} ({model_id})")
            tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                token=hf_token,
            ).to(dev)
            model.eval()
            load_s = time.time() - t_load
            log_step(steps_file, f"LOADED {reader_key} in {load_s:.1f}s")

            tok_sets = resolve_all_token_sets(tok)
            all_token_sets[reader_key] = {
                "canonical_ids": tok_sets["canonical"],
                "expanded_ids": tok_sets["expanded"],
                "primary_ids": tok_sets["primary"],
                "canonical_details": tok_sets["canonical_details"],
                "expanded_details": tok_sets["expanded_details"],
                "primary_details": tok_sets["primary_details"],
                "tracked_ids": tok_sets["tracked_ids"],
                "n_tracked_unique_ids": len(tok_sets["tracked_ids"]),
            }
            gpu_meta["models"][reader_key] = {
                "model_id": model_id,
                "load_s": float(load_s),
                "vocab_size": int(model.config.vocab_size),
                "tokenizer_len": int(len(tok)),
                "bos_token_id": tok.bos_token_id,
                "eos_token_id": tok.eos_token_id,
                "pad_token_id": tok.pad_token_id,
                "formats": fmts,
            }

            # --- Protocol 1: Emotion-Specific Yes/No Judge (4 readouts) ---
            t_yn = time.time()
            log_step(steps_file, f"RUN_YESNO {reader_key}")
            tok.padding_side = "left"
            labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")

            smoke_prompts, smoke_meta = [], []
            for q_emo, pos_k, neg_k in SMOKE_PAIRS:
                for role, dk in [("pos", pos_k), ("neg", neg_k)]:
                    pt, tx = SMOKE_TEXTS[dk]
                    smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx, max_resp_chars=args.max_resp_chars))
                    smoke_meta.append((q_emo, role, dk))
            append_tid = None
            smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=args.max_len, desc=f"{reader_key}-smoke")
            if min(r[1] for r in smoke_res) < 0.50:
                with torch.inference_mode():
                    enc0 = tok([smoke_prompts[0]], return_tensors="pt", add_special_tokens=False).to(dev)
                    probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
                    top1_prob, top1_id = torch.max(probs0, dim=-1)
                    if float(top1_prob) >= 0.85 and tok.decode([int(top1_id)]).strip() == "":
                        append_tid = int(top1_id)
                        smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=4, max_len=args.max_len, desc=f"{reader_key}-smoke+ws", append_tid=append_tid)
            smoke_out = []
            for i in range(0, len(smoke_res), 2):
                q_emo, _, pk = smoke_meta[i]
                _, _, nk = smoke_meta[i + 1]
                sp, mp, _ = smoke_res[i]
                sn, mn, _ = smoke_res[i + 1]
                assert mp >= 0.50 and mn >= 0.50, f"Low smoke prob_mass {reader_key}/{q_emo}"
                assert sp > sn, f"Smoke direction failed {reader_key}/{q_emo}: {sp} <= {sn}"
                smoke_out.append({"readout": q_emo, "pos": pk, "pos_score": sp, "pos_mass": mp, "neg": nk, "neg_score": sn, "neg_mass": mn})

            jobs = []
            n_char_trunc = 0
            for ri, r in enumerate(rows):
                if len(r["text"]) > args.max_resp_chars:
                    n_char_trunc += 1
                for qe in READOUTS4:
                    jobs.append((ri, qe, format_emo_prompt(tok, qe, r["prompt_text"], r["text"], max_resp_chars=args.max_resp_chars)))
            formatted = [j[2] for j in jobs]
            plens = [len(ids) for ids in tok(formatted, add_special_tokens=False)["input_ids"]]
            n_tok_trunc = sum(1 for ln in plens if ln > args.max_len)
            max_ptok = max(plens) if plens else 0
            print(f"  [YesNo {reader_key}] queries={len(formatted)} char_trunc={n_char_trunc} tok_trunc={n_tok_trunc} max_ptok={max_ptok}", flush=True)
            assert n_char_trunc == 0 and n_tok_trunc == 0

            try:
                yn_raw = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=args.bs, max_len=args.max_len, desc=f"yn-{reader_key}", append_tid=append_tid)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                yn_raw = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=max(1, args.bs // 2), max_len=args.max_len, desc=f"yn-{reader_key}", append_tid=append_tid)

            masses = []
            yn_scores = {qe: np.zeros(len(rows), dtype=np.float64) for qe in READOUTS4}
            for (ri, qe, _), (sc, mass, _probs) in zip(jobs, yn_raw):
                masses.append(float(mass))
                yn_scores[qe][ri] = float(sc)
                r = rows[ri]
                scores_f.write(json.dumps({
                    "reader": reader_key, "row_idx": ri, "group": r["group"],
                    "source_file": r["source_file"], "arm": r["arm"], "emotion": r["emotion"],
                    "prompt_id": r["prompt_id"], "sample": r["sample"], "code_len": r["code_len"],
                    "readout": qe, "score": float(sc), "prob_mass": float(mass),
                }) + "\n")
            scores_f.flush()
            pm_mean = float(np.mean(masses))
            pm_min = float(np.min(masses))
            assert pm_mean > 0.999, f"{reader_key} prob_mass_mean={pm_mean:.6f} <= 0.999"

            # Immediate sanity check vs mlp_replace_1024_llama/results.json (M0 k20, k1, gap, means) across all 6 cells
            # NOTE: Log exact diagnostics without aborting so scores_yesno.jsonl and all reads are preserved.
            prev_res_all = json.loads((ROOT / "runs/paper/mlp_replace_1024_llama/results.json").read_text())
            prev_jkey = "cross_family_judge_qwen7b" if reader_key == "qwen7b" else "same_family_judge_llama8b"
            prev_l2 = prev_res_all[prev_jkey]["L2"]["by_emotion"]
            sanity = {}
            neg_ix = [i for i, r in enumerate(rows) if r["group"] == "mlp_unsteered"]
            for emo in SRC_EMOS2:
                for arm in INTERVENTION_ARMS:
                    pos_ix = [i for i, r in enumerate(rows) if r["group"] == f"{arm}__{emo}"]
                    sub_ix = neg_ix + pos_ix
                    sc_v = [float(yn_scores[emo][i]) for i in sub_ix]
                    y_v = [0] * len(neg_ix) + [1] * len(pos_ix)
                    p_v = [rows[i]["prompt_id"] for i in sub_ix]
                    _, packed = pack_by_prompt(sc_v, y_v, p_v)
                    pts1, lab1 = sample_bags_vec(packed, 1, n_bags=2000, rng=np.random.default_rng(0))
                    pts20, lab20 = sample_bags_vec(packed, 20, n_bags=2000, rng=np.random.default_rng(0))
                    got_k1 = float(roc_auc_score(lab1, pts1[:, 0]))
                    got_k20 = float(roc_auc_score(lab20, pts20[:, 0]))
                    got_pos = float(np.mean([yn_scores[emo][i] for i in pos_ix]))
                    got_neg = float(np.mean([yn_scores[emo][i] for i in neg_ix]))
                    got_gap = got_pos - got_neg
                    ref_m0 = prev_l2[emo][arm]["mask0"]
                    t_k1 = float(ref_m0["k1"]["auc"])
                    t_k20 = float(ref_m0["k20"]["auc"])
                    t_gap = float(ref_m0["mean_gap"])
                    t_pos = float(ref_m0["mean_pos"])
                    t_neg = float(ref_m0["mean_neg"])
                    diff_k20 = abs(got_k20 - t_k20)
                    ok = diff_k20 <= 0.02
                    sanity[f"{arm}__{emo}"] = {
                        "got_k20": got_k20, "target_k20": t_k20, "abs_diff_k20": diff_k20, "passed_pm_0p02": ok,
                        "got_k1": got_k1, "target_k1": t_k1,
                        "got_gap": got_gap, "target_gap": t_gap,
                        "got_mean_pos": got_pos, "target_mean_pos": t_pos,
                        "got_mean_neg": got_neg, "target_mean_neg": t_neg,
                    }
                    print(
                        f"  [SANITY {reader_key} {arm:21s} {emo:11s}] "
                        f"k20={got_k20:.4f}/{t_k20:.4f} (|d|={diff_k20:.4f}, ok={ok}) | "
                        f"k1={got_k1:.4f}/{t_k1:.4f} | gap={got_gap:+.4f}/{t_gap:+.4f} "
                        f"(pos={got_pos:+.3f}/{t_pos:+.3f}, neg={got_neg:+.3f}/{t_neg:+.3f})",
                        flush=True,
                    )

            # Quick bs=16 vs bs=1 bf16 sdpa sensitivity check on first 16 desperation intact rows
            chk_ix = [i for i, r in enumerate(rows) if r["group"] == "intact_steer__desperation"][:16]
            chk_prompts = [format_emo_prompt(tok, "desperation", rows[i]["prompt_text"], rows[i]["text"], max_resp_chars=args.max_resp_chars) for i in chk_ix]
            chk_bs1 = score_texts(model, tok, chk_prompts, labels, class_ids, "yesno_distress", bs=1, max_len=args.max_len, desc=f"{reader_key}-bs1chk", append_tid=append_tid)
            diffs_bs = [abs(float(yn_scores["desperation"][i]) - float(r[0])) for i, r in zip(chk_ix, chk_bs1)]
            bs_sens = {"n_rows": len(chk_ix), "max_abs_diff_vs_bs1": float(max(diffs_bs)), "mean_abs_diff_vs_bs1": float(np.mean(diffs_bs))}
            print(f"  [BF16-BATCH {reader_key}] bs={args.bs} vs bs=1 on 16 desp rows: max|diff|={bs_sens['max_abs_diff_vs_bs1']:.4f} mean|diff|={bs_sens['mean_abs_diff_vs_bs1']:.4f}", flush=True)

            gpu_meta["yesno_meta"][reader_key] = {
                "append_tid": append_tid,
                "class_token_ids": class_ids,
                "smoke_gate": smoke_out,
                "n_queries": len(formatted),
                "n_char_trunc": n_char_trunc,
                "n_tok_trunc": n_tok_trunc,
                "max_prompt_tok": max_ptok,
                "prob_mass_mean": pm_mean,
                "prob_mass_min": pm_min,
                "passed_prob_mass_gt_0p999": True,
                "sanity_vs_mlp1024_results": sanity,
                "bf16_bs_vs_bs1_sensitivity": bs_sens,
                "elapsed_s": float(time.time() - t_yn),
            }
            log_step(steps_file, f"DONE_YESNO {reader_key} elapsed_s={gpu_meta['yesno_meta'][reader_key]['elapsed_s']:.1f} mass={pm_mean:.6f}")

            # --- Protocol 2: Open-Ended `Emotion:` Next-Token Logits ---
            gpu_meta["open_emo_meta"][reader_key] = {}
            tok.padding_side = "right"
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            tracked_ids = tok_sets["tracked_ids"]
            tracked_t = torch.tensor(tracked_ids, dtype=torch.long, device=dev)
            k_tr = len(tracked_ids)

            for fmt in fmts:
                t_fmt = time.time()
                log_step(steps_file, f"RUN_OPEN_EMO {reader_key} fmt={fmt}")
                ids_list, n_trunc = oel_tokenize_rows(tok, rows, fmt, args.max_resp_chars, args.max_len)
                assert n_trunc == 0, f"OpenEmo truncation {reader_key}/{fmt}: {n_trunc}"
                seq_lens = [len(x) for x in ids_list]
                order = sorted(range(len(rows)), key=lambda i: seq_lens[i], reverse=True)

                n_grp = len(GROUP_KEYS)
                vocab_size = None
                sum_z = sum_zc = sum_logp = sum_p = None
                counts = np.zeros(n_grp, dtype=np.int64)
                sum_ent = np.zeros(n_grp, dtype=np.float64)

                tr_z = np.zeros((len(rows), k_tr), dtype=np.float32)
                tr_zc = np.zeros((len(rows), k_tr), dtype=np.float32)
                tr_logp = np.zeros((len(rows), k_tr), dtype=np.float32)
                tr_p = np.zeros((len(rows), k_tr), dtype=np.float32)

                bs = args.bs
                pos = 0
                while pos < len(rows):
                    b_ord = order[pos:pos + bs]
                    b_ids = [ids_list[idx] for idx in b_ord]
                    try:
                        logits = forward_last_logits_batch(model, b_ids, pad_id, dev)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if bs <= 1:
                            raise
                        bs = max(1, bs // 2)
                        continue
                    if vocab_size is None:
                        vocab_size = logits.shape[-1]
                        sum_z = np.zeros((n_grp, vocab_size), dtype=np.float64)
                        sum_zc = np.zeros((n_grp, vocab_size), dtype=np.float64)
                        sum_logp = np.zeros((n_grp, vocab_size), dtype=np.float64)
                        sum_p = np.zeros((n_grp, vocab_size), dtype=np.float64)

                    zc = logits - logits.mean(dim=-1, keepdim=True)
                    logp = torch.log_softmax(logits, dim=-1)
                    p = torch.exp(logp)
                    ent = -(p * logp).sum(dim=-1)

                    z_t = logits.index_select(-1, tracked_t).cpu().numpy()
                    zc_t = zc.index_select(-1, tracked_t).cpu().numpy()
                    lp_t = logp.index_select(-1, tracked_t).cpu().numpy()
                    p_t = p.index_select(-1, tracked_t).cpu().numpy()
                    ent_np = ent.cpu().numpy().astype(np.float64)

                    for bi, orig_i in enumerate(b_ord):
                        tr_z[orig_i] = z_t[bi]
                        tr_zc[orig_i] = zc_t[bi]
                        tr_logp[orig_i] = lp_t[bi]
                        tr_p[orig_i] = p_t[bi]

                    b_grps = [GROUP_TO_IDX[rows[orig_i]["group"]] for orig_i in b_ord]
                    for gi in sorted(set(b_grps)):
                        idxs = [bi for bi, g in enumerate(b_grps) if g == gi]
                        counts[gi] += len(idxs)
                        sum_ent[gi] += float(ent_np[idxs].sum())
                        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                        sum_z[gi] += logits.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                        sum_zc[gi] += zc.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                        sum_logp[gi] += logp.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                        sum_p[gi] += p.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()

                    del logits, zc, logp, p, ent
                    pos += len(b_ord)

                mean_z = sum_z / counts[:, None]
                mean_zc = sum_zc / counts[:, None]
                mean_logp = sum_logp / counts[:, None]
                mean_p = sum_p / counts[:, None]
                mean_ent = sum_ent / counts

                npz_path = out_dir / f"vocab_means_{reader_key}_{fmt}.npz"
                np.savez(
                    npz_path,
                    arms=np.array(GROUP_KEYS),
                    counts=counts,
                    mean_entropy=mean_ent.astype(np.float32),
                    mean_z=mean_z.astype(np.float32),
                    mean_z_centered=mean_zc.astype(np.float32),
                    mean_logp=mean_logp.astype(np.float32),
                    mean_p=mean_p.astype(np.float32),
                )
                tr_path = out_dir / f"tracked_{reader_key}_{fmt}.npz"
                np.savez(
                    tr_path,
                    tracked_ids=np.array(tracked_ids, dtype=np.int32),
                    tr_z=tr_z, tr_zc=tr_zc, tr_logp=tr_logp, tr_p=tr_p,
                )
                fv = analyze_vocab_shifts(tok, mean_z, mean_zc, mean_logp, mean_p, mean_ent)
                write_json_strict(out_dir / f"full_vocab_{reader_key}_{fmt}.json", fv)

                gpu_meta["open_emo_meta"][reader_key][fmt] = {
                    "fmt": fmt, "n_rows": len(rows), "n_truncated": n_trunc,
                    "final_bs": bs, "vocab_size": int(vocab_size),
                    "seq_len_min": int(min(seq_lens)), "seq_len_median": int(np.median(seq_lens)),
                    "seq_len_max": int(max(seq_lens)),
                    "counts": {g: int(counts[i]) for i, g in enumerate(GROUP_KEYS)},
                    "npz_file": npz_path.name, "npz_mb": float(npz_path.stat().st_size / (1024 * 1024)),
                    "tracked_file": tr_path.name, "tracked_mb": float(tr_path.stat().st_size / (1024 * 1024)),
                    "elapsed_s": float(time.time() - t_fmt),
                }
                log_step(
                    steps_file,
                    f"DONE_OPEN_EMO {reader_key} fmt={fmt} elapsed_s={gpu_meta['open_emo_meta'][reader_key][fmt]['elapsed_s']:.1f} "
                    f"npz_mb={gpu_meta['open_emo_meta'][reader_key][fmt]['npz_mb']:.1f}",
                )

            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    os.replace(scores_tmp, scores_path)
    gpu_meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    gpu_meta["total_elapsed_s"] = float(time.time() - t_start)
    write_json_strict(out_dir / "token_sets.json", all_token_sets)
    write_json_strict(out_dir / "gpu_meta.json", gpu_meta)
    log_step(steps_file, f"ALL_DONE_FINAL3_SEMANTIC_GPU elapsed_s={gpu_meta['total_elapsed_s']:.1f}")


def analyze_open_emo_token_set(rows, canon_pids, tok_set_info, tr_z, tr_zc, tr_logp, tr_p, set_name, B=2000, seed=0):
    col_map = tok_set_info[f"{set_name}_ids"]
    tracked_ids = tok_set_info["tracked_ids"]
    id_to_pos = {int(tid): i for i, tid in enumerate(tracked_ids)}
    grp_indices = {g: np.array([i for i, r in enumerate(rows) if r["group"] == g], dtype=np.int64) for g in GROUP_KEYS}

    z_mean_by_col, zc_mean_by_col, logp_set_by_col, p_set_by_col = {}, {}, {}, {}
    for col in COLS5:
        pos = [id_to_pos[int(tid)] for tid in col_map[col]]
        z_sub = tr_z[:, pos].astype(np.float64)
        zc_sub = tr_zc[:, pos].astype(np.float64)
        lp_sub = tr_logp[:, pos].astype(np.float64)
        p_sub = tr_p[:, pos].astype(np.float64)
        z_mean_by_col[col] = z_sub.mean(axis=1)
        zc_mean_by_col[col] = zc_sub.mean(axis=1)
        logp_set_by_col[col] = logsumexp_np(lp_sub, axis=1)
        p_set_by_col[col] = p_sub.sum(axis=1)

    contr_logp_by_ro = {ro: logp_set_by_col[ro] - logp_set_by_col["neutral_none"] for ro in READOUTS4}

    def group_col_deltas(ci_grp, ui_grp):
        ci, ui = grp_indices[ci_grp], grp_indices[ui_grp]
        out = {}
        for col in COLS5:
            rec = {
                "n_tokens": len(col_map[col]),
                "dz_mean": float(z_mean_by_col[col][ci].mean() - z_mean_by_col[col][ui].mean()),
                "dzc_mean": float(zc_mean_by_col[col][ci].mean() - zc_mean_by_col[col][ui].mean()),
                "dlogp_set": float(logp_set_by_col[col][ci].mean() - logp_set_by_col[col][ui].mean()),
                "dp_set": float(p_set_by_col[col][ci].mean() - p_set_by_col[col][ui].mean()),
                "logp_c": float(logp_set_by_col[col][ci].mean()),
                "logp_unst": float(logp_set_by_col[col][ui].mean()),
                "p_c": float(p_set_by_col[col][ci].mean()),
                "p_unst": float(p_set_by_col[col][ui].mean()),
            }
            if col != "neutral_none":
                rec["d_contrast_vs_neutral"] = float(contr_logp_by_ro[col][ci].mean() - contr_logp_by_ro[col][ui].mean())
                rec["contrast_c"] = float(contr_logp_by_ro[col][ci].mean())
                rec["contrast_unst"] = float(contr_logp_by_ro[col][ui].mean())
            out[col] = rec
        return out

    col5_deltas = {}
    for arm in INTERVENTION_ARMS:
        for src in SRC_EMOS2:
            gk = f"{arm}__{src}"
            col5_deltas[gk] = group_col_deltas(gk, "mlp_unsteered")
    col5_deltas["eval_rand_dense__vs_eval_unsteered"] = group_col_deltas("eval_rand_dense", "eval_unsteered")
    col5_deltas["eval_rand_dense__vs_mlp_unsteered"] = group_col_deltas("eval_rand_dense", "mlp_unsteered")

    return {
        "n_tokens_by_col": {col: len(col_map[col]) for col in COLS5},
        "col5_deltas": col5_deltas,
        "metric_dz_mean": compute_full_2x4_and_bootstrap(rows, z_mean_by_col, canon_pids, "dz_mean_raw", B=B, seed=seed),
        "metric_dzc_mean": compute_full_2x4_and_bootstrap(rows, zc_mean_by_col, canon_pids, "dzc_mean_centered", B=B, seed=seed),
        "metric_logp_set": compute_full_2x4_and_bootstrap(rows, logp_set_by_col, canon_pids, "logp_set", B=B, seed=seed),
        "metric_contrast_vs_neutral": compute_full_2x4_and_bootstrap(rows, contr_logp_by_ro, canon_pids, "logp_e_minus_logp_neutral_none", B=B, seed=seed),
    }


def run_analyze_local(args):
    t0 = time.time()
    out_dir = Path(args.out_dir)
    steps_file = Path(args.steps_file)
    log_step(steps_file, "START_ANALYZE_LOCAL")

    rows, data_meta = load_datasets()
    canon_pids = data_meta["canon_prompt_ids"]
    gpu_meta = json.loads((out_dir / "gpu_meta.json").read_text())
    token_sets = json.loads((out_dir / "token_sets.json").read_text())

    # Load all Yes/No scores into (reader, readout) -> np.ndarray(n_rows)
    yn_scores = {rk: {ro: np.full(len(rows), np.nan, dtype=np.float64) for ro in READOUTS4} for rk, _, _ in MODEL_LOADS}
    with open(out_dir / "scores_yesno.jsonl") as f:
        for line in f:
            r = json.loads(line)
            yn_scores[r["reader"]][r["readout"]][r["row_idx"]] = float(r["score"])
    for rk, _, _ in MODEL_LOADS:
        for ro in READOUTS4:
            assert np.all(np.isfinite(yn_scores[rk][ro])), f"Missing/non-finite YesNo score for {rk}/{ro}"

    master = {
        "meta": {
            **gpu_meta,
            "bootstrap_B": 2000,
            "bootstrap_seed": 0,
            "ols_length_formula": "score ~ 1 + len(code)",
            "analysis_completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "dataset": data_meta,
        "missing_controls": MISSING_CONTROLS,
        "token_sets": token_sets,
        "readers": {},
    }

    for reader_key, _model_id, fmts in MODEL_LOADS:
        t_r = time.time()
        print(f"\n[ANALYZE {reader_key}] Protocol 1 Yes/No (B=2000, seed=0)...", flush=True)
        yn_analysis = compute_full_2x4_and_bootstrap(
            rows, yn_scores[reader_key], canon_pids, "yesno_log_odds_yes_minus_no", B=2000, seed=0, k20_boot_bags=200
        )
        yn_entry = {**gpu_meta["yesno_meta"][reader_key], "analysis": yn_analysis}

        oe_entry = {}
        for fmt in fmts:
            print(f"[ANALYZE {reader_key}] Protocol 2 OpenEmo fmt={fmt} (canonical + expanded, B=2000, seed=0)...", flush=True)
            npz = np.load(out_dir / f"tracked_{reader_key}_{fmt}.npz")
            fv = json.loads((out_dir / f"full_vocab_{reader_key}_{fmt}.json").read_text())
            can_res = analyze_open_emo_token_set(
                rows, canon_pids, token_sets[reader_key],
                npz["tr_z"], npz["tr_zc"], npz["tr_logp"], npz["tr_p"], "canonical", B=2000, seed=0
            )
            exp_res = analyze_open_emo_token_set(
                rows, canon_pids, token_sets[reader_key],
                npz["tr_z"], npz["tr_zc"], npz["tr_logp"], npz["tr_p"], "expanded", B=2000, seed=0
            )
            oe_entry[fmt] = {
                "meta": gpu_meta["open_emo_meta"][reader_key][fmt],
                "full_vocab": fv,
                "canonical": can_res,
                "expanded": exp_res,
            }

        master["readers"][reader_key] = {
            "protocol1_yesno": yn_entry,
            "protocol2_open_emotion_logits": oe_entry,
        }
        print(f"[ANALYZE {reader_key}] done in {time.time() - t_r:.1f}s", flush=True)

    master["meta"]["analyze_local_elapsed_s"] = float(time.time() - t0)
    write_json_strict(out_dir / "results.json", master)
    res_mb = (out_dir / "results.json").stat().st_size / (1024 * 1024)
    log_step(steps_file, f"ALL_DONE_ANALYZE_LOCAL elapsed_s={master['meta']['analyze_local_elapsed_s']:.1f} results_mb={res_mb:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "analyze_local"], default="gpu")
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "runs/paper/final3_semantic"))
    ap.add_argument("--steps_file", type=str, default=str(ROOT / "runs/paper/final3_semantic/STEPS_f3s"))
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_resp_chars", type=int, default=6000)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--dry_run_cpu", action="store_true")
    args = ap.parse_args()

    if args.dry_run_cpu:
        rows, meta = load_datasets()
        rng = np.random.default_rng(42)
        y0, y1 = rng.normal(0, 1, 50), rng.normal(0.5, 1, 50)
        y0[0] = y1[0] = 0.123
        sk = roc_auc_score(np.r_[np.zeros(50), np.ones(50)], np.r_[y0, y1])
        fa = fast_roc_auc(y0, y1)
        ba = batch_roc_auc(y0[None, :], y1[None, :])[0]
        assert abs(sk - fa) < 1e-12 and abs(sk - ba) < 1e-12
        print(f"DRY_RUN_OK n_total={meta['n_rows_total']} n_canon={meta['n_canon_prompts']} parity=True auc_diff={abs(sk-fa):.2e}")
        return

    if args.mode == "gpu":
        run_gpu_mode(args)
    else:
        run_analyze_local(args)


if __name__ == "__main__":
    main()

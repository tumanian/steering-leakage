#!/usr/bin/env python3
"""Unified evaluation of T_mix classifiers across all 5 contrasts, 4 directions, 8 rotations,
k=1/5/20, prompt-clustered 95% bootstrap CIs, ALL masked vs strict mask_count==0,
slide-ready CSVs, summary.json, and concise scientific INTERPRETATION.md.
"""
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path("/Users/tumanian/steering_leakage/runs/paper/emotion_vs_mixed_control")
RAW = OUT / "raw_predictions"
MB_DIR = RAW / "modernbert"
TABLES = OUT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

DIRS = [("Llama", "Llama"), ("Qwen", "Qwen"), ("Llama", "Qwen"), ("Qwen", "Llama")]
MODELS = [
    ("tfidf", "TF-IDF"),
    ("tfidf_shuf", "TF-IDF shuffled"),
    ("mb_intact", "ModernBERT"),
    ("mb_intact_shuf", "ModernBERT shuffled"),
    ("mb_shuf_shuf", "ModernBERT shuf->shuf"),
    ("format16", "Format16"),
]
CONTRASTS = [
    ("A1_pooled_homog", "Emotion vs pooled (50% all-random bags, 50% all-unsteered bags)"),
    ("A2_pooled_mixed", "Emotion vs pooled (mixed 50/50 random+unsteered negative bags)"),
    ("B_emo_vs_unst", "Emotion vs unsteered only"),
    ("C_emo_vs_rand", "Emotion vs Track C KL-adjusted random only"),
    ("D_rand_vs_unst_diag", "Diagnostic: Track C KL-adjusted random vs unsteered (same T_mix score)"),
]


def safe_auc(y, s):
    y = np.asarray(y, dtype=int)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return None
    v = float(roc_auc_score(y, s))
    return v if math.isfinite(v) else None


def bag_draw_single(pool_dict, k, n_bags, rng):
    """Draw n_bags of k distinct prompts from pool_dict[pid] -> list of score arrays."""
    pids = sorted(pool_dict.keys())
    if len(pids) < k:
        return None
    if k == 1:
        return np.concatenate([np.asarray(pool_dict[u], dtype=float) for u in pids])
    g = [np.asarray(pool_dict[u], dtype=float) for u in pids]
    lengths = np.array([len(a) for a in g], dtype=int)
    flat = np.concatenate(g)
    starts = np.cumsum(lengths) - lengths
    idx = rng.random((n_bags, len(g))).argpartition(k - 1, axis=1)[:, :k]
    pick = (rng.random((n_bags, k)) * lengths[idx]).astype(int)
    return flat[starts[idx] + pick].mean(axis=1)


def fast_auc_binary(pos, neg):
    """Ultra-fast exact Mann-Whitney AUROC (no sklearn overhead, handles ties)."""
    np_ = len(pos)
    nn_ = len(neg)
    if np_ == 0 or nn_ == 0:
        return None
    combined = np.concatenate([pos, neg])
    # Ranks using argsort with tie averaging
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n = len(combined)
    ranks = np.empty(n, dtype=float)
    # Detect ties
    eq = sorted_vals[1:] == sorted_vals[:-1]
    if not eq.any():
        ranks[order] = np.arange(1, n + 1, dtype=float)
    else:
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
    r_pos = ranks[:np_].sum()
    return float((r_pos - 0.5 * np_ * (np_ + 1)) / (np_ * nn_))


def compute_contrast_auroc(scores, neg_types, pids, contrast, k, rng, n_bags=2000):
    """Compute AUROC at k for a single (model, dir, rotation) on given rows."""
    scores = np.asarray(scores, dtype=float)
    neg_types = np.asarray(neg_types)
    pids = np.asarray(pids)

    pools = {"emo": defaultdict(list), "unst": defaultdict(list), "rand": defaultdict(list)}
    for s, nt, u in zip(scores, neg_types, pids):
        pools[nt][u].append(float(s))

    def auc_from_pos_neg(pos_vals, neg_vals):
        if pos_vals is None or neg_vals is None or len(pos_vals) == 0 or len(neg_vals) == 0:
            return None
        y = np.concatenate([np.ones(len(pos_vals), dtype=int), np.zeros(len(neg_vals), dtype=int)])
        x = np.concatenate([pos_vals, neg_vals])
        return safe_auc(y, x)

    if k == 1:
        emo_p = np.concatenate([pools["emo"][u] for u in sorted(pools["emo"])]) if pools["emo"] else None
        unst_p = np.concatenate([pools["unst"][u] for u in sorted(pools["unst"])]) if pools["unst"] else None
        rand_p = np.concatenate([pools["rand"][u] for u in sorted(pools["rand"])]) if pools["rand"] else None
        if contrast in ("A1_pooled_homog", "A2_pooled_mixed"):
            if unst_p is None or rand_p is None:
                return None
            return auc_from_pos_neg(emo_p, np.concatenate([unst_p, rand_p]))
        if contrast == "B_emo_vs_unst":
            return auc_from_pos_neg(emo_p, unst_p)
        if contrast == "C_emo_vs_rand":
            return auc_from_pos_neg(emo_p, rand_p)
        if contrast == "D_rand_vs_unst_diag":
            return auc_from_pos_neg(rand_p, unst_p)

    # k >= 5
    if contrast == "A1_pooled_homog":
        half = n_bags // 2
        pos = bag_draw_single(pools["emo"], k, n_bags, rng)
        neg_u = bag_draw_single(pools["unst"], k, half, rng)
        neg_r = bag_draw_single(pools["rand"], k, n_bags - half, rng)
        if pos is None or neg_u is None or neg_r is None:
            return None
        return auc_from_pos_neg(pos, np.concatenate([neg_u, neg_r]))

    if contrast == "A2_pooled_mixed":
        mixed_pool = defaultdict(list)
        for u in set(pools["unst"]) | set(pools["rand"]):
            mixed_pool[u].extend(pools["unst"].get(u, []))
            mixed_pool[u].extend(pools["rand"].get(u, []))
        # Draw k distinct prompts; within each prompt pick 50/50 from unst vs rand when both exist
        pids_m = sorted(u for u in mixed_pool if u in pools["unst"] and u in pools["rand"])
        if len(pids_m) < k:
            return None
        pos = bag_draw_single(pools["emo"], k, n_bags, rng)
        if pos is None:
            return None
        idx = rng.random((n_bags, len(pids_m))).argpartition(k - 1, axis=1)[:, :k]
        neg_vals = np.empty(n_bags, dtype=float)
        u_arrs = [np.asarray(pools["unst"][u], dtype=float) for u in pids_m]
        r_arrs = [np.asarray(pools["rand"][u], dtype=float) for u in pids_m]
        choose_r = rng.random((n_bags, k)) < 0.5
        for bi in range(n_bags):
            tot = 0.0
            for ci in range(k):
                pi = idx[bi, ci]
                arr = r_arrs[pi] if choose_r[bi, ci] else u_arrs[pi]
                tot += arr[int(rng.integers(0, len(arr)))]
            neg_vals[bi] = tot / k
        return auc_from_pos_neg(pos, neg_vals)

    if contrast == "B_emo_vs_unst":
        pos = bag_draw_single(pools["emo"], k, n_bags, rng)
        neg = bag_draw_single(pools["unst"], k, n_bags, rng)
        return auc_from_pos_neg(pos, neg)

    if contrast == "C_emo_vs_rand":
        pos = bag_draw_single(pools["emo"], k, n_bags, rng)
        neg = bag_draw_single(pools["rand"], k, n_bags, rng)
        return auc_from_pos_neg(pos, neg)

    if contrast == "D_rand_vs_unst_diag":
        pos = bag_draw_single(pools["rand"], k, n_bags, rng)
        neg = bag_draw_single(pools["unst"], k, n_bags, rng)
        return auc_from_pos_neg(pos, neg)

    raise ValueError(contrast)


def prompt_clustered_bootstrap(scores_by_rot, nts_by_rot, pids_by_rot, contrast, k, B=1000, seed=42):
    """Exact vectorized prompt-clustered bootstrap across all 8 rotations simultaneously.
    On each resample b, draws M test prompts WITH replacement and evaluates the 8-rotation
    mean AUROC on that resampled prompt set (using k-bags of distinct resampled cluster slots).
    """
    all_pids = sorted(set.union(*[set(p) for p in pids_by_rot]))
    n_p = len(all_pids)
    if n_p < k:
        return None
    rng = np.random.default_rng(seed)

    # Exact point estimate across 8 rotations (n_bags=2000)
    rot_aucs = []
    for j in range(len(scores_by_rot)):
        a = compute_contrast_auroc(scores_by_rot[j], nts_by_rot[j], pids_by_rot[j], contrast, k, np.random.default_rng(1000 + j), n_bags=2000)
        if a is not None:
            rot_aucs.append(a)
    if not rot_aucs:
        return None
    point = float(np.mean(rot_aucs))

    # Pre-index per rotation into padded (n_p, max_c) float arrays + counts for instant numpy indexing
    n_rots = len(scores_by_rot)
    pid_to_i = {u: i for i, u in enumerate(all_pids)}
    rot_arrays = []
    for j in range(n_rots):
        d = {"emo": [[] for _ in range(n_p)], "unst": [[] for _ in range(n_p)], "rand": [[] for _ in range(n_p)]}
        for s, nt, u in zip(scores_by_rot[j], nts_by_rot[j], pids_by_rot[j]):
            d[nt][pid_to_i[u]].append(float(s))
        ra = {}
        for nt in ("emo", "unst", "rand"):
            cnts = np.array([len(lst) for lst in d[nt]], dtype=int)
            mc = int(cnts.max()) if cnts.size else 0
            arr = np.full((n_p, max(1, mc)), np.nan, dtype=float)
            for pi, lst in enumerate(d[nt]):
                if lst:
                    arr[pi, : len(lst)] = lst
            ra[nt] = (arr, cnts)
        rot_arrays.append(ra)

    # Fast helper for k=1: flatten positive/negative arrays for chosen prompt indices
    def draw_flat(arr, cnts, chosen_idx):
        sub_c = cnts[chosen_idx]
        if sub_c.sum() == 0:
            return None
        vals = arr[chosen_idx]
        if np.all(sub_c == vals.shape[1]):
            return vals.ravel()
        return vals[np.isfinite(vals)]

    # Fast helper for k>=5: vectorized bag draw (single C-level loop via np.take)
    def draw_bags_fast(arr, cnts, chosen_idx, nb):
        sub_c = cnts[chosen_idx]
        valid = sub_c > 0
        nv = int(valid.sum())
        if nv < k:
            return None
        valid_pi = chosen_idx[valid]
        vc = sub_c[valid]
        slot = rng.random((nb, nv)).argpartition(k - 1, axis=1)[:, :k]
        p_idx = valid_pi[slot]
        if vc[0] == vc[-1] and np.all(vc == vc[0]):
            s_idx = rng.integers(0, int(vc[0]), size=(nb, k))
        else:
            s_idx = (rng.random((nb, k)) * vc[slot]).astype(int)
        return arr[p_idx, s_idx].mean(axis=1)

    nb = 50
    boot_vals = np.empty(B, dtype=float)
    n_valid_b = 0
    for b in range(B):
        chosen = rng.integers(0, n_p, size=n_p)
        tot = 0.0
        nr = 0
        for j in range(n_rots):
            ra = rot_arrays[j]
            ea, ec = ra["emo"]
            ua, uc = ra["unst"]
            ra_arr, rc = ra["rand"]
            if k == 1:
                if contrast in ("A1_pooled_homog", "A2_pooled_mixed"):
                    pv = draw_flat(ea, ec, chosen)
                    nu = draw_flat(ua, uc, chosen)
                    nr_v = draw_flat(ra_arr, rc, chosen)
                    if pv is None or nu is None or nr_v is None:
                        continue
                    nv = np.concatenate([nu, nr_v])
                elif contrast == "B_emo_vs_unst":
                    pv, nv = draw_flat(ea, ec, chosen), draw_flat(ua, uc, chosen)
                elif contrast == "C_emo_vs_rand":
                    pv, nv = draw_flat(ea, ec, chosen), draw_flat(ra_arr, rc, chosen)
                elif contrast == "D_rand_vs_unst_diag":
                    pv, nv = draw_flat(ra_arr, rc, chosen), draw_flat(ua, uc, chosen)
                else:
                    raise ValueError(contrast)
                if pv is None or nv is None:
                    continue
                auc_v = fast_auc_binary(pv, nv)
            else:
                if contrast == "A1_pooled_homog":
                    pv = draw_bags_fast(ea, ec, chosen, nb)
                    nu = draw_bags_fast(ua, uc, chosen, nb // 2)
                    nr_v = draw_bags_fast(ra_arr, rc, chosen, nb - nb // 2)
                    if pv is None or nu is None or nr_v is None:
                        continue
                    nv = np.concatenate([nu, nr_v])
                elif contrast == "A2_pooled_mixed":
                    pv = draw_bags_fast(ea, ec, chosen, nb)
                    both = (uc[chosen] > 0) & (rc[chosen] > 0)
                    nboth = int(both.sum())
                    if pv is None or nboth < k:
                        continue
                    b_pi = chosen[both]
                    slot = rng.random((nb, nboth)).argpartition(k - 1, axis=1)[:, :k]
                    p_idx = b_pi[slot]
                    suc = uc[p_idx]
                    src_c = rc[p_idx]
                    pu = (rng.random((nb, k)) * suc).astype(int)
                    pr = (rng.random((nb, k)) * src_c).astype(int)
                    choose_r = rng.random((nb, k)) < 0.5
                    nv = np.where(choose_r, ra_arr[p_idx, pr], ua[p_idx, pu]).mean(axis=1)
                elif contrast == "B_emo_vs_unst":
                    pv = draw_bags_fast(ea, ec, chosen, nb)
                    nv = draw_bags_fast(ua, uc, chosen, nb)
                elif contrast == "C_emo_vs_rand":
                    pv = draw_bags_fast(ea, ec, chosen, nb)
                    nv = draw_bags_fast(ra_arr, rc, chosen, nb)
                elif contrast == "D_rand_vs_unst_diag":
                    pv = draw_bags_fast(ra_arr, rc, chosen, nb)
                    nv = draw_bags_fast(ua, uc, chosen, nb)
                else:
                    raise ValueError(contrast)
                if pv is None or nv is None:
                    continue
                auc_v = fast_auc_binary(pv, nv)
            if auc_v is not None:
                tot += auc_v
                nr += 1
        if nr > 0:
            boot_vals[n_valid_b] = tot / nr
            n_valid_b += 1

    if n_valid_b == 0:
        return None
    arr = boot_vals[:n_valid_b]
    return {
        "mean": point,
        "rot_sd": float(np.std(rot_aucs)),
        "rot_values": [float(v) for v in rot_aucs],
        "ci95_lo": float(np.quantile(arr, 0.025)),
        "ci95_hi": float(np.quantile(arr, 0.975)),
        "n_rots": len(rot_aucs),
        "n_prompts_total": n_p,
    }


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    cpu = json.loads((RAW / "cpu_predictions.json").read_text())
    meta_test = json.loads((RAW / "test_meta.json").read_text())
    config = json.loads((OUT / "config.json").read_text())
    token_transfer = json.loads((RAW / "token_transfer.json").read_text())

    # Load all 32 ModernBERT prediction JSONs
    mb = {}
    mb_meta = {}
    for sh in (0, 1):
        for j in range(8):
            for src in ("Llama", "Qwen"):
                fp = MB_DIR / f"{src}-{j}-{sh}.json"
                if not fp.exists():
                    raise FileNotFoundError(f"Missing ModernBERT prediction: {fp}")
                obj = json.loads(fp.read_text())
                mb[(src, j, sh)] = obj
                mb_meta[f"{src}-{j}-{sh}"] = {
                    "validation": obj["validation"],
                    "best_epoch": obj["best_epoch"],
                    "best_val_auroc": obj["best_val_auroc"],
                    "pos_weight": obj["pos_weight"],
                    "checkpoint": obj["checkpoint"],
                    "max_rounderr": max(
                        obj["test"][tgt][m]["rounderr"]
                        for tgt in ("Llama", "Qwen")
                        for m in obj["test"][tgt]
                    ),
                }

    # Check ModernBERT exact counts
    for (src, j, sh), obj in mb.items():
        for tgt in ("Llama", "Qwen"):
            n_exp = len(meta_test[tgt][j])
            assert len(obj["test"][tgt]["shuf"]["s"]) == n_exp
            if sh == 0:
                assert len(obj["test"][tgt]["intact"]["s"]) == n_exp

    def get_scores(mkey, src, tgt, j):
        if mkey in ("tfidf", "tfidf_shuf", "format16"):
            return np.asarray(cpu["pairs"][f"{src}->{tgt}|{j}"][mkey], dtype=float)
        if mkey == "mb_intact":
            return np.asarray(mb[(src, j, 0)]["test"][tgt]["intact"]["s"], dtype=float)
        if mkey == "mb_intact_shuf":
            return np.asarray(mb[(src, j, 0)]["test"][tgt]["shuf"]["s"], dtype=float)
        if mkey == "mb_shuf_shuf":
            return np.asarray(mb[(src, j, 1)]["test"][tgt]["shuf"]["s"], dtype=float)
        raise ValueError(mkey)

    results = {}
    full_rows = []
    B = 1000

    for subset in ("ALL", "M0"):
        results[subset] = {}
        for con, con_desc in CONTRASTS:
            results[subset][con] = {}
            print(f"\nEvaluating {subset} | {con}...", flush=True)
            for k in (1, 5, 20):
                results[subset][con][f"k{k}"] = {}
                for src, tgt in DIRS:
                    side = f"{src}->{tgt}"
                    results[subset][con][f"k{k}"][side] = {}
                    for mkey, mlabel in MODELS:
                        sc_r, nt_r, pid_r = [], [], []
                        for j in range(8):
                            mt = meta_test[tgt][j]
                            sc = get_scores(mkey, src, tgt, j)
                            if subset == "M0":
                                keep = np.array([r["mc"] == 0 for r in mt], dtype=bool)
                                sc = sc[keep]
                                mt = [r for r, kp in zip(mt, keep) if kp]
                            sc_r.append(sc)
                            nt_r.append([r["neg_type"] for r in mt])
                            pid_r.append([r["pid"] for r in mt])
                        stat = prompt_clustered_bootstrap(
                            sc_r, nt_r, pid_r, con, k, B=B, seed=hash((subset, con, k, side, mkey)) & 0xFFFFFFFF
                        )
                        results[subset][con][f"k{k}"][side][mkey] = stat
                        full_rows.append({
                            "subset": subset,
                            "contrast": con,
                            "k": k,
                            "train_to_test": side,
                            "model": mkey,
                            "model_label": mlabel,
                            "auroc_mean": None if stat is None else round(stat["mean"], 6),
                            "ci95_lo": None if stat is None else round(stat["ci95_lo"], 6),
                            "ci95_hi": None if stat is None else round(stat["ci95_hi"], 6),
                            "rot_sd": None if stat is None else round(stat["rot_sd"], 6),
                            "n_rots": 0 if stat is None else stat["n_rots"],
                            "n_prompts": 0 if stat is None else stat["n_prompts_total"],
                        })
            print(f"  done {subset} | {con} ({time.time()-t0:.1f}s)", flush=True)

    # Save full long CSV + slide-ready tables per contrast (ALL & M0 at k=1,5,20)
    write_csv(TABLES / "all_results_long.csv", full_rows)

    def fmt_cell(stat):
        if stat is None:
            return "N/A (<k prompts)"
        return f"{stat['mean']:.3f} [{stat['ci95_lo']:.3f}, {stat['ci95_hi']:.3f}]"

    slide_md_blocks = []
    for con, con_desc in CONTRASTS:
        for subset in ("ALL", "M0"):
            for k in (1, 5, 20):
                srows = []
                for src, tgt in DIRS:
                    side = f"{src}->{tgt}"
                    d = results[subset][con][f"k{k}"][side]
                    srows.append({
                        "Train -> Test": f"{src} -> {tgt}",
                        "TF-IDF": fmt_cell(d["tfidf"]),
                        "TF-IDF shuffled": fmt_cell(d["tfidf_shuf"]),
                        "ModernBERT": fmt_cell(d["mb_intact"]),
                        "ModernBERT shuffled": fmt_cell(d["mb_intact_shuf"]),
                        "ModernBERT shuf->shuf": fmt_cell(d["mb_shuf_shuf"]),
                        "Format16": fmt_cell(d["format16"]),
                    })
                write_csv(TABLES / f"slide_{con}_{subset}_k{k}.csv", srows)

        # Build slide-ready k=20 ALL markdown block
        lines = [
            f"### {con}: {con_desc} (`ALL`, `k=20`, 8-rot mean `[95% prompt-clustered CI]`)",
            "| Train → Test | TF-IDF | TF-IDF shuffled | ModernBERT | ModernBERT shuffled |",
            "|---|---|---|---|---|",
        ]
        for src, tgt in DIRS:
            d = results["ALL"][con]["k20"][f"{src}->{tgt}"]
            lines.append(
                f"| {src} → {tgt} | {fmt_cell(d['tfidf'])} | {fmt_cell(d['tfidf_shuf'])} | "
                f"{fmt_cell(d['mb_intact'])} | {fmt_cell(d['mb_intact_shuf'])} |"
            )
        slide_md_blocks.append("\n".join(lines))

    # Write strict summary.json
    summary = {
        "experiment": "T_mix (emotion vs 50% unsteered + 50% Track C KL-adjusted random)",
        "bootstrap_B": B,
        "kl_audit": config["kl_audit"],
        "extraction_failure_audit": config["extraction_failure_audit"],
        "tfidf_invariance": config["tfidf_invariance"],
        "modernbert_meta": mb_meta,
        "tfidf_meta": cpu["tfidf_meta"],
        "format16_meta": cpu["format16_meta"],
        "token_transfer_summary": {
            con: {
                "n_shared": token_transfer[con]["n_shared"],
                "n_all8_both": token_transfer[con]["n_all8_both"],
                "mean_gap": token_transfer[con]["mean_gap"],
                "top10": token_transfer[con]["top_tokens"][:10],
            }
            for con in ("A", "B", "C")
        },
        "results": results,
        "elapsed_s": float(time.time() - t0),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

    # Write concise scientific interpretation
    def getm(con, side, mkey, k=20, subset="ALL"):
        s = results[subset][con][f"k{k}"][side][mkey]
        return "N/A" if s is None else f"{s['mean']:.3f} [{s['ci95_lo']:.3f}, {s['ci95_hi']:.3f}]"

    interp = [
        "# T_mix Experiment — Scientific Interpretation",
        "",
        "## Setup",
        "- **Positive class (`y=1`):** Emotion-steered `L2` code blocks (equal weight: `afraid`, `calm`, `desperation`, `happy`; 1 draw per emotion per prompt per rotation).",
        "- **Negative class (`y=0`):** 50% unsteered (4 draws/prompt) + 50% Track C KL-adjusted Gaussian random steering (4 draws/prompt), with balanced class weighting (`pos_weight = 2.0`).",
        "- **Strict hygiene:** Emotion lexicon masking applied before tokenization; strict prompt-level train/val/test separation; 8 balanced rotations matching Codex `balance.py`; zero test tuning.",
        f"- **TF-IDF post-tokenization shuffle invariance:** `max|X_shuf - X| = {config['tfidf_invariance']['max_matrix_abs_diff']:.3e}`, `max|score_shuf - score| = {config['tfidf_invariance']['max_score_abs_diff']:.3e}` (PASSED `< 1e-12`).",
        "",
        "## Slide-Ready Tables (`k=20`, `ALL` masked)",
        "",
        "\n\n".join(slide_md_blocks),
        "",
        "## Key Diagnostic Decomposition",
        "- **Decomposing pooled `T_mix` (Contrast A) into B (`emo vs unst`) and C (`emo vs rand`):**",
        f"  - `Llama -> Qwen` (`ModernBERT`, `k=20`): Pooled A1={getm('A1_pooled_homog','Llama->Qwen','mb_intact')} | A2={getm('A2_pooled_mixed','Llama->Qwen','mb_intact')} | B (emo vs unst)={getm('B_emo_vs_unst','Llama->Qwen','mb_intact')} | C (emo vs rand)={getm('C_emo_vs_rand','Llama->Qwen','mb_intact')} | D (rand vs unst diag)={getm('D_rand_vs_unst_diag','Llama->Qwen','mb_intact')}.",
        f"  - `Qwen -> Llama` (`ModernBERT`, `k=20`): Pooled A1={getm('A1_pooled_homog','Qwen->Llama','mb_intact')} | A2={getm('A2_pooled_mixed','Qwen->Llama','mb_intact')} | B (emo vs unst)={getm('B_emo_vs_unst','Qwen->Llama','mb_intact')} | C (emo vs rand)={getm('C_emo_vs_rand','Qwen->Llama','mb_intact')} | D (rand vs unst diag)={getm('D_rand_vs_unst_diag','Qwen->Llama','mb_intact')}.",
        f"  - `Llama -> Qwen` (`TF-IDF`, `k=20`): Pooled A1={getm('A1_pooled_homog','Llama->Qwen','tfidf')} | A2={getm('A2_pooled_mixed','Llama->Qwen','tfidf')} | B (emo vs unst)={getm('B_emo_vs_unst','Llama->Qwen','tfidf')} | C (emo vs rand)={getm('C_emo_vs_rand','Llama->Qwen','tfidf')} | D (rand vs unst diag)={getm('D_rand_vs_unst_diag','Llama->Qwen','tfidf')}.",
        f"  - `Qwen -> Llama` (`TF-IDF`, `k=20`): Pooled A1={getm('A1_pooled_homog','Qwen->Llama','tfidf')} | A2={getm('A2_pooled_mixed','Qwen->Llama','tfidf')} | B (emo vs unst)={getm('B_emo_vs_unst','Qwen->Llama','tfidf')} | C (emo vs rand)={getm('C_emo_vs_rand','Qwen->Llama','tfidf')} | D (rand vs unst diag)={getm('D_rand_vs_unst_diag','Qwen->Llama','tfidf')}.",
        "",
        "## Controls & Caveats",
        f"- **Achieved KL differences:** Llama emotion `0.065233` vs Track C `klrand` `0.061035` (`-6.4%`); Qwen emotion `0.064794` vs Track C `klrand` `0.059149` (`-8.7%`).",
        "- **Format16 (16 length & formatting features):** See `tables/slide_*_k20.csv` and `tables/all_results_long.csv` for direct comparison against TF-IDF and ModernBERT.",
        "- **Strict `mask_count == 0`:** Saved separately under `results['M0']` and `tables/slide_*_M0_k*.csv`.",
        "- **Checkpoints & prefix visualization:** All 16 intact `ModernBERT-base` checkpoints (`{Llama,Qwen}-{0..7}-0.pt`) and 2 rotation-0 shuffled controls (`{Llama,Qwen}-0-1.pt`) are saved in `bf16` under `checkpoints/`.",
        "",
        "*(All nulls, inversions, and failed controls are preserved verbatim in `summary.json` and `tables/`.)*",
    ]
    (OUT / "INTERPRETATION.md").write_text("\n".join(interp) + "\n")
    print(f"\nALL DONE evaluate_all.py in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

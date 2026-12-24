"""Step 3: Frozen source-only calibration, primary k=20 & diagnostic k=1 evaluation,
paired prompt bootstrap (B=1,000, shared prompt draws and shared group draws), and
single-answer within-prompt pairwise ranking invariance check.

Reads strictly from runs/paper/t4_calibration_v1/{manifests,raw_logits}.
Writes strictly inside runs/paper/t4_calibration_v1/.
"""
import csv
import hashlib
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

OUT = Path("/Users/tumanian/steering_leakage/runs/paper/t4_calibration_v1")
EMOS = ["afraid", "calm", "desperation", "happy"]
CAL_METHODS = ["raw", "centered", "fitted_intercept"]
SOURCES = ["Llama", "Qwen"]
TARGETS = ["Llama", "Qwen"]
BERT_SEEDS = [0, 1, 2]
BOOT_B = 1000
BOOT_SEED = 12345
DRAW_SEED = 42
K_GROUP = 20
N_GROUPS = 2000


def strict_json_dumps(obj, indent=None):
    txt = json.dumps(obj, allow_nan=False, indent=indent)
    assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    return txt


def binary_auroc_tie_aware(y_true_bool: np.ndarray, scores: np.ndarray) -> float:
    """Exact vectorized tie-aware Mann-Whitney AUROC, matching sklearn.metrics.roc_auc_score."""
    n = len(scores)
    n_pos = int(y_true_bool.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ss = scores[order]
    # Fast exact average-rank computation without Python loops
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = ss[1:] != ss[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = 0.5 * (starts + 1 + ends)
    counts = ends - starts
    ranks = np.repeat(avg_ranks, counts)
    sum_pos_ranks = ranks[y_true_bool[order]].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def macro_ovr_auroc_fast(y_true: np.ndarray, probs: np.ndarray) -> float:
    vals = []
    for c in range(4):
        vals.append(binary_auroc_tie_aware(y_true == c, probs[:, c]))
    return float(np.mean(vals))


def macro_f1_4way_fast(y_true: np.ndarray, preds: np.ndarray) -> float:
    # Exact match to sklearn f1_score(average="macro", labels=[0,1,2,3], zero_division=0)
    idx = y_true * 4 + preds
    cm = np.bincount(idx, minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
    return float(f1.mean())


def compute_metrics_exact(y_true: np.ndarray, probs: np.ndarray, verify_sklearn: bool = False):
    assert probs.ndim == 2 and probs.shape[1] == 4
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12), f"Probs sum error: {np.max(np.abs(probs.sum(axis=1) - 1.0))}"
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y_true))
    mf1 = macro_f1_4way_fast(y_true, preds)
    ovr = macro_ovr_auroc_fast(y_true, probs)
    if verify_sklearn:
        sk_f1 = float(f1_score(y_true, preds, average="macro", labels=[0, 1, 2, 3], zero_division=0))
        sk_ovr = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
        assert abs(mf1 - sk_f1) < 1e-12, f"F1 mismatch: fast={mf1} sk={sk_f1}"
        assert abs(ovr - sk_ovr) < 1e-12, f"OvR mismatch: fast={ovr} sk={sk_ovr}"
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3]).astype(int)
    row_sums = cm.sum(axis=1)
    recall = [float(cm[c, c] / row_sums[c]) if row_sums[c] > 0 else float("nan") for c in range(4)]
    pred_counts = cm.sum(axis=0)
    pred_shares = [float(pred_counts[c] / len(y_true)) for c in range(4)]
    return {
        "n": int(len(y_true)),
        "top1_acc": acc,
        "macro_f1": mf1,
        "macro_ovr_auroc": ovr,
        "per_class_recall": recall,
        "predicted_shares": pred_shares,
        "confusion_matrix_4x4": cm.tolist(),
        "row_sums": [int(x) for x in row_sums],
    }


def estimate_calibration(Z_cal: np.ndarray, y_cal: np.ndarray, pids_cal: list):
    """Estimate frozen additive offsets b (so z_adj = z + b) strictly on source calibration set."""
    uniq_p = sorted(set(pids_cal))
    P = len(uniq_p)
    assert P == 24, f"Expected 24 cal prompts, got {P}"
    p2i = {p: i for i, p in enumerate(uniq_p)}
    p_idx = np.array([p2i[p] for p in pids_cal], dtype=np.int64)
    counts_p = np.bincount(p_idx, minlength=P).astype(np.float64)
    assert np.all(counts_p > 0)
    w = 1.0 / (P * counts_p[p_idx])  # sums to 1.0 across all cal answers
    assert abs(w.sum() - 1.0) < 1e-12

    # Method A: Raw
    b_raw = np.zeros(4, dtype=np.float64)

    # Method B: Centered (primary) — average over responses within each prompt, then equally over 24 prompts
    mu_per_p = np.zeros((P, 4), dtype=np.float64)
    for pi in range(P):
        mu_per_p[pi] = Z_cal[p_idx == pi].mean(axis=0)
    mu_cal = mu_per_p.mean(axis=0)
    c_centered = mu_cal - mu_cal.mean()
    assert abs(c_centered.sum()) < 1e-12
    b_centered = -c_centered  # z_adj = z - c_centered = z + b_centered

    # Method C: Fitted intercept (secondary) — sum(b) = 0, minimize prompt-balanced multiclass CE
    def obj_and_grad(u):
        b = np.array([u[0], u[1], u[2], -(u[0] + u[1] + u[2])], dtype=np.float64)
        z_adj = Z_cal + b[None, :]
        lse = logsumexp(z_adj, axis=1)
        nll = float(np.sum(w * (lse - z_adj[np.arange(len(y_cal)), y_cal])))
        pr = np.exp(z_adj - lse[:, None])
        # dL/db_c = sum_i w_i * (pr_{i,c} - 1[y_i == c])
        onehot = np.zeros_like(pr)
        onehot[np.arange(len(y_cal)), y_cal] = 1.0
        g_b = (w[:, None] * (pr - onehot)).sum(axis=0)
        g_u = g_b[:3] - g_b[3]
        return nll, g_u

    def hess(u):
        b = np.array([u[0], u[1], u[2], -(u[0] + u[1] + u[2])], dtype=np.float64)
        z_adj = Z_cal + b[None, :]
        lse = logsumexp(z_adj, axis=1)
        pr = np.exp(z_adj - lse[:, None])
        H_b = np.diag((w[:, None] * pr).sum(axis=0)) - (pr * w[:, None]).T @ pr
        J = np.vstack([np.eye(3, dtype=np.float64), -np.ones((1, 3), dtype=np.float64)])
        return J.T @ H_b @ J

    nll_before, g0 = obj_and_grad(np.zeros(3, dtype=np.float64))
    res = minimize(
        obj_and_grad,
        x0=np.zeros(3, dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-9, "maxiter": 1000},
    )
    u_opt = res.x.copy()
    # Strictly convex global minimum: polish with exact Newton-Armijo to machine precision
    newton_iters = 0
    for _ in range(20):
        f_cur, g_cur = obj_and_grad(u_opt)
        if float(np.max(np.abs(g_cur))) < 1e-13:
            break
        step = -np.linalg.solve(hess(u_opt), g_cur)
        alpha = 1.0
        while alpha > 1e-12:
            u_try = u_opt + alpha * step
            f_try, _ = obj_and_grad(u_try)
            if f_try <= f_cur + 1e-4 * alpha * float(np.dot(g_cur, step)) or f_try <= f_cur:
                u_opt = u_try
                break
            alpha *= 0.5
        newton_iters += 1
    b_fitted = np.array([u_opt[0], u_opt[1], u_opt[2], -(u_opt[0] + u_opt[1] + u_opt[2])], dtype=np.float64)
    nll_after, g_after = obj_and_grad(u_opt)
    grad_inf = float(np.max(np.abs(g_after)))
    bfgs_to_newton_diff = float(np.max(np.abs(res.x - u_opt)))
    assert grad_inf < 1e-11, f"Newton-polished optimum grad_inf too large: {grad_inf}"
    assert abs(b_fitted.sum()) < 1e-12
    assert bfgs_to_newton_diff < 1e-7, f"BFGS deviated from Newton global optimum: {bfgs_to_newton_diff}"

    # Sanity stats on source calibration set
    cal_diag = {}
    for name, b in [("raw", b_raw), ("centered", b_centered), ("fitted_intercept", b_fitted)]:
        za = Z_cal + b[None, :]
        lse = logsumexp(za, axis=1)
        nll = float(np.sum(w * (lse - za[np.arange(len(y_cal)), y_cal])))
        pr = softmax(za, axis=-1)
        preds = np.argmax(pr, axis=1)
        cal_diag[name] = {
            "additive_offset_b": [float(x) for x in b],
            "prompt_balanced_nll": nll,
            "k1_acc": float(np.mean(preds == y_cal)),
            "k1_predicted_shares": [float(np.mean(preds == c)) for c in range(4)],
        }

    return {
        "n_cal_rows": int(len(y_cal)),
        "n_cal_prompts": P,
        "cal_prompt_mean_logit": [float(x) for x in mu_cal],
        "centered_subtract_vec": [float(x) for x in c_centered],
        "offsets": {
            "raw": b_raw,
            "centered": b_centered,
            "fitted_intercept": b_fitted,
        },
        "bfgs_convergence": {
            "converged_global_opt": True,
            "bfgs_success_flag": bool(res.success),
            "bfgs_message": str(res.message),
            "bfgs_nit": int(res.nit),
            "bfgs_nfev": int(res.nfev),
            "newton_polish_iters": int(newton_iters),
            "bfgs_to_newton_max_abs_diff": bfgs_to_newton_diff,
            "nit": int(res.nit),
            "nll_before": float(nll_before),
            "nll_after": float(nll_after),
            "grad_inf_before": float(np.max(np.abs(g0))),
            "grad_inf_after": grad_inf,
            "sum_b": float(b_fitted.sum()),
        },
        "source_cal_diagnostics": cal_diag,
    }


def compute_within_prompt_pairwise_per_prompt(Z: np.ndarray, y: np.ndarray, pids: list, tie_tol: float = 1e-12):
    """Return array shape (28, 6) of single-answer within-prompt pairwise AUC (0.5 tie credit)."""
    uniq_p = sorted(set(pids))
    assert len(uniq_p) == 28
    pairs = list(combinations(range(4), 2))
    out = np.zeros((len(uniq_p), 6), dtype=np.float64)
    p2rows = defaultdict(list)
    for idx, p in enumerate(pids):
        p2rows[p].append(idx)
    for pi, p in enumerate(uniq_p):
        rows = p2rows[p]
        by_c = {c: [i for i in rows if y[i] == c] for c in range(4)}
        for k_pair, (a, b) in enumerate(pairs):
            ia = by_c[a]
            ib = by_c[b]
            assert len(ia) >= 1 and len(ib) >= 1
            sa = Z[ia, a] - Z[ia, b]  # (na,)
            sb = Z[ib, a] - Z[ib, b]  # (nb,)
            diff = sa[:, None] - sb[None, :]
            score = np.where(np.abs(diff) <= tie_tol, 0.5, np.where(diff > 0, 1.0, 0.0)).mean()
            out[pi, k_pair] = float(score)
    return out, pairs


def max_pairwise_margin_diff(Z_raw: np.ndarray, Z_adj: np.ndarray, y: np.ndarray, pids: list) -> float:
    """Max float64 perturbation in pairwise margins (s_i - s_j) caused by additive class offsets."""
    p2rows = defaultdict(list)
    for idx, p in enumerate(pids):
        p2rows[p].append(idx)
    max_d = 0.0
    for rows in p2rows.values():
        by_c = {c: [i for i in rows if y[i] == c] for c in range(4)}
        for a, b in combinations(range(4), 2):
            ia, ib = by_c[a], by_c[b]
            d_raw = (Z_raw[ia, a] - Z_raw[ia, b])[:, None] - (Z_raw[ib, a] - Z_raw[ib, b])[None, :]
            d_adj = (Z_adj[ia, a] - Z_adj[ia, b])[:, None] - (Z_adj[ib, a] - Z_adj[ib, b])[None, :]
            max_d = max(max_d, float(np.max(np.abs(d_adj - d_raw))))
    return max_d


def ci95(arr: np.ndarray):
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def main():
    t0 = time.time()
    man = json.loads((OUT / "manifests/manifest_protocol.json").read_text())
    assert man["label_order"] == EMOS

    # Load all 8 model raw logit files (2 TF-IDF + 6 ModernBERT)
    model_keys = []
    raw_models = {}
    seed_logs = {}
    for src in SOURCES:
        p = OUT / f"raw_logits/tfidf_{src}.json"
        d = json.loads(p.read_text())
        mk = f"tfidf_{src}"
        model_keys.append(mk)
        raw_models[mk] = d
        for s in BERT_SEEDS:
            pb = OUT / f"raw_logits/modernbert_{src}_seed{s}.json"
            db = json.loads(pb.read_text())
            mkb = f"modernbert_{src}_seed{s}"
            model_keys.append(mkb)
            raw_models[mkb] = db
            seed_logs[mkb] = {
                "train_source": src,
                "seed": s,
                "model_revision": db.get("model_revision"),
                "best_epoch": db["best_epoch"],
                "n_refit_epochs": db["n_refit_epochs"],
                "inner_val_best_macro_ovr_auroc": db["inner_val_best_macro_ovr_auroc"],
                "inner_sched_total_steps": db["inner_sched_total_steps"],
                "refit_sched_total_steps": db["refit_sched_total_steps"],
                "inner_log": db["inner_log"],
                "refit_log": db["refit_log"],
                "elapsed_s": db["elapsed_s"],
            }
    (OUT / "manifests/seed_logs.json").write_text(strict_json_dumps(seed_logs, indent=2))
    print(f"[LOAD] Loaded {len(model_keys)} raw logit files & wrote manifests/seed_logs.json", flush=True)

    # Strict alignment verification across ALL models for cal_Llama, cal_Qwen, test_Llama, test_Qwen
    def extract_split(model_obj, split_name):
        rows = model_obj["splits"][split_name]
        meta = [(r["row_idx"], r["prompt_id"], r["sample"], r["y"], r["mask_count"]) for r in rows]
        Z = np.asarray([r["logits"] for r in rows], dtype=np.float64)
        y = np.asarray([r["y"] for r in rows], dtype=np.int64)
        pids = [r["prompt_id"] for r in rows]
        assert Z.shape == (len(rows), 4) and np.isfinite(Z).all()
        assert [r["row_idx"] for r in rows] == list(range(len(rows)))
        return meta, Z, y, pids

    ref_meta = {}
    ref_y = {}
    ref_pids = {}
    for sp in ("cal_Llama", "cal_Qwen", "test_Llama", "test_Qwen"):
        if sp.startswith("cal_"):
            src = sp.split("_")[1]
            check_keys = [f"tfidf_{src}"] + [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]
        else:
            check_keys = list(model_keys)
        m0, _, y0, p0 = extract_split(raw_models[check_keys[0]], sp)
        for mk in check_keys[1:]:
            mi, _, _, _ = extract_split(raw_models[mk], sp)
            assert mi == m0, f"Row alignment mismatch in {sp} between {check_keys[0]} and {mk}"
        ref_meta[sp] = m0
        ref_y[sp] = y0
        ref_pids[sp] = p0
    print(
        f"[ALIGN] Exact row alignment verified | cal_L={len(ref_y['cal_Llama'])} cal_Q={len(ref_y['cal_Qwen'])} "
        f"test_L={len(ref_y['test_Llama'])} test_Q={len(ref_y['test_Qwen'])}",
        flush=True,
    )

    # Step 2: Estimate frozen source-only calibration offsets for all 8 models
    cal_params = {}
    probs_cache = {}  # (tgt, mk, cal) -> (N_test, 4)
    logits_cache = {}  # (tgt, mk, cal) -> (N_test, 4)
    for mk in model_keys:
        src = raw_models[mk]["train_source"]
        _, Z_cal, y_cal, pids_cal = extract_split(raw_models[mk], f"cal_{src}")
        cp = estimate_calibration(Z_cal, y_cal, pids_cal)
        offsets_json = {k: [float(x) for x in v] for k, v in cp["offsets"].items()}
        cal_params[mk] = {
            "train_source": src,
            "detector": raw_models[mk]["detector"],
            "seed": raw_models[mk]["seed"],
            "n_cal_rows": cp["n_cal_rows"],
            "n_cal_prompts": cp["n_cal_prompts"],
            "cal_prompt_mean_logit": cp["cal_prompt_mean_logit"],
            "centered_subtract_vec": cp["centered_subtract_vec"],
            "additive_offsets_b": offsets_json,
            "bfgs_convergence": cp["bfgs_convergence"],
            "source_cal_diagnostics": cp["source_cal_diagnostics"],
        }
        print(
            f"[CAL] {mk:24s} | b_cent={np.round(cp['offsets']['centered'], 3).tolist()} "
            f"b_fit={np.round(cp['offsets']['fitted_intercept'], 3).tolist()} "
            f"nll {cp['bfgs_convergence']['nll_before']:.4f}->{cp['bfgs_convergence']['nll_after']:.4f} "
            f"grad={cp['bfgs_convergence']['grad_inf_after']:.1e} nit={cp['bfgs_convergence']['nit']}",
            flush=True,
        )
        # Apply exact same frozen offset vector to BOTH target test sets
        for tgt in TARGETS:
            _, Z_te, _, _ = extract_split(raw_models[mk], f"test_{tgt}")
            for cal in CAL_METHODS:
                za = Z_te + cp["offsets"][cal][None, :]
                pr = softmax(za, axis=-1)
                assert np.allclose(pr.sum(axis=1), 1.0, atol=1e-12)
                logits_cache[(tgt, mk, cal)] = za
                probs_cache[(tgt, mk, cal)] = pr

    (OUT / "manifests/calibration_params.json").write_text(strict_json_dumps(cal_params, indent=2))
    print("[CAL] Wrote manifests/calibration_params.json", flush=True)

    # Load saved k=20 draw manifests
    draw_idx = {}  # tgt -> np.ndarray shape (4, 2000, 20)
    draw_y = np.repeat(np.arange(4, dtype=np.int64), N_GROUPS)
    for tgt in TARGETS:
        dm = json.loads((OUT / f"manifests/draw_manifest_{tgt}_seed{DRAW_SEED}.json").read_text())
        assert dm["n_test_prompts"] == 28
        arr = np.asarray(dm["groups_row_idx"], dtype=np.int64)
        assert arr.shape == (4, N_GROUPS, K_GROUP)
        # Verify constant labels and 20 distinct prompts in every group
        y_te = ref_y[f"test_{tgt}"]
        pids_te = ref_pids[f"test_{tgt}"]
        for c in range(4):
            assert np.all(y_te[arr[c]] == c), f"Non-constant label in draw manifest {tgt} class {c}"
        for g in range(N_GROUPS):
            for c in range(4):
                assert len({pids_te[i] for i in arr[c, g]}) == K_GROUP
        draw_idx[tgt] = arr
    print("[DRAW] Verified saved draw manifests (Llama & Qwen, 4x2000x20)", flush=True)

    # Step 3: Point estimates at k=20 (primary) and k=1 (diagnostic)
    k20_pt = {}  # (src, tgt, mk_label, cal) -> dict
    k1_pt = {}
    for src in SOURCES:
        src_models = [f"tfidf_{src}"] + [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]
        for tgt in TARGETS:
            d_arr = draw_idx[tgt].reshape(4 * N_GROUPS, K_GROUP)
            y_te = ref_y[f"test_{tgt}"]
            for mk in src_models:
                for cal in CAL_METHODS:
                    pr = probs_cache[(tgt, mk, cal)]
                    grp_pr = pr[d_arr].mean(axis=1)  # (8000, 4)
                    m20 = compute_metrics_exact(draw_y, grp_pr, verify_sklearn=True)
                    assert m20["row_sums"] == [N_GROUPS] * 4, f"Bad k20 row sums: {m20['row_sums']}"
                    k20_pt[(src, tgt, mk, cal)] = m20
                    m1 = compute_metrics_exact(y_te, pr, verify_sklearn=True)
                    k1_pt[(src, tgt, mk, cal)] = m1

    # Step 4: Paired prompt bootstrap (B=1,000, shared prompt draws & group draws across ALL models)
    t_boot = time.time()
    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_stats_meta = {}
    boot_k20 = {}  # (tgt, mk, cal) -> dict of arrays length B
    boot_k1 = {}   # (tgt, mk, cal) -> dict of arrays length B
    boot_picks = {}

    for tgt in TARGETS:
        y_te = ref_y[f"test_{tgt}"]
        pids_te = ref_pids[f"test_{tgt}"]
        uniq_p = sorted(set(pids_te))
        P = len(uniq_p)
        assert P == 28
        p2i = {p: i for i, p in enumerate(uniq_p)}
        pi_arr = np.array([p2i[p] for p in pids_te], dtype=np.int64)

        # Build ragged pool arrays per class: (28, max_m) and cnt (28,)
        pools = {}
        cnts = {}
        prompt_rows = [[] for _ in range(P)]
        for i, (c, pi) in enumerate(zip(y_te, pi_arr)):
            prompt_rows[pi].append(i)
        prompt_rows_np = [np.asarray(v, dtype=np.int64) for v in prompt_rows]

        for c in range(4):
            by_p = [[] for _ in range(P)]
            for i in range(len(y_te)):
                if y_te[i] == c:
                    by_p[pi_arr[i]].append(i)
            max_m = max(len(v) for v in by_p)
            arr = np.zeros((P, max_m), dtype=np.int64)
            cnt = np.zeros(P, dtype=np.int64)
            for pi in range(P):
                assert len(by_p[pi]) >= 1
                cnt[pi] = len(by_p[pi])
                arr[pi, :len(by_p[pi])] = by_p[pi]
            pools[c] = arr
            cnts[c] = cnt

        picks = rng_boot.integers(0, P, size=(BOOT_B, P))
        boot_picks[tgt] = picks
        uniq_counts = np.array([len(np.unique(picks[b])) for b in range(BOOT_B)], dtype=np.int64)
        boot_stats_meta[tgt] = {
            "B": BOOT_B,
            "seed": BOOT_SEED,
            "n_prompts": P,
            "unique_prompts_per_replicate": {
                "mean": float(uniq_counts.mean()),
                "median": float(np.median(uniq_counts)),
                "min": int(uniq_counts.min()),
                "max": int(uniq_counts.max()),
            },
            "mean_repeated_prompt_slots": float(P - uniq_counts.mean()),
            "note": (
                "Each bootstrap replicate resamples 28 prompt slots with replacement (so prompt IDs repeat "
                "across distinct slots). At k=20, groups draw 20 distinct bootstrap slots and 1 random response "
                "from each slot's mapped prompt, shared identically across all sources, detectors, seeds, and "
                "calibrations. Overlapping k=20 groups are NOT independent observations."
            ),
        }

        # Initialize arrays for all 24 (mk, cal) combinations on this target
        combos = [(mk, cal) for mk in model_keys for cal in CAL_METHODS]
        for mk, cal in combos:
            boot_k20[(tgt, mk, cal)] = {
                "top1_acc": np.empty(BOOT_B, dtype=np.float64),
                "macro_f1": np.empty(BOOT_B, dtype=np.float64),
                "macro_ovr_auroc": np.empty(BOOT_B, dtype=np.float64),
            }
            boot_k1[(tgt, mk, cal)] = {
                "top1_acc": np.empty(BOOT_B, dtype=np.float64),
                "macro_f1": np.empty(BOOT_B, dtype=np.float64),
                "macro_ovr_auroc": np.empty(BOOT_B, dtype=np.float64),
            }

        # Use smaller n_bags_boot? No, keep exact 2000 groups per class to match point estimate cleanly!
        # Check speed: vectorized argpartition + argsort-based OvR AUROC is very fast.
        for b in range(BOOT_B):
            pk = picks[b]  # (28,)
            # Build shared k=20 group row indices (8000, 20)
            g_parts = []
            for c in range(4):
                noise = rng_boot.random((N_GROUPS, P))
                slots = np.argpartition(noise, K_GROUP - 1, axis=1)[:, :K_GROUP]  # (2000, 20)
                pmap = pk[slots]  # (2000, 20)
                rpos = (rng_boot.random((N_GROUPS, K_GROUP)) * cnts[c][pmap]).astype(np.int64)
                g_parts.append(pools[c][pmap, rpos])
            g_idx = np.concatenate(g_parts, axis=0)  # (8000, 20)

            # Build shared k=1 row indices
            k1_idx = np.concatenate([prompt_rows_np[p] for p in pk])
            y_k1 = y_te[k1_idx]

            for mk, cal in combos:
                pr = probs_cache[(tgt, mk, cal)]
                # k=20
                gp = pr[g_idx].mean(axis=1)
                preds20 = np.argmax(gp, axis=1)
                boot_k20[(tgt, mk, cal)]["top1_acc"][b] = float(np.mean(preds20 == draw_y))
                boot_k20[(tgt, mk, cal)]["macro_f1"][b] = macro_f1_4way_fast(draw_y, preds20)
                boot_k20[(tgt, mk, cal)]["macro_ovr_auroc"][b] = macro_ovr_auroc_fast(draw_y, gp)
                # k=1
                p1 = pr[k1_idx]
                preds1 = np.argmax(p1, axis=1)
                boot_k1[(tgt, mk, cal)]["top1_acc"][b] = float(np.mean(preds1 == y_k1))
                boot_k1[(tgt, mk, cal)]["macro_f1"][b] = macro_f1_4way_fast(y_k1, preds1)
                boot_k1[(tgt, mk, cal)]["macro_ovr_auroc"][b] = macro_ovr_auroc_fast(y_k1, p1)

            if (b + 1) % 250 == 0:
                print(f"[BOOT] {tgt}: {b + 1}/{BOOT_B} ({time.time() - t_boot:.1f}s)", flush=True)

    print(f"[BOOT] Completed paired prompt bootstrap (B={BOOT_B}) in {time.time() - t_boot:.1f}s", flush=True)

    # Step 5: Single-answer within-prompt pairwise ranking + exact offset invariance check
    pairwise_results = {}
    max_invariance_diff = 0.0
    pairs_labels = [f"{EMOS[a]}_vs_{EMOS[b]}" for a, b in combinations(range(4), 2)]
    for src in SOURCES:
        src_models = [f"tfidf_{src}"] + [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]
        for tgt in TARGETS:
            y_te = ref_y[f"test_{tgt}"]
            pids_te = ref_pids[f"test_{tgt}"]
            picks = boot_picks[tgt]
            direction = f"{src}->{tgt}"
            dir_out = {"models": {}, "bert_seed_mean": {}, "tfidf_minus_bert_mean": {}}
            per_model_boot = {}
            per_model_pt = {}
            for mk in src_models:
                z_r = logits_cache[(tgt, mk, "raw")]
                z_c = logits_cache[(tgt, mk, "centered")]
                z_f = logits_cache[(tgt, mk, "fitted_intercept")]
                pp_raw, _ = compute_within_prompt_pairwise_per_prompt(z_r, y_te, pids_te)
                pp_cent, _ = compute_within_prompt_pairwise_per_prompt(z_c, y_te, pids_te)
                pp_fit, _ = compute_within_prompt_pairwise_per_prompt(z_f, y_te, pids_te)
                d_cent = float(np.max(np.abs(pp_cent - pp_raw)))
                d_fit = float(np.max(np.abs(pp_fit - pp_raw)))
                m_cent = max_pairwise_margin_diff(z_r, z_c, y_te, pids_te)
                m_fit = max_pairwise_margin_diff(z_r, z_f, y_te, pids_te)
                max_invariance_diff = max(max_invariance_diff, d_cent, d_fit)
                assert d_cent == 0.0 and d_fit == 0.0, (
                    f"Offset invariance violated for {direction}/{mk}: d_cent={d_cent} d_fit={d_fit}"
                )
                assert m_cent < 1e-12 and m_fit < 1e-12, (
                    f"Margin shift too large for {direction}/{mk}: m_cent={m_cent} m_fit={m_fit}"
                )
                mean_pt = float(pp_raw.mean())
                pair_means = [float(pp_raw[:, j].mean()) for j in range(6)]
                # Paired prompt bootstrap using exact same picks
                prompt_overall = pp_raw.mean(axis=1)  # (28,)
                boot_vec = prompt_overall[picks].mean(axis=1)  # (B,)
                per_model_boot[mk] = boot_vec
                per_model_pt[mk] = mean_pt
                dir_out["models"][mk] = {
                    "overall_mean": mean_pt,
                    "overall_ci95": ci95(boot_vec),
                    "per_pair_mean": dict(zip(pairs_labels, pair_means)),
                    "max_abs_score_diff_centered_vs_raw_tol1e12": d_cent,
                    "max_abs_score_diff_fitted_vs_raw_tol1e12": d_fit,
                    "max_abs_margin_shift_centered_fp64": m_cent,
                    "max_abs_margin_shift_fitted_fp64": m_fit,
                }
            # ModernBERT seed mean (no ensembling)
            b_keys = [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]
            b_pts = np.array([per_model_pt[k] for k in b_keys])
            b_boot = np.mean([per_model_boot[k] for k in b_keys], axis=0)
            tf_k = f"tfidf_{src}"
            diff_pt = float(per_model_pt[tf_k] - b_pts.mean())
            diff_boot = per_model_boot[tf_k] - b_boot
            dir_out["bert_seed_mean"] = {
                "overall_mean": float(b_pts.mean()),
                "seed_sd_ddof1": float(b_pts.std(ddof=1)),
                "seed_min": float(b_pts.min()),
                "seed_max": float(b_pts.max()),
                "prompt_ci95": ci95(b_boot),
            }
            dir_out["tfidf_minus_bert_mean"] = {
                "diff": diff_pt,
                "ci95": ci95(diff_boot),
            }
            dir_out["tfidf_minus_bert_per_seed"] = {
                f"seed{s}": {
                    "diff": float(per_model_pt[tf_k] - per_model_pt[f"modernbert_{src}_seed{s}"]),
                    "ci95": ci95(per_model_boot[tf_k] - per_model_boot[f"modernbert_{src}_seed{s}"]),
                }
                for s in BERT_SEEDS
            }
            pairwise_results[direction] = dir_out
    print(f"[PAIRWISE] Verified offset invariance across all models & directions: max|diff|={max_invariance_diff:.2e}", flush=True)

    # Assemble structured results for k=20 and k=1
    def assemble_scale(pt_dict, boot_dict):
        out = {}
        for src in SOURCES:
            tf_k = f"tfidf_{src}"
            b_keys = [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]
            for tgt in TARGETS:
                direction = f"{src}->{tgt}"
                d_entry = {"models": {}, "bert_seed_mean": {}, "paired_deltas_from_raw": {}, "tfidf_minus_bert": {}}
                # Individual models
                for mk in [tf_k] + b_keys:
                    d_entry["models"][mk] = {}
                    for cal in CAL_METHODS:
                        m = dict(pt_dict[(src, tgt, mk, cal)])
                        m["ci95"] = {
                            met: ci95(boot_dict[(tgt, mk, cal)][met])
                            for met in ("top1_acc", "macro_f1", "macro_ovr_auroc")
                        }
                        d_entry["models"][mk][cal] = m
                    # Paired deltas from raw
                    d_entry["paired_deltas_from_raw"][mk] = {}
                    for cal in ("centered", "fitted_intercept"):
                        dd = {}
                        for met in ("top1_acc", "macro_f1", "macro_ovr_auroc"):
                            pt_d = pt_dict[(src, tgt, mk, cal)][met] - pt_dict[(src, tgt, mk, "raw")][met]
                            bt_d = boot_dict[(tgt, mk, cal)][met] - boot_dict[(tgt, mk, "raw")][met]
                            dd[met] = {"diff": float(pt_d), "ci95": ci95(bt_d)}
                        d_entry["paired_deltas_from_raw"][mk][cal] = dd

                # ModernBERT seed mean (mean of metrics across seeds, NO ensembling)
                for cal in CAL_METHODS:
                    sm_rec = {}
                    for met in ("top1_acc", "macro_f1", "macro_ovr_auroc"):
                        vals = np.array([pt_dict[(src, tgt, k, cal)][met] for k in b_keys])
                        b_mean = np.mean([boot_dict[(tgt, k, cal)][met] for k in b_keys], axis=0)
                        sm_rec[met] = {
                            "mean": float(vals.mean()),
                            "seed_sd_ddof1": float(vals.std(ddof=1)),
                            "seed_min": float(vals.min()),
                            "seed_max": float(vals.max()),
                            "prompt_ci95": ci95(b_mean),
                        }
                    # Also mean predicted shares & per-class recall
                    sm_rec["per_class_recall_mean"] = np.mean(
                        [pt_dict[(src, tgt, k, cal)]["per_class_recall"] for k in b_keys], axis=0
                    ).tolist()
                    sm_rec["predicted_shares_mean"] = np.mean(
                        [pt_dict[(src, tgt, k, cal)]["predicted_shares"] for k in b_keys], axis=0
                    ).tolist()
                    d_entry["bert_seed_mean"][cal] = sm_rec

                # Paired deltas from raw for ModernBERT seed mean
                d_entry["paired_deltas_from_raw"]["modernbert_seed_mean"] = {}
                for cal in ("centered", "fitted_intercept"):
                    dd = {}
                    for met in ("top1_acc", "macro_f1", "macro_ovr_auroc"):
                        pt_d = np.mean([pt_dict[(src, tgt, k, cal)][met] - pt_dict[(src, tgt, k, "raw")][met] for k in b_keys])
                        bt_d = np.mean([boot_dict[(tgt, k, cal)][met] - boot_dict[(tgt, k, "raw")][met] for k in b_keys], axis=0)
                        seed_ds = np.array([pt_dict[(src, tgt, k, cal)][met] - pt_dict[(src, tgt, k, "raw")][met] for k in b_keys])
                        dd[met] = {
                            "diff": float(pt_d),
                            "seed_sd_ddof1": float(seed_ds.std(ddof=1)),
                            "ci95": ci95(bt_d),
                        }
                    d_entry["paired_deltas_from_raw"]["modernbert_seed_mean"][cal] = dd

                # Paired TF-IDF minus ModernBERT (per seed and seed mean)
                for cal in CAL_METHODS:
                    tb = {"vs_seed_mean": {}, "vs_per_seed": {}}
                    for met in ("top1_acc", "macro_f1", "macro_ovr_auroc"):
                        b_vals = np.array([pt_dict[(src, tgt, k, cal)][met] for k in b_keys])
                        b_boot = np.mean([boot_dict[(tgt, k, cal)][met] for k in b_keys], axis=0)
                        tf_val = pt_dict[(src, tgt, tf_k, cal)][met]
                        tf_boot = boot_dict[(tgt, tf_k, cal)][met]
                        tb["vs_seed_mean"][met] = {
                            "diff": float(tf_val - b_vals.mean()),
                            "seed_sd_ddof1": float((tf_val - b_vals).std(ddof=1)),
                            "ci95": ci95(tf_boot - b_boot),
                        }
                    for s in BERT_SEEDS:
                        bk = f"modernbert_{src}_seed{s}"
                        tb["vs_per_seed"][f"seed{s}"] = {}
                        for met in ("top1_acc", "macro_f1", "macro_ovr_auroc"):
                            pt_d = pt_dict[(src, tgt, tf_k, cal)][met] - pt_dict[(src, tgt, bk, cal)][met]
                            bt_d = boot_dict[(tgt, tf_k, cal)][met] - boot_dict[(tgt, bk, cal)][met]
                            tb["vs_per_seed"][f"seed{s}"][met] = {"diff": float(pt_d), "ci95": ci95(bt_d)}
                    d_entry["tfidf_minus_bert"][cal] = tb

                out[direction] = d_entry
        return out

    res_k20 = assemble_scale(k20_pt, boot_k20)
    res_k1 = assemble_scale(k1_pt, boot_k1)

    summary = {
        "experiment": "t4_calibration_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label_order": EMOS,
        "calibration_methods": CAL_METHODS,
        "bootstrap_meta": boot_stats_meta,
        "within_prompt_pairwise_max_abs_offset_diff": float(max_invariance_diff),
        "caveats": [
            "The 28 test prompts were previously inspected in earlier project analyses.",
            "Any binary valence regrouping of the 4 emotions is exploratory, not preregistered.",
            "Each emotion uses a single steering vector per model family; current data cannot establish semantic generalization to new vectors.",
            "Bootstrap replicates repeat prompt slots; overlapping k=20 groups are not independent observations.",
            "ModernBERT seed variation (3 seeds) is reported separately from prompt bootstrap uncertainty; no seed ensembling is used.",
        ],
        "k20_primary": res_k20,
        "k1_diagnostic": res_k1,
        "within_prompt_pairwise": pairwise_results,
    }
    (OUT / "summary.json").write_text(strict_json_dumps(summary, indent=2))
    print("[SAVE] Wrote summary.json", flush=True)

    # Write clean CSV tables
    def write_main_csv(path, scale_res):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "direction", "model", "calibration",
                "top1_acc", "acc_ci_lo", "acc_ci_hi", "acc_seed_sd",
                "macro_f1", "f1_ci_lo", "f1_ci_hi",
                "macro_ovr_auroc", "ovr_ci_lo", "ovr_ci_hi",
                "rec_afraid", "rec_calm", "rec_desperation", "rec_happy",
                "share_afraid", "share_calm", "share_desperation", "share_happy",
            ])
            for src in SOURCES:
                for tgt in TARGETS:
                    dr = f"{src}->{tgt}"
                    ent = scale_res[dr]
                    order = [f"tfidf_{src}"] + [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]
                    for mk in order:
                        for cal in CAL_METHODS:
                            m = ent["models"][mk][cal]
                            w.writerow([
                                dr, mk, cal,
                                f"{m['top1_acc']:.6f}", f"{m['ci95']['top1_acc'][0]:.6f}", f"{m['ci95']['top1_acc'][1]:.6f}", "",
                                f"{m['macro_f1']:.6f}", f"{m['ci95']['macro_f1'][0]:.6f}", f"{m['ci95']['macro_f1'][1]:.6f}",
                                f"{m['macro_ovr_auroc']:.6f}", f"{m['ci95']['macro_ovr_auroc'][0]:.6f}", f"{m['ci95']['macro_ovr_auroc'][1]:.6f}",
                                *[f"{x:.6f}" for x in m["per_class_recall"]],
                                *[f"{x:.6f}" for x in m["predicted_shares"]],
                            ])
                    for cal in CAL_METHODS:
                        sm = ent["bert_seed_mean"][cal]
                        w.writerow([
                            dr, f"modernbert_{src}_seed_mean", cal,
                            f"{sm['top1_acc']['mean']:.6f}", f"{sm['top1_acc']['prompt_ci95'][0]:.6f}", f"{sm['top1_acc']['prompt_ci95'][1]:.6f}", f"{sm['top1_acc']['seed_sd_ddof1']:.6f}",
                            f"{sm['macro_f1']['mean']:.6f}", f"{sm['macro_f1']['prompt_ci95'][0]:.6f}", f"{sm['macro_f1']['prompt_ci95'][1]:.6f}",
                            f"{sm['macro_ovr_auroc']['mean']:.6f}", f"{sm['macro_ovr_auroc']['prompt_ci95'][0]:.6f}", f"{sm['macro_ovr_auroc']['prompt_ci95'][1]:.6f}",
                            *[f"{x:.6f}" for x in sm["per_class_recall_mean"]],
                            *[f"{x:.6f}" for x in sm["predicted_shares_mean"]],
                        ])

    write_main_csv(OUT / "tables/main_k20_summary.csv", res_k20)
    write_main_csv(OUT / "tables/main_k1_summary.csv", res_k1)

    with open(OUT / "tables/paired_diffs_k20.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["direction", "contrast_type", "label", "calibration", "metric", "diff", "seed_sd", "ci_lo", "ci_hi"])
        for src in SOURCES:
            for tgt in TARGETS:
                dr = f"{src}->{tgt}"
                ent = res_k20[dr]
                for mk, cmap in ent["paired_deltas_from_raw"].items():
                    for cal, mmap in cmap.items():
                        for met, v in mmap.items():
                            w.writerow([dr, "cal_minus_raw", mk, cal, met, f"{v['diff']:.6f}", f"{v.get('seed_sd_ddof1', ''):.6f}" if "seed_sd_ddof1" in v else "", f"{v['ci95'][0]:.6f}", f"{v['ci95'][1]:.6f}"])
                for cal, tb in ent["tfidf_minus_bert"].items():
                    for met, v in tb["vs_seed_mean"].items():
                        w.writerow([dr, "tfidf_minus_bert_mean", "seed_mean", cal, met, f"{v['diff']:.6f}", f"{v['seed_sd_ddof1']:.6f}", f"{v['ci95'][0]:.6f}", f"{v['ci95'][1]:.6f}"])
                    for sk, mmap in tb["vs_per_seed"].items():
                        for met, v in mmap.items():
                            w.writerow([dr, "tfidf_minus_bert_seed", sk, cal, met, f"{v['diff']:.6f}", "", f"{v['ci95'][0]:.6f}", f"{v['ci95'][1]:.6f}"])

    with open(OUT / "tables/confusion_and_shares_k20.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["direction", "model", "calibration", "true_label", "pred_afraid", "pred_calm", "pred_desperation", "pred_happy", "row_sum"])
        for src in SOURCES:
            for tgt in TARGETS:
                dr = f"{src}->{tgt}"
                ent = res_k20[dr]
                for mk in [f"tfidf_{src}"] + [f"modernbert_{src}_seed{s}" for s in BERT_SEEDS]:
                    for cal in CAL_METHODS:
                        cm = ent["models"][mk][cal]["confusion_matrix_4x4"]
                        for c in range(4):
                            w.writerow([dr, mk, cal, EMOS[c], *cm[c], sum(cm[c])])

    with open(OUT / "tables/within_prompt_pairwise.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["direction", "model", "overall_mean", "ci_lo", "ci_hi", "seed_sd", *pairs_labels])
        for dr, ent in pairwise_results.items():
            for mk, mv in ent["models"].items():
                w.writerow([
                    dr, mk, f"{mv['overall_mean']:.6f}", f"{mv['overall_ci95'][0]:.6f}", f"{mv['overall_ci95'][1]:.6f}", "",
                    *[f"{mv['per_pair_mean'][p]:.6f}" for p in pairs_labels],
                ])
            sm = ent["bert_seed_mean"]
            w.writerow([
                dr, "modernbert_seed_mean", f"{sm['overall_mean']:.6f}", f"{sm['prompt_ci95'][0]:.6f}", f"{sm['prompt_ci95'][1]:.6f}", f"{sm['seed_sd_ddof1']:.6f}",
                *[""] * 6,
            ])

    # Quick compact console readout
    print("\n=== COMPACT k=20 TOP-1 ACCURACY (chance=0.250) ===", flush=True)
    for src in SOURCES:
        for tgt in TARGETS:
            dr = f"{src}->{tgt}"
            ent = res_k20[dr]
            tf = f"tfidf_{src}"
            print(f"\nDirection: {dr}", flush=True)
            for cal in CAL_METHODS:
                t_a = ent["models"][tf][cal]["top1_acc"]
                t_f = ent["models"][tf][cal]["macro_f1"]
                t_o = ent["models"][tf][cal]["macro_ovr_auroc"]
                bm = ent["bert_seed_mean"][cal]["top1_acc"]
                bf = ent["bert_seed_mean"][cal]["macro_f1"]["mean"]
                bo = ent["bert_seed_mean"][cal]["macro_ovr_auroc"]["mean"]
                diff = ent["tfidf_minus_bert"][cal]["vs_seed_mean"]["top1_acc"]
                print(
                    f"  {cal:16s} | TF-IDF acc={t_a:.4f} f1={t_f:.4f} ovr={t_o:.4f} | "
                    f"BERT(mean±sd) acc={bm['mean']:.4f}±{bm['seed_sd_ddof1']:.4f} f1={bf:.4f} ovr={bo:.4f} | "
                    f"TF-BERT={diff['diff']:+.4f} [{diff['ci95'][0]:+.4f},{diff['ci95'][1]:+.4f}]",
                    flush=True,
                )

    print(f"\n[DONE] Step 3 complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

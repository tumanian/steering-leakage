"""Step B4: Local analysis for l2_zero_shot_no_calm_v1 (runs strictly after GPU shutdown).

1. Runs local/score.py UNMODIFIED check verification (reads saved score_py_{tag}.json outputs
   and verifies exact numerical agreement with our vectorized scorer, max|diff| < 1e-12).
2. Computes k=1 diagnostic using ALL retained answers (1,641 keyed records) with equal prompt
   weighting across the 27 shared prompts (w_i = 1 / (27 * n_{p,arm}) per (prompt, arm)).
3. Runs B=1,000 paired prompt-bootstrap 95% CIs (seed=20261225), resampling the 27 shared
   prompt IDs with replacement and sharing EXACT prompt draws and 2,000-group slot draws
   across ALL conditions AND BOTH readers (Llama-8B and Qwen-7B) for each generator.
   Documents repeated prompt slots across resampled groups.
4. Saves analysis/summary_full.json (strict allow_nan=False) and compact CSV tables.
"""
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path("/Users/tumanian/steering_leakage/runs/paper/l2_zero_shot_no_calm_v1")
sys.path.insert(0, str(OUT / "reader"))
from prompts import ORDERS, OPTIONS  # noqa: E402
sys.path.insert(0, str(OUT / "local"))
import score as score_mod  # noqa: E402

ARMS = ["happy", "afraid", "desperation", "unsteered", "rand_dense"]
READERS = ["llama8b", "qwen7b"]
GENERATORS = ["Llama", "Qwen"]
BOOT_B = 1000
BOOT_SEED = 20261225
N_GROUPS = 2000
K_GROUP = 20


def strict_json_dumps(obj, indent=None):
    txt = json.dumps(obj, allow_nan=False, indent=indent)
    assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    return txt


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weighted_auroc(pos_scores, pos_w, neg_scores, neg_w):
    """Exact tie-aware weighted Mann-Whitney AUROC."""
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    pos_w = np.asarray(pos_w, dtype=np.float64)
    neg_w = np.asarray(neg_w, dtype=np.float64)
    # Vectorized exact pairwise comparison with half-credit for ties
    diff = pos_scores[:, None] - neg_scores[None, :]
    win = np.where(diff > 0.0, 1.0, np.where(diff == 0.0, 0.5, 0.0))
    pw = pos_w[:, None] * neg_w[None, :]
    return float((win * pw).sum() / pw.sum())


def fast_auc_tie_aware(pos, neg):
    s = np.concatenate([pos, neg])
    n_pos = len(pos)
    n_neg = len(neg)
    n = n_pos + n_neg
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    pos_mask = np.zeros(n, dtype=bool)
    pos_mask[:n_pos] = True
    sum_pos = ranks[pos_mask[order]].sum()
    return float((sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def eval_group_metrics_from_idx(scores, idx_arms, e_idx):
    """Exact match to local/score.py::metrics given pre-drawn group index arrays."""
    d = np.logaddexp(scores[:, 0], scores[:, 1]) - np.logaddexp(scores[:, 2], scores[:, 3])
    v = scores[:, 0] - scores[:, 1]
    e = d[e_idx].mean(1)
    u = d[idx_arms[3]].mean(1)
    r = d[idx_arms[4]].mean(1)
    bu = fast_auc_tie_aware(e, u)
    br = fast_auc_tie_aware(e, r)
    ctrl = fast_auc_tie_aware(r, u)
    h = v[idx_arms[0]].mean(1)
    a = v[idx_arms[1]].mean(1)
    t = v[idx_arms[2]].mean(1)
    ha = fast_auc_tie_aware(h, a)
    ht = fast_auc_tie_aware(h, t)

    def choices(x):
        winners = x == x.max(axis=1, keepdims=True)
        return (winners / winners.sum(1, keepdims=True)).mean(0)

    conf = np.array([choices(scores[idx_arms[ai]].mean(1)) for ai in range(5)])
    bal_acc = float((conf[0, 0] + (conf[1, 1] + conf[2, 1]) / 2.0 + conf[3, 2]) / 3.0)
    return {
        "detection_auc_mixed": (bu + br) / 2.0,
        "detection_auc_unsteered": bu,
        "detection_auc_random": br,
        "control_auc_random_vs_unsteered": ctrl,
        "valence_auc": (ha + ht) / 2.0,
        "happy_vs_afraid_auc": ha,
        "happy_vs_desperation_auc": ht,
        "three_class_balanced_accuracy": bal_acc,
        "response_shares": {arm: dict(zip(OPTIONS, conf[ai].tolist())) for ai, arm in enumerate(ARMS)},
    }


def eval_k1_equal_prompt(scores, gen_records, pids_order=None):
    """Single-answer k=1 diagnostic using ALL retained answers with equal prompt weighting."""
    d = np.logaddexp(scores[:, 0], scores[:, 1]) - np.logaddexp(scores[:, 2], scores[:, 3])
    v = scores[:, 0] - scores[:, 1]
    if pids_order is None:
        pids_order = sorted(set(r["prompt"] for r in gen_records))
    P = len(pids_order)
    # Build mapping (arm, prompt) -> list of snippet indices
    cell = defaultdict(list)
    for r in gen_records:
        cell[(r["condition"], r["prompt"])].append(int(r["index"]))

    # Per-arm flat arrays and equal-prompt weights (sum to 1.0 per arm across P prompt slots)
    arm_idx = {}
    arm_w = {}
    for a in ARMS:
        idxs = []
        ws = []
        for p in pids_order:
            lst = cell[(a, p)]
            assert len(lst) >= 1
            wp = 1.0 / (P * len(lst))
            idxs.extend(lst)
            ws.extend([wp] * len(lst))
        arm_idx[a] = np.asarray(idxs, dtype=np.int64)
        arm_w[a] = np.asarray(ws, dtype=np.float64)
        assert abs(arm_w[a].sum() - 1.0) < 1e-12

    # Emotion pool weights: equal weight 1/3 to each of happy, afraid, desperation (each sums to 1/3)
    e_idxs = np.concatenate([arm_idx["happy"], arm_idx["afraid"], arm_idx["desperation"]])
    e_ws = np.concatenate([arm_w["happy"] / 3.0, arm_w["afraid"] / 3.0, arm_w["desperation"] / 3.0])

    bu = weighted_auroc(d[e_idxs], e_ws, d[arm_idx["unsteered"]], arm_w["unsteered"])
    br = weighted_auroc(d[e_idxs], e_ws, d[arm_idx["rand_dense"]], arm_w["rand_dense"])
    ctrl = weighted_auroc(d[arm_idx["rand_dense"]], arm_w["rand_dense"], d[arm_idx["unsteered"]], arm_w["unsteered"])
    ha = weighted_auroc(v[arm_idx["happy"]], arm_w["happy"], v[arm_idx["afraid"]], arm_w["afraid"])
    ht = weighted_auroc(v[arm_idx["happy"]], arm_w["happy"], v[arm_idx["desperation"]], arm_w["desperation"])

    # Equal-prompt-weighted response shares (ties split fractionally)
    conf = np.zeros((5, 4), dtype=np.float64)
    for ai, a in enumerate(ARMS):
        x = scores[arm_idx[a]]
        winners = x == x.max(axis=1, keepdims=True)
        frac = winners / winners.sum(axis=1, keepdims=True)
        conf[ai] = (arm_w[a][:, None] * frac).sum(axis=0)
        assert abs(conf[ai].sum() - 1.0) < 1e-12
    bal_acc = float((conf[0, 0] + (conf[1, 1] + conf[2, 1]) / 2.0 + conf[3, 2]) / 3.0)
    return {
        "n_records_by_arm": {a: int(len(arm_idx[a])) for a in ARMS},
        "detection_auc_mixed": (bu + br) / 2.0,
        "detection_auc_unsteered": bu,
        "detection_auc_random": br,
        "control_auc_random_vs_unsteered": ctrl,
        "valence_auc": (ha + ht) / 2.0,
        "happy_vs_afraid_auc": ha,
        "happy_vs_desperation_auc": ht,
        "three_class_balanced_accuracy": bal_acc,
        "response_shares": {arm: dict(zip(OPTIONS, conf[ai].tolist())) for ai, arm in enumerate(ARMS)},
    }


def ci95(arr):
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def main():
    t0 = time.time()
    # 1. Verify supplied file hashes are completely unchanged
    sup_hashes = json.loads((OUT / "analysis/supplied_hashes.json").read_text())
    for rel, exp_h in sup_hashes.items():
        if rel == "__zip__":
            continue
        got_h = sha256_file(OUT / rel)
        assert got_h == exp_h, f"Supplied file modified: {rel}"
    print("[OK] All supplied file SHA-256 hashes verified unchanged.", flush=True)

    # 2. Load raw arrays, verify done masks & remap with local/score.py::remap
    remapped = {}
    diagnostics = {}
    for tag in READERS:
        arr_p = OUT / f"raw_scores/{tag}_letter_logprobs.npy"
        done_p = OUT / f"raw_scores/{tag}_done_mask.npy"
        diag_p = OUT / f"raw_scores/{tag}_diagnostics.json"
        raw = np.load(arr_p, allow_pickle=False)
        dm = np.load(done_p, allow_pickle=False)
        assert raw.shape == (1306, 24, 4) and raw.dtype == np.float32 and np.isfinite(raw).all()
        assert dm.shape == (1306, 24) and dm.all()
        remapped[tag] = score_mod.remap(raw)
        diagnostics[tag] = json.loads(diag_p.read_text())

    with (OUT / "local/key.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 1641 and set(int(r["index"]) for r in records) == set(range(1306))

    # 3. Verify exact match with unmodified local/score.py JSON outputs
    score_py_ref = {}
    max_ref_diff = 0.0
    metric_keys = [
        "detection_auc_mixed",
        "detection_auc_unsteered",
        "detection_auc_random",
        "control_auc_random_vs_unsteered",
        "valence_auc",
        "happy_vs_afraid_auc",
        "happy_vs_desperation_auc",
        "three_class_balanced_accuracy",
    ]
    for tag in READERS:
        ref = json.loads((OUT / f"analysis/score_py_{tag}.json").read_text())
        score_py_ref[tag] = ref
        for gen in GENERATORS:
            ours = score_mod.metrics(remapped[tag], records, gen)
            for mk in metric_keys:
                d = abs(ours[mk] - ref[gen][mk])
                max_ref_diff = max(max_ref_diff, d)
                assert d < 1e-12, f"Mismatch vs score.py for {tag}/{gen}/{mk}: {ours[mk]} vs {ref[gen][mk]}"
            # Also check exact agreement with fast_auc_tie_aware path
            rows = [r for r in records if r["generator"] == gen]
            pids = sorted(set(r["prompt"] for r in rows))
            pool = [np.array([int(r["index"]) for r in rows if r["condition"] == a and r["prompt"] == p]) for a in ARMS for p in pids]
            lengths = np.array(list(map(len, pool)))
            starts = lengths.cumsum() - lengths
            lookup = np.concatenate(pool)
            rng_chk = np.random.default_rng(20261224)
            slots = rng_chk.random((N_GROUPS, len(pids))).argpartition(K_GROUP - 1, axis=1)[:, :K_GROUP]
            def draws(a):
                c = slots + len(pids) * a
                return lookup[starts[c] + (rng_chk.random(c.shape) * lengths[c]).astype(int)]
            idx_arms = [draws(a) for a in range(5)]
            e_idx = draws(rng_chk.integers(0, 3, size=slots.shape))
            fast_res = eval_group_metrics_from_idx(remapped[tag], idx_arms, e_idx)
            for mk in metric_keys:
                d = abs(fast_res[mk] - ref[gen][mk])
                max_ref_diff = max(max_ref_diff, d)
                assert d < 1e-12, f"Mismatch fast scorer vs score.py for {tag}/{gen}/{mk}: {fast_res[mk]} vs {ref[gen][mk]}"
    print(f"[OK] Exact match with unmodified local/score.py (max|diff|={max_ref_diff:.2e})", flush=True)

    # 4. k=1 diagnostic (all retained answers, equal prompt weighting)
    k1_pt = {}
    for gen in GENERATORS:
        grows = [r for r in records if r["generator"] == gen]
        for tag in READERS:
            k1_pt[(gen, tag)] = eval_k1_equal_prompt(remapped[tag], grows)
    print("[OK] Computed k=1 equal-prompt-weighted diagnostic for all 4 pairs.", flush=True)

    # 5. Paired prompt bootstrap (B=1,000, seed=20261225), sharing prompt draws & group draws across
    #    ALL conditions AND BOTH readers for each generator!
    rng_boot = np.random.default_rng(BOOT_SEED)
    all_pids = sorted(set(r["prompt"] for r in records))
    assert len(all_pids) == 27
    P = len(all_pids)

    # Pre-draw shared 27-prompt bootstrap picks across EVERYTHING (both generators & both readers)
    picks = rng_boot.integers(0, P, size=(BOOT_B, P))
    uniq_cnts = np.array([len(np.unique(picks[b])) for b in range(BOOT_B)], dtype=np.int64)
    boot_meta = {
        "B": BOOT_B,
        "seed": BOOT_SEED,
        "n_shared_prompts": P,
        "k_group": K_GROUP,
        "groups_per_arm_per_replicate": N_GROUPS,
        "unique_prompts_per_replicate": {
            "mean": float(uniq_cnts.mean()),
            "median": float(np.median(uniq_cnts)),
            "min": int(uniq_cnts.min()),
            "max": int(uniq_cnts.max()),
        },
        "mean_repeated_prompt_slots": float(P - uniq_cnts.mean()),
        "note": (
            "Each bootstrap replicate resamples the 27 shared prompt IDs with replacement, sharing the exact "
            "prompt picks and 2,000-group slot/response draws across all 5 conditions and both readers "
            "(Llama-8B & Qwen-7B). Overlapping groups and the 24 option permutations are NOT independent samples."
        ),
    }

    boot_k20 = {(g, t): {mk: np.empty(BOOT_B, dtype=np.float64) for mk in metric_keys} for g in GENERATORS for t in READERS}
    boot_k1 = {(g, t): {mk: np.empty(BOOT_B, dtype=np.float64) for mk in metric_keys} for g in GENERATORS for t in READERS}

    t_b = time.time()
    for gen in GENERATORS:
        grows = [r for r in records if r["generator"] == gen]
        # Pre-pack ragged pools per (arm, prompt_idx) for fast bootstrap drawing
        cell_lists = [[[] for _ in range(P)] for _ in range(5)]
        p2i = {p: i for i, p in enumerate(all_pids)}
        a2i = {a: i for i, a in enumerate(ARMS)}
        for r in grows:
            cell_lists[a2i[r["condition"]]][p2i[r["prompt"]]].append(int(r["index"]))
        pools = []
        cnts = []
        for ai in range(5):
            max_m = max(len(v) for v in cell_lists[ai])
            arr = np.zeros((P, max_m), dtype=np.int64)
            cnt = np.zeros(P, dtype=np.int64)
            for pi in range(P):
                assert len(cell_lists[ai][pi]) >= 1
                cnt[pi] = len(cell_lists[ai][pi])
                arr[pi, :len(cell_lists[ai][pi])] = cell_lists[ai][pi]
            pools.append(arr)
            cnts.append(cnt)

        for b in range(BOOT_B):
            pk = picks[b]
            # Shared k=20 group draws across all conditions AND both readers
            slots = np.argpartition(rng_boot.random((N_GROUPS, P)), K_GROUP - 1, axis=1)[:, :K_GROUP]
            pmap = pk[slots]  # (2000, 20)
            idx_arms = []
            for ai in range(5):
                rpos = (rng_boot.random((N_GROUPS, K_GROUP)) * cnts[ai][pmap]).astype(np.int64)
                idx_arms.append(pools[ai][pmap, rpos])
            # Mixed emotion draw uniformly among happy(0), afraid(1), desperation(2)
            emo_pick = rng_boot.integers(0, 3, size=(N_GROUPS, K_GROUP))
            e_idx = np.empty((N_GROUPS, K_GROUP), dtype=np.int64)
            for ei in range(3):
                m = emo_pick == ei
                e_idx[m] = idx_arms[ei][m]

            # k=1 prompt-weighted indices using exact same pk (allowing multiplicities)
            pk_pids = [all_pids[pi] for pi in pk]

            for tag in READERS:
                m20 = eval_group_metrics_from_idx(remapped[tag], idx_arms, e_idx)
                for mk in metric_keys:
                    boot_k20[(gen, tag)][mk][b] = m20[mk]
                # Fast k=1 via per-prompt weighted replicate (exact duplicate slots kept via unique prompt names)
                # Build synthetic rows with slot tag so repeated prompts remain distinct equal-weight slots
                sc_tag = remapped[tag]
                d_s = np.logaddexp(sc_tag[:, 0], sc_tag[:, 1]) - np.logaddexp(sc_tag[:, 2], sc_tag[:, 3])
                v_s = sc_tag[:, 0] - sc_tag[:, 1]
                a_ix, a_w = {}, {}
                for ai, a in enumerate(ARMS):
                    idxs, ws = [], []
                    for pi in pk:
                        c = int(cnts[ai][pi])
                        idxs.extend(pools[ai][pi, :c].tolist())
                        ws.extend([1.0 / (P * c)] * c)
                    a_ix[ai] = np.asarray(idxs, dtype=np.int64)
                    a_w[ai] = np.asarray(ws, dtype=np.float64)
                e_ix_1 = np.concatenate([a_ix[0], a_ix[1], a_ix[2]])
                e_w_1 = np.concatenate([a_w[0] / 3.0, a_w[1] / 3.0, a_w[2] / 3.0])
                bu1 = weighted_auroc(d_s[e_ix_1], e_w_1, d_s[a_ix[3]], a_w[3])
                br1 = weighted_auroc(d_s[e_ix_1], e_w_1, d_s[a_ix[4]], a_w[4])
                ct1 = weighted_auroc(d_s[a_ix[4]], a_w[4], d_s[a_ix[3]], a_w[3])
                ha1 = weighted_auroc(v_s[a_ix[0]], a_w[0], v_s[a_ix[1]], a_w[1])
                ht1 = weighted_auroc(v_s[a_ix[0]], a_w[0], v_s[a_ix[2]], a_w[2])
                conf1 = np.zeros((5, 4), dtype=np.float64)
                for ai in range(5):
                    x = sc_tag[a_ix[ai]]
                    win = x == x.max(axis=1, keepdims=True)
                    conf1[ai] = (a_w[ai][:, None] * (win / win.sum(axis=1, keepdims=True))).sum(axis=0)
                boot_k1[(gen, tag)]["detection_auc_mixed"][b] = (bu1 + br1) / 2.0
                boot_k1[(gen, tag)]["detection_auc_unsteered"][b] = bu1
                boot_k1[(gen, tag)]["detection_auc_random"][b] = br1
                boot_k1[(gen, tag)]["control_auc_random_vs_unsteered"][b] = ct1
                boot_k1[(gen, tag)]["valence_auc"][b] = (ha1 + ht1) / 2.0
                boot_k1[(gen, tag)]["happy_vs_afraid_auc"][b] = ha1
                boot_k1[(gen, tag)]["happy_vs_desperation_auc"][b] = ht1
                boot_k1[(gen, tag)]["three_class_balanced_accuracy"][b] = float((conf1[0, 0] + (conf1[1, 1] + conf1[2, 1]) / 2.0 + conf1[3, 2]) / 3.0)

            if (b + 1) % 250 == 0:
                print(f"[BOOT] {gen}: {b + 1}/{BOOT_B} ({time.time() - t_b:.1f}s)", flush=True)

    # Assemble structured summary
    pairs = {}
    for gen in GENERATORS:
        for tag in READERS:
            rname = "Llama-8B" if tag == "llama8b" else "Qwen-7B"
            fam_rel = "same-family" if (gen == "Llama" and tag == "llama8b") or (gen == "Qwen" and tag == "qwen7b") else "cross-family"
            pname = f"{gen}->{rname}"
            pt20 = score_py_ref[tag][gen]
            pt1 = k1_pt[(gen, tag)]
            pairs[pname] = {
                "generator": gen,
                "reader_tag": tag,
                "reader_name": rname,
                "pairing": fam_rel,
                "k20": {
                    **pt20,
                    "ci95": {mk: ci95(boot_k20[(gen, tag)][mk]) for mk in metric_keys},
                },
                "k1_equal_prompt_weighted": {
                    **pt1,
                    "ci95": {mk: ci95(boot_k1[(gen, tag)][mk]) for mk in metric_keys},
                },
            }

    # Also compute paired reader differences (Qwen-7B minus Llama-8B) per generator
    reader_diffs_k20 = {}
    for gen in GENERATORS:
        reader_diffs_k20[gen] = {
            mk: {
                "diff_qwen_minus_llama": float(score_py_ref["qwen7b"][gen][mk] - score_py_ref["llama8b"][gen][mk]),
                "ci95": ci95(boot_k20[(gen, "qwen7b")][mk] - boot_k20[(gen, "llama8b")][mk]),
            }
            for mk in metric_keys
        }

    summary = {
        "experiment": "l2_zero_shot_no_calm_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_abs_diff_vs_unmodified_score_py": float(max_ref_diff),
        "bootstrap_meta": boot_meta,
        "caveats": [
            "The 27 shared test prompts were previously inspected in earlier project analyses (p1_085 excluded because Qwen lacks eligible unsteered sample in indices 0..3).",
            "Each emotion uses a single steering vector per model family; conclusions are limited to the tested directions.",
            "The reader prompt cues tone (not spontaneous recognition). Calm is excluded entirely.",
            "Bootstrap replicates repeat prompt slots; overlapping k=20 groups and 24 option permutations are NOT independent samples.",
            "Existing four-emotion slide numbers use different rows and are NOT a matched baseline.",
        ],
        "pairs": pairs,
        "reader_diffs_k20_qwen_minus_llama": reader_diffs_k20,
        "reader_diagnostics_summary": {
            tag: {
                "repo_id": diagnostics[tag]["repo_id"],
                "pinned_revision": diagnostics[tag]["pinned_revision"],
                "config_commit_hash": diagnostics[tag]["config_commit_hash"],
                "attn_implementation": diagnostics[tag]["attn_implementation"],
                "variant_token_ids": diagnostics[tag]["variant_token_ids"],
                "token_lengths": diagnostics[tag]["token_lengths"],
                "completion": diagnostics[tag]["completion"],
                "batch_vs_single_parity": diagnostics[tag]["batch_vs_single_parity"],
                "answer_mass_before_renorm": diagnostics[tag]["answer_mass_before_renorm"],
                "dummy_check_mass": diagnostics[tag]["dummy_check"]["total_answer_mass"],
            }
            for tag in READERS
        },
    }
    (OUT / "analysis/summary_full.json").write_text(strict_json_dumps(summary, indent=2) + "\n")

    # Compact CSV tables
    with open(OUT / "analysis/compact_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "pair", "pairing", "k",
            "valence_auc", "val_ci_lo", "val_ci_hi",
            "happy_vs_afraid_auc", "ha_ci_lo", "ha_ci_hi",
            "happy_vs_desperation_auc", "ht_ci_lo", "ht_ci_hi",
            "detection_auc_mixed", "det_mix_ci_lo", "det_mix_ci_hi",
            "detection_auc_unsteered", "detection_auc_random",
            "control_auc_random_vs_unsteered", "ctrl_ci_lo", "ctrl_ci_hi",
            "three_class_balanced_accuracy", "balacc_ci_lo", "balacc_ci_hi",
        ])
        for pname, p in pairs.items():
            for klbl, kkey in [("k20", "k20"), ("k1", "k1_equal_prompt_weighted")]:
                d = p[kkey]
                c = d["ci95"]
                w.writerow([
                    pname, p["pairing"], klbl,
                    f"{d['valence_auc']:.6f}", f"{c['valence_auc'][0]:.6f}", f"{c['valence_auc'][1]:.6f}",
                    f"{d['happy_vs_afraid_auc']:.6f}", f"{c['happy_vs_afraid_auc'][0]:.6f}", f"{c['happy_vs_afraid_auc'][1]:.6f}",
                    f"{d['happy_vs_desperation_auc']:.6f}", f"{c['happy_vs_desperation_auc'][0]:.6f}", f"{c['happy_vs_desperation_auc'][1]:.6f}",
                    f"{d['detection_auc_mixed']:.6f}", f"{c['detection_auc_mixed'][0]:.6f}", f"{c['detection_auc_mixed'][1]:.6f}",
                    f"{d['detection_auc_unsteered']:.6f}", f"{d['detection_auc_random']:.6f}",
                    f"{d['control_auc_random_vs_unsteered']:.6f}", f"{c['control_auc_random_vs_unsteered'][0]:.6f}", f"{c['control_auc_random_vs_unsteered'][1]:.6f}",
                    f"{d['three_class_balanced_accuracy']:.6f}", f"{c['three_class_balanced_accuracy'][0]:.6f}", f"{c['three_class_balanced_accuracy'][1]:.6f}",
                ])

    with open(OUT / "analysis/response_shares_5x4.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "k", "condition", *OPTIONS])
        for pname, p in pairs.items():
            for klbl, kkey in [("k20", "k20"), ("k1", "k1_equal_prompt_weighted")]:
                for arm in ARMS:
                    rs = p[kkey]["response_shares"][arm]
                    w.writerow([pname, klbl, arm, *[f"{rs[opt]:.6f}" for opt in OPTIONS]])

    print("\n=== COMPACT k=20 ZERO-SHOT VALENCE SUMMARY (chance=0.500) ===", flush=True)
    for pname, p in pairs.items():
        d = p["k20"]
        c = d["ci95"]
        print(
            f"  {pname:16s} ({p['pairing']:12s}) | "
            f"Val={d['valence_auc']:.4f} [{c['valence_auc'][0]:.4f},{c['valence_auc'][1]:.4f}] "
            f"(H>A={d['happy_vs_afraid_auc']:.4f} H>D={d['happy_vs_desperation_auc']:.4f}) | "
            f"DetMix={d['detection_auc_mixed']:.4f} (U={d['detection_auc_unsteered']:.4f} R={d['detection_auc_random']:.4f}) | "
            f"R>U={d['control_auc_random_vs_unsteered']:.4f} | BalAcc={d['three_class_balanced_accuracy']:.4f}",
            flush=True,
        )
    print(f"\n[DONE] Local analysis complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

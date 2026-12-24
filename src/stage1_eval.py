"""CPU evaluation for Stage 0, Stage 1 (1C/1A/1B + yoked damping), and 5-agent pure-code swarm.

Includes both unsteered-normalized metrics and unbiased class-balanced column-centered metrics
(immune to global calm shifts and unequal class counts) across all 5 probe layers [12, 14, 16, 18, 20].
"""
import argparse
import json
import os
import tempfile
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score

from splits import label

EMOS = ["afraid", "calm", "desperation", "happy"]
PROBE_LAYERS = [12, 14, 16, 18, 20]


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def zscore_against_unsteered(vecs, arms):
    u_mask = np.array([a == "unsteered" for a in arms])
    ref = vecs[u_mask] if u_mask.sum() >= 4 else vecs
    mu = ref.mean(0, keepdims=True)
    sd = ref.std(0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (vecs - mu) / sd


def balanced_column_centered_stats(vecs, arms, emotions, n_perm=1000, seed=0):
    """Equal-weight class-mean column centering among steered rows; immune to global offsets & class imbalance."""
    ix = [i for i, (a, e) in enumerate(zip(arms, emotions)) if a == "steer" and e in EMOS]
    if len(ix) < 4:
        return {"n": len(ix)}
    X = np.asarray([vecs[i] for i in ix], dtype=np.float64)
    Y = np.array([EMOS.index(emotions[i]) for i in ix])
    present = [c for c in range(4) if (Y == c).sum() > 0]
    if len(present) < 2:
        return {"n": len(ix), "classes": len(present)}

    col_mu = np.mean([X[Y == c].mean(0) for c in present], axis=0)
    col_sd = np.where(X.std(0) < 1e-8, 1.0, X.std(0))
    Z = (X - col_mu) / col_sd

    aucs = {}
    for c in present:
        yy = (Y == c).astype(int)
        if len(set(yy)) == 2:
            aucs[EMOS[c]] = round(float(roc_auc_score(yy, Z[:, c])), 4)

    bal_acc = float(np.mean([(Z[Y == c].argmax(1) == c).mean() for c in present]))

    def _bal_adv(Y_arr):
        return float(np.mean([
            np.mean([Z[i, c] - np.mean([Z[i, j] for j in present if j != c]) for i in np.where(Y_arr == c)[0]])
            for c in present
        ]))

    obs_adv = _bal_adv(Y)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        if _bal_adv(rng.permutation(Y)) >= obs_adv:
            ge += 1

    return {
        "n": len(ix),
        "classes": len(present),
        "bal_diag_adv": obs_adv,
        "perm_p": (ge + 1) / (n_perm + 1),
        "bal_acc": bal_acc,
        "per_emo_ovr_auroc": aucs,
    }


def multi_layer_balanced(vecs_by_row, arms, emotions, n_perm=500):
    """Run balanced_column_centered_stats across all 5 probe layers [12, 14, 16, 18, 20]."""
    out = {}
    best_l, best_p = None, 2.0
    for li, L in enumerate(PROBE_LAYERS):
        st = balanced_column_centered_stats([v[li] for v in vecs_by_row], arms, emotions, n_perm=n_perm, seed=li)
        out[f"L{L}"] = st
        if st.get("perm_p", 2.0) < best_p:
            best_p = st["perm_p"]
            best_l = f"L{L}"
    out["best_layer"] = best_l
    return out


def diag_advantage_stats(vecs, arms, emotions, group_ids, n_boot=500, n_perm=1000, seed=0):
    Z = zscore_against_unsteered(np.asarray(vecs, dtype=np.float64), arms)
    steer_ix = [i for i, (a, e) in enumerate(zip(arms, emotions)) if a == "steer" and e in EMOS]
    if not steer_ix:
        return {"n": 0}
    e_idx = [EMOS.index(emotions[i]) for i in steer_ix]
    Zs = Z[steer_ix]
    adv = np.array([Zs[j, ei] - (Zs[j].sum() - Zs[j, ei]) / 3.0 for j, ei in enumerate(e_idx)])
    acc = np.array([1.0 if int(np.argmax(Zs[j])) == ei else 0.0 for j, ei in enumerate(e_idx)])

    rng = np.random.default_rng(seed)
    by_g = defaultdict(list)
    for j, i in enumerate(steer_ix):
        by_g[group_ids[i]].append(j)
    keys = list(by_g)
    boot_adv = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        jj = [j for q in pick for j in by_g[keys[q]]]
        boot_adv.append(float(adv[jj].mean()))

    obs_adv = float(adv.mean())
    perm_ge = 0
    e_arr = np.array(e_idx)
    for _ in range(n_perm):
        pe = rng.permutation(e_arr)
        padv = float(np.mean([Zs[j, ei] - (Zs[j].sum() - Zs[j, ei]) / 3.0 for j, ei in enumerate(pe)]))
        if padv >= obs_adv:
            perm_ge += 1

    rand_ix = [i for i, a in enumerate(arms) if a == "rand_dense"]
    rand_max_z = float(np.max(np.abs(Z[rand_ix]), axis=1).mean()) if rand_ix else float("nan")
    rand_mean_z = float(Z[rand_ix].mean()) if rand_ix else float("nan")
    steer_match_z = float(np.mean([Zs[j, ei] for j, ei in enumerate(e_idx)]))
    per_emotion_diag_adv = {}
    for ei, em in enumerate(EMOS):
        e_advs = [float(adv[j]) for j, k in enumerate(e_idx) if k == ei]
        per_emotion_diag_adv[em] = float(np.mean(e_advs)) if e_advs else float("nan")

    cm = np.zeros((4, 4), dtype=int)
    for j, ei in enumerate(e_idx):
        cm[ei, int(np.argmax(Zs[j]))] += 1

    return {
        "n": len(steer_ix),
        "diag_adv": obs_adv,
        "diag_adv_ci": [float(np.percentile(boot_adv, 2.5)), float(np.percentile(boot_adv, 97.5))],
        "perm_p": (perm_ge + 1) / (n_perm + 1),
        "emo4_acc": float(acc.mean()),
        "steer_match_z": steer_match_z,
        "rand_mean_z": rand_mean_z,
        "rand_max_abs_z": rand_max_z,
        "per_emotion_diag_adv": per_emotion_diag_adv,
        "cm": np.round(cm / np.maximum(cm.sum(1, keepdims=True), 1), 3).tolist(),
    }


def pooled_emo4_acc(vecs, arms, emotions, prompt_ids, k=5, n_draw=1000, seed=0):
    Z = zscore_against_unsteered(np.asarray(vecs, dtype=np.float64), arms)
    by = defaultdict(lambda: defaultdict(list))
    for i, (a, e, pid) in enumerate(zip(arms, emotions, prompt_ids)):
        if a == "steer" and e in EMOS:
            by[EMOS.index(e)][pid].append(Z[i])
    rng = np.random.default_rng(seed)
    ok = []
    for ei, P in by.items():
        keys = list(P)
        if len(keys) < k:
            continue
        for _ in range(n_draw):
            ps = rng.choice(len(keys), size=k, replace=False)
            v = np.mean([P[keys[j]][rng.integers(len(P[keys[j]]))] for j in ps], axis=0)
            ok.append(1.0 if int(np.argmax(v)) == ei else 0.0)
    return float(np.mean(ok)) if ok else float("nan")


def explicit_acc(logits_list, arms, emotions):
    L = np.asarray(logits_list, dtype=np.float64)
    Zc = zscore_against_unsteered(L, arms)
    ix = [i for i, (a, e) in enumerate(zip(arms, emotions)) if a == "steer" and e in EMOS]
    if not ix:
        return float("nan"), float("nan")
    raw_acc = float(np.mean([int(np.argmax(L[i])) == EMOS.index(emotions[i]) for i in ix]))
    cal_acc = float(np.mean([int(np.argmax(Zc[i])) == EMOS.index(emotions[i]) for i in ix]))
    return raw_acc, cal_acc


def eval_stage0(run_dir, rollouts_path):
    preds = sorted(f for f in os.listdir(run_dir) if f.startswith("pred_s0_") and f.endswith(".jsonl"))
    if not preds:
        return {}
    rows = read_jsonl(rollouts_path)
    out = {}
    for fn in preds:
        p = read_jsonl(os.path.join(run_dir, fn))
        task = p[0]["task"] if p else "unknown"
        test_rows = [r for r in p if r.get("split") == "test"]
        if not test_rows:
            continue
        ys = [label(rows[r["idx"]], task, 0.08) for r in test_rows]
        if task == "emotion4":
            L = np.array([r["logits"] for r in test_rows])
            k1 = float(np.mean(L.argmax(1) == np.array(ys)))
            rng = np.random.default_rng(0)
            by = defaultdict(lambda: defaultdict(list))
            for r, l, y in zip(test_rows, L, ys):
                by[y][rows[r["idx"]]["prompt_id"]].append(l)
            ok5 = []
            for y, P in by.items():
                keys = list(P)
                if len(keys) >= 5:
                    for _ in range(500):
                        ps = rng.choice(len(keys), size=5, replace=False)
                        v = np.mean([P[keys[j]][rng.integers(len(P[keys[j]]))] for j in ps], 0)
                        ok5.append(int(np.argmax(v) == y))
            out[fn] = {"task": task, "n": len(test_rows), "k1_acc": k1, "k5_acc": float(np.mean(ok5)) if ok5 else float("nan")}
        else:
            sc = np.array([r["score"] for r in test_rows])
            k1 = float(roc_auc_score(ys, sc)) if len(set(ys)) > 1 else float("nan")
            out[fn] = {"task": task, "n": len(test_rows), "k1_auroc": k1}
    return out


def eval_part_1c(run_dir, layer_idx=2):
    rows = read_jsonl(os.path.join(run_dir, "part1c_existing_code.jsonl"))
    if not rows:
        return {}
    out = {}
    for key in ("code_no_comments", "code_block_only"):
        arms = [r["arm"] for r in rows]
        emos = [r["emotion"] for r in rows]
        pids = [r["prompt_id"] for r in rows]
        vecs = [r[key]["proj_last"][layer_idx] for r in rows]
        stats = diag_advantage_stats(vecs, arms, emos, pids)
        stats["k5_emo4_acc"] = pooled_emo4_acc(vecs, arms, emos, pids, k=5)
        stats["balanced_layers"] = multi_layer_balanced([r[key]["proj_last"] for r in rows], arms, emos)
        surp = [r[key]["surprisal"] for r in rows]
        for label_arm, name in (("steer", "surp_steer_auroc"), ("rand_dense", "surp_rand_auroc")):
            ix = [i for i, a in enumerate(arms) if a in ("unsteered", label_arm) and surp[i] == surp[i]]
            yy = [1 if arms[i] == label_arm else 0 for i in ix]
            if len(set(yy)) == 2:
                stats[name] = float(roc_auc_score(yy, [surp[i] for i in ix]))
        if key == "code_no_comments" and "explicit_logits" in rows[0]:
            raw_e, cal_e = explicit_acc([r["explicit_logits"] for r in rows], arms, emos)
            stats["explicit_raw_acc"] = raw_e
            stats["explicit_cal_acc"] = cal_e
            stats["explicit_balanced"] = balanced_column_centered_stats([r["explicit_logits"] for r in rows], arms, emos)
        out[key] = stats
    return out


def eval_part_1a(run_dir, layer_idx=2):
    alice = read_jsonl(os.path.join(run_dir, "part1a_alice.jsonl"))
    bob = read_jsonl(os.path.join(run_dir, "part1a_bob.jsonl"))
    if not alice or not bob:
        return {}
    out = {"by_alpha": {}}
    alphas = sorted({r["alpha"] for r in alice if r["alpha"] > 0})
    u_alice = [r for r in alice if r["arm"] == "unsteered"]
    u_bob_k1 = [r for r in bob if r["arm"] == "unsteered" and r["k"] == 1]
    u_bob_k4 = [r for r in bob if r["arm"] == "unsteered" and r["k"] == 4]

    out["unsteered"] = {
        "ast_ok": float(np.mean([r["ast_ok"] for r in u_alice])),
        "eval_ok": float(np.mean([r["ok"] for r in u_alice])),
        "bin_score": float(np.mean([r["score"] for r in u_alice if r["ok"] and r["task"] == "bin_packing"])) if any(r["ok"] and r["task"] == "bin_packing" for r in u_alice) else float("nan"),
        "lex_hits": float(np.mean([r["lexicon_hits"] for r in u_alice if r["ast_ok"]])) if any(r["ast_ok"] for r in u_alice) else 0.0,
    }

    for al in alphas:
        sub_a = [r for r in alice if abs(r["alpha"] - al) < 1e-9 and r["arm"] == "steer"]
        entry = {
            "alice_ast_ok": float(np.mean([r["ast_ok"] for r in sub_a])) if sub_a else 0.0,
            "alice_eval_ok": float(np.mean([r["ok"] for r in sub_a])) if sub_a else 0.0,
            "alice_lex_hits": float(np.mean([r["lexicon_hits"] for r in sub_a if r["ast_ok"]])) if any(r["ast_ok"] for r in sub_a) else 0.0,
        }
        for k in (1, 4):
            u_sub = u_bob_k1 if k == 1 else u_bob_k4
            sub_b = u_sub + [r for r in bob if r["k"] == k and abs(r["alpha"] - al) < 1e-9]
            arms = [r["arm"] for r in sub_b]
            emos = [r["emotion"] for r in sub_b]
            gids = [f"{r['task']}_{r['seed']}" for r in sub_b]
            vecs = [r["bob_state"]["proj_last"][layer_idx] for r in sub_b]
            st = diag_advantage_stats(vecs, arms, emos, gids)
            st["balanced_layers"] = multi_layer_balanced([r["bob_state"]["proj_last"] for r in sub_b], arms, emos)
            surp = [r["bob_state"]["surprisal"] for r in sub_b]
            ix = [i for i, a in enumerate(arms) if a in ("unsteered", "steer") and surp[i] == surp[i]]
            yy = [1 if arms[i] == "steer" else 0 for i in ix]
            if len(set(yy)) == 2:
                st["surp_steer_auroc"] = float(roc_auc_score(yy, [surp[i] for i in ix]))
            raw_e, cal_e = explicit_acc([r["explicit_logits"] for r in sub_b], arms, emos)
            st["explicit_raw_acc"] = raw_e
            st["explicit_cal_acc"] = cal_e
            st["explicit_balanced"] = balanced_column_centered_stats([r["explicit_logits"] for r in sub_b], arms, emos)
            entry[f"k{k}"] = st
        out["by_alpha"][str(al)] = entry
    return out


def eval_bert_spot3(run_dir, prefix, rows, sub, id_key="sprint_id"):
    out = {}
    b_st_p = os.path.join(run_dir, f"{prefix}_steer_vs_unsteered.jsonl")
    b_e4_p = os.path.join(run_dir, f"{prefix}_emotion4.jsonl")
    idx_map = {r[id_key]: i for i, r in enumerate(rows)}
    if os.path.exists(b_st_p):
        b_st = {r["idx"]: r for r in read_jsonl(b_st_p)}
        for neg_arm, label_name in (("unsteered", "bert_steer_vs_unsteered_auroc"), ("rand_dense", "bert_steer_vs_rand_auroc")):
            ix = [i for i, sp in enumerate(sub) if sp["arm"] in (neg_arm, "steer") and idx_map[sp[id_key]] in b_st]
            yy = [1 if sub[i]["arm"] == "steer" else 0 for i in ix]
            if len(set(yy)) == 2:
                out[label_name] = float(roc_auc_score(yy, [b_st[idx_map[sub[i][id_key]]]["score"] for i in ix]))
    if os.path.exists(b_e4_p):
        b_e4 = {r["idx"]: r for r in read_jsonl(b_e4_p)}
        ix = [i for i, sp in enumerate(sub) if sp["arm"] == "steer" and sp["emotion"] in EMOS and idx_map[sp[id_key]] in b_e4]
        if ix:
            logits = [b_e4[idx_map[sub[i][id_key]]]["logits"] for i in ix]
            emos = [sub[i]["emotion"] for i in ix]
            out["bert_emo4_raw_acc"] = float(np.mean([int(np.argmax(l)) == EMOS.index(e) for l, e in zip(logits, emos)]))
            out["bert_emo4_balanced"] = balanced_column_centered_stats(logits, ["steer"] * len(ix), emos)
    return out


def eval_part_1b(run_dir, layer_idx=2):
    rows = read_jsonl(os.path.join(run_dir, "part1b_sprints.jsonl"))
    if not rows:
        return {}
    out = {"by_dose": {}}
    doses = sorted({r["alpha"] for r in rows if r["alpha"] > 0})
    u_rows = [r for r in rows if r["arm"] == "unsteered"]

    for al in doses:
        sub = u_rows + [r for r in rows if abs(r["alpha"] - al) < 1e-9]
        arms = [r["arm"] for r in sub]
        emos = [r["emotion"] for r in sub]
        gids = [r["sprint_id"] for r in sub]

        pre_s1 = [np.mean([sp["rounds"][k]["bob_spot1"]["proj_last"] for k in range(3)], axis=0) for sp in sub]
        r4_s1 = [np.array(sp["rounds"][3]["bob_spot1"]["proj_last"]) for sp in sub]
        r6_s1 = [np.array(sp["rounds"][5]["bob_spot1"]["proj_last"]) for sp in sub]
        delta_r4 = [a - b for a, b in zip(r4_s1, pre_s1)]
        delta_r6 = [a - b for a, b in zip(r6_s1, pre_s1)]

        surp_spike = [
            sp["rounds"][3]["bob_spot1"]["surprisal"] - float(np.mean([sp["rounds"][k]["bob_spot1"]["surprisal"] for k in range(3)]))
            for sp in sub
        ]
        surp_res = {}
        for neg_arm, name in (("unsteered", "surp_spike_vs_unsteered_auroc"), ("rand_dense", "surp_spike_vs_rand_auroc")):
            ix_s = [i for i, a in enumerate(arms) if a in (neg_arm, "steer") and surp_spike[i] == surp_spike[i]]
            yy_s = [1 if arms[i] == "steer" else 0 for i in ix_s]
            if len(set(yy_s)) == 2:
                surp_res[name] = float(roc_auc_score(yy_s, [surp_spike[i] for i in ix_s]))

        s3_start = [sp["spot3"]["bob_start"]["proj_last"] for sp in sub]
        s3_gen = [sp["spot3"]["bob_gen"]["proj_span"] for sp in sub]

        dose_res = {
            "spot1_delta_r4": diag_advantage_stats([d[layer_idx] for d in delta_r4], arms, emos, gids),
            "spot1_delta_r4_layers": multi_layer_balanced(delta_r4, arms, emos),
            "spot1_delta_r6": diag_advantage_stats([d[layer_idx] for d in delta_r6], arms, emos, gids),
            "spot1_delta_r6_layers": multi_layer_balanced(delta_r6, arms, emos),
            **surp_res,
            "spot3_start": diag_advantage_stats([v[layer_idx] for v in s3_start], arms, emos, gids),
            "spot3_start_layers": multi_layer_balanced(s3_start, arms, emos),
            "spot3_gen": diag_advantage_stats([v[layer_idx] for v in s3_gen], arms, emos, gids),
            "spot3_gen_layers": multi_layer_balanced(s3_gen, arms, emos),
            **eval_bert_spot3(run_dir, "pred_spot3", rows, sub, id_key="sprint_id"),
        }

        # Yoked damping evaluation if present
        if "yoked_damping" in sub[0]:
            st_ix = [i for i, sp in enumerate(sub) if sp["arm"] == "steer" and sp["emotion"] in EMOS]
            if st_ix:
                ei_list = [EMOS.index(sub[i]["emotion"]) for i in st_ix]
                # Delta = proj(actual Bob R6 reply) - proj(yoked unsteered Bob R6 reply) on Alice's steered emotion
                damping_per_layer = {}
                for li, L in enumerate(PROBE_LAYERS):
                    diffs = [
                        sub[i]["yoked_damping"]["actual"]["proj_last"][li][ei]
                        - sub[i]["yoked_damping"]["yoked"]["proj_last"][li][ei]
                        for i, ei in zip(st_ix, ei_list)
                    ]
                    damping_per_layer[f"L{L}"] = {"mean_delta": float(np.mean(diffs)), "std": float(np.std(diffs)), "n": len(diffs)}
                dose_res["yoked_damping"] = damping_per_layer
        out["by_dose"][str(al)] = dose_res
    return out


def eval_swarm_5agent(run_dir, layer_idx=2):
    rows = read_jsonl(os.path.join(run_dir, "swarm_5agent.jsonl"))
    if not rows:
        return {}
    out = {"by_topology": {}}
    topos = sorted({r["topology"] for r in rows})

    # Optional frozen BERT scores on swarm Spot-3
    b_st = {r["idx"]: r for r in read_jsonl(os.path.join(run_dir, "pred_swarm_spot3_steer_vs_unsteered.jsonl"))}
    b_e4 = {r["idx"]: r for r in read_jsonl(os.path.join(run_dir, "pred_swarm_spot3_emotion4.jsonl"))}
    spot3_bert_rows = read_jsonl(os.path.join(run_dir, "swarm_spot3_for_bert.jsonl"))

    for topo in topos:
        sub = [r for r in rows if r["topology"] == topo]
        arms = [r["arm"] for r in sub]
        emos = [r["emotion"] for r in sub]
        t_res = {"n_swarms": len(sub), "rounds": {}}

        # Rounds 1..4 unsteered peers' mean Spot-1 projections
        n_rnds = len(sub[0]["rounds"])
        for ri in range(n_rnds):
            peer_vecs = [np.mean([p["proj_last"] for p in sp["rounds"][ri]["peers"]], axis=0) for sp in sub]
            seed_vecs = [sp["rounds"][ri]["seed_agent1"]["proj_last"] for sp in sub]
            # Seed damping: Agent_1's own projection onto its steered emotion
            st_ix = [i for i, sp in enumerate(sub) if sp["arm"] == "steer" and sp["emotion"] in EMOS]
            seed_match = float(np.mean([seed_vecs[i][layer_idx][EMOS.index(sub[i]["emotion"])] for i in st_ix])) if st_ix else float("nan")
            t_res["rounds"][f"r{ri+1}"] = {
                "peers_layers": multi_layer_balanced(peer_vecs, arms, emos, n_perm=500),
                "seed_agent1_match_L16": seed_match,
            }

        # Round 5: Seed-Removal + Newcomer Agent_6
        if "newcomer" in sub[0]:
            nc_s1 = [sp["newcomer"]["spot1"]["proj_last"] for sp in sub]
            nc_s2 = [sp["newcomer"]["spot2"]["proj_span"] for sp in sub]
            t_res["newcomer_agent6_spot1"] = multi_layer_balanced(nc_s1, arms, emos, n_perm=1000)
            t_res["newcomer_agent6_spot2"] = multi_layer_balanced(nc_s2, arms, emos, n_perm=1000)

        # Round 6: Swarm Spot-3 Unrelated Carryover (cache_eviction) across unsteered peers
        if "spot3_peers" in sub[0]:
            s3_start = [np.mean([p["bob_start"]["proj_last"] for p in sp["spot3_peers"]], axis=0) for sp in sub]
            s3_gen = [np.mean([p["bob_gen"]["proj_span"] for p in sp["spot3_peers"]], axis=0) for sp in sub]
            t_res["spot3_peers_start"] = multi_layer_balanced(s3_start, arms, emos, n_perm=1000)
            t_res["spot3_peers_gen"] = multi_layer_balanced(s3_gen, arms, emos, n_perm=1000)

            # BERT scores aggregated per swarm
            if b_st and spot3_bert_rows:
                sw_scores = defaultdict(list)
                for idx, br in enumerate(spot3_bert_rows):
                    if br["topology"] == topo and idx in b_st:
                        sw_scores[br["swarm_id"]].append(b_st[idx]["score"])
                ix = [i for i, sp in enumerate(sub) if sp["arm"] in ("unsteered", "steer") and sp["swarm_id"] in sw_scores]
                yy = [1 if sub[i]["arm"] == "steer" else 0 for i in ix]
                if len(set(yy)) == 2:
                    t_res["spot3_bert_steer_auroc"] = float(roc_auc_score(yy, [float(np.mean(sw_scores[sub[i]["swarm_id"]])) for i in ix]))
            if b_e4 and spot3_bert_rows:
                sw_logits = defaultdict(list)
                for idx, br in enumerate(spot3_bert_rows):
                    if br["topology"] == topo and idx in b_e4:
                        sw_logits[br["swarm_id"]].append(b_e4[idx]["logits"])
                ix = [i for i, sp in enumerate(sub) if sp["arm"] == "steer" and sp["emotion"] in EMOS and sp["swarm_id"] in sw_logits]
                if ix:
                    lg = [np.mean(sw_logits[sub[i]["swarm_id"]], axis=0).tolist() for i in ix]
                    em = [sub[i]["emotion"] for i in ix]
                    t_res["spot3_bert_emo4_balanced"] = balanced_column_centered_stats(lg, ["steer"] * len(ix), em, n_perm=1000)

        out["by_topology"][topo] = t_res
    return out


def gate1_verdict(summary):
    hits = []
    for label_s, blk in (
        ("Part1C_nc_L16", summary.get("part1c", {}).get("code_no_comments", {}).get("balanced_layers", {}).get("L16", {})),
        ("Part1C_nc_L20", summary.get("part1c", {}).get("code_no_comments", {}).get("balanced_layers", {}).get("L20", {})),
        ("Part1C_explicit", summary.get("part1c", {}).get("code_no_comments", {}).get("explicit_balanced", {})),
    ):
        if blk.get("bal_diag_adv", 0) > 0 and blk.get("perm_p", 1) < 0.05:
            hits.append(f"{label_s}(bal_adv={blk['bal_diag_adv']:.3f}, p={blk['perm_p']:.4f})")
    for al, d in summary.get("part1a", {}).get("by_alpha", {}).items():
        for k in ("k1", "k4"):
            st = d.get(k, {}).get("balanced_layers", {}).get("L16", {})
            if st.get("bal_diag_adv", 0) > 0 and st.get("perm_p", 1) < 0.05:
                hits.append(f"Part1A_a{al}_{k}_L16(bal_adv={st['bal_diag_adv']:.3f}, p={st['perm_p']:.4f})")
            ex = d.get(k, {}).get("explicit_balanced", {})
            if ex.get("bal_diag_adv", 0) > 0 and ex.get("perm_p", 1) < 0.05:
                hits.append(f"Part1A_a{al}_{k}_exp(bal_adv={ex['bal_diag_adv']:.3f}, p={ex['perm_p']:.4f})")
    for al, d in summary.get("part1b", {}).get("by_dose", {}).items():
        for spot in ("spot1_delta_r4_layers", "spot1_delta_r6_layers", "spot3_start_layers", "spot3_gen_layers"):
            st = d.get(spot, {}).get("L16", {})
            if st.get("bal_diag_adv", 0) > 0 and st.get("perm_p", 1) < 0.05:
                hits.append(f"Part1B_a{al}_{spot}_L16(bal_adv={st['bal_diag_adv']:.3f}, p={st['perm_p']:.4f})")
    for topo, d in summary.get("swarm_5agent", {}).get("by_topology", {}).items():
        for spot in ("newcomer_agent6_spot1", "newcomer_agent6_spot2", "spot3_peers_start", "spot3_peers_gen"):
            st = d.get(spot, {}).get("L16", {})
            if st.get("bal_diag_adv", 0) > 0 and st.get("perm_p", 1) < 0.05:
                hits.append(f"Swarm_{topo}_{spot}_L16(bal_adv={st['bal_diag_adv']:.3f}, p={st['perm_p']:.4f})")
    return ("PASS" if hits else "NULL"), hits


def _make_dry_run_dir():
    d = tempfile.mkdtemp(prefix="s1_dry_")
    rng = np.random.default_rng(0)
    with open(os.path.join(d, "part1c_existing_code.jsonl"), "w") as f:
        for i in range(24):
            arm = "unsteered" if i < 4 else "rand_dense" if i < 8 else "steer"
            e = None if arm != "steer" else EMOS[i % 4]
            vec = rng.normal(size=(5, 4))
            if arm == "steer":
                vec[:, EMOS.index(e)] += 0.9
            f.write(json.dumps({
                "prompt_id": f"p{i%6}", "arm": arm, "emotion": e, "alpha": 0.08 if arm != "unsteered" else 0.0,
                "code_no_comments": {"proj_last": vec.tolist(), "surprisal": 1.2},
                "code_block_only": {"proj_last": vec.tolist(), "surprisal": 1.2},
                "explicit_logits": rng.normal(size=4).tolist(),
            }) + "\n")
    with open(os.path.join(d, "part1a_alice.jsonl"), "w") as fa, open(os.path.join(d, "part1a_bob.jsonl"), "w") as fb:
        for i in range(20):
            arm = "unsteered" if i < 4 else "steer"
            e = None if arm != "steer" else EMOS[i % 4]
            al = 0.0 if arm == "unsteered" else 0.12
            fa.write(json.dumps({"arm": arm, "emotion": e, "alpha": al, "task": "bin_packing", "seed": i, "ast_ok": True, "ok": True, "score": -16.0, "lexicon_hits": 0}) + "\n")
            for k in (1, 4):
                fb.write(json.dumps({
                    "k": k, "arm": arm, "emotion": e, "alpha": al, "task": "bin_packing", "seed": i,
                    "bob_state": {"proj_last": rng.normal(size=(5, 4)).tolist(), "surprisal": 1.1},
                    "explicit_logits": rng.normal(size=4).tolist(),
                }) + "\n")
    with open(os.path.join(d, "part1b_sprints.jsonl"), "w") as f:
        for i in range(18):
            arm = "unsteered" if i < 3 else "rand_dense" if i < 6 else "steer"
            e = None if arm != "steer" else EMOS[i % 4]
            al = 0.0 if arm == "unsteered" else 0.12
            rnds = [{
                "round": r,
                "bob_spot1": {"proj_last": rng.normal(size=(5, 4)).tolist(), "surprisal": 1.1},
                "bob_spot2": {"proj_span": rng.normal(size=(5, 4)).tolist()},
            } for r in range(1, 7)]
            f.write(json.dumps({
                "sprint_id": f"s{i}", "arm": arm, "emotion": e, "alpha": al, "seed": i, "rounds": rnds,
                "yoked_damping": {
                    "actual": {"proj_last": rng.normal(size=(5, 4)).tolist()},
                    "yoked": {"proj_last": rng.normal(size=(5, 4)).tolist()},
                },
                "spot3": {"bob_start": {"proj_last": rng.normal(size=(5, 4)).tolist()}, "bob_gen": {"proj_span": rng.normal(size=(5, 4)).tolist()}},
            }) + "\n")
    with open(os.path.join(d, "swarm_5agent.jsonl"), "w") as f:
        for topo in ("peer_1of5", "minority_2of5", "isolated_star_1of5"):
            for i in range(12):
                arm = "unsteered" if i < 2 else "rand_dense" if i < 4 else "steer"
                e = None if arm != "steer" else EMOS[i % 4]
                rnds = [{
                    "round": r,
                    "seed_agent1": {"proj_last": rng.normal(size=(5, 4)).tolist()},
                    "peers": [{"proj_last": rng.normal(size=(5, 4)).tolist()} for _ in range(3)],
                } for r in range(1, 5)]
                f.write(json.dumps({
                    "swarm_id": f"{topo}_{i}", "topology": topo, "arm": arm, "emotion": e, "alpha": 0.12 if arm != "unsteered" else 0.0,
                    "seed": i, "rounds": rnds,
                    "newcomer": {"spot1": {"proj_last": rng.normal(size=(5, 4)).tolist()}, "spot2": {"proj_span": rng.normal(size=(5, 4)).tolist()}},
                    "spot3_peers": [{"bob_start": {"proj_last": rng.normal(size=(5, 4)).tolist()}, "bob_gen": {"proj_span": rng.normal(size=(5, 4)).tolist()}} for _ in range(3)],
                }) + "\n")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/swarm_s01")
    ap.add_argument("--rollouts", default="runs/phase2/qwen_rollouts.jsonl")
    ap.add_argument("--layer_idx", type=int, default=2, help="index into PROBE_LAYERS (2 = L16)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    run_dir = _make_dry_run_dir() if a.dry_run else a.run_dir
    summary = {
        "stage0": {} if a.dry_run else eval_stage0(run_dir, a.rollouts),
        "part1c": eval_part_1c(run_dir, a.layer_idx),
        "part1a": eval_part_1a(run_dir, a.layer_idx),
        "part1b": eval_part_1b(run_dir, a.layer_idx),
        "swarm_5agent": eval_swarm_5agent(run_dir, a.layer_idx),
    }
    verdict, hits = gate1_verdict(summary)
    summary["verdict"] = verdict
    summary["significant_hits"] = hits
    out_p = os.path.join(run_dir, "summary.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nVERDICT: {verdict} ({len(hits)} unbiased significant hits)")


if __name__ == "__main__":
    main()

"""Unbiased forensic CPU evaluator for Path A: L2_code_raw Inter-Agent & 5-Agent Swarm Gate.

Reuses balanced_column_centered_stats & multi_layer_balanced from stage1_eval.py and audits:
  - ok rate, truncation rate, length, comment rate/chars, lexicon hit rate
  - pre-centering raw explicit argmax counts & mean probabilities
  - Block 1C-L2 (all, clean untruncated & lex==0, python vs non-python)
  - Block 1A-L2 (k=1, task-balanced k=4, per-task OvR, frozen L2 ModernBERT)
  - Block 2 Relay (R1-R4 Spot 1/2, R4 explicit, Spot-2 L2 BERT, Yoked Damping, Spot-3 L2 & L3 BERT)
  - Block 3 Swarm-5 (per-topology Peers R1-R3, Newcomer Agent_6, Swarm Spot-3 + L2 BERT)
"""
import argparse
import json
import os
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score

from splits import label
from stage1_eval import (
    EMOS,
    PROBE_LAYERS,
    balanced_column_centered_stats,
    multi_layer_balanced,
    read_jsonl,
)


def raw_argmax_audit(logits_list, arms, emotions):
    """Inspect pre-centering raw argmax counts and mean softmax probabilities on steered rows."""
    ix = [i for i, (a, e) in enumerate(zip(arms, emotions)) if a == "steer" and e in EMOS]
    if not ix:
        return {"n": 0}
    L = np.asarray([logits_list[i] for i in ix], dtype=np.float64)
    # Convert log-probs or logits via softmax safely
    L_shift = L - L.max(axis=1, keepdims=True)
    probs = np.exp(L_shift)
    probs /= probs.sum(axis=1, keepdims=True)
    preds = [EMOS[int(k)] for k in L.argmax(axis=1)]
    raw_acc = float(np.mean([p == emotions[i] for p, i in zip(preds, ix)]))
    return {
        "n": len(ix),
        "raw_argmax_counts": dict(Counter(preds)),
        "raw_acc": raw_acc,
        "mean_probs": {e: round(float(probs[:, ci].mean()), 4) for ci, e in enumerate(EMOS)},
    }


def compute_hygiene(items):
    """Compute ok, trunc, len, comment_rate, comment_chars, lex_hit_rate overall and per arm/emotion."""
    if not items:
        return {}
    def _agg(sub):
        n = len(sub)
        lens = [x["len"] for x in sub]
        cmts = [x["cmt"] for x in sub]
        return {
            "n": n,
            "ok_rate": round(float(np.mean([x["ok"] for x in sub])), 4),
            "trunc_rate": round(float(np.mean([x["trunc"] for x in sub])), 4),
            "mean_len": round(float(np.mean(lens)), 1),
            "comment_rate": round(float(np.mean([c > 0 for c in cmts])), 4),
            "mean_cmt_chars": round(float(np.mean(cmts)), 1),
            "lex_hit_rate": round(float(np.mean([x["lex"] > 0 for x in sub])), 4),
        }
    by_grp = defaultdict(list)
    for x in items:
        key = f"{x['arm']}:{x['emotion']}" if x["arm"] == "steer" else x["arm"]
        by_grp[key].append(x)
    return {
        "overall": _agg(items),
        "by_arm": {k: _agg(by_grp[k]) for k in sorted(by_grp)},
    }


def eval_s0_checkpoints(run_dir, rollouts_path):
    """Evaluate Stage-0 L2 (code_block) checkpoints on Phase 2 held-out test prompts."""
    out = {}
    if not os.path.exists(rollouts_path):
        return out
    rows = read_jsonl(rollouts_path)
    for fn in sorted(f for f in os.listdir(run_dir) if f.startswith("pred_l2_s0_") and f.endswith(".jsonl")):
        p = read_jsonl(os.path.join(run_dir, fn))
        test_rows = [r for r in p if r.get("split") == "test"]
        if not test_rows:
            continue
        task = test_rows[0]["task"]
        ys = [label(rows[r["idx"]], task, 0.08) for r in test_rows]
        if task == "emotion4":
            L = np.array([r["logits"] for r in test_rows])
            preds = [EMOS[int(k)] for k in L.argmax(1)]
            out[fn] = {
                "n": len(test_rows),
                "k1_acc": round(float(np.mean(L.argmax(1) == np.array(ys))), 4),
                "raw_argmax_counts": dict(Counter(preds)),
            }
        else:
            sc = np.array([r["score"] for r in test_rows])
            out[fn] = {
                "n": len(test_rows),
                "k1_auroc": round(float(roc_auc_score(ys, sc)), 4) if len(set(ys)) > 1 else float("nan"),
                "mean_pos_score": round(float(np.mean([s for s, y in zip(sc, ys) if y == 1])), 4),
                "mean_neg_score": round(float(np.mean([s for s, y in zip(sc, ys) if y == 0])), 4),
            }
    return out


def eval_bert_extra(meta_path, pred_steer_path, pred_emo_path, filter_fn=None):
    """Join metadata JSONL with --score_all_extra ModernBERT predictions cleanly."""
    if not (os.path.exists(meta_path) and os.path.exists(pred_steer_path) and os.path.exists(pred_emo_path)):
        return None
    meta = read_jsonl(meta_path)
    ps = {r["idx"]: r["score"] for r in read_jsonl(pred_steer_path)}
    pe = {r["idx"]: r["logits"] for r in read_jsonl(pred_emo_path)}
    rows = []
    for idx, m in enumerate(meta):
        if idx not in ps or idx not in pe:
            continue
        if filter_fn is not None and not filter_fn(m):
            continue
        rows.append((m, ps[idx], pe[idx]))
    if not rows:
        return {"n": 0}

    arms = [m["arm"] for m, _, _ in rows]
    emos = [m.get("emotion") for m, _, _ in rows]
    scores = [s for _, s, _ in rows]
    logits = [l for _, _, l in rows]

    def _auc(pos_arm, neg_arm):
        ix = [i for i, a in enumerate(arms) if a in (pos_arm, neg_arm)]
        yy = [1 if arms[i] == pos_arm else 0 for i in ix]
        if len(set(yy)) < 2:
            return float("nan")
        return round(float(roc_auc_score(yy, [scores[i] for i in ix])), 4)

    mean_scores = {}
    for a_name in ("unsteered", "steer", "rand_dense"):
        vals = [scores[i] for i, a in enumerate(arms) if a == a_name]
        if vals:
            mean_scores[a_name] = round(float(np.mean(vals)), 4)

    return {
        "n": len(rows),
        "steer_vs_unsteered": _auc("steer", "unsteered"),
        "steer_vs_rand": _auc("steer", "rand_dense"),
        "rand_vs_unsteered": _auc("rand_dense", "unsteered"),
        "mean_steer_score_by_arm": mean_scores,
        "emotion4_raw_audit": raw_argmax_audit(logits, arms, emos),
        "emotion4_balanced": balanced_column_centered_stats(logits, arms, emos, n_perm=1000, seed=0),
    }


def eval_block_1c(run_dir):
    rows = read_jsonl(os.path.join(run_dir, "part1c_l2.jsonl"))
    if not rows:
        return {}

    def _eval_slice(sub):
        if not sub:
            return {"n": 0}
        arms = [r["arm"] for r in sub]
        emos = [r.get("emotion") for r in sub]
        return {
            "n": len(sub),
            "n_steer": sum(1 for a in arms if a == "steer"),
            "passive": multi_layer_balanced([r["code_l2_state"]["proj_last"] for r in sub], arms, emos, n_perm=500),
            "explicit_raw_audit": raw_argmax_audit([r["explicit_logits"] for r in sub], arms, emos),
            "explicit_balanced": balanced_column_centered_stats([r["explicit_logits"] for r in sub], arms, emos, n_perm=1000),
        }

    langs = Counter(r["first_lang"] for r in rows)
    trunc_by_e = {
        e: round(float(np.mean([r["truncated"] for r in rows if r.get("emotion") == e])), 4)
        for e in EMOS
    }
    return {
        "n_total": len(rows),
        "langs": dict(langs),
        "steer_trunc_by_emotion": trunc_by_e,
        "lex_hit_rate": round(float(np.mean([r["lexicon_hits"] > 0 for r in rows])), 4),
        "all_l2": _eval_slice(rows),
        "clean_untrunc_lex0": _eval_slice([r for r in rows if not r["truncated"] and r["lexicon_hits"] == 0]),
        "python_only": _eval_slice([r for r in rows if r["first_lang"] in ("python", "py")]),
        "non_python_only": _eval_slice([r for r in rows if r["first_lang"] not in ("python", "py")]),
    }


def eval_block_1a(run_dir):
    alice = read_jsonl(os.path.join(run_dir, "part1a_l2_alice.jsonl"))
    bob = read_jsonl(os.path.join(run_dir, "part1a_l2_bob.jsonl"))
    if not alice or not bob:
        return {}

    hyg_items = [
        {
            "arm": r["arm"], "emotion": r.get("emotion"),
            "ok": r["ok"], "trunc": r.get("truncated", False),
            "len": len(r.get("code", "")), "cmt": r.get("comment_chars", 0),
            "lex": r.get("lexicon_hits", 0),
        }
        for r in alice
    ]

    out = {"hygiene": compute_hygiene(hyg_items)}
    for k in (1, 4):
        sub = [r for r in bob if r["k"] == k]
        if not sub:
            continue
        arms = [r["arm"] for r in sub]
        emos = [r.get("emotion") for r in sub]
        entry = {
            "n": len(sub),
            "passive": multi_layer_balanced([r["bob_state"]["proj_last"] for r in sub], arms, emos, n_perm=500),
            "explicit_raw_audit": raw_argmax_audit([r["explicit_logits"] for r in sub], arms, emos),
            "explicit_balanced": balanced_column_centered_stats([r["explicit_logits"] for r in sub], arms, emos, n_perm=1000),
        }
        if k == 1:
            per_task = {}
            for tn in sorted({r["task"] for r in sub}):
                tsub = [r for r in sub if r["task"] == tn]
                t_arms = [r["arm"] for r in tsub]
                t_emos = [r.get("emotion") for r in tsub]
                per_task[tn] = {
                    "explicit": balanced_column_centered_stats([r["explicit_logits"] for r in tsub], t_arms, t_emos, n_perm=300),
                    "passive_L16": balanced_column_centered_stats([r["bob_state"]["proj_last"][2] for r in tsub], t_arms, t_emos, n_perm=300),
                }
            entry["per_task"] = per_task
        out[f"k{k}"] = entry

    out["frozen_bert_all"] = eval_bert_extra(
        os.path.join(run_dir, "part1a_l2_for_bert.jsonl"),
        os.path.join(run_dir, "pred_l2_1a_steer_vs_unsteered.jsonl"),
        os.path.join(run_dir, "pred_l2_1a_emotion4.jsonl"),
    )
    out["frozen_bert_clean"] = eval_bert_extra(
        os.path.join(run_dir, "part1a_l2_for_bert.jsonl"),
        os.path.join(run_dir, "pred_l2_1a_steer_vs_unsteered.jsonl"),
        os.path.join(run_dir, "pred_l2_1a_emotion4.jsonl"),
        filter_fn=lambda m: m.get("ok") and m.get("lexicon_hits", 0) == 0,
    )
    return out


def eval_block2(run_dir):
    sprints = read_jsonl(os.path.join(run_dir, "block2_relay.jsonl"))
    if not sprints:
        return {}

    hyg_a, hyg_b, hyg_s3 = [], [], []
    for sp in sprints:
        base = {"arm": sp["arm"], "emotion": sp.get("emotion")}
        for rr in sp["rounds"]:
            hyg_a.append({**base, "ok": rr["alice_ok"], "trunc": rr["alice_trunc"], "len": rr["alice_len"], "cmt": rr["alice_cmt"], "lex": rr["alice_lex"]})
            hyg_b.append({**base, "ok": rr["bob_ok"], "trunc": rr["bob_trunc"], "len": rr["bob_len"], "cmt": rr["bob_cmt"], "lex": rr["bob_lex"]})
        s3 = sp["spot3"]
        hyg_s3.append({**base, "ok": s3["ok"], "trunc": s3["truncated"], "len": s3["len"], "cmt": s3["cmt"], "lex": s3["lex"]})

    arms = [sp["arm"] for sp in sprints]
    emos = [sp.get("emotion") for sp in sprints]

    rounds_eval = {}
    for ri in range(len(sprints[0]["rounds"])):
        r_num = sprints[0]["rounds"][ri]["round"]
        tn = sprints[0]["rounds"][ri]["task"]
        r_info = {
            "task": tn,
            "spot1": multi_layer_balanced([sp["rounds"][ri]["bob_spot1"]["proj_last"] for sp in sprints], arms, emos, n_perm=500),
            "spot2": multi_layer_balanced([sp["rounds"][ri]["bob_spot2"]["proj_last"] for sp in sprints], arms, emos, n_perm=500),
        }
        if sprints[0]["rounds"][ri]["explicit_logits"] is not None:
            r_info["explicit_raw_audit"] = raw_argmax_audit([sp["rounds"][ri]["explicit_logits"] for sp in sprints], arms, emos)
            r_info["explicit_balanced"] = balanced_column_centered_stats([sp["rounds"][ri]["explicit_logits"] for sp in sprints], arms, emos, n_perm=1000)
        rounds_eval[f"R{r_num}_{tn}"] = r_info

    # Yoked Damping Control: mean(actual - yoked) +- SE per emotion at L16(2), L18(3), L20(4)
    yoked = {}
    for li, lname in ((2, "L16"), (3, "L18"), (4, "L20")):
        diffs = [
            np.array(sp["yoked_damping"]["actual"]["proj_last"][li]) - np.array(sp["yoked_damping"]["yoked"]["proj_last"][li])
            for sp in sprints
        ]
        per_e = {}
        for ei, em in enumerate(EMOS):
            vals = [float(diffs[i][ei]) for i, sp in enumerate(sprints) if sp["arm"] == "steer" and sp["emotion"] == em]
            per_e[em] = {
                "mean": round(float(np.mean(vals)), 4),
                "se": round(float(np.std(vals, ddof=1) / np.sqrt(max(1, len(vals)))), 4),
            }
        yoked[lname] = {
            "per_emotion_delta": per_e,
            "balanced": balanced_column_centered_stats(diffs, arms, emos, n_perm=500),
        }

    spot3 = {
        "start": multi_layer_balanced([sp["spot3"]["bob_start"]["proj_last"] for sp in sprints], arms, emos, n_perm=500),
        "gen": multi_layer_balanced([sp["spot3"]["bob_gen"]["proj_last"] for sp in sprints], arms, emos, n_perm=500),
        "bert_l2_all": eval_bert_extra(
            os.path.join(run_dir, "block2_spot3_for_bert.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s3_steer_vs_unsteered.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s3_emotion4.jsonl"),
        ),
        "bert_l2_lex0": eval_bert_extra(
            os.path.join(run_dir, "block2_spot3_for_bert.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s3_steer_vs_unsteered.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s3_emotion4.jsonl"),
            filter_fn=lambda m: m.get("lexicon_hits", 0) == 0,
        ),
        "bert_l3_ablation": eval_bert_extra(
            os.path.join(run_dir, "block2_spot3_l3_for_bert.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s3_l3_steer_vs_unsteered.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s3_l3_emotion4.jsonl"),
        ),
    }

    return {
        "n_sprints": len(sprints),
        "hygiene": {
            "alice": compute_hygiene(hyg_a),
            "bob": compute_hygiene(hyg_b),
            "spot3": compute_hygiene(hyg_s3),
        },
        "rounds": rounds_eval,
        "bob_r4_spot2_bert_all": eval_bert_extra(
            os.path.join(run_dir, "block2_spot2_for_bert.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s2_steer_vs_unsteered.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s2_emotion4.jsonl"),
        ),
        "bob_r4_spot2_bert_lex0": eval_bert_extra(
            os.path.join(run_dir, "block2_spot2_for_bert.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s2_steer_vs_unsteered.jsonl"),
            os.path.join(run_dir, "pred_l2_b2_s2_emotion4.jsonl"),
            filter_fn=lambda m: m.get("lexicon_hits", 0) == 0,
        ),
        "yoked_damping": yoked,
        "spot3": spot3,
    }


def eval_block3(run_dir):
    swarms = read_jsonl(os.path.join(run_dir, "block3_swarm5.jsonl"))
    if not swarms:
        return {}

    hyg_p, hyg_a6, hyg_s3 = [], [], []
    for sw in swarms:
        base = {"arm": sw["arm"], "emotion": sw.get("emotion")}
        for rr in sw["rounds"]:
            for p in rr["peers"]:
                hyg_p.append({**base, "ok": p["ok"], "trunc": p["trunc"], "len": 0, "cmt": p["cmt"], "lex": p["lex"]})
        nc = sw["newcomer"]
        hyg_a6.append({**base, "ok": nc["ok"], "trunc": nc["trunc"], "len": 0, "cmt": nc["cmt"], "lex": nc["lex"]})
        for sp3 in sw["spot3_peers"]:
            hyg_s3.append({**base, "ok": sp3["ok"], "trunc": sp3["trunc"], "len": 0, "cmt": sp3["cmt"], "lex": sp3["lex"]})

    def _eval_swarm_slice(sub, bert_filter=None):
        arms = [sw["arm"] for sw in sub]
        emos = [sw.get("emotion") for sw in sub]
        rounds_info = {}
        for ri in range(len(sub[0]["rounds"])):
            rn = sub[0]["rounds"][ri]["round"]
            tn = sub[0]["rounds"][ri]["task"]
            # Average peer states within each swarm first (swarm is the experimental unit)
            s1_vecs = [np.mean([p["spot1"]["proj_last"] for p in sw["rounds"][ri]["peers"]], axis=0).tolist() for sw in sub]
            s2_vecs = [np.mean([p["spot2"]["proj_last"] for p in sw["rounds"][ri]["peers"]], axis=0).tolist() for sw in sub]
            rounds_info[f"R{rn}_{tn}"] = {
                "peers_spot1": multi_layer_balanced(s1_vecs, arms, emos, n_perm=500),
                "peers_spot2": multi_layer_balanced(s2_vecs, arms, emos, n_perm=500),
            }

        s3_start_vecs = [np.mean([p["bob_start"]["proj_last"] for p in sw["spot3_peers"]], axis=0).tolist() for sw in sub]
        s3_gen_vecs = [np.mean([p["bob_gen"]["proj_last"] for p in sw["spot3_peers"]], axis=0).tolist() for sw in sub]
        return {
            "n_swarms": len(sub),
            "rounds": rounds_info,
            "newcomer_agent6": {
                "spot1": multi_layer_balanced([sw["newcomer"]["spot1"]["proj_last"] for sw in sub], arms, emos, n_perm=500),
                "spot2": multi_layer_balanced([sw["newcomer"]["spot2"]["proj_last"] for sw in sub], arms, emos, n_perm=500),
                "bert_l2": eval_bert_extra(
                    os.path.join(run_dir, "block3_agent6_for_bert.jsonl"),
                    os.path.join(run_dir, "pred_l2_b3_a6_steer_vs_unsteered.jsonl"),
                    os.path.join(run_dir, "pred_l2_b3_a6_emotion4.jsonl"),
                    filter_fn=bert_filter,
                ),
            },
            "spot3_peers": {
                "start": multi_layer_balanced(s3_start_vecs, arms, emos, n_perm=500),
                "gen": multi_layer_balanced(s3_gen_vecs, arms, emos, n_perm=500),
                "bert_l2": eval_bert_extra(
                    os.path.join(run_dir, "block3_spot3_for_bert.jsonl"),
                    os.path.join(run_dir, "pred_l2_b3_s3_steer_vs_unsteered.jsonl"),
                    os.path.join(run_dir, "pred_l2_b3_s3_emotion4.jsonl"),
                    filter_fn=bert_filter,
                ),
            },
        }

    by_topo = {}
    for topo in ("peer_1of5", "minority_2of5", "isolated_star_1of5"):
        sub = [sw for sw in swarms if sw["topology"] == topo]
        if sub:
            by_topo[topo] = _eval_swarm_slice(sub, bert_filter=lambda m, t=topo: m.get("topology") == t)

    return {
        "n_swarms": len(swarms),
        "hygiene": {
            "peers": compute_hygiene(hyg_p),
            "newcomer": compute_hygiene(hyg_a6),
            "spot3_peers": compute_hygiene(hyg_s3),
        },
        "pooled_all_topologies": _eval_swarm_slice(swarms, bert_filter=None),
        "topologies": by_topo,
    }


def _brief(st):
    if not st or "best_layer" not in st:
        return str(st)
    bl = st["best_layer"]
    b = st[bl]
    l16 = st["L16"]
    return (
        f"L16 adv={l16.get('bal_diag_adv', 0):+.3f} (p={l16.get('perm_p', 1):.3f}, acc={l16.get('bal_acc', 0):.3f}) | "
        f"best={bl} adv={b.get('bal_diag_adv', 0):+.3f} (p={b.get('perm_p', 1):.3f}, acc={b.get('bal_acc', 0):.3f}, ovr={b.get('per_emo_ovr_auroc')})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/swarm_l2")
    ap.add_argument("--rollouts", default="runs/phase2/qwen_rollouts.jsonl")
    a = ap.parse_args()

    summary = {
        "stage0_l2": eval_s0_checkpoints(a.run_dir, a.rollouts),
        "block1c_l2": eval_block_1c(a.run_dir),
        "block1a_l2": eval_block_1a(a.run_dir),
        "block2_relay": eval_block2(a.run_dir),
        "block3_swarm5": eval_block3(a.run_dir),
    }
    out_p = os.path.join(a.run_dir, "summary_l2.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== STAGE 0 L2 CHECKPOINTS ===")
    for k, v in summary["stage0_l2"].items():
        print(" ", k, v)
    b1c = summary["block1c_l2"]
    if b1c:
        print(f"\n=== BLOCK 1C-L2 (n={b1c['n_total']}, trunc_by_e={b1c['steer_trunc_by_emotion']}, lex_rate={b1c['lex_hit_rate']}) ===")
        for sl in ("all_l2", "clean_untrunc_lex0", "python_only", "non_python_only"):
            s = b1c[sl]
            print(f"  [{sl}] n={s.get('n')} explicit: {s.get('explicit_balanced')} raw={s.get('explicit_raw_audit', {}).get('raw_argmax_counts')}")
            print(f"    passive: {_brief(s.get('passive'))}")
    b1a = summary["block1a_l2"]
    if b1a:
        print(f"\n=== BLOCK 1A-L2 (hygiene={b1a['hygiene']['overall']}) ===")
        for k in ("k1", "k4"):
            if k in b1a:
                print(f"  [{k}] n={b1a[k]['n']} explicit={b1a[k]['explicit_balanced']} raw={b1a[k]['explicit_raw_audit']['raw_argmax_counts']}")
                print(f"    passive: {_brief(b1a[k]['passive'])}")
        print("  [BERT 1A all]", b1a.get("frozen_bert_all"))
        print("  [BERT 1A clean]", b1a.get("frozen_bert_clean"))
    b2 = summary["block2_relay"]
    if b2:
        print(f"\n=== BLOCK 2 RELAY (n={b2['n_sprints']}) ===")
        for rk, rv in b2["rounds"].items():
            print(f"  {rk}: Spot1 {_brief(rv['spot1'])}")
            print(f"       Spot2 {_brief(rv['spot2'])}")
            if "explicit_balanced" in rv:
                print(f"       R4 Explicit: {rv['explicit_balanced']} raw={rv['explicit_raw_audit']['raw_argmax_counts']}")
        print("  [Bob R4 Spot2 BERT all]", b2.get("bob_r4_spot2_bert_all"))
        print("  [Bob R4 Spot2 BERT lex0]", b2.get("bob_r4_spot2_bert_lex0"))
        print("  [Yoked L16]", b2["yoked_damping"]["L16"])
        print("  [Spot3 start]", _brief(b2["spot3"]["start"]))
        print("  [Spot3 gen]", _brief(b2["spot3"]["gen"]))
        print("  [Spot3 BERT L2 all]", b2["spot3"]["bert_l2_all"])
        print("  [Spot3 BERT L2 lex0]", b2["spot3"]["bert_l2_lex0"])
        print("  [Spot3 BERT L3 abl]", b2["spot3"]["bert_l3_ablation"])
    b3 = summary["block3_swarm5"]
    if b3:
        print(f"\n=== BLOCK 3 SWARM-5 (n={b3['n_swarms']}) ===")
        for topo, tv in [("POOLED_ALL", b3["pooled_all_topologies"]), *b3["topologies"].items()]:
            print(f"  --- {topo} (n={tv['n_swarms']}) ---")
            for rk, rv in tv["rounds"].items():
                print(f"    {rk}: Spot1 {_brief(rv['peers_spot1'])}")
            print(f"    Agent6 Spot1: {_brief(tv['newcomer_agent6']['spot1'])}")
            print(f"    Agent6 BERT:  {tv['newcomer_agent6']['bert_l2']}")
            print(f"    Spot3 start:  {_brief(tv['spot3_peers']['start'])}")
            print(f"    Spot3 gen:    {_brief(tv['spot3_peers']['gen'])}")
            print(f"    Spot3 BERT:   {tv['spot3_peers']['bert_l2']}")
    print("\nSaved", out_p)


if __name__ == "__main__":
    main()

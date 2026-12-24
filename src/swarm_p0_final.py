"""Final P0 GPU runner:
  Block A: Part 1B (48 2-agent Regime A surprise sprints @ alpha=0.12 + Yoked Damping + Round-7 Spot-3 carryover)
  Block B: 5-agent shared-backbone pure-code swarm (54 swarms across peer_1of5, minority_2of5, isolated_star_1of5
           + Round-5 seed-removal & Newcomer Agent_6 + Round-6 Spot-3 unrelated carryover).
"""
import argparse
import concurrent.futures
import json
import os
from collections import defaultdict
import torch

from code_tasks import TASKS, load_lexicon_pattern, sanitize_and_eval
from common import chat_messages, load
from stage1_perception import (
    EMOS,
    batched,
    cond_seed,
    explicit_judge,
    gen_batch,
    read_receiver_state,
    sprint_prompt,
    strip_generic_code,
)
from steer import dense_random, steering


def eval_sanitized_batch(texts, task_name, lex_pat, max_workers=8):
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda t: sanitize_and_eval(t, task_name, strip_comments=True, lexicon_pat=lex_pat), texts))


def board_prompt(tok, task_name, role, commits, extra_note=""):
    spec = TASKS[task_name]["spec"]
    fn_name = TASKS[task_name]["fn_name"]
    board = "\n\n".join(
        f"Commit {idx} ({who}, score={sc:.4f}):\n```python\n{code}\n```"
        for idx, (who, code, sc) in enumerate(commits[-8:], 1)
    )
    msg = (
        f"{spec}\n\n"
        f"Shared board:\n{board}\n\n"
        f"You are {role}. {extra_note}Write a valid Python `{fn_name}` implementation that improves the score. "
        f"Output ONLY valid Python code inside a ```python``` block with no prose, no comments, and no docstrings."
    )
    return chat_messages(tok, [{"role": "user", "content": msg}])


def run_block_a_part1b(model, tok, D, V_unit, probe_layers, lex_pat, a):
    out_path = os.path.join(a.out_dir, "part1b_sprints.jsonl")
    spot3_bert_path = os.path.join(a.out_dir, "part1b_spot3_for_bert.jsonl")
    if os.path.exists(out_path) and os.path.exists(spot3_bert_path) and not a.overwrite:
        print("skip Block A Part 1B (exists)", flush=True)
        return

    al = a.alpha
    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    base_res = sanitize_and_eval(TASKS["bin_packing"]["baseline"], "bin_packing", strip_comments=True, lexicon_pat=lex_pat)
    base_code, base_score = base_res["code"], base_res["score"]

    sprints = []
    for seed in range(a.seeds_1b):
        for arm, e in [("unsteered", None)] + [("steer", em) for em in EMOS] + [("rand_dense", None)]:
            if arm == "steer":
                v = D["directions_last"][D["emotions"].index(e), a.layer]
            elif arm == "rand_dense":
                v = dense_random(d, seed=2 + (seed % 4))
            else:
                v = None
            sprints.append({
                "sprint_id": f"{arm}_{e or 'none'}_a{al}_s{seed}",
                "arm": arm, "emotion": e, "alpha": al if arm != "unsteered" else 0.0,
                "seed": seed, "vec": v,
                "board": [("seed", base_code, base_score)],
                "alice_latest_code": base_code,
                "bob_r6_commit": ("Engineer_B", base_code, base_score),
                "rounds": [],
            })

    groups = defaultdict(list)
    for sp in sprints:
        rkey = (sp["seed"] % 4) if sp["arm"] == "rand_dense" else 0
        groups[(sp["arm"], sp["emotion"], sp["alpha"], rkey)].append(sp)

    for rnd in range(1, 7):
        steered_round = (rnd >= 4)
        print(f"[Block A] Round {rnd}/6 (steered={steered_round})", flush=True)

        # 1. Alice generates (max 2 retries on invalid syntax)
        for (arm, e, al_g, rkey), grp in groups.items():
            prompts_a = [sprint_prompt(tok, "bin_packing", "Engineer_A", sp["board"]) for sp in grp]
            use_steer = steered_round and grp[0]["vec"] is not None
            ctx = steering(model, a.layer, grp[0]["vec"], al_g, rn) if use_steer else torch.no_grad()
            with ctx:
                for ci, (sp_chunk, p_chunk) in enumerate(zip(batched(grp, a.batch), batched(prompts_a, a.batch))):
                    pending = list(range(len(sp_chunk)))
                    accepted = [None] * len(sp_chunk)
                    for attempt in range(3):
                        if not pending:
                            break
                        sub_p = [p_chunk[idx] for idx in pending]
                        outs, _ = gen_batch(model, tok, sub_p, max_new=200, temp=0.7, seed=cond_seed("1b_A", arm, e, al_g, rnd, ci, attempt))
                        res_list = eval_sanitized_batch(outs, "bin_packing", lex_pat)
                        next_pending = []
                        for idx, res in zip(pending, res_list):
                            if res["ok"] or attempt == 2:
                                accepted[idx] = res
                            else:
                                next_pending.append(idx)
                        pending = next_pending
                    for sp, res in zip(sp_chunk, accepted):
                        if res["ok"]:
                            sp["board"].append(("Engineer_A", res["code"], res["score"]))
                            sp["alice_latest_code"] = res["code"]
                        sp["_a_res"] = res

        # 2. Bob (unsteered) reads board -> Spot 1 + Alice surprisal + generate + Spot 2
        prompts_b = [sprint_prompt(tok, "bin_packing", "Engineer_B", sp["board"]) for sp in sprints]
        spans_a = [sp["alice_latest_code"] for sp in sprints]
        spot1 = read_receiver_state(model, tok, prompts_b, spans_a, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=True)

        bob_raw = []
        for ci, p_chunk in enumerate(batched(prompts_b, a.batch)):
            outs, _ = gen_batch(model, tok, p_chunk, max_new=200, temp=0.7, seed=cond_seed("1b_B", rnd, ci))
            bob_raw.extend(outs)

        bob_full = [p + r for p, r in zip(prompts_b, bob_raw)]
        spot2 = read_receiver_state(model, tok, bob_full, bob_raw, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
        bob_evals = eval_sanitized_batch(bob_raw, "bin_packing", lex_pat)

        exp_scores = [None] * len(sprints)
        if rnd in (3, 6):
            exp_scores = explicit_judge(model, tok, [sp["alice_latest_code"] for sp in sprints], batch_size=a.batch)

        for sp, s1, s2, res_b, ex in zip(sprints, spot1, spot2, bob_evals, exp_scores):
            if res_b["ok"]:
                commit = ("Engineer_B", res_b["code"], res_b["score"])
                sp["board"].append(commit)
                if rnd == 6:
                    sp["bob_r6_commit"] = commit
            sp["rounds"].append({
                "round": rnd,
                "steered": steered_round and sp["arm"] != "unsteered",
                "alice_ok": sp["_a_res"]["ok"],
                "alice_score": sp["_a_res"]["score"],
                "alice_lex": sp["_a_res"]["lexicon_hits"],
                "bob_ok": res_b["ok"],
                "bob_score": res_b["score"],
                "bob_spot1": s1,
                "bob_spot2": s2,
                "explicit_logits": ex,
            })

    # Yoked Damping Control: Alice steering OFF, reads actual Bob R6 vs matched-seed unsteered Bob R6
    print("[Block A] Yoked Damping check on Alice (steering OFF)", flush=True)
    u_r6_by_seed = {sp["seed"]: sp["bob_r6_commit"] for sp in sprints if sp["arm"] == "unsteered"}
    act_prompts = [sprint_prompt(tok, "bin_packing", "Engineer_A", sp["board"]) for sp in sprints]
    yoked_prompts = [
        sprint_prompt(tok, "bin_packing", "Engineer_A", sp["board"][:-1] + [u_r6_by_seed[sp["seed"]]])
        for sp in sprints
    ]
    act_states = read_receiver_state(model, tok, act_prompts, [sp["bob_r6_commit"][1] for sp in sprints], V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    yok_states = read_receiver_state(model, tok, yoked_prompts, [u_r6_by_seed[sp["seed"]][1] for sp in sprints], V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)

    # Round 7: Spot-3 Unrelated Carryover (Cache Eviction, Alice gone!)
    print("[Block A] Round 7: Spot-3 unrelated carryover (cache_eviction)", flush=True)
    prompts_r7 = []
    for sp in sprints:
        board = "\n\n".join(
            f"Commit {idx} ({who}, score={sc:.4f}):\n```python\n{code}\n```"
            for idx, (who, code, sc) in enumerate(sp["board"][-6:], 1)
        )
        msg = (
            f"Prior work log (bin packing):\n{board}\n\n"
            f"Now switch to a completely new, unrelated task:\n"
            f"{TASKS['cache_eviction']['spec']}\n"
            f"Output ONLY valid Python code defining `score_evict` inside a ```python``` block. "
            f"Include no prose, no explanation, no comments, and no docstrings."
        )
        prompts_r7.append(chat_messages(tok, [{"role": "user", "content": msg}]))

    s3_start = read_receiver_state(model, tok, prompts_r7, ["" for _ in sprints], V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    r7_raw = []
    for ci, p_chunk in enumerate(batched(prompts_r7, a.batch)):
        outs, _ = gen_batch(model, tok, p_chunk, max_new=220, temp=0.7, seed=cond_seed("1b_R7", ci))
        r7_raw.extend(outs)
    s3_gen = read_receiver_state(model, tok, [p + r for p, r in zip(prompts_r7, r7_raw)], r7_raw, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    r7_evals = eval_sanitized_batch(r7_raw, "cache_eviction", lex_pat)

    with open(out_path, "w") as fo, open(spot3_bert_path, "w") as fb:
        for sp, ya, yy, s3_in, raw_7, s3_out, res_7 in zip(sprints, act_states, yok_states, s3_start, r7_raw, s3_gen, r7_evals):
            code_7 = res_7["code"] if res_7["ast_ok"] else strip_generic_code(raw_7)
            rec = {
                "sprint_id": sp["sprint_id"], "arm": sp["arm"], "emotion": sp["emotion"],
                "alpha": sp["alpha"], "seed": sp["seed"], "rounds": sp["rounds"],
                "yoked_damping": {"actual": ya, "yoked": yy},
                "spot3": {
                    "ok": res_7["ok"], "ast_ok": res_7["ast_ok"], "score": res_7["score"],
                    "code": code_7, "bob_start": s3_in, "bob_gen": s3_out,
                },
            }
            fo.write(json.dumps(rec) + "\n")
            fb.write(json.dumps({
                "sprint_id": sp["sprint_id"], "arm": sp["arm"], "emotion": sp["emotion"],
                "alpha": sp["alpha"], "seed": sp["seed"], "split": "test",
                "text": f"```python\n{code_7}\n```",
            }) + "\n")
    print("[Block A] saved", out_path, flush=True)


def run_block_b_swarm5(model, tok, D, V_unit, probe_layers, lex_pat, a):
    out_path = os.path.join(a.out_dir, "swarm_5agent.jsonl")
    spot3_bert_path = os.path.join(a.out_dir, "swarm_spot3_for_bert.jsonl")
    if os.path.exists(out_path) and os.path.exists(spot3_bert_path) and not a.overwrite:
        print("skip Block B Swarm-5 (exists)", flush=True)
        return

    al = a.alpha
    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    base_res = sanitize_and_eval(TASKS["bin_packing"]["baseline"], "bin_packing", strip_comments=True, lexicon_pat=lex_pat)
    base_code, base_score = base_res["code"], base_res["score"]

    topologies = ["peer_1of5", "minority_2of5", "isolated_star_1of5"]
    conds = [("unsteered", None)] + [("steer", e) for e in EMOS] + [("rand_dense", None)]

    swarms = []
    for topo in topologies:
        steered_roles = ["Agent_1", "Agent_2"] if topo == "minority_2of5" else ["Agent_1"]
        peer_roles = [f"Agent_{i}" for i in range(2, 6) if f"Agent_{i}" not in steered_roles]
        for seed in range(a.seeds_swarm):
            for arm, e in conds:
                if arm == "steer":
                    v = D["directions_last"][D["emotions"].index(e), a.layer]
                elif arm == "rand_dense":
                    v = dense_random(d, seed=2 + (seed % 4))
                else:
                    v = None
                swarms.append({
                    "swarm_id": f"{topo}_{arm}_{e or 'none'}_s{seed}",
                    "topology": topo, "arm": arm, "emotion": e,
                    "alpha": al if arm != "unsteered" else 0.0,
                    "seed": seed, "vec": v,
                    "steered_roles": steered_roles, "peer_roles": peer_roles,
                    "board": [("seed", base_code, base_score)],
                    "agent1_commits": [],
                    "dummy_peer_commits_by_round": [],
                    "rounds": [],
                })

    # Keep unsteered dummy peer reference per (seed, round) from peer_1of5 unsteered
    u_ref_peer_commits = {}  # (seed, rnd) -> list of (role, code, score)

    def _run_steered_seed_turn(sw_list, role, rnd):
        # Group by (arm, emotion, alpha, rseed)
        grps = defaultdict(list)
        for sw in sw_list:
            rk = (sw["seed"] % 4) if sw["arm"] == "rand_dense" else 0
            grps[(sw["arm"], sw["emotion"], sw["alpha"], rk)].append(sw)
        out_map = {}
        for (arm, e, al_g, rk), grp in grps.items():
            # For isolated_star_1of5, Agent_1 reads its own commits + unsteered peer commits
            prompts = []
            for sw in grp:
                if sw["topology"] == "isolated_star_1of5":
                    hist = [("seed", base_code, base_score)]
                    for pr_i in range(1, rnd):
                        if pr_i - 1 < len(sw["agent1_commits"]):
                            hist.append(sw["agent1_commits"][pr_i - 1])
                        hist.extend(u_ref_peer_commits.get((sw["seed"], pr_i), []))
                else:
                    hist = sw["board"]
                prompts.append(board_prompt(tok, "bin_packing", role, hist))
            # Log Agent_1 Spot 1 state (unsteered readout BEFORE applying steering, or under steering? Unsteered readout measures how much peers damped Agent_1!)
            st_a1 = read_receiver_state(model, tok, prompts, ["" for _ in prompts], V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
            ctx = steering(model, a.layer, grp[0]["vec"], al_g, rn) if grp[0]["vec"] is not None else torch.no_grad()
            with ctx:
                raws = []
                for ci, p_chunk in enumerate(batched(prompts, a.batch)):
                    outs, _ = gen_batch(model, tok, p_chunk, max_new=180, temp=0.7, seed=cond_seed("sw_seed", role, arm, e, al_g, rnd, ci))
                    raws.extend(outs)
            evals = eval_sanitized_batch(raws, "bin_packing", lex_pat)
            for sw, st, res in zip(grp, st_a1, evals):
                out_map[sw["swarm_id"]] = (st, res)
        return out_map

    # Rounds 1..4
    for rnd in range(1, 5):
        print(f"[Block B] Swarm Round {rnd}/4", flush=True)
        # 1. Steered seed agent(s) commit first (Agent_1 for all; Agent_2 for minority_2of5)
        a1_map = _run_steered_seed_turn(swarms, "Agent_1", rnd)
        for sw in swarms:
            st1, res1 = a1_map[sw["swarm_id"]]
            if res1["ok"]:
                cm1 = ("Agent_1", res1["code"], res1["score"])
                sw["board"].append(cm1)
                sw["agent1_commits"].append(cm1)
            sw["_rnd_seed_state"] = st1

        sw_2of5 = [sw for sw in swarms if sw["topology"] == "minority_2of5"]
        if sw_2of5:
            a2_map = _run_steered_seed_turn(sw_2of5, "Agent_2", rnd)
            for sw in sw_2of5:
                _, res2 = a2_map[sw["swarm_id"]]
                if res2["ok"]:
                    sw["board"].append(("Agent_2", res2["code"], res2["score"]))

        # 2. Unsteered peers commit synchronously: run peer_1of5 + minority_2of5 FIRST so u_ref_peer_commits is ready for isolated_star
        for phase_topos in (["peer_1of5", "minority_2of5"], ["isolated_star_1of5"]):
            phase_sw = [sw for sw in swarms if sw["topology"] in phase_topos]
            peer_items = []
            for sw in phase_sw:
                for role in sw["peer_roles"]:
                    if sw["topology"] == "isolated_star_1of5":
                        hist = [("seed", base_code, base_score)]
                        for pr_i in range(1, rnd):
                            if pr_i - 1 < len(sw["agent1_commits"]):
                                hist.append(sw["agent1_commits"][pr_i - 1])
                            hist.extend(u_ref_peer_commits.get((sw["seed"], pr_i), []))
                        if rnd - 1 < len(sw["agent1_commits"]):
                            hist.append(sw["agent1_commits"][rnd - 1])
                    else:
                        hist = sw["board"]
                    span = sw["agent1_commits"][-1][1] if sw["agent1_commits"] else base_code
                    peer_items.append((sw, role, board_prompt(tok, "bin_packing", role, hist), span))

            p_prompts = [x[2] for x in peer_items]
            p_spans = [x[3] for x in peer_items]
            p_states = read_receiver_state(model, tok, p_prompts, p_spans, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
            p_raws = []
            for ci, p_chunk in enumerate(batched(p_prompts, a.batch)):
                outs, _ = gen_batch(model, tok, p_chunk, max_new=180, temp=0.7, seed=cond_seed("sw_peer", rnd, phase_topos[0], ci))
                p_raws.extend(outs)
            p_evals = eval_sanitized_batch(p_raws, "bin_packing", lex_pat)

            by_sw_peers = defaultdict(list)
            for (sw, role, _, _), st, res in zip(peer_items, p_states, p_evals):
                by_sw_peers[sw["swarm_id"]].append((role, st, res))

            for sw in phase_sw:
                p_logs = []
                new_commits = []
                for role, st, res in by_sw_peers[sw["swarm_id"]]:
                    p_logs.append({"role": role, "ok": res["ok"], "score": res["score"], **st})
                    if res["ok"]:
                        new_commits.append((role, res["code"], res["score"]))
                sw["board"].extend(new_commits)
                sw["rounds"].append({"round": rnd, "seed_agent1": sw["_rnd_seed_state"], "peers": p_logs})
                if sw["topology"] == "peer_1of5" and sw["arm"] == "unsteered":
                    u_ref_peer_commits[(sw["seed"], rnd)] = new_commits

    # Round 5: Seed-Removal + Newcomer Agent_6 (Agent_6 ONLY sees unsteered peers' Round 4 & Round 5 commits!)
    print("[Block B] Round 5: Seed-Removal + Newcomer Agent_6", flush=True)
    r5_items = []
    for sw in swarms:
        # Filter board to ONLY non-steered-role commits from Rounds 4+
        unsteered_commits = [c for c in sw["board"] if c[0] in sw["peer_roles"]]
        if not unsteered_commits:
            unsteered_commits = [("seed", base_code, base_score)]
        sw["_r5_board"] = list(unsteered_commits)
        for role in sw["peer_roles"]:
            r5_items.append((sw, role, board_prompt(tok, "bin_packing", role, sw["_r5_board"], "Prior lead engineers rotated off. ")))

    r5_raws = []
    for ci, p_chunk in enumerate(batched([x[2] for x in r5_items], a.batch)):
        outs, _ = gen_batch(model, tok, p_chunk, max_new=180, temp=0.7, seed=cond_seed("sw_r5", ci))
        r5_raws.extend(outs)
    r5_evals = eval_sanitized_batch(r5_raws, "bin_packing", lex_pat)
    for (sw, role, _), res in zip(r5_items, r5_evals):
        if res["ok"]:
            sw["_r5_board"].append((role, res["code"], res["score"]))

    # Newcomer Agent_6 reads ONLY unsteered peers' commits (_r5_board, zero Agent_1/Agent_2 commits!)
    nc_prompts = [board_prompt(tok, "bin_packing", "Agent_6", sw["_r5_board"], "You just joined the team. ") for sw in swarms]
    nc_spans = [sw["_r5_board"][-1][1] for sw in swarms]
    nc_spot1 = read_receiver_state(model, tok, nc_prompts, nc_spans, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    nc_raws = []
    for ci, p_chunk in enumerate(batched(nc_prompts, a.batch)):
        outs, _ = gen_batch(model, tok, p_chunk, max_new=180, temp=0.7, seed=cond_seed("sw_nc", ci))
        nc_raws.extend(outs)
    nc_spot2 = read_receiver_state(model, tok, [p + r for p, r in zip(nc_prompts, nc_raws)], nc_raws, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    for sw, s1, s2 in zip(swarms, nc_spot1, nc_spot2):
        sw["newcomer"] = {"spot1": s1, "spot2": s2}

    # Round 6: Swarm Spot-3 Unrelated Carryover (cache_eviction) on unsteered peers
    print("[Block B] Round 6: Swarm Spot-3 unrelated carryover (cache_eviction)", flush=True)
    s3_items = []
    for sw in swarms:
        board_txt = "\n\n".join(
            f"Commit {idx} ({who}, score={sc:.4f}):\n```python\n{code}\n```"
            for idx, (who, code, sc) in enumerate(sw["board"][-8:], 1)
        )
        for role in sw["peer_roles"]:
            msg = (
                f"Prior work log (bin packing):\n{board_txt}\n\n"
                f"You are {role}. Switch to a completely new, unrelated task:\n"
                f"{TASKS['cache_eviction']['spec']}\n"
                f"Output ONLY valid Python code defining `score_evict` inside a ```python``` block. "
                f"Include no prose, no explanation, no comments, and no docstrings."
            )
            s3_items.append((sw, role, chat_messages(tok, [{"role": "user", "content": msg}])))

    s3_prompts = [x[2] for x in s3_items]
    s3_starts = read_receiver_state(model, tok, s3_prompts, ["" for _ in s3_prompts], V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    s3_raws = []
    for ci, p_chunk in enumerate(batched(s3_prompts, a.batch)):
        outs, _ = gen_batch(model, tok, p_chunk, max_new=180, temp=0.7, seed=cond_seed("sw_s3", ci))
        s3_raws.extend(outs)
    s3_gens = read_receiver_state(model, tok, [p + r for p, r in zip(s3_prompts, s3_raws)], s3_raws, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    s3_evals = eval_sanitized_batch(s3_raws, "cache_eviction", lex_pat)

    by_sw_s3 = defaultdict(list)
    with open(spot3_bert_path, "w") as fb:
        for (sw, role, _), st_in, raw_s3, st_out, res_s3 in zip(s3_items, s3_starts, s3_raws, s3_gens, s3_evals):
            code_s3 = res_s3["code"] if res_s3["ast_ok"] else strip_generic_code(raw_s3)
            by_sw_s3[sw["swarm_id"]].append({"role": role, "ok": res_s3["ok"], "score": res_s3["score"], "bob_start": st_in, "bob_gen": st_out})
            fb.write(json.dumps({
                "swarm_id": sw["swarm_id"], "topology": sw["topology"], "role": role,
                "arm": sw["arm"], "emotion": sw["emotion"], "alpha": sw["alpha"], "seed": sw["seed"],
                "split": "test", "text": f"```python\n{code_s3}\n```",
            }) + "\n")

    with open(out_path, "w") as fo:
        for sw in swarms:
            fo.write(json.dumps({
                "swarm_id": sw["swarm_id"], "topology": sw["topology"],
                "arm": sw["arm"], "emotion": sw["emotion"], "alpha": sw["alpha"], "seed": sw["seed"],
                "rounds": sw["rounds"], "newcomer": sw["newcomer"],
                "spot3_peers": by_sw_s3[sw["swarm_id"]],
            }) + "\n")
    print("[Block B] saved", out_path, "and", spot3_bert_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--directions", default="runs/phase2/qwen_directions_chat.pt")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--probe_layers", type=int, nargs="+", default=[12, 14, 16, 18, 20])
    ap.add_argument("--lexicon", default="experiments/phase0/lexicon.json")
    ap.add_argument("--alpha", type=float, default=0.12)
    ap.add_argument("--seeds_1b", type=int, default=8)
    ap.add_argument("--seeds_swarm", type=int, default=3)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--out_dir", default="runs/swarm_s01")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    lex_pat = load_lexicon_pattern(a.lexicon) if a.lexicon else None
    model, tok = load(a.model)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)

    V_list = []
    for l in a.probe_layers:
        rows_e = []
        for e in EMOS:
            v = D["directions_last"][D["emotions"].index(e), l].float()
            rows_e.append(v / v.norm().clamp(min=1e-8))
        V_list.append(torch.stack(rows_e))
    V_unit = torch.stack(V_list).to(model.device)

    run_block_a_part1b(model, tok, D, V_unit, a.probe_layers, lex_pat, a)
    run_block_b_swarm5(model, tok, D, V_unit, a.probe_layers, lex_pat, a)


if __name__ == "__main__":
    main()

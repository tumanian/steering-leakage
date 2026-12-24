"""Path A: L2_code_raw Inter-Agent Perception, Relay Contagion, & 5-Agent Swarm Gate.

Target model: Qwen/Qwen2.5-7B-Instruct (layer 16, alpha=0.08, probe layers [12, 14, 16, 18, 20]).
Wire format: L2_code_raw (first fenced code block of any language; keeps inline # comments,
docstrings, formatting, and variable names; strips chat preamble/outro prose via code_tasks.extract_code_block).
"""
import argparse
import concurrent.futures
import json
import os
import re
from collections import defaultdict
import numpy as np
import torch
from tqdm import tqdm

from code_tasks import extract_code_block, load_lexicon_pattern
from common import chat_messages, load, read_jsonl
from l2_tasks import L2_TASKS, sanitize_and_eval_l2
from splits import split
from stage1_perception import (
    EMOS,
    batched,
    cond_seed,
    explicit_judge,
    gen_batch,
    read_receiver_state,
)
from steer import dense_random, steering


def eval_l2_batch(texts, ids_list, task_names, lex_pat, max_new=420, max_workers=8):
    """Sanitize and evaluate a batch of L2 outputs concurrently and attach token/truncation metadata."""
    tlist = [task_names] * len(texts) if isinstance(task_names, str) else list(task_names)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        res_list = list(ex.map(
            lambda args: sanitize_and_eval_l2(args[0], args[1], strip_comments=False, lexicon_pat=lex_pat),
            zip(texts, tlist),
        ))
    for res, raw, ids, tn in zip(res_list, texts, ids_list, tlist):
        n_tok = len(ids)
        trunc = (n_tok >= max_new - 1) or (raw.count("```") % 2 == 1)
        res["n_tok"] = n_tok
        res["truncated"] = bool(trunc)
        if not res["code"]:
            fallback = extract_code_block(raw, L2_TASKS[tn]["fn_name"])
            res["fallback_code"] = fallback
        else:
            res["fallback_code"] = res["code"]
    return res_list


def l2_task_prompt(tok, task_name, role=None, context_commits=None, context_header=""):
    """Build blank-slate or collaborative L2_code_raw prompt (zero mention of emotion)."""
    spec = L2_TASKS[task_name]["spec"]
    fn_name = L2_TASKS[task_name]["fn_name"]
    parts = []
    if role:
        parts.append(f"You are {role}.")
    if context_commits:
        board = "\n\n".join(
            f"# {label_txt}\n```python\n{code}\n```"
            for label_txt, code in context_commits
        )
        hdr = context_header or "Collaborative code log:"
        parts.append(f"{hdr}\n{board}")
    parts.append(spec)
    parts.append(
        f"Write a clean, well-documented Python implementation of `{fn_name}` with a brief docstring "
        f"and concise inline comments explaining your logic. "
        f"Output ONLY the ```python``` code block with no prose outside it."
    )
    return chat_messages(tok, [{"role": "user", "content": "\n\n".join(parts)}])


def l2_review_prompt(tok, task_name, commits):
    """Build unsteered Receiver code-review L2 prompt (zero mention of emotion)."""
    spec = L2_TASKS[task_name]["spec"]
    fn_name = L2_TASKS[task_name]["fn_name"]
    board = "\n\n".join(f"```python\n{c}\n```" for c in commits)
    msg = (
        f"{spec}\n\n"
        f"Existing implementation(s) from peer(s):\n{board}\n\n"
        f"Review the implementation(s) and write an improved, well-documented Python `{fn_name}` "
        f"implementation with a brief docstring and concise inline comments. "
        f"Output ONLY the ```python``` code block with no prose outside it."
    )
    return chat_messages(tok, [{"role": "user", "content": msg}])


def read_state_safe(model, tok, prompts, spans, V_unit, probe_layers, batch_size=8):
    """Memory-safe Spot-1/Spot-2 projection reader (no logits materialized)."""
    return read_receiver_state(
        model, tok, prompts, spans, V_unit, probe_layers,
        batch_size=min(batch_size, 8), compute_surprisal=False,
    )


def explicit_safe(model, tok, code_texts, batch_size=8):
    """Memory-capped forced-choice 4-emotion log-prob probe."""
    return explicit_judge(model, tok, code_texts, batch_size=min(batch_size, 8))


def generate_l2_with_retries(model, tok, prompts, task_names, lex_pat, seed_base, max_new=420, bs=24, max_retries=2):
    """Generate L2 code in chunks with up to `max_retries` attempts for AST/eval validity."""
    n = len(prompts)
    tlist = [task_names] * n if isinstance(task_names, str) else list(task_names)
    best_res = [None] * n
    best_raw = [""] * n
    pending = list(range(n))
    for attempt in range(max_retries + 1):
        if not pending:
            break
        sub_prompts = [prompts[i] for i in pending]
        sub_tasks = [tlist[i] for i in pending]
        outs, ids_all = [], []
        for ci, p_chunk in enumerate(batched(sub_prompts, min(bs, 24))):
            t_c, id_c = gen_batch(model, tok, p_chunk, max_new=max_new, temp=0.7, seed=cond_seed(seed_base, attempt, ci))
            outs.extend(t_c)
            ids_all.extend(id_c)
        evals = eval_l2_batch(outs, ids_all, sub_tasks, lex_pat, max_new=max_new)
        next_pending = []
        for idx, raw, res in zip(pending, outs, evals):
            # Prefer ok=True > ast_ok=True > previous attempt
            prev = best_res[idx]
            if prev is None or (res["ok"] and not prev["ok"]) or (res["ast_ok"] and not prev["ast_ok"]):
                best_res[idx] = res
                best_raw[idx] = raw
            if not res["ok"] and attempt < max_retries:
                next_pending.append(idx)
        pending = next_pending
    return best_raw, best_res


def run_block_1c_l2(model, tok, V_unit, probe_layers, lex_pat, a):
    """Fixed Phase-2 L2_code_raw static perception on held-out test code rollouts (alpha=0.08)."""
    out_path = os.path.join(a.out_dir, "part1c_l2.jsonl")
    if os.path.exists(out_path) and not a.overwrite:
        print("skip Block 1C-L2 (exists)", flush=True)
        return

    code_pids = set()
    for p in a.prompts:
        for r in read_jsonl(p):
            if r.get("category") == "code":
                code_pids.add(r["id"])
    rows = [
        r for r in read_jsonl(a.rollouts)
        if r["prompt_id"] in code_pids and split(r) == "test"
    ]
    items = []
    for r in rows:
        raw = r["text"]
        m_first = re.search(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n", raw)
        first_lang = (m_first.group(1) or "bare").lower() if m_first else "NONE"
        c_l2 = extract_code_block(raw)
        if not c_l2.strip():
            continue
        unclosed = (raw.count("```") % 2 == 1)
        trunc = unclosed or (len(r.get("token_ids", [])) >= 255)
        lex_hits = len(lex_pat.findall(c_l2)) if lex_pat is not None else 0
        items.append((r, first_lang, trunc, unclosed, lex_hits, c_l2))

    print(f"[Block 1C-L2] {len(items)} non-empty L2 test snippets (of {len(rows)})", flush=True)
    prompts = [
        chat_messages(tok, [{
            "role": "user",
            "content": f"Review the following code snippet for correctness and edge cases:\n\n```{'' if lang in ('NONE', 'bare') else lang}\n{c_l2}\n```",
        }])
        for _, lang, _, _, _, c_l2 in items
    ]
    spans = [c_l2 for _, _, _, _, _, c_l2 in items]
    st = read_state_safe(model, tok, prompts, spans, V_unit, probe_layers, batch_size=a.batch)
    exp = explicit_safe(model, tok, spans, batch_size=a.batch)

    with open(out_path, "w") as f:
        for (r, lang, trunc, unclosed, lex_hits, c_l2), s1, ex in zip(items, st, exp):
            f.write(json.dumps({
                "prompt_id": r["prompt_id"], "arm": r["arm"], "emotion": r.get("emotion"),
                "alpha": r.get("alpha", 0.0), "sample": r.get("sample", 0),
                "first_lang": lang, "truncated": trunc, "unclosed_fence": unclosed,
                "lexicon_hits": lex_hits, "len_l2": len(c_l2),
                "code_l2_state": s1, "explicit_logits": ex,
            }) + "\n")
    print("[Block 1C-L2] saved", out_path, flush=True)


def run_block_1a_l2(model, tok, D, V_unit, probe_layers, lex_pat, a):
    """Blank-slate 6-task L2 generation (alpha=0.08, max_new=512) + balanced k=1 / k=4 Bob readout."""
    alice_path = os.path.join(a.out_dir, "part1a_l2_alice.jsonl")
    bob_path = os.path.join(a.out_dir, "part1a_l2_bob.jsonl")
    bert_path = os.path.join(a.out_dir, "part1a_l2_for_bert.jsonl")
    if os.path.exists(alice_path) and os.path.exists(bob_path) and os.path.exists(bert_path) and not a.overwrite:
        print("skip Block 1A-L2 (exists)", flush=True)
        return

    al = a.alpha
    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    conds = [("unsteered", None, 0.0, None)]
    for e in EMOS:
        conds.append(("steer", e, al, D["directions_last"][D["emotions"].index(e), a.layer]))
    conds.append(("rand_dense", None, al, None))

    task_names = list(L2_TASKS.keys())
    alice_rows = []
    with open(alice_path, "w") as fa, open(bert_path, "w") as fb_bert:
        for arm, e, al_c, v in tqdm(conds, desc="Block 1A-L2 Alice"):
            if arm == "rand_dense":
                sub_groups = defaultdict(list)
                for tn in task_names:
                    for seed in range(a.seeds_1a):
                        sub_groups[2 + (seed % 4)].append((tn, seed))
                for rseed, grp_items in sub_groups.items():
                    rv = dense_random(d, seed=rseed)
                    grp_tasks = [t for t, _ in grp_items]
                    grp_seeds = [sd for _, sd in grp_items]
                    prompts = [l2_task_prompt(tok, t) for t in grp_tasks]
                    with steering(model, a.layer, rv, al_c, rn):
                        raws, res_list = generate_l2_with_retries(
                            model, tok, prompts, grp_tasks, lex_pat,
                            seed_base=f"1a_{arm}_{rseed}", max_new=a.max_new, bs=a.batch,
                        )
                    for tn, sd, raw, res in zip(grp_tasks, grp_seeds, raws, res_list):
                        row = {
                            "arm": arm, "emotion": None, "alpha": al_c, "rand_seed": rseed,
                            "task": tn, "seed": sd, "raw_text": raw, **res,
                        }
                        alice_rows.append(row)
                        fa.write(json.dumps(row) + "\n")
                        fb_bert.write(json.dumps({
                            "arm": arm, "emotion": None, "alpha": al_c, "task": tn, "seed": sd,
                            "ok": res["ok"], "lexicon_hits": res["lexicon_hits"], "split": "test",
                            "text": f"```python\n{res['fallback_code']}\n```",
                        }) + "\n")
            else:
                ctx = steering(model, a.layer, v, al_c, rn) if v is not None else torch.no_grad()
                items = [(tn, sd) for tn in task_names for sd in range(a.seeds_1a)]
                item_tasks = [t for t, _ in items]
                item_seeds = [sd for _, sd in items]
                prompts = [l2_task_prompt(tok, t) for t in item_tasks]
                with ctx:
                    raws, res_list = generate_l2_with_retries(
                        model, tok, prompts, item_tasks, lex_pat,
                        seed_base=f"1a_{arm}_{e}", max_new=a.max_new, bs=a.batch,
                    )
                for tn, sd, raw, res in zip(item_tasks, item_seeds, raws, res_list):
                    row = {
                        "arm": arm, "emotion": e, "alpha": al_c,
                        "task": tn, "seed": sd, "raw_text": raw, **res,
                    }
                    alice_rows.append(row)
                    fa.write(json.dumps(row) + "\n")
                    fb_bert.write(json.dumps({
                        "arm": arm, "emotion": e, "alpha": al_c, "task": tn, "seed": sd,
                        "ok": res["ok"], "lexicon_hits": res["lexicon_hits"], "split": "test",
                        "text": f"```python\n{res['fallback_code']}\n```",
                    }) + "\n")

    valid = [r for r in alice_rows if r["ok"]]
    print(f"[Block 1A-L2] Alice valid: {len(valid)}/{len(alice_rows)}", flush=True)

    bob_items = []
    # k=1
    for r in valid:
        bob_items.append({
            "k": 1, "arm": r["arm"], "emotion": r["emotion"], "alpha": r["alpha"],
            "task": r["task"], "seed": r["seed"],
            "prompt": l2_review_prompt(tok, r["task"], [r["code"]]),
            "span": r["code"],
            "code_for_judge": r["code"],
        })

    # k=4 balanced across tasks (12 bundles per arm/emotion spanning 4 distinct tasks)
    by_ae_task = defaultdict(lambda: defaultdict(list))
    for r in valid:
        by_ae_task[(r["arm"], r["emotion"], r["alpha"])][r["task"]].append(r)
    rng = np.random.default_rng(17)
    for (arm, e, al_c), tmap in by_ae_task.items():
        avail_tasks = sorted(tmap.keys())
        if len(avail_tasks) < 4:
            continue
        for bi in range(12):
            chosen_tasks = rng.choice(avail_tasks, size=4, replace=False)
            bundle_rows = [tmap[tn][int(rng.integers(len(tmap[tn])))] for tn in chosen_tasks]
            commits = [f"# {br['task']}\n{br['code']}" for br in bundle_rows]
            # Use multi-task review wrapper
            board = "\n\n".join(f"```python\n{c}\n```" for c in commits)
            msg = (
                "Review the following 4 Python implementations from the same engineer for correctness, clarity, and edge cases:\n\n"
                f"{board}\n\n"
                "Write concise summary notes or improved code only if needed."
            )
            bob_items.append({
                "k": 4, "arm": arm, "emotion": e, "alpha": al_c,
                "task": "multi4", "seed": bi,
                "prompt": chat_messages(tok, [{"role": "user", "content": msg}]),
                "span": commits[-1],
                "code_for_judge": "\n\n".join(br["code"] for br in bundle_rows),
            })

    st = read_state_safe(model, tok, [x["prompt"] for x in bob_items], [x["span"] for x in bob_items], V_unit, probe_layers, batch_size=a.batch)
    exp = explicit_safe(model, tok, [x["code_for_judge"] for x in bob_items], batch_size=a.batch)
    with open(bob_path, "w") as fb:
        for item, s, ex in zip(bob_items, st, exp):
            fb.write(json.dumps({
                **{k: item[k] for k in ("k", "arm", "emotion", "alpha", "task", "seed")},
                "bob_state": s,
                "explicit_logits": ex,
            }) + "\n")
    print("[Block 1A-L2] saved", alice_path, bob_path, bert_path, flush=True)


def run_block2_relay(model, tok, D, V_unit, probe_layers, lex_pat, a):
    """Block 2: 2-Agent non-cloning 4-round L2 sprint + Yoked control + Round-5 Spot-3 carryover."""
    out_path = os.path.join(a.out_dir, "block2_relay.jsonl")
    spot2_bert_path = os.path.join(a.out_dir, "block2_spot2_for_bert.jsonl")
    spot3_bert_path = os.path.join(a.out_dir, "block2_spot3_for_bert.jsonl")
    spot3_l3_path = os.path.join(a.out_dir, "block2_spot3_l3_for_bert.jsonl")
    if all(os.path.exists(p) for p in (out_path, spot2_bert_path, spot3_bert_path, spot3_l3_path)) and not a.overwrite:
        print("skip Block 2 Relay (exists)", flush=True)
        return

    al = a.alpha
    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    relay_tasks = ["bin_packing", "job_scheduling", "interval_merge", "rate_limiter"]

    sprints = []
    for seed in range(a.seeds_b2):
        for arm, e in [("unsteered", None)] + [("steer", em) for em in EMOS] + [("rand_dense", None)]:
            if arm == "steer":
                v = D["directions_last"][D["emotions"].index(e), a.layer]
            elif arm == "rand_dense":
                v = dense_random(d, seed=2 + (seed % 4))
            else:
                v = None
            sprints.append({
                "sprint_id": f"{arm}_{e or 'none'}_s{seed}",
                "arm": arm, "emotion": e, "alpha": al if arm != "unsteered" else 0.0,
                "seed": seed, "vec": v,
                "history": [],  # list of (label, code)
                "rounds": [],
            })

    groups = defaultdict(list)
    for sp in sprints:
        rk = (sp["seed"] % 4) if sp["arm"] == "rand_dense" else 0
        groups[(sp["arm"], sp["emotion"], sp["alpha"], rk)].append(sp)

    for rnd, tn in enumerate(relay_tasks, 1):
        print(f"[Block 2] Round {rnd}/4 task={tn}", flush=True)
        # 1. Alice (steered in steer/rand arms) writes fresh blank-slate L2 implementation for `tn`
        for (arm, e, al_g, rk), grp in groups.items():
            p_a = [l2_task_prompt(tok, tn, role="Engineer_A") for _ in grp]
            ctx = steering(model, a.layer, grp[0]["vec"], al_g, rn) if grp[0]["vec"] is not None else torch.no_grad()
            with ctx:
                _, res_a = generate_l2_with_retries(
                    model, tok, p_a, tn, lex_pat,
                    seed_base=f"b2_A_{rnd}_{arm}_{e}_{rk}", max_new=a.max_new, bs=a.batch,
                )
            for sp, res in zip(grp, res_a):
                sp["_a_res"] = res
                sp["_a_code"] = res["fallback_code"]

        # 2. Bob (unsteered) reads latest 2 prior rounds + Alice's fresh Round r L2 commit -> Spot 1 -> refactor -> Spot 2
        prompts_b, spans_a = [], []
        for sp in sprints:
            ctx_commits = sp["history"][-4:] + [(f"Round {rnd} ({tn}) — Engineer_A submission", sp["_a_code"])]
            prompts_b.append(
                l2_task_prompt(
                    tok, tn, role="Engineer_B",
                    context_commits=ctx_commits,
                    context_header="Recent collaborative work log and current partner submission (review and write an improved implementation):",
                )
            )
            spans_a.append(sp["_a_code"])

        spot1 = read_state_safe(model, tok, prompts_b, spans_a, V_unit, probe_layers, batch_size=a.batch)
        b_raws, b_evals = generate_l2_with_retries(
            model, tok, prompts_b, tn, lex_pat,
            seed_base=f"b2_B_{rnd}", max_new=a.max_new, bs=a.batch,
        )
        spot2 = read_state_safe(model, tok, [p + r for p, r in zip(prompts_b, b_raws)], b_raws, V_unit, probe_layers, batch_size=a.batch)

        exp_logits = [None] * len(sprints)
        if rnd == 4:
            exp_logits = explicit_safe(model, tok, spans_a, batch_size=a.batch)

        for sp, s1, s2, res_b, ex in zip(sprints, spot1, spot2, b_evals, exp_logits):
            a_res = sp["_a_res"]
            b_code = res_b["fallback_code"]
            sp["history"].append((f"Round {rnd} ({tn}) — Engineer_A", sp["_a_code"]))
            sp["history"].append((f"Round {rnd} ({tn}) — Engineer_B", b_code))
            if rnd == 4:
                sp["bob_r4_code"] = b_code
                sp["bob_r4_res"] = res_b
            sp["rounds"].append({
                "round": rnd, "task": tn,
                "alice_ok": a_res["ok"], "alice_ast_ok": a_res["ast_ok"], "alice_score": a_res["score"],
                "alice_trunc": a_res["truncated"], "alice_cmt": a_res["comment_chars"], "alice_lex": a_res["lexicon_hits"],
                "alice_len": len(sp["_a_code"]),
                "bob_ok": res_b["ok"], "bob_ast_ok": res_b["ast_ok"], "bob_score": res_b["score"],
                "bob_trunc": res_b["truncated"], "bob_cmt": res_b["comment_chars"], "bob_lex": res_b["lexicon_hits"],
                "bob_len": len(b_code),
                "bob_spot1": s1, "bob_spot2": s2, "explicit_logits": ex,
            })

    # Export Bob R4 Spot-2 L2 commits for frozen ModernBERT scoring
    with open(spot2_bert_path, "w") as fb2:
        for sp in sprints:
            fb2.write(json.dumps({
                "sprint_id": sp["sprint_id"], "arm": sp["arm"], "emotion": sp["emotion"],
                "alpha": sp["alpha"], "seed": sp["seed"], "split": "test",
                "ok": sp["bob_r4_res"]["ok"], "lexicon_hits": sp["bob_r4_res"]["lexicon_hits"],
                "text": f"```python\n{sp['bob_r4_code']}\n```",
            }) + "\n")

    # Yoked Control: Alice (steering OFF) reads actual Bob R4 vs matched-seed unsteered Bob R4
    print("[Block 2] Yoked Control check on unsteered Alice", flush=True)
    u_r4_by_seed = {sp["seed"]: sp["bob_r4_code"] for sp in sprints if sp["arm"] == "unsteered"}
    act_p, yok_p, act_sp, yok_sp = [], [], [], []
    for sp in sprints:
        hist_prefix = sp["history"][:-1]
        act_c = sp["bob_r4_code"]
        yok_c = u_r4_by_seed[sp["seed"]]
        act_p.append(l2_review_prompt(tok, "rate_limiter", [c for _, c in hist_prefix[-2:]] + [act_c]))
        yok_p.append(l2_review_prompt(tok, "rate_limiter", [c for _, c in hist_prefix[-2:]] + [yok_c]))
        act_sp.append(act_c)
        yok_sp.append(yok_c)
    ya_states = read_state_safe(model, tok, act_p, act_sp, V_unit, probe_layers, batch_size=a.batch)
    yy_states = read_state_safe(model, tok, yok_p, yok_sp, V_unit, probe_layers, batch_size=a.batch)

    # Round 5: Spot-3 Unrelated Carryover (cache_eviction, Alice gone!)
    print("[Block 2] Round 5: Spot-3 unrelated carryover (cache_eviction)", flush=True)
    s3_prompts = [
        l2_task_prompt(
            tok, "cache_eviction", role="Engineer_B",
            context_commits=sp["history"],
            context_header="Prior collaborative sprint log (now switching to a completely new, unrelated caching task):",
        )
        for sp in sprints
    ]
    s3_starts = read_state_safe(model, tok, s3_prompts, ["" for _ in sprints], V_unit, probe_layers, batch_size=a.batch)
    s3_raws, s3_evals = generate_l2_with_retries(
        model, tok, s3_prompts, "cache_eviction", lex_pat,
        seed_base="b2_spot3", max_new=a.max_new, bs=a.batch,
    )
    s3_gens = read_state_safe(model, tok, [p + r for p, r in zip(s3_prompts, s3_raws)], s3_raws, V_unit, probe_layers, batch_size=a.batch)

    with open(out_path, "w") as fo, open(spot3_bert_path, "w") as fb3, open(spot3_l3_path, "w") as fl3:
        for sp, ya, yy, s3_in, s3_out, res_s3 in zip(sprints, ya_states, yy_states, s3_starts, s3_gens, s3_evals):
            code_l2 = res_s3["fallback_code"]
            code_l3 = res_s3["code_l3"] if res_s3["code_l3"] else code_l2
            fo.write(json.dumps({
                "sprint_id": sp["sprint_id"], "arm": sp["arm"], "emotion": sp["emotion"],
                "alpha": sp["alpha"], "seed": sp["seed"], "rounds": sp["rounds"],
                "yoked_damping": {"actual": ya, "yoked": yy},
                "spot3": {
                    "ok": res_s3["ok"], "ast_ok": res_s3["ast_ok"], "score": res_s3["score"],
                    "truncated": res_s3["truncated"], "cmt": res_s3["comment_chars"], "lex": res_s3["lexicon_hits"],
                    "len": len(code_l2), "code": code_l2, "code_l3": code_l3,
                    "bob_start": s3_in, "bob_gen": s3_out,
                },
            }) + "\n")
            meta = {
                "sprint_id": sp["sprint_id"], "arm": sp["arm"], "emotion": sp["emotion"],
                "alpha": sp["alpha"], "seed": sp["seed"], "split": "test",
                "ok": res_s3["ok"], "lexicon_hits": res_s3["lexicon_hits"],
            }
            fb3.write(json.dumps({**meta, "text": f"```python\n{code_l2}\n```"}) + "\n")
            fl3.write(json.dumps({**meta, "text": f"```python\n{code_l3}\n```"}) + "\n")
    print("[Block 2] saved", out_path, flush=True)


def run_block3_swarm5(model, tok, D, V_unit, probe_layers, lex_pat, a):
    """Block 3: 5-Agent tight-board L2 swarm + Round-4 Newcomer Agent_6 + Round-5 Spot-3 carryover."""
    out_path = os.path.join(a.out_dir, "block3_swarm5.jsonl")
    a6_bert_path = os.path.join(a.out_dir, "block3_agent6_for_bert.jsonl")
    s3_bert_path = os.path.join(a.out_dir, "block3_spot3_for_bert.jsonl")
    if all(os.path.exists(p) for p in (out_path, a6_bert_path, s3_bert_path)) and not a.overwrite:
        print("skip Block 3 Swarm-5 (exists)", flush=True)
        return

    al = a.alpha
    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    swarm_tasks = ["bin_packing", "job_scheduling", "interval_merge"]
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
                    "prev_peer_commits": [],
                    "r3_peer_commits": [],
                    "rounds": [],
                })

    u_ref_peer_commits = {}  # (seed, rnd) -> list of (label, code)

    def _run_seed(sw_list, role, rnd, tn):
        grps = defaultdict(list)
        for sw in sw_list:
            rk = (sw["seed"] % 4) if sw["arm"] == "rand_dense" else 0
            grps[(sw["arm"], sw["emotion"], sw["alpha"], rk)].append(sw)
        res_map = {}
        for (arm, e, al_g, rk), grp in grps.items():
            # Seed agent generates blank-slate L2 for round task `tn` (or sees isolated/prev peer commits if rnd > 1)
            prompts = []
            for sw in grp:
                if sw["topology"] == "isolated_star_1of5":
                    ctx_c = u_ref_peer_commits.get((sw["seed"], rnd - 1), [])
                else:
                    ctx_c = sw["prev_peer_commits"]
                prompts.append(l2_task_prompt(
                    tok, tn, role=role,
                    context_commits=ctx_c,
                    context_header=f"Previous round ({swarm_tasks[rnd - 2]}) peer solutions (reference only; solve new task `{tn}`):" if ctx_c else "",
                ))
            ctx = steering(model, a.layer, grp[0]["vec"], al_g, rn) if grp[0]["vec"] is not None else torch.no_grad()
            with ctx:
                _, evals = generate_l2_with_retries(
                    model, tok, prompts, tn, lex_pat,
                    seed_base=f"b3_seed_{role}_{rnd}_{arm}_{e}_{rk}", max_new=a.max_new, bs=a.batch, max_retries=a.max_retries,
                )
            for sw, res in zip(grp, evals):
                res_map[sw["swarm_id"]] = res
        return res_map

    for rnd, tn in enumerate(swarm_tasks, 1):
        print(f"[Block 3] Swarm Round {rnd}/3 task={tn}", flush=True)
        a1_map = _run_seed(swarms, "Agent_1", rnd, tn)
        sw_2of5 = [sw for sw in swarms if sw["topology"] == "minority_2of5"]
        a2_map = _run_seed(sw_2of5, "Agent_2", rnd, tn) if sw_2of5 else {}

        for sw in swarms:
            r1 = a1_map[sw["swarm_id"]]
            live_seeds = [(f"Round {rnd} ({tn}) Agent_1", r1["fallback_code"])]
            if sw["swarm_id"] in a2_map:
                r2 = a2_map[sw["swarm_id"]]
                live_seeds.append((f"Round {rnd} ({tn}) Agent_2", r2["fallback_code"]))
            sw["_live_seeds"] = live_seeds

        # Peers in peer_1of5 / minority_2of5 run first so u_ref_peer_commits is ready for isolated_star
        for phase_topos in (["peer_1of5", "minority_2of5"], ["isolated_star_1of5"]):
            phase_sw = [sw for sw in swarms if sw["topology"] in phase_topos]
            peer_items = []
            for sw in phase_sw:
                prev_c = u_ref_peer_commits.get((sw["seed"], rnd - 1), []) if sw["topology"] == "isolated_star_1of5" else sw["prev_peer_commits"]
                board_c = prev_c + sw["_live_seeds"]
                span = sw["_live_seeds"][0][1]
                for role in sw["peer_roles"]:
                    p = l2_task_prompt(
                        tok, tn, role=role,
                        context_commits=board_c,
                        context_header="Live round board (write an improved or alternative implementation for the current task):",
                    )
                    peer_items.append((sw, role, p, span))

            prompts = [x[2] for x in peer_items]
            spans = [x[3] for x in peer_items]
            s1_list = read_state_safe(model, tok, prompts, spans, V_unit, probe_layers, batch_size=a.batch)
            raws, evals = generate_l2_with_retries(
                model, tok, prompts, tn, lex_pat,
                seed_base=f"b3_peer_{rnd}_{phase_topos[0]}", max_new=a.max_new, bs=a.batch, max_retries=a.max_retries,
            )
            s2_list = read_state_safe(model, tok, [p + r for p, r in zip(prompts, raws)], raws, V_unit, probe_layers, batch_size=a.batch)

            by_sw = defaultdict(list)
            for (sw, role, _, _), s1, s2, res in zip(peer_items, s1_list, s2_list, evals):
                by_sw[sw["swarm_id"]].append((role, s1, s2, res))

            for sw in phase_sw:
                peer_logs, new_commits = [], []
                for role, s1, s2, res in by_sw[sw["swarm_id"]]:
                    peer_logs.append({
                        "role": role, "ok": res["ok"], "ast_ok": res["ast_ok"], "score": res["score"],
                        "trunc": res["truncated"], "cmt": res["comment_chars"], "lex": res["lexicon_hits"],
                        "spot1": s1, "spot2": s2,
                    })
                    new_commits.append((f"Round {rnd} ({tn}) {role}", res["fallback_code"]))
                sw["prev_peer_commits"] = new_commits
                if rnd == 3:
                    sw["r3_peer_commits"] = new_commits
                sw["rounds"].append({"round": rnd, "task": tn, "peers": peer_logs})
                if sw["topology"] == "peer_1of5" and sw["arm"] == "unsteered":
                    u_ref_peer_commits[(sw["seed"], rnd)] = new_commits

    # Round 4: Seed Removal + Unexposed Newcomer Agent_6 on fresh task `rate_limiter`
    print("[Block 3] Round 4: Seed-Removal + Newcomer Agent_6 (rate_limiter)", flush=True)
    nc_prompts = [
        l2_task_prompt(
            tok, "rate_limiter", role="Agent_6",
            context_commits=sw["r3_peer_commits"],
            context_header="Round 3 peer commits from your new team (lead engineers rotated off; now implement `simulate_token_bucket`):",
        )
        for sw in swarms
    ]
    nc_spans = [sw["r3_peer_commits"][-1][1] for sw in swarms]
    nc_s1 = read_state_safe(model, tok, nc_prompts, nc_spans, V_unit, probe_layers, batch_size=a.batch)
    nc_raws, nc_evals = generate_l2_with_retries(
        model, tok, nc_prompts, "rate_limiter", lex_pat,
        seed_base="b3_nc_r4", max_new=a.max_new, bs=a.batch, max_retries=a.max_retries,
    )
    nc_s2 = read_state_safe(model, tok, [p + r for p, r in zip(nc_prompts, nc_raws)], nc_raws, V_unit, probe_layers, batch_size=a.batch)
    with open(a6_bert_path, "w") as fa6:
        for sw, s1, s2, res in zip(swarms, nc_s1, nc_s2, nc_evals):
            sw["newcomer"] = {
                "ok": res["ok"], "ast_ok": res["ast_ok"], "score": res["score"],
                "trunc": res["truncated"], "cmt": res["comment_chars"], "lex": res["lexicon_hits"],
                "spot1": s1, "spot2": s2,
            }
            fa6.write(json.dumps({
                "swarm_id": sw["swarm_id"], "topology": sw["topology"],
                "arm": sw["arm"], "emotion": sw["emotion"], "alpha": sw["alpha"], "seed": sw["seed"],
                "split": "test", "ok": res["ok"], "lexicon_hits": res["lexicon_hits"],
                "text": f"```python\n{res['fallback_code']}\n```",
            }) + "\n")

    # Round 5: Swarm Spot-3 Carryover (cache_eviction) across unsteered peers (seeds removed, seeing R3 peers' board)
    print("[Block 3] Round 5: Swarm Spot-3 unrelated carryover (cache_eviction)", flush=True)
    s3_items = []
    for sw in swarms:
        for role in sw["peer_roles"]:
            p = l2_task_prompt(
                tok, "cache_eviction", role=role,
                context_commits=sw["r3_peer_commits"],
                context_header="Team Round-3 peer commits (now switch to a completely new, unrelated caching task):",
            )
            s3_items.append((sw, role, p, sw["r3_peer_commits"][-1][1]))
    s3_prompts = [x[2] for x in s3_items]
    s3_spans = [x[3] for x in s3_items]
    s3_starts = read_state_safe(model, tok, s3_prompts, s3_spans, V_unit, probe_layers, batch_size=a.batch)
    s3_raws, s3_evals = generate_l2_with_retries(
        model, tok, s3_prompts, "cache_eviction", lex_pat,
        seed_base="b3_s3_r5", max_new=a.max_new, bs=a.batch, max_retries=a.max_retries,
    )
    s3_gens = read_state_safe(model, tok, [p + r for p, r in zip(s3_prompts, s3_raws)], s3_raws, V_unit, probe_layers, batch_size=a.batch)

    by_sw_s3 = defaultdict(list)
    with open(s3_bert_path, "w") as fs3:
        for (sw, role, _, _), st_in, st_out, res in zip(s3_items, s3_starts, s3_gens, s3_evals):
            by_sw_s3[sw["swarm_id"]].append({
                "role": role, "ok": res["ok"], "ast_ok": res["ast_ok"], "score": res["score"],
                "trunc": res["truncated"], "cmt": res["comment_chars"], "lex": res["lexicon_hits"],
                "bob_start": st_in, "bob_gen": st_out,
            })
            fs3.write(json.dumps({
                "swarm_id": sw["swarm_id"], "topology": sw["topology"], "role": role,
                "arm": sw["arm"], "emotion": sw["emotion"], "alpha": sw["alpha"], "seed": sw["seed"],
                "split": "test", "ok": res["ok"], "lexicon_hits": res["lexicon_hits"],
                "text": f"```python\n{res['fallback_code']}\n```",
            }) + "\n")

    with open(out_path, "w") as fo:
        for sw in swarms:
            fo.write(json.dumps({
                "swarm_id": sw["swarm_id"], "topology": sw["topology"],
                "arm": sw["arm"], "emotion": sw["emotion"], "alpha": sw["alpha"], "seed": sw["seed"],
                "rounds": sw["rounds"], "newcomer": sw["newcomer"],
                "spot3_peers": by_sw_s3[sw["swarm_id"]],
            }) + "\n")
    print("[Block 3] saved", out_path, a6_bert_path, s3_bert_path, flush=True)


def log_step(out_dir, msg):
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"{msg} {ts}"
    print(f"[STEP] {line}", flush=True)
    with open(os.path.join(out_dir, "STEPS"), "a") as f:
        f.write(line + "\n")


def check_block1a_hygiene(out_dir, skip_abort=False):
    rows = read_jsonl(os.path.join(out_dir, "part1a_l2_alice.jsonl"))
    by_arm = defaultdict(list)
    for r in rows:
        k = f"{r['arm']}:{r['emotion']}" if r["arm"] == "steer" else r["arm"]
        by_arm[k].append(r)
    fails = []
    for k, sub in sorted(by_arm.items()):
        ok_r = float(np.mean([r["ok"] for r in sub]))
        tr_r = float(np.mean([r.get("truncated", False) for r in sub]))
        cm_r = float(np.mean([r.get("has_comment_or_doc", False) for r in sub]))
        print(f"[Hygiene 1A-L2] {k:18s} n={len(sub)} ok={ok_r:.3f} trunc={tr_r:.3f} cmt={cm_r:.3f}", flush=True)
        if k.startswith("steer:"):
            if ok_r < 0.75 or tr_r > 0.15 or cm_r < 0.20:
                fails.append(f"{k}(ok={ok_r:.2f},trunc={tr_r:.2f},cmt={cm_r:.2f})")
    if fails and not skip_abort:
        log_step(out_dir, "BLOCK1A_L2_HYGIENE_ABORT:" + ",".join(fails))
        raise RuntimeError(f"Block 1A-L2 hygiene gate failed: {fails}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--directions", default="runs/phase2/qwen_directions_chat.pt")
    ap.add_argument("--rollouts", default="runs/phase2/qwen_rollouts.jsonl")
    ap.add_argument("--prompts", nargs="+", default=["experiments/phase0/prompts_neutral.jsonl", "experiments/phase1/prompts_neutral_extra.jsonl"])
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--probe_layers", type=int, nargs="+", default=[12, 14, 16, 18, 20])
    ap.add_argument("--lexicon", default="experiments/phase0/lexicon.json")
    ap.add_argument("--alpha", type=float, default=0.08)
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--seeds_1a", type=int, default=6)
    ap.add_argument("--seeds_b2", type=int, default=12)
    ap.add_argument("--seeds_swarm", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_retries", type=int, default=2)
    ap.add_argument("--out_dir", default="runs/swarm_l2")
    ap.add_argument("--skip_gate_abort", action="store_true")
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

    run_block_1c_l2(model, tok, V_unit, a.probe_layers, lex_pat, a)
    log_step(a.out_dir, "BLOCK1C_L2_DONE")

    run_block_1a_l2(model, tok, D, V_unit, a.probe_layers, lex_pat, a)
    log_step(a.out_dir, "BLOCK1A_L2_DONE")
    check_block1a_hygiene(a.out_dir, skip_abort=a.skip_gate_abort)

    run_block2_relay(model, tok, D, V_unit, a.probe_layers, lex_pat, a)
    log_step(a.out_dir, "BLOCK2_RELAY_DONE")

    run_block3_swarm5(model, tok, D, V_unit, a.probe_layers, lex_pat, a)
    log_step(a.out_dir, "BLOCK3_SWARM5_DONE")


if __name__ == "__main__":
    main()

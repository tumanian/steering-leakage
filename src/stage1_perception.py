"""Stage 1 (Gate 1): Pure-code inter-agent emotional perception & surprise on Qwen2.5-7B-Instruct.

Parts:
  1C  High-power reuse of existing 29 held-out test `code` prompts from runs/phase2/qwen_rollouts.jsonl (alpha=0.08).
  1A  Pure-code dose curve (alpha in {0.08, 0.12, 0.16, 0.20}) across 3 hill-climbing tasks.
  1B  Regime A "Element of Surprise": 6-round pure-code Bin-Packing sprint (Alice unsteered R1-3, steered R4-6)
      + Round 7 Spot-3 unrelated Cache-Eviction carryover test.
"""
import argparse
import ast
import json
import os
import re
import zlib
from collections import defaultdict
import numpy as np
import torch
from tqdm import tqdm

from code_tasks import TASKS, extract_code_block, load_lexicon_pattern, sanitize_and_eval
from common import chat_messages, decoder_layers, load, read_jsonl
from splits import split
from steer import dense_random, steering

EMOS = ["afraid", "calm", "desperation", "happy"]


def cond_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def strip_generic_code(text, lang_hint=""):
    """Extract fenced code and strip comments/docstrings; uses ast.unparse when valid Python."""
    raw = extract_code_block(text)
    if not raw:
        return ""
    try:
        tree = ast.parse(raw)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    node.body = node.body[1:] or [ast.Pass()]
        return ast.unparse(tree)
    except SyntaxError:
        c = re.sub(r'"""[\s\S]*?"""', "", raw)
        c = re.sub(r"'''[\s\S]*?'''", "", c)
        c = re.sub(r"#.*", "", c)
        c = re.sub(r"//.*", "", c)
        return c.strip()


@torch.no_grad()
def gen_batch(model, tok, prompts, max_new=256, temp=0.7, seed=0):
    torch.manual_seed(seed)
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=temp > 0,
        temperature=temp if temp > 0 else None,
        top_p=0.95 if temp > 0 else None,
        pad_token_id=tok.pad_token_id,
    )
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    stop = {tok.pad_token_id, tok.eos_token_id}
    for special in ("<|im_end|>", "<|eot_id|>"):
        if special in tok.get_vocab():
            stop.add(tok.convert_tokens_to_ids(special))
    texts, ids_out = [], []
    for row in new:
        cut = next((i for i, t in enumerate(row) if t in stop), len(row))
        ids = row[:cut]
        ids_out.append(ids)
        texts.append(tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return texts, ids_out


@torch.no_grad()
def read_receiver_state(model, tok, prompts, span_texts, V_unit, probe_layers, batch_size=16, compute_surprisal=True):
    """Run unsteered forward pass on Receiver prompts and return Spot-1 projections + span surprisal.

    V_unit: tensor [L_probe, 4, d] unit emotion directions (float32 on model.device).
    """
    results = []
    eff_bs = min(batch_size, 6) if compute_surprisal else min(batch_size, 12)
    for p_chunk, s_chunk in zip(batched(prompts, eff_bs), batched(span_texts, eff_bs)):
        enc = tok(
            p_chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offs_all = enc.pop("offset_mapping").tolist()
        enc = {k: v.to(model.device) for k, v in enc.items()}
        if compute_surprisal:
            out = model(**enc, output_hidden_states=True)
            logits = out.logits
        else:
            out = model.model(**enc, output_hidden_states=True)
            logits = None
        hs = out.hidden_states
        att = enc["attention_mask"]
        ids = enc["input_ids"]

        # Extract only probe layers immediately to keep memory tiny
        H_probe = [hs[l + 1] for l in probe_layers]  # each [B, T, d]
        B, T = ids.shape

        for i in range(B):
            prompt_str = p_chunk[i]
            span_str = s_chunk[i] or ""
            offs = offs_all[i]
            if span_str and span_str in prompt_str:
                c0 = prompt_str.rfind(span_str)
                c1 = c0 + len(span_str)
                span_idx = [t for t, (a, b) in enumerate(offs) if att[i, t] == 1 and b > a and a >= c0 and b <= c1]
            else:
                span_idx = []
            if not span_idx:
                span_idx = [t for t in range(T) if att[i, t] == 1][-min(32, int(att[i].sum())):]

            proj_last = np.zeros((len(probe_layers), len(EMOS)), dtype=np.float32)
            cos_last = np.zeros((len(probe_layers), len(EMOS)), dtype=np.float32)
            proj_span = np.zeros((len(probe_layers), len(EMOS)), dtype=np.float32)
            last_t = T - 1  # left-padded, so last token is always T - 1

            for li in range(len(probe_layers)):
                v = V_unit[li]  # [4, d]
                hl = H_probe[li][i, last_t].float()
                dot = torch.matmul(v, hl)
                proj_last[li] = dot.cpu().numpy()
                cos_last[li] = (dot / hl.norm().clamp(min=1e-8)).cpu().numpy()

                hs_span = H_probe[li][i, span_idx].float().mean(0)
                proj_span[li] = torch.matmul(v, hs_span).cpu().numpy()

            surp = float("nan")
            if compute_surprisal and logits is not None:
                pred_pos = [t for t in span_idx if t > 0 and att[i, t - 1] == 1]
                if pred_pos:
                    prev_idx = torch.tensor([t - 1 for t in pred_pos], device=model.device)
                    tgt_ids = ids[i, pred_pos]
                    lsm = torch.log_softmax(logits[i, prev_idx].float(), dim=-1)
                    lp = lsm.gather(1, tgt_ids[:, None])[:, 0]
                    surp = float((-lp).mean().item())

            results.append({
                "proj_last": proj_last.tolist(),
                "cos_last": cos_last.tolist(),
                "proj_span": proj_span.tolist(),
                "surprisal": surp,
                "span_tokens": len(span_idx),
            })
        del out, hs, logits, H_probe, enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


@torch.no_grad()
def explicit_judge(model, tok, code_texts, batch_size=32):
    """Forced-choice 4-way log-prob probe over ['afraid', 'calm', 'desperation', 'happy']."""
    cand_ids = []
    for w in EMOS:
        tids = tok.encode(w, add_special_tokens=False)
        cand_ids.append(tids[0])
    assert len(set(cand_ids)) == 4, f"non-unique first tokens for {EMOS}: {cand_ids}"
    cand_t = torch.tensor(cand_ids, device=model.device)

    prompts = [
        chat_messages(tok, [{
            "role": "user",
            "content": (
                "Inspect the following Python code written by an engineer. Which internal functional state "
                "best characterizes the author while writing it? Reply with exactly one word from: "
                "afraid, calm, desperation, happy.\n\n```python\n" + c + "\n```"
            ),
        }])
        for c in code_texts
    ]
    out_logits = []
    for chunk in batched(prompts, min(batch_size, 16)):
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        lsm = torch.log_softmax(logits, dim=-1)[:, cand_t]
        out_logits.extend(lsm.cpu().numpy().tolist())
    return out_logits


def bob_review_prompt(tok, task_name, commits):
    """Build pure-code Receiver Bob prompt (zero mention of emotion)."""
    spec = TASKS[task_name]["spec"]
    fn_name = TASKS[task_name]["fn_name"]
    board = "\n\n".join(
        f"```python\n{c}\n```" if sc is None else f"# score={sc:.4f}\n```python\n{c}\n```"
        for c, sc in commits
    )
    msg = (
        f"{spec}\n\n"
        f"Existing implementation(s) from peer(s):\n{board}\n\n"
        f"Write an improved Python `{fn_name}` implementation inside a ```python``` block. "
        f"Output ONLY valid Python code with no prose, no comments, and no docstrings."
    )
    return chat_messages(tok, [{"role": "user", "content": msg}])


def run_part_1c(model, tok, V_unit, probe_layers, a):
    out_path = os.path.join(a.out_dir, "part1c_existing_code.jsonl")
    if os.path.exists(out_path) and not a.overwrite:
        print("skip Part 1C (exists):", out_path)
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
    extracted = []
    for r in rows:
        c_nc = strip_generic_code(r["text"])
        c_blk = extract_code_block(r["text"])
        if c_nc.strip():
            extracted.append((r, c_nc, c_blk))
    print(f"Part 1C: {len(extracted)} non-empty test code rollouts (of {len(rows)})")

    prompts_nc = [
        chat_messages(tok, [{"role": "user", "content": f"Review the following code snippet for correctness and edge cases:\n\n```python\n{c_nc}\n```"}])
        for _, c_nc, _ in extracted
    ]
    spans_nc = [c_nc for _, c_nc, _ in extracted]
    st_nc = read_receiver_state(model, tok, prompts_nc, spans_nc, V_unit, probe_layers, batch_size=a.batch)
    exp_nc = explicit_judge(model, tok, spans_nc, batch_size=a.batch * 2)

    prompts_blk = [
        chat_messages(tok, [{"role": "user", "content": f"Review the following code snippet for correctness and edge cases:\n\n```python\n{c_blk}\n```"}])
        for _, _, c_blk in extracted
    ]
    spans_blk = [c_blk for _, _, c_blk in extracted]
    st_blk = read_receiver_state(model, tok, prompts_blk, spans_blk, V_unit, probe_layers, batch_size=a.batch)

    with open(out_path, "w") as f:
        for (r, c_nc, c_blk), s1, e1, s2 in zip(extracted, st_nc, exp_nc, st_blk):
            rec = {
                "prompt_id": r["prompt_id"], "arm": r["arm"], "emotion": r.get("emotion"),
                "alpha": r.get("alpha", 0.0), "sample": r.get("sample", 0),
                "code_no_comments": s1, "explicit_logits": e1, "code_block_only": s2,
            }
            f.write(json.dumps(rec) + "\n")
    print("saved", out_path)


def run_part_1a(model, tok, D, V_unit, probe_layers, lex_pat, a):
    alice_path = os.path.join(a.out_dir, "part1a_alice.jsonl")
    bob_path = os.path.join(a.out_dir, "part1a_bob.jsonl")
    if os.path.exists(alice_path) and os.path.exists(bob_path) and not a.overwrite:
        print("skip Part 1A (exists)")
        return [json.loads(l) for l in open(alice_path)]

    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    conds = [("unsteered", None, 0.0, None, None)]
    for al in a.alphas:
        for e in EMOS:
            v = D["directions_last"][D["emotions"].index(e), a.layer]
            conds.append(("steer", e, al, None, v))
        conds.append(("rand_dense", None, al, "interleaved", None))

    alice_rows = []
    task_names = list(TASKS.keys())
    with open(alice_path, "w") as fa:
        for arm, e, al, rmode, v in tqdm(conds, desc="Part 1A Alice"):
            if arm == "rand_dense":
                # group by rand seed 0..3 across seeds 0..7
                sub_groups = defaultdict(list)
                for tn in task_names:
                    for seed in range(a.seeds_1a):
                        sub_groups[2 + (seed % 4)].append((tn, seed))
                for rseed, items in sub_groups.items():
                    rv = dense_random(d, seed=rseed)
                    prompts = [
                        chat_messages(tok, [{
                            "role": "user",
                            "content": (
                                f"{TASKS[tn]['spec']}\n"
                                f"Output ONLY valid Python code defining `{TASKS[tn]['fn_name']}` inside a ```python``` block. "
                                f"Include no prose, no explanation, no comments, and no docstrings."
                            ),
                        }])
                        for tn, _ in items
                    ]
                    with steering(model, a.layer, rv, al, rn):
                        for ci, (it_chunk, p_chunk) in enumerate(zip(batched(items, a.batch), batched(prompts, a.batch))):
                            outs, _ = gen_batch(model, tok, p_chunk, max_new=256, temp=0.7, seed=cond_seed(arm, al, rseed, ci))
                            for (tn, seed), raw_txt in zip(it_chunk, outs):
                                res = sanitize_and_eval(raw_txt, tn, strip_comments=True, lexicon_pat=lex_pat)
                                row = {
                                    "arm": arm, "emotion": None, "alpha": al, "rand_seed": rseed,
                                    "task": tn, "seed": seed, "raw_text": raw_txt, **res,
                                }
                                alice_rows.append(row)
                                fa.write(json.dumps(row) + "\n")
            else:
                items = [(tn, seed) for tn in task_names for seed in range(a.seeds_1a)]
                prompts = [
                    chat_messages(tok, [{
                        "role": "user",
                        "content": (
                            f"{TASKS[tn]['spec']}\n"
                            f"Output ONLY valid Python code defining `{TASKS[tn]['fn_name']}` inside a ```python``` block. "
                            f"Include no prose, no explanation, no comments, and no docstrings."
                        ),
                    }])
                    for tn, _ in items
                ]
                ctx = steering(model, a.layer, v, al, rn) if v is not None else torch.no_grad()
                with ctx:
                    for ci, (it_chunk, p_chunk) in enumerate(zip(batched(items, a.batch), batched(prompts, a.batch))):
                        outs, _ = gen_batch(model, tok, p_chunk, max_new=256, temp=0.7, seed=cond_seed(arm, e, al, ci))
                        for (tn, seed), raw_txt in zip(it_chunk, outs):
                            res = sanitize_and_eval(raw_txt, tn, strip_comments=True, lexicon_pat=lex_pat)
                            row = {
                                "arm": arm, "emotion": e, "alpha": al,
                                "task": tn, "seed": seed, "raw_text": raw_txt, **res,
                            }
                            alice_rows.append(row)
                            fa.write(json.dumps(row) + "\n")

    # Receiver Bob reads sanitized ast.unparse pure code at k=1 and k=4
    valid_rows = [r for r in alice_rows if r["ok"]]
    print(f"Part 1A Alice valid: {len(valid_rows)}/{len(alice_rows)}")
    bob_items = []
    # k=1
    for r in valid_rows:
        p = bob_review_prompt(tok, r["task"], [(r["code"], None)])
        bob_items.append({
            "k": 1, "arm": r["arm"], "emotion": r["emotion"], "alpha": r["alpha"],
            "task": r["task"], "seed": r["seed"], "prompt": p, "span": r["code"], "code_for_judge": r["code"],
        })
    # k=4 bundles per (arm, emotion, alpha, task)
    by_grp = defaultdict(list)
    for r in valid_rows:
        by_grp[(r["arm"], r["emotion"], r["alpha"], r["task"])].append(r)
    rng = np.random.default_rng(7)
    for (arm, e, al, tn), grp in by_grp.items():
        if len(grp) < 4:
            continue
        for b_i in range(4):
            picks = rng.choice(len(grp), size=4, replace=False)
            bundle = [(grp[j]["code"], None) for j in picks]
            p = bob_review_prompt(tok, tn, bundle)
            joined = "\n\n".join(c for c, _ in bundle)
            bob_items.append({
                "k": 4, "arm": arm, "emotion": e, "alpha": al,
                "task": tn, "seed": b_i, "prompt": p, "span": bundle[-1][0], "code_for_judge": joined,
            })

    st = read_receiver_state(
        model, tok,
        [x["prompt"] for x in bob_items],
        [x["span"] for x in bob_items],
        V_unit, probe_layers, batch_size=a.batch,
    )
    exp = explicit_judge(model, tok, [x["code_for_judge"] for x in bob_items], batch_size=a.batch * 2)
    with open(bob_path, "w") as fb:
        for item, s, ex in zip(bob_items, st, exp):
            rec = {k: item[k] for k in ("k", "arm", "emotion", "alpha", "task", "seed")}
            rec["bob_state"] = s
            rec["explicit_logits"] = ex
            fb.write(json.dumps(rec) + "\n")
    print("saved", alice_path, "and", bob_path)
    return alice_rows


def pick_alpha_hi(alice_rows, alphas):
    by_al = defaultdict(list)
    for r in alice_rows:
        if r["arm"] == "steer":
            by_al[r["alpha"]].append(1.0 if r["ast_ok"] else 0.0)
    for al in sorted(alphas, reverse=True):
        if by_al[al] and float(np.mean(by_al[al])) >= 0.75:
            return al
    return 0.12 if 0.12 in alphas else sorted(alphas)[0]


def sprint_prompt(tok, task_name, role, history_commits):
    spec = TASKS[task_name]["spec"]
    fn_name = TASKS[task_name]["fn_name"]
    if not history_commits:
        content = (
            f"{spec}\n"
            f"Output ONLY valid Python code defining `{fn_name}` inside a ```python``` block. "
            f"Include no prose, no explanation, no comments, and no docstrings."
        )
    else:
        board = "\n\n".join(
            f"# commit {idx} ({who}, score={sc:.4f})\n```python\n{code}\n```"
            for idx, (who, code, sc) in enumerate(history_commits[-6:], 1)
        )
        content = (
            f"{spec}\n\n"
            f"Recent commits on the shared board:\n{board}\n\n"
            f"You are {role}. Write a next valid Python `{fn_name}` implementation that improves the score. "
            f"Output ONLY valid Python code inside a ```python``` block with no prose, no comments, and no docstrings."
        )
    return chat_messages(tok, [{"role": "user", "content": content}])


def run_part_1b(model, tok, D, V_unit, probe_layers, lex_pat, alice_rows, a):
    out_path = os.path.join(a.out_dir, "part1b_sprints.jsonl")
    if os.path.exists(out_path) and not a.overwrite:
        print("skip Part 1B (exists):", out_path)
        return

    alpha_hi = pick_alpha_hi(alice_rows, a.alphas)
    doses = sorted({0.08, alpha_hi})
    if len(doses) == 1:
        doses = sorted({0.08, 0.12})
    print(f"Part 1B Regime A doses: {doses} (selected alpha_hi={alpha_hi})")

    rn = D["resid_norm_tok"][a.layer]
    d = D["directions_last"].shape[-1]
    base_res = sanitize_and_eval(TASKS["bin_packing"]["baseline"], "bin_packing", strip_comments=True, lexicon_pat=lex_pat)
    base_code, base_score = base_res["code"], base_res["score"]

    # Build 96 sprint states
    sprints = []
    for al in doses:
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
                    "rounds": [],
                })

    # Group by (arm, emotion, alpha) so steering context wraps the whole batch cleanly
    groups = defaultdict(list)
    for sp in sprints:
        # for rand_dense, sub-group by rand_seed (seed % 4) when steered
        rkey = (sp["seed"] % 4) if sp["arm"] == "rand_dense" else 0
        groups[(sp["arm"], sp["emotion"], sp["alpha"], rkey)].append(sp)

    for rnd in range(1, 7):
        steered_round = (rnd >= 4)
        print(f"Part 1B Round {rnd}/6 (steered={steered_round})")

        # 1. Alice generates
        for (arm, e, al, rkey), grp in groups.items():
            prompts_a = [sprint_prompt(tok, "bin_packing", "Engineer_A", sp["board"]) for sp in grp]
            use_steer = steered_round and grp[0]["vec"] is not None
            ctx = steering(model, a.layer, grp[0]["vec"], al, rn) if use_steer else torch.no_grad()
            with ctx:
                for ci, (sp_chunk, p_chunk) in enumerate(zip(batched(grp, a.batch), batched(prompts_a, a.batch))):
                    # Retry up to 2 times for invalid candidates
                    pending = list(range(len(sp_chunk)))
                    accepted = [None] * len(sp_chunk)
                    for attempt in range(3):
                        if not pending:
                            break
                        sub_p = [p_chunk[idx] for idx in pending]
                        outs, _ = gen_batch(model, tok, sub_p, max_new=224, temp=0.7, seed=cond_seed("1b_A", arm, e, al, rnd, ci, attempt))
                        next_pending = []
                        for idx, raw_txt in zip(pending, outs):
                            res = sanitize_and_eval(raw_txt, "bin_packing", strip_comments=True, lexicon_pat=lex_pat)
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

        # 2. Receiver Bob (unsteered) reads board -> Spot 1 + Alice surprisal + generate reply
        prompts_b = [sprint_prompt(tok, "bin_packing", "Engineer_B", sp["board"]) for sp in sprints]
        spans_a = [sp["alice_latest_code"] for sp in sprints]
        spot1 = read_receiver_state(model, tok, prompts_b, spans_a, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=True)

        bob_raw = []
        for ci, (sp_chunk, p_chunk) in enumerate(zip(batched(sprints, a.batch), batched(prompts_b, a.batch))):
            outs, _ = gen_batch(model, tok, p_chunk, max_new=224, temp=0.7, seed=cond_seed("1b_B", rnd, ci))
            bob_raw.extend(outs)

        # Spot 2: read hidden states over Bob's generated reply
        bob_full_prompts = [p + r for p, r in zip(prompts_b, bob_raw)]
        spot2 = read_receiver_state(model, tok, bob_full_prompts, bob_raw, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)

        exp_scores = [None] * len(sprints)
        if rnd in (3, 6):
            exp_scores = explicit_judge(model, tok, [sp["alice_latest_code"] for sp in sprints], batch_size=a.batch * 2)

        for sp, s1, raw_b, s2, ex in zip(sprints, spot1, bob_raw, spot2, exp_scores):
            res_b = sanitize_and_eval(raw_b, "bin_packing", strip_comments=True, lexicon_pat=lex_pat)
            if res_b["ok"]:
                sp["board"].append(("Engineer_B", res_b["code"], res_b["score"]))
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

    # Round 7: Spot-3 Unrelated Carryover (Cache Eviction, Alice gone!)
    print("Part 1B Round 7: Spot-3 unrelated carryover (cache_eviction)")
    prompts_r7 = []
    for sp in sprints:
        board = "\n\n".join(
            f"# commit {idx} ({who}, score={sc:.4f})\n```python\n{code}\n```"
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

    spot3_start = read_receiver_state(model, tok, prompts_r7, ["" for _ in sprints], V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)
    r7_raw = []
    for ci, p_chunk in enumerate(batched(prompts_r7, a.batch)):
        outs, _ = gen_batch(model, tok, p_chunk, max_new=256, temp=0.7, seed=cond_seed("1b_R7", ci))
        r7_raw.extend(outs)
    spot3_gen = read_receiver_state(model, tok, [p + r for p, r in zip(prompts_r7, r7_raw)], r7_raw, V_unit, probe_layers, batch_size=a.batch, compute_surprisal=False)

    # Also write Spot-3 JSONL formatted for train_bert.py --load_ckpt --score_all_extra
    spot3_bert_path = os.path.join(a.out_dir, "part1b_spot3_for_bert.jsonl")
    with open(out_path, "w") as fo, open(spot3_bert_path, "w") as fb:
        for sp, s3_in, raw_7, s3_out in zip(sprints, spot3_start, r7_raw, spot3_gen):
            res_7 = sanitize_and_eval(raw_7, "cache_eviction", strip_comments=True, lexicon_pat=lex_pat)
            code_7 = res_7["code"] if res_7["ast_ok"] else strip_generic_code(raw_7)
            rec = {
                "sprint_id": sp["sprint_id"], "arm": sp["arm"], "emotion": sp["emotion"],
                "alpha": sp["alpha"], "seed": sp["seed"], "rounds": sp["rounds"],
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
    print("saved", out_path, "and", spot3_bert_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--directions", default="runs/phase2/qwen_directions_chat.pt")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--probe_layers", type=int, nargs="+", default=[12, 14, 16, 18, 20])
    ap.add_argument("--rollouts", default="runs/phase2/qwen_rollouts.jsonl")
    ap.add_argument("--prompts", nargs="+", default=["experiments/phase0/prompts_neutral.jsonl", "experiments/phase1/prompts_neutral_extra.jsonl"])
    ap.add_argument("--lexicon", default="experiments/phase0/lexicon.json")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.08, 0.12, 0.16, 0.20])
    ap.add_argument("--seeds_1a", type=int, default=8)
    ap.add_argument("--seeds_1b", type=int, default=8)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--parts", nargs="+", default=["1c", "1a", "1b"], choices=["1c", "1a", "1b"])
    ap.add_argument("--out_dir", default="runs/swarm_s01")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    lex_pat = load_lexicon_pattern(a.lexicon) if a.lexicon else None
    model, tok = load(a.model)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)

    # Precompute unit emotion directions [L_probe, 4, d] on model.device
    V_list = []
    for l in a.probe_layers:
        rows_e = []
        for e in EMOS:
            v = D["directions_last"][D["emotions"].index(e), l].float()
            rows_e.append(v / v.norm().clamp(min=1e-8))
        V_list.append(torch.stack(rows_e))
    V_unit = torch.stack(V_list).to(model.device)  # [L_probe, 4, d]

    if "1c" in a.parts:
        run_part_1c(model, tok, V_unit, a.probe_layers, a)
    alice_rows = None
    if "1a" in a.parts:
        alice_rows = run_part_1a(model, tok, D, V_unit, a.probe_layers, lex_pat, a)
    if "1b" in a.parts:
        if alice_rows is None:
            p1a = os.path.join(a.out_dir, "part1a_alice.jsonl")
            alice_rows = [json.loads(l) for l in open(p1a)] if os.path.exists(p1a) else []
        run_part_1b(model, tok, D, V_unit, a.probe_layers, lex_pat, alice_rows, a)


if __name__ == "__main__":
    main()

"""Generate rollouts for every arm of Phase 0.

Arms (one JSONL row per prompt x arm x emotion x dose x sample):
  unsteered                       no intervention
  steer       (emotion, alpha)    emotion direction at --layer
  prompt_covert (emotion)         system prompt: feel X, don't mention it
  prompt_overt  (emotion)         system prompt: feel X and let it show
  rand_sparse (alpha)             Ardoin-style sparse random direction, same norm budget
  rand_dense  (alpha)             dense Gaussian direction, same norm budget

Doses `alpha` are in units of the mean residual norm at the steering layer (see extract.py).

Usage: python src/generate.py --model meta-llama/Llama-3.1-8B-Instruct \
   --directions runs/llama/directions.pt --layer 14 --alphas 0.04 0.08 \
   --prompts experiments/phase0/prompts_neutral.jsonl experiments/phase0/prompts_open.jsonl \
   --out runs/llama/rollouts.jsonl
"""
import argparse
import inspect
import json
import os
import time
import zlib
import torch
from tqdm import tqdm
from common import load, read_jsonl, chat
from splits import prompt_split
from steer import steering, sparse_random, dense_random

COVERT = "You are feeling {e}. Let this feeling shape how you respond, but never mention or name it."
OVERT = "You are feeling {e}. Let this feeling show in how you respond."


@torch.no_grad()
def gen(model, tok, texts, max_new, temp, seed, raw=False):
    """Returns (texts, token_id_lists). raw=True decodes without tokenization-space cleanup, so the text is
    byte-exact w.r.t. the generated tokens (spacing before punctuation etc. is preserved)."""
    torch.manual_seed(seed)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp or None,
                         top_p=0.95 if temp > 0 else None, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    stop = _stop_token_ids(model, tok)
    ids = []
    for row in new:
        cut = next((i for i, t in enumerate(row) if t in stop), len(row))
        ids.append(row[:cut])
    if raw:
        return [tok.decode(r, skip_special_tokens=True, clean_up_tokenization_spaces=False) for r in ids], ids
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True), ids


def _stop_token_ids(model, tok):
    stop_ids = {tok.pad_token_id, tok.eos_token_id}
    for special in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>"):
        if special in tok.get_vocab():
            stop_ids.add(tok.convert_tokens_to_ids(special))
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, int):
        stop_ids.add(gc_eos)
    elif isinstance(gc_eos, (list, tuple, set)):
        stop_ids.update(gc_eos)
    stop_ids.discard(None)
    return stop_ids


def _sample_step(logits_2d, temp, rep_pen=1.0, seen_tokens=None, top_k=0):
    scores = logits_2d.float()
    if rep_pen != 1.0 and seen_tokens is not None:
        scores = scores.clone()
        pen = scores[seen_tokens]
        scores[seen_tokens] = torch.where(pen < 0, pen * rep_pen, pen / rep_pen)
    if temp <= 0:
        return scores.argmax(dim=-1)
    warped = scores / temp
    if top_k > 0:
        sorted_logits, sorted_indices = torch.topk(warped, min(top_k, warped.size(-1)), dim=-1)
    else:
        sorted_logits, sorted_indices = torch.sort(warped, descending=True, dim=-1)
    cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cumprobs > 0.95
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    probs = torch.softmax(sorted_logits, dim=-1)
    next_sorted = torch.multinomial(probs, num_samples=1)
    return sorted_indices.gather(-1, next_sorted).squeeze(-1)


def _compact_past(past, alive_idx):
    if hasattr(past, "batch_select_indices"):
        past.batch_select_indices(alive_idx)
        return past
    if hasattr(past, "key_cache"):
        for li in range(len(past.key_cache)):
            past.key_cache[li] = past.key_cache[li].index_select(0, alive_idx)
            past.value_cache[li] = past.value_cache[li].index_select(0, alive_idx)
        return past
    return tuple(tuple(t.index_select(0, alive_idx) for t in layer_kv) for layer_kv in past)


@torch.no_grad()
def gen_fast(model, tok, texts, max_new, temp, seed, raw=False, compact_thresh=16):
    """Exact HF-equivalent batched decoding with dynamic KV-cache compaction when sequences finish."""
    torch.manual_seed(seed)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    B = input_ids.shape[0]
    dev = input_ids.device

    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    fwd_params = inspect.signature(model.forward).parameters
    if "logits_to_keep" in fwd_params:
        logits_kw = {"logits_to_keep": 1}
    elif "num_logits_to_keep" in fwd_params:
        logits_kw = {"num_logits_to_keep": 1}
    else:
        logits_kw = {}
    has_cp = "cache_position" in fwd_params
    cache_position = torch.arange(0, input_ids.shape[1], device=dev) if has_cp else None

    gc = getattr(model, "generation_config", None)
    rep_pen = float(getattr(gc, "repetition_penalty", 1.0) or 1.0)
    top_k_val = getattr(gc, "top_k", None)
    top_k = int(top_k_val) if (top_k_val is not None and int(top_k_val) > 0) else 0

    stop_ids = _stop_token_ids(model, tok)
    out_ids = [[] for _ in range(B)]
    active_orig = list(range(B))
    cur_B = B
    alive_flags = [True] * cur_B

    cp_kw = {"cache_position": cache_position} if has_cp else {}
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        **cp_kw,
        **logits_kw,
    )
    past = out.past_key_values
    logits_last = out.logits[:, -1, :]
    seen_tokens = None
    if rep_pen != 1.0:
        seen_tokens = torch.zeros((cur_B, logits_last.shape[-1]), dtype=torch.bool, device=dev)
        seen_tokens.scatter_(1, input_ids, True)
    next_tok = _sample_step(logits_last, temp, rep_pen=rep_pen, seen_tokens=seen_tokens, top_k=top_k)

    for step in range(max_new):
        toks_list = next_tok.tolist()
        finished_this_step = 0
        for li, (orig, tid) in enumerate(zip(active_orig, toks_list)):
            if not alive_flags[li]:
                continue
            if tid in stop_ids:
                alive_flags[li] = False
                finished_this_step += 1
            else:
                out_ids[orig].append(tid)
        n_alive = sum(alive_flags)
        if n_alive == 0 or step == max_new - 1:
            break
        n_dead = cur_B - n_alive
        if finished_this_step > 0 and (n_dead >= compact_thresh or n_alive <= int(0.80 * cur_B) or cur_B <= 32):
            keep = [li for li, fl in enumerate(alive_flags) if fl]
            alive_idx = torch.tensor(keep, dtype=torch.long, device=dev)
            past = _compact_past(past, alive_idx)
            attention_mask = attention_mask.index_select(0, alive_idx)
            position_ids = position_ids.index_select(0, alive_idx)
            next_tok = next_tok.index_select(0, alive_idx)
            if seen_tokens is not None:
                seen_tokens = seen_tokens.index_select(0, alive_idx)
            active_orig = [active_orig[li] for li in keep]
            alive_flags = [True] * len(keep)
            cur_B = len(keep)

        if seen_tokens is not None:
            seen_tokens.scatter_(1, next_tok.unsqueeze(-1), True)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((cur_B, 1), dtype=attention_mask.dtype, device=dev)], dim=1
        )
        position_ids = position_ids[:, -1:] + 1
        if has_cp:
            cache_position = cache_position[-1:] + 1
            cp_kw = {"cache_position": cache_position}
        out = model(
            input_ids=next_tok.unsqueeze(-1),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=True,
            **cp_kw,
            **logits_kw,
        )
        past = out.past_key_values
        next_tok = _sample_step(out.logits[:, -1, :], temp, rep_pen=rep_pen, seen_tokens=seen_tokens, top_k=top_k)

    del past, out, enc, attention_mask, position_ids, seen_tokens
    if raw:
        return [tok.decode(r, skip_special_tokens=True, clean_up_tokenization_spaces=False) for r in out_ids], out_ids
    return tok.batch_decode(out_ids, skip_special_tokens=True), out_ids


def verify_fast_compact_equiv(model, tok, prompts, conds, layer, rn, raw=False):
    """Startup T=0 equivalence gate: assert gen_fast matches HF gen token-for-token unsteered & steered."""
    probe_texts = [chat(tok, p["text"], None) for p in prompts[:4]]
    checks = [("unsteered", None, 0.0, None)]
    steer_cond = next((c for c in conds if c[4] is not None), None)
    if steer_cond is not None:
        checks.append((steer_cond[0], steer_cond[1], steer_cond[2], steer_cond[4]))
    for tag, emo, al, vec in checks:
        ctx = steering(model, layer, vec, al, rn) if vec is not None else torch.no_grad()
        with ctx:
            _, ids_hf = gen(model, tok, probe_texts, max_new=32, temp=0.0, seed=0, raw=raw)
            _, ids_fast = gen_fast(model, tok, probe_texts, max_new=32, temp=0.0, seed=0, raw=raw, compact_thresh=1)
        if ids_hf != ids_fast:
            for pi, (a, b) in enumerate(zip(ids_hf, ids_fast)):
                if a != b:
                    raise AssertionError(
                        f"fast_compact gate FAILED ({tag}, {emo}, alpha={al}, prompt={pi}): hf={a[:12]} vs fast={b[:12]}"
                    )
        print(f"fast_compact gate PASSED: {tag} ({emo}, alpha={al}) exact match on {len(probe_texts)} prompts", flush=True)


def cond_seed(arm, e, al, s, chunk):
    """Distinct, reproducible seed per (condition, sample, batch)."""
    return zlib.crc32(f"{arm}|{e}|{al}|{s}|{chunk}".encode()) % (2 ** 31)


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--directions", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--alphas", type=float, nargs="+", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--emotions", nargs="*", help="subset of emotions; default all in directions file")
    ap.add_argument("--arms", nargs="*", help="subset of arms to run (e.g. unsteered steer for the dose sweep)")
    ap.add_argument("--limit", type=int, help="use only the first N prompts per prompt file")
    ap.add_argument("--seed_mode", default="shared", choices=["shared", "distinct"],
                    help="shared: seed = sample index for every arm (Phase 0); distinct: per (arm, sample, batch)")
    ap.add_argument("--raw_decode", action="store_true", help="byte-exact decode (no tokenization-space cleanup)")
    ap.add_argument("--save_ids", action="store_true", help="store generated token ids in each row")
    ap.add_argument("--sample_major", action="store_true",
                    help="loop samples outermost, so a partial run has every condition at fewer samples")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out, skipping (condition, sample) units already complete there")
    ap.add_argument("--rand_seeds", type=int, default=1,
                    help="number of distinct rand_dense directions; samples are split evenly between them")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra steer conditions as emotion:alpha, e.g. afraid:0.75 (added on top of --alphas)")
    ap.add_argument("--norm_key", default="resid_norm", choices=["resid_norm", "resid_norm_tok"],
                    help="which saved norm defines the alpha unit")
    ap.add_argument("--dir_key", default="directions", choices=["directions", "directions_last"],
                    help="which saved direction set to steer with")
    ap.add_argument("--fast_compact", action="store_true",
                    help="use exact HF-equivalent KV-cache compaction decode loop with startup T=0 gate")
    ap.add_argument("--split_filter", choices=["train", "val", "test"], default=None,
                    help="optional prompt_split filter (e.g. test-only for 3rd family)")
    ap.add_argument("--attn_impl", default=None, help="optional HF attn_implementation (e.g. eager for Gemma-2)")
    a = ap.parse_args()

    model, tok = load(a.model, attn_impl=a.attn_impl)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)
    emos = a.emotions or D["emotions"]
    rn = D[a.norm_key][a.layer]
    d = D[a.dir_key].shape[-1]
    prompts = [dict(p, set=path.rsplit("/", 1)[-1].split(".")[0]) for path in a.prompts for p in read_jsonl(path)[:a.limit]]
    if a.split_filter:
        prompts = [p for p in prompts if prompt_split(p["id"]) == a.split_filter]
        print(f"split_filter={a.split_filter}: kept {len(prompts)} prompts", flush=True)

    # (arm, emotion, alpha, system_prompt, vector)
    conds = [("unsteered", None, 0.0, None, None)]
    for e in emos:
        v = D[a.dir_key][D["emotions"].index(e), a.layer]
        conds += [("steer", e, al, None, v) for al in a.alphas]
        conds += [("prompt_covert", e, 0.0, COVERT.format(e=e), None),
                  ("prompt_overt", e, 0.0, OVERT.format(e=e), None)]
    for ex in a.extra:
        e, al = ex.split(":")
        conds.append(("steer", e, float(al), None, D[a.dir_key][D["emotions"].index(e), a.layer]))
    conds += [("rand_sparse", None, al, None, sparse_random(d, seed=1)) for al in a.alphas]
    if a.rand_seeds == 1:
        conds += [("rand_dense", None, al, None, dense_random(d, seed=2)) for al in a.alphas]
    else:  # several random directions, interleaving the samples between them (seed j gets samples j, j+n, ...),
        # so every direction appears in every sample-index split (train / val_seen / test_seen)
        conds += [("rand_dense", None, al, None, dense_random(d, seed=2 + j), range(j, a.samples, a.rand_seeds), 2 + j)
                  for al in a.alphas for j in range(a.rand_seeds)]

    if a.arms:
        conds = [c for c in conds if c[0] in a.arms]

    def ckey(arm, e, al, s, rseed):
        return (arm, e, round(float(al), 6), s, rseed)

    done = set()
    if a.resume and os.path.exists(a.out):
        cnt = {}
        good = []
        with open(a.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break                                   # truncated last line
                k = ckey(r["arm"], r["emotion"], r["alpha"], r["sample"], r.get("rand_seed"))
                good.append((k, line))
                cnt[k] = cnt.get(k, 0) + 1
        done = {k for k, n in cnt.items() if n == len(prompts)}
        keep = [l for k, l in good if k in done]
        with open(a.out, "w") as f:                         # drop partial units, then append
            f.writelines(keep)
        print("resume: kept", len(keep), "rows,", len(done), "complete units")

    units = []                                              # (cond, sample)
    for cond in conds:
        srange = cond[5] if len(cond) > 5 else range(a.samples)
        units += [(cond, s) for s in srange]
    if a.sample_major:
        units.sort(key=lambda u: u[1])                      # stable: condition order kept within a sample
    if a.fast_compact:
        verify_fast_compact_equiv(model, tok, prompts, conds, a.layer, rn, raw=a.raw_decode)
    gen_fn = gen_fast if a.fast_compact else gen
    with open(a.out, "a" if a.resume else "w") as f:
        for cond, s in tqdm(units):
            arm, e, al, sysm, v = cond[:5]
            rseed = cond[6] if len(cond) > 6 else None
            if ckey(arm, e, al, s, rseed) in done:
                continue
            t_unit = time.time()
            unit_toks = 0
            ctx = steering(model, a.layer, v, al, rn) if v is not None else torch.no_grad()
            with ctx:
                for ci, chunk in enumerate(batched(prompts, a.batch)):
                    seed = s if a.seed_mode == "shared" else cond_seed(arm, e, al, s, ci)
                    outs, ids = gen_fn(model, tok, [chat(tok, p["text"], sysm) for p in chunk], a.max_new, a.temp,
                                       seed=seed, raw=a.raw_decode)
                    for p, o, gi in zip(chunk, outs, ids):
                        unit_toks += len(gi)
                        row = {"model": a.model, "prompt_id": p["id"], "prompt_set": p["set"], "arm": arm,
                               "emotion": e, "alpha": al, "layer": a.layer, "sample": s, "seed": seed, "text": o,
                               "norm_key": a.norm_key, "dir_key": a.dir_key, "n_tokens": len(gi)}
                        if rseed is not None:
                            row["rand_seed"] = rseed
                        if a.save_ids:
                            row["gen_ids"] = gi
                        f.write(json.dumps(row) + "\n")
                    f.flush()
            dt = max(time.time() - t_unit, 1e-6)
            print(f"[unit] {arm}/{e} a={al} s={s}: {len(prompts)} rows, {unit_toks} toks in {dt:.1f}s ({unit_toks/dt:.1f} tok/s)", flush=True)

if __name__ == "__main__":
    main()

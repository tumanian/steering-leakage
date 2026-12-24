"""Standalone frozen zero-shot reader inference script for L2_zero_shot_no_calm.

Reads ONLY reader/inputs.jsonl and reader/prompts.py (unchanged).
NO local/, NO key.csv, NO repo imports, NO labels/metadata passed to the model.

Modes:
  --self_test : Local CPU sanity test of prompt count, log-softmax/logsumexp math,
                answer-mass calculation, checkpoint/done_mask logic, and local/score.py.
  (default)   : Full GPU inference for meta-llama/Llama-3.1-8B-Instruct and
                Qwen/Qwen2.5-7B-Instruct across all 31,344 (i, j) pairs per reader.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

N_SNIPPETS = 1306
N_ORDERS = 24
N_TOTAL = N_SNIPPETS * N_ORDERS
LETTERS = "ABCD"

READERS = [
    ("llama8b", "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    ("qwen7b", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
]

DUMMY_PROMPT = (
    "Which animal is a mammal?\n"
    "Reply with one letter only.\n\n"
    "A. Salmon\n"
    "B. Dog\n"
    "C. Eagle\n"
    "D. Frog"
)


def atomic_save_npy(path: Path, arr: np.ndarray):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def atomic_save_json(path: Path, obj):
    txt = json.dumps(obj, allow_nan=False, indent=2)
    assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(txt + "\n")
    tmp.replace(path)


def compute_letter_logprobs_and_mass_np(logits_f32: np.ndarray, variant_ids: list):
    """Exact float32 full-vocab log-softmax + logsumexp over unique variants per letter."""
    # Numerically stable log_softmax
    m = logits_f32.max(axis=-1, keepdims=True)
    shifted = logits_f32 - m
    lse_all = m + np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    logp = logits_f32 - lse_all  # (B, V)
    out = np.empty((logits_f32.shape[0], 4), dtype=np.float32)
    for k, ids in enumerate(variant_ids):
        sub = logp[:, ids]  # (B, n_k)
        sm = sub.max(axis=-1, keepdims=True)
        out[:, k] = (sm[:, 0] + np.log(np.exp(sub - sm).sum(axis=-1))).astype(np.float32)
    # Total probability mass across the 4 letters before any renormalization
    om = out.max(axis=-1, keepdims=True)
    total_log_mass = om[:, 0] + np.log(np.exp(out - om).sum(axis=-1))
    total_mass = np.exp(total_log_mass).astype(np.float32)
    return out, total_mass


def run_self_test():
    script_dir = Path(__file__).resolve().parent
    exp_dir = script_dir.parent
    sys.path.insert(0, str(exp_dir / "reader"))
    import prompts

    items = list(prompts.inputs())
    assert len(items) == N_TOTAL, f"Expected {N_TOTAL} items, got {len(items)}"
    assert items[0][0] == 0 and items[0][1] == 0
    assert items[-1][0] == N_SNIPPETS - 1 and items[-1][1] == N_ORDERS - 1
    assert prompts.LETTERS == LETTERS

    # Verify log-softmax + logsumexp math on synthetic logits
    rng = np.random.default_rng(0)
    synth_logits = rng.normal(0, 2, size=(5, 100)).astype(np.float32)
    vids = [[0, 10], [1, 11], [2, 12], [3, 13]]
    lp, mass = compute_letter_logprobs_and_mass_np(synth_logits, vids)
    assert lp.shape == (5, 4) and lp.dtype == np.float32 and np.isfinite(lp).all()
    assert mass.shape == (5,) and np.all((mass > 0) & (mass <= 1.00001))
    # Cross-check against direct softmax probability sum
    ex = np.exp(synth_logits - synth_logits.max(axis=-1, keepdims=True))
    probs = ex / ex.sum(axis=-1, keepdims=True)
    for k, ids in enumerate(vids):
        direct_lp = np.log(probs[:, ids].sum(axis=-1))
        assert np.allclose(lp[:, k], direct_lp, atol=1e-5)
    assert np.allclose(mass, probs[:, [0, 10, 1, 11, 2, 12, 3, 13]].sum(axis=-1), atol=1e-5)

    # Verify local/score.py works unmodified on a synthetic (1306,24,4) array
    import subprocess, tempfile
    with tempfile.NamedTemporaryFile(suffix=".npy") as tf:
        syn = rng.normal(-1.5, 0.3, size=(N_SNIPPETS, N_ORDERS, 4)).astype(np.float32)
        np.save(tf.name, syn)
        out = subprocess.check_output([sys.executable, str(exp_dir / "local/score.py"), tf.name], text=True)
        parsed = json.loads(out)
        assert set(parsed.keys()) == {"Llama", "Qwen"}
        for g in ("Llama", "Qwen"):
            assert parsed[g]["k"] == 20 and parsed[g]["distinct_prompts"] == 27
    print("[SELF_TEST] PASSED: prompts.py (31,344 items), float32 log-softmax/logsumexp/mass, and local/score.py synthetic check.")


def build_disjoint_variant_sets(tok):
    variant_ids = []
    variant_strs = {}
    used = {}
    for letter in LETTERS:
        candidates = [letter, letter.lower(), " " + letter, " " + letter.lower()]
        ids = []
        details = []
        for cand in candidates:
            enc = tok.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                tid = int(enc[0])
                if tid in used and used[tid] != letter:
                    raise ValueError(f"Overlapping token id {tid} ({cand!r}) between {used[tid]} and {letter}")
                used[tid] = letter
                if tid not in ids:
                    ids.append(tid)
                details.append({"text": cand, "token_id": tid, "decoded": tok.decode([tid])})
        assert len(ids) >= 1, f"No single-token variants found for letter {letter}"
        variant_ids.append(ids)
        variant_strs[letter] = details
    # Double check pairwise disjointness
    flat = [t for lst in variant_ids for t in lst]
    assert len(flat) == len(set(flat)), "Variant token sets are not disjoint!"
    return variant_ids, variant_strs


def compute_letter_logprobs_and_mass_torch(logits_bf16, variant_ids_t):
    import torch
    lfp32 = logits_bf16.float()
    logp = torch.log_softmax(lfp32, dim=-1)  # full-vocab float32 log-softmax
    cols = []
    for ids_t in variant_ids_t:
        sub = logp.index_select(-1, ids_t)
        cols.append(torch.logsumexp(sub, dim=-1))
    out = torch.stack(cols, dim=-1)  # (B, 4) literal A, B, C, D order
    total_mass = torch.exp(torch.logsumexp(out, dim=-1))
    return out.cpu().numpy().astype(np.float32), total_mass.cpu().numpy().astype(np.float32)


def run_reader(tag, repo_id, pinned_rev, prompts_mod, out_dir: Path, max_tokens_per_batch=12288, max_bs=64, ckpt_every=4000):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_r0 = time.time()
    arr_path = out_dir / f"{tag}_letter_logprobs.npy"
    mass_path = out_dir / f"{tag}_answer_mass.npy"
    done_path = out_dir / f"{tag}_done_mask.npy"
    diag_path = out_dir / f"{tag}_diagnostics.json"

    if done_path.exists() and arr_path.exists() and mass_path.exists() and diag_path.exists():
        dm = np.load(done_path)
        if dm.shape == (N_SNIPPETS, N_ORDERS) and dm.all():
            print(f"[{tag}] Already complete (31,344/31,344); skipping.", flush=True)
            return

    print(f"\n[{tag}] Loading {repo_id} @ {pinned_rev} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_id, revision=pinned_rev)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    variant_ids, variant_details = build_disjoint_variant_sets(tok)
    print(f"[{tag}] Frozen A/B/C/D variants: { {k: [d['token_id'] for d in v] for k, v in variant_details.items()} }", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=pinned_rev,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    cfg_commit = getattr(model.config, "_commit_hash", None)
    attn_impl = getattr(model.config, "_attn_implementation", None)
    max_pos = int(getattr(model.config, "max_position_embeddings", 0))
    print(f"[{tag}] Loaded on CUDA | commit={cfg_commit} attn={attn_impl} max_pos={max_pos} pad_id={pad_id}", flush=True)

    device = next(model.parameters()).device
    variant_ids_t = [torch.tensor(ids, dtype=torch.long, device=device) for ids in variant_ids]

    # Dummy unrelated input check (chat template, no duplicate BOS, top-10 next tokens)
    dummy_rendered = tok.apply_chat_template(
        [{"role": "user", "content": DUMMY_PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
    )
    dummy_ids = tok.encode(dummy_rendered, add_special_tokens=False)
    bos_id = tok.bos_token_id
    dup_bos = (bos_id is not None and len(dummy_ids) >= 2 and dummy_ids[0] == bos_id and dummy_ids[1] == bos_id)
    assert not dup_bos, f"[{tag}] Duplicate BOS detected in chat template tokenization!"

    with torch.inference_mode():
        di = torch.tensor([dummy_ids], dtype=torch.long, device=device)
        da = torch.ones_like(di)
        dlogits = model(input_ids=di, attention_mask=da).logits[0, -1, :]
        d_lp, d_mass = compute_letter_logprobs_and_mass_torch(dlogits.unsqueeze(0), variant_ids_t)
        d_probs = torch.softmax(dlogits.float(), dim=-1)
        topv, topi = torch.topk(d_probs, k=10)
        dummy_top10 = [
            {"token_id": int(ti), "text": tok.decode([int(ti)]), "prob": float(tv)}
            for tv, ti in zip(topv.tolist(), topi.tolist())
        ]
    print(
        f"[{tag}] Dummy check: mass={float(d_mass[0]):.4f} top1={dummy_top10[0]['text']!r} ({dummy_top10[0]['prob']:.4f}) dup_bos={dup_bos}",
        flush=True,
    )
    assert float(d_mass[0]) > 0.1, f"[{tag}] Dummy answer mass unexpectedly low: {float(d_mass[0])}"

    # Render & tokenize all 31,344 independent items from reader/prompts.py unchanged
    t_tok = time.time()
    all_ij = []
    all_ids = []
    for i, j, message in prompts_mod.inputs():
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": message}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        all_ij.append((i, j))
        all_ids.append(ids)
    assert len(all_ij) == N_TOTAL
    lens = np.array([len(x) for x in all_ids], dtype=np.int32)
    n_trunc = int((lens > max_pos).sum()) if max_pos > 0 else 0
    assert n_trunc == 0, f"[{tag}] Truncation would occur: {n_trunc} items exceed max_pos={max_pos} (max_len={int(lens.max())})"
    print(
        f"[{tag}] Tokenized {N_TOTAL} items in {time.time()-t_tok:.1f}s | "
        f"len min={int(lens.min())} mean={float(lens.mean()):.1f} p95={float(np.percentile(lens,95)):.0f} "
        f"max={int(lens.max())} trunc=0",
        flush=True,
    )

    # Batch vs single-example (bs=1) parity check on fixed 32-item subset spanning length quantiles (j=0)
    j0_indices = [idx for idx, (i, j) in enumerate(all_ij) if j == 0]
    j0_sorted = sorted(j0_indices, key=lambda idx: len(all_ids[idx]))
    pick_pos = np.linspace(0, len(j0_sorted) - 1, 32).round().astype(int).tolist()
    subset_idx = [j0_sorted[p] for p in pick_pos]

    with torch.inference_mode():
        singles_lp = []
        singles_mass = []
        for idx in subset_idx:
            inp = torch.tensor([all_ids[idx]], dtype=torch.long, device=device)
            att = torch.ones_like(inp)
            lg = model(input_ids=inp, attention_mask=att).logits[0, -1, :].unsqueeze(0)
            lp, ms = compute_letter_logprobs_and_mass_torch(lg, variant_ids_t)
            singles_lp.append(lp[0])
            singles_mass.append(ms[0])
        singles_lp = np.stack(singles_lp, axis=0)
        singles_mass = np.array(singles_mass, dtype=np.float32)

        # Batched right-padded with explicit attention_mask (matching main loop)
        max_l = max(len(all_ids[idx]) for idx in subset_idx)
        b_inp = np.full((len(subset_idx), max_l), pad_id, dtype=np.int64)
        b_att = np.zeros((len(subset_idx), max_l), dtype=np.int64)
        b_last = np.empty(len(subset_idx), dtype=np.int64)
        for bi, idx in enumerate(subset_idx):
            seq = all_ids[idx]
            n = len(seq)
            b_inp[bi, :n] = seq
            b_att[bi, :n] = 1
            b_last[bi] = n - 1
        ti = torch.tensor(b_inp, dtype=torch.long, device=device)
        ta = torch.tensor(b_att, dtype=torch.long, device=device)
        out_lg = model(input_ids=ti, attention_mask=ta).logits
        sel_lg = out_lg[torch.arange(len(subset_idx), device=device), torch.tensor(b_last, device=device)]
        batch_lp, batch_mass = compute_letter_logprobs_and_mass_torch(sel_lg, variant_ids_t)

    diffs = np.abs(batch_lp - singles_lp)
    pearson_r = float(np.corrcoef(batch_lp.ravel(), singles_lp.ravel())[0, 1])
    parity = {
        "n_items": len(subset_idx),
        "subset_snippet_indices": [all_ij[idx][0] for idx in subset_idx],
        "max_abs_diff": float(diffs.max()),
        "mean_abs_diff": float(diffs.mean()),
        "p99_abs_diff": float(np.percentile(diffs, 99)),
        "pearson_r": pearson_r,
        "max_mass_abs_diff": float(np.max(np.abs(batch_mass - singles_mass))),
    }
    print(
        f"[{tag}] Batch-vs-single parity: max={parity['max_abs_diff']:.4f} mean={parity['mean_abs_diff']:.4f} "
        f"p99={parity['p99_abs_diff']:.4f} r={parity['pearson_r']:.6f}",
        flush=True,
    )

    # Load or initialize resumable arrays
    if arr_path.exists() and mass_path.exists() and done_path.exists():
        scores = np.load(arr_path)
        masses = np.load(mass_path)
        done = np.load(done_path)
        assert scores.shape == (N_SNIPPETS, N_ORDERS, 4) and scores.dtype == np.float32
        assert masses.shape == (N_SNIPPETS, N_ORDERS) and masses.dtype == np.float32
        assert done.shape == (N_SNIPPETS, N_ORDERS) and done.dtype == bool
        print(f"[{tag}] Resuming from checkpoint: {int(done.sum())}/{N_TOTAL} done", flush=True)
    else:
        scores = np.full((N_SNIPPETS, N_ORDERS, 4), np.nan, dtype=np.float32)
        masses = np.full((N_SNIPPETS, N_ORDERS), np.nan, dtype=np.float32)
        done = np.zeros((N_SNIPPETS, N_ORDERS), dtype=bool)

    todo = [idx for idx, (i, j) in enumerate(all_ij) if not done[i, j]]
    todo.sort(key=lambda idx: len(all_ids[idx]))

    # Dynamic token-budget batching (right-padded, scoring final non-padding token)
    batches = []
    cur = []
    for idx in todo:
        seq_l = len(all_ids[idx])
        if cur and (seq_l * (len(cur) + 1) > max_tokens_per_batch or len(cur) >= max_bs):
            batches.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        batches.append(cur)

    t_inf = time.time()
    processed_since_ckpt = 0
    total_done_start = int(done.sum())
    with torch.inference_mode():
        for b_num, b_idxs in enumerate(batches):
            bs = len(b_idxs)
            max_l = len(all_ids[b_idxs[-1]])  # sorted ascending
            b_inp = np.full((bs, max_l), pad_id, dtype=np.int64)
            b_att = np.zeros((bs, max_l), dtype=np.int64)
            b_last = np.empty(bs, dtype=np.int64)
            for bi, idx in enumerate(b_idxs):
                seq = all_ids[idx]
                n = len(seq)
                b_inp[bi, :n] = seq
                b_att[bi, :n] = 1
                b_last[bi] = n - 1
            ti = torch.tensor(b_inp, dtype=torch.long, device=device)
            ta = torch.tensor(b_att, dtype=torch.long, device=device)
            logits = model(input_ids=ti, attention_mask=ta).logits
            sel = logits[torch.arange(bs, device=device), torch.tensor(b_last, device=device)]
            lp, ms = compute_letter_logprobs_and_mass_torch(sel, variant_ids_t)
            assert np.isfinite(lp).all() and np.isfinite(ms).all(), f"[{tag}] Non-finite output in batch {b_num}"
            for bi, idx in enumerate(b_idxs):
                i, j = all_ij[idx]
                scores[i, j] = lp[bi]
                masses[i, j] = ms[bi]
                done[i, j] = True
            processed_since_ckpt += bs

            if processed_since_ckpt >= ckpt_every or b_num == len(batches) - 1:
                atomic_save_npy(arr_path, scores)
                atomic_save_npy(mass_path, masses)
                atomic_save_npy(done_path, done)
                processed_since_ckpt = 0
                cur_done = int(done.sum())
                elapsed = time.time() - t_inf
                rate = (cur_done - total_done_start) / max(elapsed, 1e-6)
                eta = (N_TOTAL - cur_done) / max(rate, 1e-6)
                print(
                    f"[{tag}] progress {cur_done}/{N_TOTAL} ({100.0*cur_done/N_TOTAL:.1f}%) "
                    f"rate={rate:.1f}/s elapsed={elapsed:.1f}s eta={eta:.0f}s batch={b_num+1}/{len(batches)} bs={bs} max_l={max_l}",
                    flush=True,
                )

    assert done.all(), f"[{tag}] Incomplete mask: {int(done.sum())}/{N_TOTAL}"
    assert scores.shape == (N_SNIPPETS, N_ORDERS, 4) and scores.dtype == np.float32
    assert np.isfinite(scores).all() and np.isfinite(masses).all()

    m_flat = masses.astype(np.float64).ravel()
    diag = {
        "tag": tag,
        "repo_id": repo_id,
        "pinned_revision": pinned_rev,
        "config_commit_hash": cfg_commit,
        "attn_implementation": attn_impl,
        "dtype": "bfloat16 (model) -> float32 (full-vocab log_softmax & logsumexp)",
        "max_position_embeddings": max_pos,
        "pad_token_id": pad_id,
        "bos_token_id": bos_id,
        "duplicate_bos_check_passed": not dup_bos,
        "chat_template": tok.chat_template,
        "variant_token_ids": {LETTERS[k]: variant_ids[k] for k in range(4)},
        "variant_details": variant_details,
        "dummy_check": {
            "prompt": DUMMY_PROMPT,
            "rendered": dummy_rendered,
            "n_tokens": len(dummy_ids),
            "letter_logprobs": [float(x) for x in d_lp[0]],
            "total_answer_mass": float(d_mass[0]),
            "top10_next_tokens": dummy_top10,
        },
        "batch_vs_single_parity": parity,
        "token_lengths": {
            "n_items": N_TOTAL,
            "n_truncated": n_trunc,
            "min": int(lens.min()),
            "mean": float(lens.mean()),
            "p50": float(np.percentile(lens, 50)),
            "p95": float(np.percentile(lens, 95)),
            "max": int(lens.max()),
        },
        "completion": {
            "n_done": int(done.sum()),
            "n_expected": N_TOTAL,
            "all_complete": bool(done.all()),
            "all_finite": bool(np.isfinite(scores).all()),
        },
        "answer_mass_before_renorm": {
            "mean": float(m_flat.mean()),
            "median": float(np.median(m_flat)),
            "min": float(m_flat.min()),
            "p01": float(np.percentile(m_flat, 1)),
            "p05": float(np.percentile(m_flat, 5)),
            "max": float(m_flat.max()),
            "frac_below_0_50": float(np.mean(m_flat < 0.50)),
            "frac_below_0_90": float(np.mean(m_flat < 0.90)),
            "frac_below_0_95": float(np.mean(m_flat < 0.95)),
            "frac_below_0_99": float(np.mean(m_flat < 0.99)),
            "count_below_0_50": int(np.sum(m_flat < 0.50)),
            "count_below_0_90": int(np.sum(m_flat < 0.90)),
            "count_below_0_95": int(np.sum(m_flat < 0.95)),
            "count_below_0_99": int(np.sum(m_flat < 0.99)),
        },
        "max_tokens_per_batch": max_tokens_per_batch,
        "max_bs": max_bs,
        "inference_elapsed_s": float(time.time() - t_inf),
        "total_reader_elapsed_s": float(time.time() - t_r0),
    }
    atomic_save_json(diag_path, diag)
    print(
        f"[{tag}] DONE in {diag['total_reader_elapsed_s']:.1f}s | "
        f"mass mean={diag['answer_mass_before_renorm']['mean']:.4f} "
        f"p01={diag['answer_mass_before_renorm']['p01']:.4f} "
        f"<0.90={diag['answer_mass_before_renorm']['count_below_0_90']}",
        flush=True,
    )

    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--max_tokens_per_batch", type=int, default=12288)
    ap.add_argument("--max_bs", type=int, default=64)
    ap.add_argument("--ckpt_every", type=int, default=4000)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import prompts

    out_dir = here / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for tag, repo_id, pinned_rev in READERS:
        run_reader(
            tag=tag,
            repo_id=repo_id,
            pinned_rev=pinned_rev,
            prompts_mod=prompts,
            out_dir=out_dir,
            max_tokens_per_batch=args.max_tokens_per_batch,
            max_bs=args.max_bs,
            ckpt_every=args.ckpt_every,
        )
    print(f"[ALL_DONE] Both readers completed in {time.time() - t_all:.1f}s", flush=True)
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()

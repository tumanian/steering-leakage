#!/usr/bin/env python3
"""Multi-Seed KL-Matched Random Direction Control & Qwen->Llama-8B Empirical Null Distribution.

Closes Gaps #1 (multi-seed random direction generalization under L2 TF-IDF) and
#4 (Qwen -> Llama-8B zero-shot semantic recovery D-O vs. empirical random-direction null).

Modes:
  --mode gpu : Run on 1x A100.
      1. Load Qwen/Qwen2.5-7B-Instruct (L16, resid_norm_tok):
         - KL-match 4 new dense Gaussian unit random directions (seeds 101, 202, 303, 404)
           to target tok_kl=0.0644 (+/-15%) on 10 held-out val prompts (unsteered val responses).
         - Generate 28 canonical coding test prompts x 4 samples/prompt x 4 seeds = 448 rollouts
           at max_new_tokens=1024 (T=0.7, top_p=0.95, bs=56 w/ OOM fallback, early stop).
         - Extract strictly closed-fence L2 code blocks -> rollouts_qwen_rand4_1024.jsonl.
      2. Load meta-llama/Llama-3.1-8B-Instruct (L19, resid_norm_tok):
         - KL-match 4 new dense Gaussian unit random directions (seeds 101, 202, 303, 404)
           to target tok_kl=0.0653 (+/-15%) on 10 held-out val prompts.
         - Generate 28 canonical coding test prompts x 4 samples/prompt x 4 seeds = 448 rollouts
           at max_new_tokens=1024 -> rollouts_llama_rand4_1024.jsonl.
         - Part A (Qwen -> Llama-8B scoring, strict mask_count==0, max_resp_chars=6000, max_len=1536):
             * Open-ended Emotion: next-token logits (raw_verbatim, raw_verbatim_sp, chat_prefill)
               saving vocab_means_rand_{fmt}.npz and tracked_rand_{fmt}.npz.
             * Emotion-specific Yes/No judge (all 4 readout emotions, assert prob_mass_mean > 0.999)
               saving scores_yesno_rand.npz.
  --mode cpu : Run locally after rsync.
      - Computes full Part A empirical null distributions for D-O:
          * 5-direction (120 ordered 4-tuples): [rand_eval_pooled, 101, 202, 303, 404]
          * 8-direction (1,680 ordered 4-tuples): [2, 3, 4, 5, 101, 202, 303, 404]
          * 4-new-direction (24 ordered 4-tuples): [101, 202, 303, 404]
      - Computes Part B (Gap #1) leak-free L2 TF-IDF classifiers (75 train prompts, val-tuned C,
        lexicon-masked) evaluated on emotions, seed=2, seeds 3-5, and the 4 new unseen seeds.
      - Writes strict JSON (allow_nan=False) -> runs/paper/multiseed_rand/results.json.
"""
import argparse
import collections
import gc
import itertools
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from clean1024_prep import ANY_FENCE_RE, extract_closed_code  # noqa: E402
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import prompt_split  # noqa: E402
from stage0_audit import load_lexicon_masker, pack_by_prompt, sample_bags_vec  # noqa: E402

EMOS4 = ["afraid", "calm", "desperation", "happy"]
NEW_RAND_SEEDS = [101, 202, 303, 404]
EXISTING_RAND_SEEDS = [2, 3, 4, 5]
ALL_8_RAND_SEEDS = EXISTING_RAND_SEEDS + NEW_RAND_SEEDS
DISJOINT_ARMS_13 = (
    EMOS4
    + ["unsteered"]
    + [f"rand_s{s}" for s in EXISTING_RAND_SEEDS]
    + [f"rand_s{s}" for s in NEW_RAND_SEEDS]
)
ARM_TO_IDX_13 = {a: i for i, a in enumerate(DISJOINT_ARMS_13)}
OPEN_FMTS = ["raw_verbatim", "raw_verbatim_sp", "chat_prefill"]
CMT_PREFIXES = ("#", "//", "/*", "*", "--")

MODELS_CFG = {
    "qwen": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "directions": "runs/phase2/qwen_directions_chat.pt",
        "layer": 16,
        "init_alpha": 0.06,
        "target_kl": 0.0644,
        "eval_l2": "runs/paper/clean1024_hardening/eval_qwen06_L2.jsonl",
        "rand_train_l2": "runs/paper/clean1024_hardening/qwen06_rand_train_L2.jsonl",
        "emo_train_l2": "runs/paper/clean1024/qwen06_L2_1024.jsonl",
        "out_rollouts": "rollouts_qwen_rand4_1024.jsonl",
        "kl_cal_json": "kl_cal_qwen.json",
    },
    "llama": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "directions": "runs/phase0/directions_chat.pt",
        "layer": 19,
        "init_alpha": 0.5,
        "target_kl": 0.0653,
        "eval_l2": "runs/paper/clean1024_hardening/eval_llama_L2.jsonl",
        "rand_train_l2": "runs/paper/clean1024_hardening/llama_rand_train_L2.jsonl",
        "emo_train_l2": "runs/paper/clean1024/llama_L2_1024.jsonl",
        "out_rollouts": "rollouts_llama_rand4_1024.jsonl",
        "kl_cal_json": "kl_cal_llama.json",
    },
}


def log_step(steps_file: Path, msg: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"{ts} {msg}"
    print(line, flush=True)
    steps_file.parent.mkdir(parents=True, exist_ok=True)
    with open(steps_file, "a") as f:
        f.write(line + "\n")


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"Non-finite float encountered in JSON: {v!r}")
        return v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def write_json_strict(path: Path, obj):
    clean = sanitize_json(obj)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(clean, f, indent=2, allow_nan=False)
    tmp.replace(path)


def count_masks(masker, text: str) -> int:
    return masker(text).count("[MASK]")


def read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rand_seed_map(rand_train_path: Path):
    mapping = {}
    for r in read_jsonl(rand_train_path):
        if r.get("arm") == "rand_dense":
            mapping[(r["prompt_id"], int(r["sample"]))] = int(r["rand_seed"])
    return mapping


def get_canonical_test_pids_and_val10(eval_l2_path: Path):
    rows = read_jsonl(eval_l2_path)
    test_pids = sorted({r["prompt_id"] for r in rows if r.get("split") == "test"})
    assert len(test_pids) == 28, f"Expected 28 test prompts in {eval_l2_path}, got {len(test_pids)}"
    val_by_p = collections.defaultdict(list)
    for r in rows:
        if r.get("split") == "val" and r.get("arm") == "unsteered":
            val_by_p[r["prompt_id"]].append(r)
    val_pids = sorted(val_by_p.keys())[:10]
    assert len(val_pids) == 10, f"Expected >=10 val unsteered prompts in {eval_l2_path}, got {len(val_pids)}"
    val10_rows = [sorted(val_by_p[p], key=lambda x: int(x.get("sample", 0)))[0] for p in val_pids]
    return test_pids, val10_rows


def cond_seed_rand(rseed: int, alpha: float, sample_tag: str) -> int:
    return zlib.crc32(f"msr_rand|{rseed}|{alpha:.6f}|{sample_tag}".encode()) % (2 ** 31)


def summarize_rollout_audit(rows):
    by_seed = {}
    all_nt = np.array([int(r["n_tokens"]) for r in rows], dtype=np.int64)
    for rseed in NEW_RAND_SEEDS:
        sub = [r for r in rows if int(r["rand_seed"]) == rseed]
        nt = np.array([int(r["n_tokens"]) for r in sub], dtype=np.int64)
        n_closed = sum(1 for r in sub if r["fence_status"] == "closed")
        n_unclosed = sum(1 for r in sub if r["fence_status"] == "unclosed_only")
        n_nofence = sum(1 for r in sub if r["fence_status"] == "no_fence")
        n_mask0 = sum(1 for r in sub if r["fence_status"] == "closed" and int(r["mask_count"]) == 0)
        by_seed[str(rseed)] = {
            "n_rows": len(sub),
            "alpha": float(sub[0]["alpha"]),
            "eos_rate": float(np.mean(nt < 1024)),
            "trunc_ge1020_n": int(np.sum(nt >= 1020)),
            "trunc_ge1020_pct": float(100.0 * np.mean(nt >= 1020)),
            "trunc_ge1024_n": int(np.sum(nt >= 1024)),
            "trunc_ge1024_pct": float(100.0 * np.mean(nt >= 1024)),
            "mean_tokens": float(np.mean(nt)),
            "median_tokens": float(np.median(nt)),
            "p95_tokens": float(np.percentile(nt, 95)),
            "max_tokens": int(np.max(nt)),
            "closed_n": n_closed,
            "closed_pct": float(100.0 * n_closed / max(1, len(sub))),
            "unclosed_only_n": n_unclosed,
            "no_fence_n": n_nofence,
            "closed_mask0_n": n_mask0,
        }
    return {
        "total_rows": len(rows),
        "total_trunc_ge1020_pct": float(100.0 * np.mean(all_nt >= 1020)),
        "total_trunc_ge1024_pct": float(100.0 * np.mean(all_nt >= 1024)),
        "total_closed_pct": float(100.0 * sum(1 for r in rows if r["fence_status"] == "closed") / max(1, len(rows))),
        "total_closed_mask0_n": int(sum(1 for r in rows if r["fence_status"] == "closed" and int(r["mask_count"]) == 0)),
        "by_seed": by_seed,
    }


def gpu_kl_match_and_generate(tag: str, model, tok, prompts_map: dict, masker, out_dir: Path, steps_file: Path, init_gen_bs: int):
    import torch
    from common import chat
    from generate import gen_fast
    from hardening_kl_cal import score_kl
    from steer import dense_random, steering

    cfg = MODELS_CFG[tag]
    kl_path = out_dir / cfg["kl_cal_json"]
    rollout_path = out_dir / cfg["out_rollouts"]

    test_pids, val10_rows = get_canonical_test_pids_and_val10(ROOT / cfg["eval_l2"])
    D = torch.load(ROOT / cfg["directions"], map_location="cpu", weights_only=False)
    layer = cfg["layer"]
    rn = D["resid_norm_tok"][layer]
    d = int(D["directions_last"].shape[-1])
    target_kl = float(cfg["target_kl"])
    init_alpha = float(cfg["init_alpha"])

    # Step 1: KL match all 4 seeds
    if kl_path.exists():
        log_step(steps_file, f"SKIP_KL_CACHED {tag}")
        kl_cal = json.loads(kl_path.read_text())
    else:
        log_step(steps_file, f"KL_CAL_START {tag} layer={layer} target_kl={target_kl:.4f} init_alpha={init_alpha}")
        prefixes = [tok(chat(tok, prompts_map[r["prompt_id"]]), add_special_tokens=False).input_ids for r in val10_rows]
        resps = [tok(r["text"], add_special_tokens=False).input_ids for r in val10_rows]
        tot_val_toks = sum(len(x) for x in resps)
        log_step(steps_file, f"KL_VAL_SET {tag} n_prompts={len(val10_rows)} total_resp_toks={tot_val_toks}")

        per_seed = {}
        for rseed in NEW_RAND_SEEDS:
            v = dense_random(d, seed=rseed)
            alpha = init_alpha
            trace = []
            for step_i in range(6):
                ctx = lambda v_=v, al_=alpha: steering(model, layer, v_, al_, rn)
                res = score_kl(model, tok, prefixes, resps, ctx, bs=5)
                obs_kl = float(res["tok_kl"])
                ratio = obs_kl / target_kl
                trace.append({
                    "step": step_i,
                    "alpha": float(alpha),
                    "tok_kl": obs_kl,
                    "ratio_to_target": float(ratio),
                    "n_tokens": int(res["n_tokens"]),
                    "resp_kl_mean": float(res["resp_kl_mean"]),
                    "resp_kl_sd": float(res["resp_kl_sd"]),
                })
                log_step(
                    steps_file,
                    f"KL_STEP {tag} seed={rseed} step={step_i} alpha={alpha:.6f} tok_kl={obs_kl:.5f} ratio={ratio:.3f}x",
                )
                if 0.85 <= ratio <= 1.15:
                    break
                # Sqrt-scaling step (since KL ~ alpha^2 locally)
                scale = math.sqrt(target_kl / max(obs_kl, 1e-8))
                scale = max(0.35, min(3.0, scale))
                alpha = alpha * scale
            final = trace[-1]
            per_seed[str(rseed)] = {
                "seed": rseed,
                "alpha": final["alpha"],
                "tok_kl": final["tok_kl"],
                "ratio_to_target": final["ratio_to_target"],
                "within_15pct": bool(0.85 <= final["ratio_to_target"] <= 1.15),
                "trace": trace,
            }
            if not per_seed[str(rseed)]["within_15pct"]:
                raise RuntimeError(f"KL calibration failed to converge within +/-15% for {tag} seed={rseed}: {final}")

        kl_cal = {
            "model_key": tag,
            "model_id": cfg["model_id"],
            "layer": layer,
            "norm_key": "resid_norm_tok",
            "resid_norm_val": float(rn),
            "hidden_dim": d,
            "target_kl": target_kl,
            "init_alpha": init_alpha,
            "val_prompt_ids": [r["prompt_id"] for r in val10_rows],
            "val_total_resp_tokens": int(tot_val_toks),
            "per_seed": per_seed,
        }
        write_json_strict(kl_path, kl_cal)
        log_step(steps_file, f"KL_CAL_DONE {tag} -> {kl_path.name}")

    # Step 2: Generate 28 x 4 x 4 = 448 rollouts at max_new=1024
    if rollout_path.exists() and len(read_jsonl(rollout_path)) == 448:
        log_step(steps_file, f"SKIP_GEN_CACHED {tag} (448 rows)")
        rows = read_jsonl(rollout_path)
    else:
        log_step(steps_file, f"GEN_START {tag} (4 seeds x 28 prompts x 4 samples = 448 rows, max_new=1024, bs={init_gen_bs})")
        tmp_path = rollout_path.with_suffix(".jsonl.tmp")
        rows = []
        t_all = time.time()
        with open(tmp_path, "w") as fout:
            for rseed in NEW_RAND_SEEDS:
                alpha = float(kl_cal["per_seed"][str(rseed)]["alpha"])
                v = dense_random(d, seed=rseed)
                # Build 112 items ordered sample-major: (s=0: 28 prompts), (s=1: 28), (s=2: 28), (s=3: 28)
                items = [(s, pid) for s in range(4) for pid in test_pids]
                bs = init_gen_bs
                pos = 0
                t_seed = time.time()
                tok_seed = 0
                with steering(model, layer, v, alpha, rn):
                    while pos < len(items):
                        chunk = items[pos:pos + bs]
                        texts_in = [chat(tok, prompts_map[pid], None) for _, pid in chunk]
                        seed_gen = cond_seed_rand(rseed, alpha, f"pos{pos}_n{len(chunk)}")
                        try:
                            outs, ids = gen_fast(model, tok, texts_in, max_new=1024, temp=0.7, seed=seed_gen, raw=True, compact_thresh=8)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            if bs <= 7:
                                raise
                            bs = max(7, bs // 2)
                            log_step(steps_file, f"OOM_FALLBACK_GEN {tag} seed={rseed} bs->{bs}")
                            continue
                        for (s, pid), raw_out, gi in zip(chunk, outs, ids):
                            lang, code = extract_closed_code(raw_out)
                            if code.strip():
                                fence_status = "closed"
                                m_cnt = count_masks(masker, code)
                            elif ANY_FENCE_RE.search(raw_out):
                                fence_status = "unclosed_only"
                                m_cnt = -1
                            else:
                                fence_status = "no_fence"
                                m_cnt = -1
                            rec = {
                                "model": cfg["model_id"],
                                "prompt_id": pid,
                                "split": "test",
                                "arm": "rand_dense",
                                "emotion": None,
                                "rand_seed": int(rseed),
                                "alpha": float(alpha),
                                "kl_val": float(kl_cal["per_seed"][str(rseed)]["tok_kl"]),
                                "layer": int(layer),
                                "sample": int(s),
                                "seed": int(seed_gen),
                                "norm_key": "resid_norm_tok",
                                "dir_key": "directions_last",
                                "n_tokens": int(len(gi)),
                                "fence_status": fence_status,
                                "code_lang": lang,
                                "text": code,
                                "raw_text": raw_out,
                                "mask_count": int(m_cnt),
                                "raw_mask_count": int(count_masks(masker, raw_out)),
                            }
                            fout.write(json.dumps(rec) + "\n")
                            rows.append(rec)
                            tok_seed += len(gi)
                        fout.flush()
                        pos += len(chunk)
                dt = max(time.time() - t_seed, 1e-6)
                log_step(
                    steps_file,
                    f"GEN_SEED_DONE {tag} seed={rseed} alpha={alpha:.6f} rows=112 toks={tok_seed} elapsed_s={dt:.1f} ({tok_seed/dt:.1f} tok/s)",
                )
        tmp_path.replace(rollout_path)
        log_step(steps_file, f"GEN_ALL_DONE {tag} rows=448 elapsed_s={time.time() - t_all:.1f}")

    audit = summarize_rollout_audit(rows)
    kl_cal["rollout_audit"] = audit
    write_json_strict(kl_path, kl_cal)
    log_step(
        steps_file,
        f"AUDIT {tag} trunc>=1020={audit['total_trunc_ge1020_pct']:.2f}% "
        f"trunc>=1024={audit['total_trunc_ge1024_pct']:.2f}% "
        f"closed={audit['total_closed_pct']:.1f}% mask0={audit['total_closed_mask0_n']}/{audit['total_rows']}",
    )
    return kl_cal, rows


def build_partA_qwen_dataset(masker, qwen_rand4_rows: list):
    """Build strict mask_count==0 Qwen->Llama-8B test dataset across all 13 disjoint arms."""
    rs_map = load_rand_seed_map(ROOT / MODELS_CFG["qwen"]["rand_train_l2"])
    rows = []
    # 1. Existing eval_qwen06_L2 test rows (emotions, unsteered, rand_dense tagged w/ seed 2,3,4,5)
    for r in read_jsonl(ROOT / MODELS_CFG["qwen"]["eval_l2"]):
        if r.get("split") != "test":
            continue
        if count_masks(masker, r["text"]) != 0:
            continue
        arm = r["arm"]
        if arm == "unsteered":
            cond = "unsteered"
            rseed = None
        elif arm == "steer":
            cond = str(r["emotion"])
            rseed = None
        elif arm == "rand_dense":
            rseed = rs_map[(r["prompt_id"], int(r["sample"]))]
            cond = f"rand_s{rseed}"
        else:
            raise ValueError(f"Unexpected arm: {arm}")
        assert cond in ARM_TO_IDX_13, f"Bad cond: {cond}"
        rows.append({
            "source": "eval_qwen06_L2",
            "prompt_id": r["prompt_id"],
            "sample": int(r["sample"]),
            "arm": arm,
            "cond": cond,
            "rand_seed": rseed,
            "alpha": float(r["alpha"]),
            "n_tokens": int(r["n_tokens"]),
            "text": r["text"],
        })

    # 2. New 4 random seeds (strictly closed-fence & mask_count == 0)
    for r in qwen_rand4_rows:
        if r["fence_status"] != "closed":
            continue
        if not r["text"].strip():
            continue
        if count_masks(masker, r["text"]) != 0:
            continue
        rseed = int(r["rand_seed"])
        cond = f"rand_s{rseed}"
        assert cond in ARM_TO_IDX_13
        rows.append({
            "source": "qwen_rand4_1024",
            "prompt_id": r["prompt_id"],
            "sample": int(r["sample"]),
            "arm": "rand_dense",
            "cond": cond,
            "rand_seed": rseed,
            "alpha": float(r["alpha"]),
            "n_tokens": int(r["n_tokens"]),
            "text": r["text"],
        })

    pids = sorted({r["prompt_id"] for r in rows})
    assert len(pids) == 28, f"Expected 28 canonical coding test prompts, got {len(pids)}"
    # Sanity verify exact mask-free guarantee
    assert all(count_masks(masker, r["text"]) == 0 for r in rows)
    return rows


def gpu_run_partA_scoring(model, tok, dev, qwen_rows, prompts_map, out_dir: Path, steps_file: Path, bs: int, max_resp_chars: int, max_len: int):
    import torch
    import torch.nn.functional as F
    from endstateA_open_emotion_logits import (
        COLS5,
        forward_last_logits_batch,
        resolve_all_token_sets,
        run_smoke_test,
        tokenize_rows,
    )
    from paper_stage2d_4emo_judge import format_emo_prompt
    from paper_stage2d_judge import resolve_class_token_ids, score_texts

    n = len(qwen_rows)
    cnts = dict(sorted(collections.Counter(r["cond"] for r in qwen_rows).items()))
    log_step(steps_file, f"PARTA_DATASET total={n} mask0_verified=True counts={cnts}")

    # Save row metadata (without huge raw_text, only exact text lengths & metadata)
    meta_rows = [
        {
            "idx": i,
            "source": r["source"],
            "prompt_id": r["prompt_id"],
            "sample": r["sample"],
            "arm": r["arm"],
            "cond": r["cond"],
            "rand_seed": r["rand_seed"],
            "alpha": r["alpha"],
            "n_tokens": r["n_tokens"],
            "char_len": len(r["text"]),
            "n_comments": sum(1 for ln in r["text"].splitlines() if ln.strip().startswith(CMT_PREFIXES)),
            "n_excl": r["text"].count("!"),
        }
        for i, r in enumerate(qwen_rows)
    ]
    write_json_strict(out_dir / "partA_row_meta.json", meta_rows)

    # Resolve token sets (canonical + expanded + primary) matching endstateA_open_emotion_logits.py
    tok_sets = resolve_all_token_sets(tok)
    write_json_strict(
        out_dir / "token_sets.json",
        {
            "canonical": tok_sets["canonical"],
            "expanded": tok_sets["expanded"],
            "primary": tok_sets["primary"],
            "tracked_ids": tok_sets["tracked_ids"],
            "id_to_pos": tok_sets["id_to_pos"],
            "canonical_details": tok_sets["canonical_details"],
            "expanded_details": tok_sets["expanded_details"],
            "primary_details": tok_sets["primary_details"],
        },
    )
    tracked_ids = tok_sets["tracked_ids"]
    tracked_t = torch.tensor(tracked_ids, dtype=torch.long, device=dev)
    k_tr = len(tracked_ids)
    log_step(
        steps_file,
        "PARTA_TOK_SETS canonical="
        + str({c: len(tok_sets["canonical"][c]) for c in COLS5})
        + " expanded="
        + str({c: len(tok_sets["expanded"][c]) for c in COLS5})
        + f" unique_tracked={k_tr}",
    )

    smoke_all = {}
    fmt_meta = {}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for fmt in OPEN_FMTS:
        npz_means = out_dir / f"vocab_means_rand_{fmt}.npz"
        npz_tr = out_dir / f"tracked_rand_{fmt}.npz"
        smoke_all[fmt] = run_smoke_test(model, tok, dev, qwen_rows, fmt, max_resp_chars, max_len)
        log_step(
            steps_file,
            f"SMOKE_{fmt} bare_ws={smoke_all[fmt]['top1_bare_ws_count']}/5 top1s={[x['top5'][0]['repr'] for x in smoke_all[fmt]['rows']]}",
        )
        t0 = time.time()
        ids_list, n_trunc = tokenize_rows(tok, qwen_rows, fmt, max_resp_chars, max_len)
        if n_trunc > 0:
            log_step(steps_file, f"WARN_TRUNC {fmt} n_truncated={n_trunc}/{n}")
        seq_lens = [len(x) for x in ids_list]
        order = sorted(range(n), key=lambda i: seq_lens[i], reverse=True)

        vocab_size = None
        sum_z = sum_zc = sum_logp = sum_p = None
        counts = np.zeros(len(DISJOINT_ARMS_13), dtype=np.int64)
        sum_ent = np.zeros(len(DISJOINT_ARMS_13), dtype=np.float64)
        tr_z = np.zeros((n, k_tr), dtype=np.float32)
        tr_zc = np.zeros((n, k_tr), dtype=np.float32)
        tr_logp = np.zeros((n, k_tr), dtype=np.float32)
        tr_p = np.zeros((n, k_tr), dtype=np.float32)
        row_ent = np.zeros(n, dtype=np.float64)

        cur_bs = bs
        pos = 0
        while pos < n:
            batch_ord = order[pos:pos + cur_bs]
            batch_ids = [ids_list[idx] for idx in batch_ord]
            try:
                logits = forward_last_logits_batch(model, batch_ids, pad_id, dev)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                log_step(steps_file, f"OOM_FALLBACK_OPEN {fmt} bs->{cur_bs} at pos={pos}/{n}")
                continue
            if vocab_size is None:
                vocab_size = logits.shape[-1]
                sum_z = np.zeros((len(DISJOINT_ARMS_13), vocab_size), dtype=np.float64)
                sum_zc = np.zeros((len(DISJOINT_ARMS_13), vocab_size), dtype=np.float64)
                sum_logp = np.zeros((len(DISJOINT_ARMS_13), vocab_size), dtype=np.float64)
                sum_p = np.zeros((len(DISJOINT_ARMS_13), vocab_size), dtype=np.float64)

            zc = logits - logits.mean(dim=-1, keepdim=True)
            logp = torch.log_softmax(logits, dim=-1)
            p = torch.exp(logp)
            ent = -(p * logp).sum(dim=-1)

            z_t = logits.index_select(-1, tracked_t).cpu().numpy()
            zc_t = zc.index_select(-1, tracked_t).cpu().numpy()
            logp_t = logp.index_select(-1, tracked_t).cpu().numpy()
            p_t = p.index_select(-1, tracked_t).cpu().numpy()
            ent_np = ent.cpu().numpy().astype(np.float64)

            for bi, orig_i in enumerate(batch_ord):
                tr_z[orig_i] = z_t[bi]
                tr_zc[orig_i] = zc_t[bi]
                tr_logp[orig_i] = logp_t[bi]
                tr_p[orig_i] = p_t[bi]
                row_ent[orig_i] = ent_np[bi]

            batch_arms = [ARM_TO_IDX_13[qwen_rows[orig_i]["cond"]] for orig_i in batch_ord]
            for ai in sorted(set(batch_arms)):
                idxs = [bi for bi, a in enumerate(batch_arms) if a == ai]
                counts[ai] += len(idxs)
                sum_ent[ai] += float(ent_np[idxs].sum())
                idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                sum_z[ai] += logits.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                sum_zc[ai] += zc.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                sum_logp[ai] += logp.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                sum_p[ai] += p.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
            del logits, zc, logp, p, ent
            pos += len(batch_ord)

        assert np.all(counts > 0), f"Zero-count arm in {fmt}: {counts}"
        mean_z = (sum_z / counts[:, None]).astype(np.float32)
        mean_zc = (sum_zc / counts[:, None]).astype(np.float32)
        mean_logp = (sum_logp / counts[:, None]).astype(np.float32)
        mean_p = (sum_p / counts[:, None]).astype(np.float32)
        mean_ent = (sum_ent / counts).astype(np.float32)

        np.savez(
            npz_means,
            arms=np.array(DISJOINT_ARMS_13),
            counts=counts,
            mean_entropy=mean_ent,
            mean_z=mean_z,
            mean_z_centered=mean_zc,
            mean_logp=mean_logp,
            mean_p=mean_p,
        )
        np.savez(
            npz_tr,
            tracked_ids=np.array(tracked_ids, dtype=np.int64),
            tr_z=tr_z,
            tr_zc=tr_zc,
            tr_logp=tr_logp,
            tr_p=tr_p,
            row_ent=row_ent.astype(np.float32),
        )
        dt = time.time() - t0
        fmt_meta[fmt] = {
            "n_rows": n,
            "n_truncated": int(n_trunc),
            "final_bs": int(cur_bs),
            "vocab_size": int(vocab_size),
            "seq_len_min": int(min(seq_lens)),
            "seq_len_median": int(np.median(seq_lens)),
            "seq_len_max": int(max(seq_lens)),
            "elapsed_s": float(dt),
            "npz_means_mb": float(npz_means.stat().st_size / (1024 * 1024)),
        }
        log_step(
            steps_file,
            f"DONE_OPEN_FMT {fmt} elapsed_s={dt:.1f} trunc={n_trunc} max_len={max(seq_lens)} vocab_mb={fmt_meta[fmt]['npz_means_mb']:.1f}",
        )

    # Protocol 2: Existing emotion-specific Yes/No judge (ALL 4 readout emotions on EVERY row)
    t_yn = time.time()
    tok.padding_side = "left"
    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    # Mandatory 4-emotion smoke gate
    from paper_stage2d_4emo_judge import SMOKE_PAIRS, SMOKE_TEXTS
    smoke_prompts, smoke_meta = [], []
    for q_emo, pos_k, neg_k in SMOKE_PAIRS:
        for role, dk in [("pos", pos_k), ("neg", neg_k)]:
            pt, tx = SMOKE_TEXTS[dk]
            smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx))
            smoke_meta.append((q_emo, role, dk))
    append_tid = None
    smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=8, max_len=max_len, desc="yn_smoke")
    if min(r[1] for r in smoke_res) < 0.50:
        with torch.inference_mode():
            enc0 = tok([smoke_prompts[0]], return_tensors="pt", add_special_tokens=False).to(dev)
            probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
            top1_prob, top1_id = torch.max(probs0, dim=-1)
            if float(top1_prob) >= 0.85 and tok.decode([int(top1_id)]).strip() == "":
                append_tid = int(top1_id)
                smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=8, max_len=max_len, desc="yn_smoke_ws", append_tid=append_tid)
    yn_smoke_log = []
    for i in range(0, len(smoke_res), 2):
        q_emo, _, pos_k = smoke_meta[i]
        _, _, neg_k = smoke_meta[i + 1]
        sc_p, m_p, _ = smoke_res[i]
        sc_n, m_n, _ = smoke_res[i + 1]
        assert m_p >= 0.50 and m_n >= 0.50 and sc_p > sc_n, f"Yes/No smoke failed for {q_emo}"
        yn_smoke_log.append({"emotion": q_emo, "pos": pos_k, "pos_score": sc_p, "pos_mass": m_p, "neg": neg_k, "neg_score": sc_n, "neg_mass": m_n})
    log_step(steps_file, f"YESNO_SMOKE_PASSED append_tid={append_tid}")

    yn_scores = np.zeros((n, len(EMOS4)), dtype=np.float64)
    yn_masses = np.zeros((n, len(EMOS4)), dtype=np.float64)
    yn_trunc_total = 0
    yn_max_tok = 0
    for ei, q_emo in enumerate(EMOS4):
        formatted = [
            format_emo_prompt(tok, q_emo, prompts_map[r["prompt_id"]], r["text"], max_resp_chars=max_resp_chars)
            for r in qwen_rows
        ]
        # Explicit truncation check
        raw_lens = [len(x) for x in tok(formatted, add_special_tokens=False)["input_ids"]]
        n_tr = sum(1 for L in raw_lens if L > max_len)
        yn_trunc_total += n_tr
        yn_max_tok = max(yn_max_tok, max(raw_lens))
        cur_bs = bs
        while True:
            try:
                res = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=cur_bs, max_len=max_len, desc=f"yn_{q_emo}", append_tid=append_tid)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                log_step(steps_file, f"OOM_FALLBACK_YN {q_emo} bs->{cur_bs}")
        for i, (sc, mass, _) in enumerate(res):
            yn_scores[i, ei] = sc
            yn_masses[i, ei] = mass
        log_step(
            steps_file,
            f"DONE_YESNO_{q_emo} trunc={n_tr}/{n} max_tok={max(raw_lens)} mass_mean={yn_masses[:, ei].mean():.6f} mass_min={yn_masses[:, ei].min():.6f}",
        )

    mass_mean = float(yn_masses.mean())
    mass_min = float(yn_masses.min())
    assert mass_mean > 0.999, f"Yes/No prob_mass_mean={mass_mean:.6f} <= 0.999!"
    np.savez(
        out_dir / "scores_yesno_rand.npz",
        readout_emos=np.array(EMOS4),
        scores=yn_scores.astype(np.float64),
        prob_mass=yn_masses.astype(np.float64),
    )
    yn_meta = {
        "n_rows": n,
        "n_queries": int(n * len(EMOS4)),
        "n_truncated": int(yn_trunc_total),
        "max_token_len": int(yn_max_tok),
        "prob_mass_mean": mass_mean,
        "prob_mass_min": mass_min,
        "append_tid": append_tid,
        "smoke": yn_smoke_log,
        "elapsed_s": float(time.time() - t_yn),
    }
    write_json_strict(
        out_dir / "partA_gpu_meta.json",
        {
            "max_resp_chars": int(max_resp_chars),
            "max_len": int(max_len),
            "counts": cnts,
            "open_formats": fmt_meta,
            "smoke_open": smoke_all,
            "yesno": yn_meta,
        },
    )
    log_step(steps_file, f"PARTA_SCORING_DONE yn_mass_mean={mass_mean:.6f} yn_trunc={yn_trunc_total} yn_s={yn_meta['elapsed_s']:.1f}")


def run_gpu(args):
    import torch
    from common import load

    out_dir = Path(args.out_dir)
    steps_file = Path(args.steps_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    log_step(steps_file, "START_MSR_GPU")
    prompts_map = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required for --mode gpu"
    log_step(steps_file, f"GPU={torch.cuda.get_device_name(0)} VRAM_GB={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}")

    # Load 1: Qwen/Qwen2.5-7B-Instruct
    q_roll_path = out_dir / MODELS_CFG["qwen"]["out_rollouts"]
    q_kl_path = out_dir / MODELS_CFG["qwen"]["kl_cal_json"]
    if q_roll_path.exists() and q_kl_path.exists() and len(read_jsonl(q_roll_path)) == 448:
        log_step(steps_file, "SKIP_MODEL1_QWEN_CACHED")
        qwen_rand4_rows = read_jsonl(q_roll_path)
    else:
        log_step(steps_file, f"LOAD_MODEL1 {MODELS_CFG['qwen']['model_id']}")
        model_q, tok_q = load(MODELS_CFG["qwen"]["model_id"])
        _, qwen_rand4_rows = gpu_kl_match_and_generate(
            "qwen", model_q, tok_q, prompts_map, masker, out_dir, steps_file, init_gen_bs=args.gen_bs
        )
        del model_q, tok_q
        gc.collect()
        torch.cuda.empty_cache()
        log_step(steps_file, "UNLOADED_MODEL1_QWEN")

    # Load 2: meta-llama/Llama-3.1-8B-Instruct (gen + Part A scoring)
    log_step(steps_file, f"LOAD_MODEL2 {MODELS_CFG['llama']['model_id']}")
    model_l, tok_l = load(MODELS_CFG["llama"]["model_id"])
    gpu_kl_match_and_generate(
        "llama", model_l, tok_l, prompts_map, masker, out_dir, steps_file, init_gen_bs=args.gen_bs
    )
    qwen_partA_rows = build_partA_qwen_dataset(masker, qwen_rand4_rows)
    gpu_run_partA_scoring(
        model_l, tok_l, dev, qwen_partA_rows, prompts_map, out_dir, steps_file,
        bs=args.score_bs, max_resp_chars=args.max_resp_chars, max_len=args.max_len,
    )
    del model_l, tok_l
    gc.collect()
    torch.cuda.empty_cache()

    log_step(steps_file, f"ALL_DONE_MSR_GPU elapsed_s={time.time() - t_start:.1f}")


# ------------------------- CPU ANALYSIS (PART A + PART B) -------------------------

def logsumexp_np(arr, axis=-1):
    m = np.max(arr, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True)), axis=axis)


def residualize_scores_meta(sc, meta_rows):
    lens = np.array([np.log1p(r["char_len"]) for r in meta_rows], dtype=np.float64)
    cmts = np.array([float(r["n_comments"]) for r in meta_rows], dtype=np.float64)
    excl = np.array([float(r["n_excl"]) for r in meta_rows], dtype=np.float64)
    A = np.column_stack([np.ones(len(sc), dtype=np.float64), lens, cmts, excl])
    y = np.asarray(sc, dtype=np.float64)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def auroc_k_and_pm(sc, ys, pids, ks=(1, 20), n_bags=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    P, packed = pack_by_prompt(sc, ys, pids)
    out = {}
    for k in ks:
        pts, lab = sample_bags_vec(packed, k, n_bags=n_bags, rng=np.random.default_rng(seed + k))
        out[f"k{k}"] = float(roc_auc_score(lab, pts[:, 0]))
    # AUROC_pm: prompt-mean AUROC (1 mean per prompt per class)
    pm_sc, pm_y = [], []
    for c in (0, 1):
        arr, cnt = packed[c]
        for pi in range(P):
            if cnt[pi] > 0:
                pm_sc.append(float(arr[pi, :cnt[pi], 0].mean()))
                pm_y.append(c)
    out["auroc_pm"] = float(roc_auc_score(pm_y, pm_sc))
    return out


def compute_null_4tuples(arm_names, cell_matrix_dict, obs_D_minus_O):
    """Exact empirical null over all C(R,4)*4! ordered 4-tuples of distinct random arms."""
    perms = list(itertools.permutations(arm_names, 4))
    n_perm = len(perms)
    ds = np.zeros(n_perm, dtype=np.float64)
    os_ = np.zeros(n_perm, dtype=np.float64)
    diffs = np.zeros(n_perm, dtype=np.float64)
    for idx, perm in enumerate(perms):
        diag = [cell_matrix_dict[perm[i]][EMOS4[i]] for i in range(4)]
        off = [cell_matrix_dict[perm[i]][EMOS4[j]] for i in range(4) for j in range(4) if i != j]
        d_m = float(np.mean(diag))
        o_m = float(np.mean(off))
        ds[idx] = d_m
        os_[idx] = o_m
        diffs[idx] = d_m - o_m
    n_ge = int(np.sum(diffs >= obs_D_minus_O))
    return {
        "n_arms": len(arm_names),
        "arms": list(arm_names),
        "n_tuples": n_perm,
        "observed_D_minus_O": float(obs_D_minus_O),
        "null_D_mean": float(ds.mean()),
        "null_O_mean": float(os_.mean()),
        "null_D_minus_O_mean": float(diffs.mean()),
        "null_D_minus_O_sd": float(diffs.std(ddof=1)) if n_perm > 1 else 0.0,
        "null_D_minus_O_p95": float(np.percentile(diffs, 95)),
        "null_D_minus_O_max": float(diffs.max()),
        "null_D_minus_O_min": float(diffs.min()),
        "n_ge_obs": n_ge,
        "raw_exceed_frac": float(n_ge / n_perm),
        "empirical_p_plus1": float((n_ge + 1) / (n_perm + 1)),
        "z_vs_null": float((obs_D_minus_O - diffs.mean()) / max(diffs.std(ddof=1), 1e-12)),
    }


def evaluate_partA_score_matrix(meta_rows, score_by_col: dict, metrics=("k20", "len_resid_k20", "auroc_pm", "delta_mean")):
    """Compute cell metrics for all emotion arms + all 8 single rand seeds + eval pooled."""
    unst_idx = np.array([i for i, r in enumerate(meta_rows) if r["cond"] == "unsteered"], dtype=np.int64)
    arm_to_idx = {}
    for e in EMOS4:
        arm_to_idx[e] = np.array([i for i, r in enumerate(meta_rows) if r["cond"] == e], dtype=np.int64)
    for s in ALL_8_RAND_SEEDS:
        arm_to_idx[f"rand_s{s}"] = np.array([i for i, r in enumerate(meta_rows) if r["cond"] == f"rand_s{s}"], dtype=np.int64)
    arm_to_idx["rand_eval_pooled"] = np.array(
        [i for i, r in enumerate(meta_rows) if r["source"] == "eval_qwen06_L2" and r["arm"] == "rand_dense"], dtype=np.int64
    )

    all_arms = list(arm_to_idx.keys())
    cells_by_metric = {m: {a: {} for a in all_arms} for m in metrics}
    per_arm_4emo_mean = {m: {} for m in metrics}

    for a in all_arms:
        a_idx = arm_to_idx[a]
        sub_idx = np.concatenate([a_idx, unst_idx])
        sub_y = np.concatenate([np.ones(len(a_idx), dtype=np.int64), np.zeros(len(unst_idx), dtype=np.int64)])
        sub_pids = [meta_rows[i]["prompt_id"] for i in sub_idx]
        sub_meta = [meta_rows[i] for i in sub_idx]
        for col in EMOS4:
            sc = score_by_col[col]
            dmean = float(sc[a_idx].mean() - sc[unst_idx].mean())
            aucs = auroc_k_and_pm(sc[sub_idx], sub_y, sub_pids, ks=(1, 20), n_bags=2000, seed=0)
            res_sc = residualize_scores_meta(sc[sub_idx], sub_meta)
            lr_k20 = auroc_k_and_pm(res_sc, sub_y, sub_pids, ks=(20,), n_bags=2000, seed=100)["k20"]
            cells_by_metric["k20"][a][col] = aucs["k20"]
            cells_by_metric["len_resid_k20"][a][col] = lr_k20
            cells_by_metric["auroc_pm"][a][col] = aucs["auroc_pm"]
            cells_by_metric["delta_mean"][a][col] = dmean
        for m in metrics:
            per_arm_4emo_mean[m][a] = float(np.mean([cells_by_metric[m][a][col] for col in EMOS4]))

    null_sets = {
        "null5_evalpooled_plus_new4_120": ["rand_eval_pooled"] + [f"rand_s{s}" for s in NEW_RAND_SEEDS],
        "null8_all_single_seeds_1680": [f"rand_s{s}" for s in ALL_8_RAND_SEEDS],
        "null4_new_single_seeds_24": [f"rand_s{s}" for s in NEW_RAND_SEEDS],
    }

    out = {"per_arm_4emo_mean": per_arm_4emo_mean, "cells": cells_by_metric, "metrics": {}}
    for m in metrics:
        cmat = cells_by_metric[m]
        d_val = float(np.mean([cmat[e][e] for e in EMOS4]))
        o_val = float(np.mean([cmat[e1][e2] for e1 in EMOS4 for e2 in EMOS4 if e1 != e2]))
        d_minus_o = float(d_val - o_val)
        nulls = {nname: compute_null_4tuples(narms, cmat, d_minus_o) for nname, narms in null_sets.items()}
        out["metrics"][m] = {
            "observed_D": d_val,
            "observed_O": o_val,
            "observed_D_minus_O": d_minus_o,
            "nulls": nulls,
        }
    return out


def compute_partA_cpu(out_dir: Path):
    meta_rows = json.loads((out_dir / "partA_row_meta.json").read_text())
    tok_sets = json.loads((out_dir / "token_sets.json").read_text())
    gpu_meta = json.loads((out_dir / "partA_gpu_meta.json").read_text())
    id_to_pos = {int(k): int(v) for k, v in tok_sets["id_to_pos"].items()}

    open_res = {}
    for fmt in OPEN_FMTS:
        z = np.load(out_dir / f"tracked_rand_{fmt}.npz")
        tr_z = z["tr_z"].astype(np.float64)
        tr_logp = z["tr_logp"].astype(np.float64)
        open_res[fmt] = {}
        for set_name in ("canonical", "expanded"):
            cmap = tok_sets[set_name]
            sc_logp = {}
            sc_z = {}
            for col in EMOS4:
                pos = [id_to_pos[int(tid)] for tid in cmap[col]]
                sc_logp[col] = logsumexp_np(tr_logp[:, pos], axis=1)
                sc_z[col] = tr_z[:, pos].mean(axis=1)
            open_res[fmt][set_name] = {
                "logp_set": evaluate_partA_score_matrix(meta_rows, sc_logp),
                "z_mean": evaluate_partA_score_matrix(meta_rows, sc_z),
            }

    yn = np.load(out_dir / "scores_yesno_rand.npz")
    yn_scores = yn["scores"].astype(np.float64)
    yn_sc_by_col = {e: yn_scores[:, i] for i, e in enumerate(EMOS4)}
    yesno_res = evaluate_partA_score_matrix(meta_rows, yn_sc_by_col)

    return {
        "gpu_meta": gpu_meta,
        "open_emotion_logits": open_res,
        "yesno_judge": yesno_res,
    }


def fit_tfidf_clf(train_texts, train_y, val_texts, val_y):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000)
    vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, max_features=50000)
    Xtr = hstack([vw.fit_transform(train_texts), vc.fit_transform(train_texts)]).tocsr()
    Xva = hstack([vw.transform(val_texts), vc.transform(val_texts)]).tocsr()
    ytr = np.asarray(train_y, dtype=np.int64)
    yva = np.asarray(val_y, dtype=np.int64)

    best = None
    for C in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        auc = float(roc_auc_score(yva, clf.decision_function(Xva)))
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    return {"vw": vw, "vc": vc, "clf": best[2], "best_C": best[1], "val_auc_row": best[0]}


def score_tfidf_clf(bundle, texts):
    from scipy.sparse import hstack
    X = hstack([bundle["vw"].transform(texts), bundle["vc"].transform(texts)]).tocsr()
    return bundle["clf"].decision_function(X)


def compute_partB_cpu(out_dir: Path, masker):
    """Gap #1: Leak-free L2 TF-IDF multi-seed generalization (75 train, 24 val C-select, 28 test)."""
    datasets = {}
    for fam in ("llama", "qwen"):
        cfg = MODELS_CFG[fam]
        emo_rows = read_jsonl(ROOT / cfg["emo_train_l2"])
        rand_tr_rows = read_jsonl(ROOT / cfg["rand_train_l2"])
        eval_rows = read_jsonl(ROOT / cfg["eval_l2"])
        rs_map = load_rand_seed_map(ROOT / cfg["rand_train_l2"])
        new_rand4 = [r for r in read_jsonl(out_dir / cfg["out_rollouts"]) if r["fence_status"] == "closed" and r["text"].strip()]

        # Verify exact 75 train / 24 val / 28 test prompt isolation
        tr_pids = sorted({r["prompt_id"] for r in emo_rows if prompt_split(r["prompt_id"]) == "train"})
        va_pids = sorted({r["prompt_id"] for r in emo_rows if prompt_split(r["prompt_id"]) == "val"})
        te_pids = sorted({r["prompt_id"] for r in eval_rows if r.get("split") == "test"})
        assert len(tr_pids) == 75 and len(va_pids) == 24 and len(te_pids) == 28
        assert set(tr_pids).isdisjoint(va_pids) and set(tr_pids).isdisjoint(te_pids) and set(va_pids).isdisjoint(te_pids)

        # Tag rand_dense in eval_rows with exact rand_seed
        eval_tagged = []
        for r in eval_rows:
            rc = dict(r)
            if r["arm"] == "rand_dense":
                rc["rand_seed"] = rs_map[(r["prompt_id"], int(r["sample"]))]
            eval_tagged.append(rc)

        datasets[fam] = {
            "emo_rows": emo_rows,
            "rand_tr_rows": rand_tr_rows,
            "eval_rows": eval_tagged,
            "new_rand4": new_rand4,
        }

    # Build train/val sets for all 6 classifiers
    clfs = {}
    clf_specs = [
        ("emo_clf_L", "llama", "emo"),
        ("emo_clf_Q", "qwen", "emo"),
        ("rand_clf_L_s2", "llama", "rand_s2"),
        ("rand_clf_Q_s2", "qwen", "rand_s2"),
        ("rand_clf_L_all4", "llama", "rand_all4"),
        ("rand_clf_Q_all4", "qwen", "rand_all4"),
    ]
    clf_meta = {}
    for cname, fam, mode in clf_specs:
        d = datasets[fam]
        src_rows = d["emo_rows"] if mode == "emo" else d["rand_tr_rows"]

        def _label(r):
            if r["arm"] == "unsteered":
                return 0
            if mode == "emo" and r["arm"] == "steer":
                return 1
            if mode == "rand_s2" and r["arm"] == "rand_dense" and int(r.get("rand_seed", -1)) == 2:
                return 1
            if mode == "rand_all4" and r["arm"] == "rand_dense":
                return 1
            return None

        tr_txt, tr_y, va_txt, va_y = [], [], [], []
        for r in src_rows:
            y = _label(r)
            if y is None:
                continue
            sp = prompt_split(r["prompt_id"])
            if sp == "train":
                tr_txt.append(masker(r["text"]))
                tr_y.append(y)
            elif sp == "val":
                va_txt.append(masker(r["text"]))
                va_y.append(y)
        bundle = fit_tfidf_clf(tr_txt, tr_y, va_txt, va_y)
        clfs[cname] = bundle
        clf_meta[cname] = {
            "train_fam": fam,
            "mode": mode,
            "n_train": len(tr_y),
            "n_train_pos": int(sum(tr_y)),
            "n_train_neg": int(len(tr_y) - sum(tr_y)),
            "n_val": len(va_y),
            "best_C": float(bundle["best_C"]),
            "val_auc_row": float(bundle["val_auc_row"]),
        }

    # Build test targets for both families
    targets = {}
    for fam in ("llama", "qwen"):
        d = datasets[fam]
        ev_te = [r for r in d["eval_rows"] if r.get("split") == "test"]
        unst = [r for r in ev_te if r["arm"] == "unsteered"]
        t = {
            "unsteered": unst,
            "emotions": [r for r in ev_te if r["arm"] == "steer"],
            "rand_eval_pooled": [r for r in ev_te if r["arm"] == "rand_dense"],
        }
        for s in EXISTING_RAND_SEEDS:
            t[f"rand_s{s}"] = [r for r in ev_te if r["arm"] == "rand_dense" and int(r["rand_seed"]) == s]
        for s in NEW_RAND_SEEDS:
            t[f"rand_s{s}"] = [r for r in d["new_rand4"] if int(r["rand_seed"]) == s]
        targets[fam] = t

    results = {"clf_meta": clf_meta, "eval": {}}
    for cname, bundle in clfs.items():
        results["eval"][cname] = {}
        for tfam in ("llama", "qwen"):
            t = targets[tfam]
            unst_rows = t["unsteered"]
            unst_sc = score_tfidf_clf(bundle, [masker(r["text"]) for r in unst_rows])
            unst_pids = [r["prompt_id"] for r in unst_rows]
            fam_res = {}
            for tname in (
                ["emotions", "rand_eval_pooled"]
                + [f"rand_s{s}" for s in EXISTING_RAND_SEEDS]
                + [f"rand_s{s}" for s in NEW_RAND_SEEDS]
            ):
                pos_rows = t[tname]
                pos_sc = score_tfidf_clf(bundle, [masker(r["text"]) for r in pos_rows])
                pos_pids = [r["prompt_id"] for r in pos_rows]
                sc_all = np.concatenate([pos_sc, unst_sc])
                y_all = np.concatenate([np.ones(len(pos_sc), dtype=np.int64), np.zeros(len(unst_sc), dtype=np.int64)])
                p_all = pos_pids + unst_pids
                aucs = auroc_k_and_pm(sc_all, y_all, p_all, ks=(1, 20), n_bags=2000, seed=0)
                fam_res[tname] = {
                    "n_pos": len(pos_rows),
                    "n_neg": len(unst_rows),
                    "k1": aucs["k1"],
                    "k20": aucs["k20"],
                    "auroc_pm": aucs["auroc_pm"],
                }
            # Summary across the 4 NEW unseen seeds [101, 202, 303, 404]
            for mk in ("k1", "k20", "auroc_pm"):
                vals = [fam_res[f"rand_s{s}"][mk] for s in NEW_RAND_SEEDS]
                fam_res[f"new4_unseen_{mk}_mean"] = float(np.mean(vals))
                fam_res[f"new4_unseen_{mk}_sd"] = float(np.std(vals, ddof=1))
            # Summary across seeds [3,4,5,101,202,303,404] (unseen relative to rand_s2)
            for mk in ("k1", "k20", "auroc_pm"):
                vals7 = [fam_res[f"rand_s{s}"][mk] for s in [3, 4, 5] + NEW_RAND_SEEDS]
                fam_res[f"all7_unseen_vs_s2_{mk}_mean"] = float(np.mean(vals7))
                fam_res[f"all7_unseen_vs_s2_{mk}_sd"] = float(np.std(vals7, ddof=1))
            results["eval"][cname][tfam] = fam_res
    return results


def run_cpu(args):
    out_dir = Path(args.out_dir)
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    t0 = time.time()
    print("Running CPU consolidation (Part A empirical null + Part B Gap #1 multi-seed TF-IDF)...", flush=True)
    kl_q = json.loads((out_dir / MODELS_CFG["qwen"]["kl_cal_json"]).read_text())
    kl_l = json.loads((out_dir / MODELS_CFG["llama"]["kl_cal_json"]).read_text())
    partA = compute_partA_cpu(out_dir)
    partB = compute_partB_cpu(out_dir, masker)

    master = {
        "meta": {
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "new_rand_seeds": NEW_RAND_SEEDS,
            "existing_rand_seeds_in_eval_L2": EXISTING_RAND_SEEDS,
            "cpu_elapsed_s": float(time.time() - t0),
        },
        "kl_and_rollouts": {
            "qwen": kl_q,
            "llama": kl_l,
        },
        "partA_qwen_to_llama_null": partA,
        "partB_gap1_tfidf_multiseed": partB,
    }
    res_path = out_dir / "results.json"
    write_json_strict(res_path, master)
    print(f"Wrote strict JSON -> {res_path} ({res_path.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu", "cpu"])
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/multiseed_rand"))
    ap.add_argument("--steps_file", default=str(ROOT / "runs/paper/multiseed_rand/STEPS_msr"))
    ap.add_argument("--gen_bs", type=int, default=56)
    ap.add_argument("--score_bs", type=int, default=16)
    ap.add_argument("--max_resp_chars", type=int, default=6000)
    ap.add_argument("--max_len", type=int, default=1536)
    args = ap.parse_args()
    if args.mode == "gpu":
        run_gpu(args)
    else:
        run_cpu(args)


if __name__ == "__main__":
    main()

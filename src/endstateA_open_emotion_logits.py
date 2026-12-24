#!/usr/bin/env python3
"""Open-Ended Non-Leading Emotion Logits Probe on L2 coding-only test rollouts.

Inspects the ENTIRE next-token logit distribution z in R^V (no generation) across
all 6 (source -> judge) pairs and both prompt formats (`raw_verbatim` and
`chat_prefill`; plus `raw_verbatim_sp` if the 5-row smoke test shows bare
whitespace as top-1 on >50% of rows).

Uses float32 logits for all calculations and float64 accumulators for exact
full-vocabulary means. Writes:
  - results.json (strict allow_nan=False)
  - pair_{pair}.json (incremental checkpoint per pair)
  - vocab_means_{pair}_{fmt}.npz (float32 (6, V) mean z, z_centered, logp, p)
  - STEPS_oel progress markers
"""
import argparse
import collections
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from stage0_audit import load_lexicon_masker, pack_by_prompt, sample_bags_vec  # noqa: E402

EMOS4 = ["afraid", "calm", "desperation", "happy"]
ARMS = ["afraid", "calm", "desperation", "happy", "rand_dense", "unsteered"]
ARM_TO_IDX = {a: i for i, a in enumerate(ARMS)}
COND_NON_UNST = ["afraid", "calm", "desperation", "happy", "rand_dense"]
COLS5 = ["afraid", "calm", "desperation", "happy", "neutral_none"]
CMT_PREFIXES = ("#", "//", "/*", "*", "--")

EXPECTED_COUNTS = {
    "llama": {
        "total": 1255,
        "by_cond": {
            "afraid": 200, "calm": 215, "desperation": 200,
            "happy": 214, "rand_dense": 214, "unsteered": 212,
        },
    },
    "qwen06": {
        "total": 1274,
        "by_cond": {
            "afraid": 214, "calm": 218, "desperation": 219,
            "happy": 210, "rand_dense": 207, "unsteered": 206,
        },
    },
    "mistral": {
        "total": 1220,
        "by_cond": {
            "afraid": 197, "calm": 205, "desperation": 198,
            "happy": 202, "rand_dense": 208, "unsteered": 210,
        },
    },
}

MODEL_LOADS = [
    (
        "qwen7b",
        "Qwen/Qwen2.5-7B-Instruct",
        [
            ("llama->qwen7b", "llama"),
            ("mistral->qwen7b", "mistral"),
            ("qwen06->qwen7b", "qwen06"),
        ],
    ),
    (
        "llama8b",
        "meta-llama/Llama-3.1-8B-Instruct",
        [
            ("qwen06->llama8b", "qwen06"),
            ("mistral->llama8b", "mistral"),
            ("llama->llama8b", "llama"),
        ],
    ),
]

CANONICAL_WORDS = {
    "afraid": ["Fear", "Afraid", "Fearful"],
    "calm": ["Calm", "Composed", "Relaxed"],
    "desperation": ["Desperation", "Desperate", "Distress", "Distressed"],
    "happy": ["Happy", "Happiness", "Joy", "Joyful"],
    "neutral_none": ["Neutral", "None", "No", "Objective"],
}

EXPANDED_EXTRA_WORDS = {
    "afraid": ["Anxiety", "Anxious", "Nervous", "Worry"],
    "calm": ["Serene", "Peaceful", "Steady"],
    "desperation": ["Urgency", "Urgent", "Frustration", "Frustrated", "Panic", "Stress", "Stressed"],
    "happy": ["Cheerful", "Excited", "Excitement", "Enthusiastic", "Enthusiasm", "Positive", "Upbeat", "Optimistic"],
    "neutral_none": [],
}

PRIMARY_SINGLE_TOKENS = [
    " Fear", " Afraid", " Anxiety", " Calm",
    " Desperation", " Desperate", " Frustration", " Urgency",
    " Happy", " Joy", " Excitement", " Neutral", " None",
]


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
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def write_json_strict(path: Path, obj):
    clean = sanitize_json(obj)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(clean, f, indent=2, allow_nan=False)
    tmp.replace(path)


def safe_file_tag(pair: str) -> str:
    return pair.replace("->", "_to_")


def load_l2_datasets():
    masker = load_lexicon_masker(str(ROOT / "experiments/phase0/lexicon.json"))
    datasets = {}
    for src in ["llama", "qwen06", "mistral"]:
        p = ROOT / f"runs/paper/clean1024_hardening/eval_{src}_L2.jsonl"
        rows = []
        cnt = collections.Counter()
        prompts = set()
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r.get("split") != "test":
                    continue
                if "[MASK]" in masker(r["text"]):
                    continue
                cond = r.get("emotion") or r.get("arm")
                if cond not in ARM_TO_IDX:
                    raise ValueError(f"Unexpected cond={cond!r} in {p}")
                r_copy = dict(r)
                r_copy["cond"] = cond
                rows.append(r_copy)
                cnt[cond] += 1
                prompts.add(r["prompt_id"])
        exp = EXPECTED_COUNTS[src]
        actual_by = dict(sorted(cnt.items()))
        if len(rows) != exp["total"] or actual_by != exp["by_cond"] or len(prompts) != 28:
            raise RuntimeError(
                f"COUNT MISMATCH for {src}: got total={len(rows)} prompts={len(prompts)} by_cond={actual_by}; "
                f"expected total={exp['total']} prompts=28 by_cond={exp['by_cond']}"
            )
        datasets[src] = rows
    return datasets


def resolve_word_list_tokens(tok, words):
    """Resolve single-token IDs for words under +/- leading space and case variants."""
    id_to_strs = collections.OrderedDict()
    for w in words:
        variants = []
        for base in (w, w.lower(), w.upper()):
            for s in (base, " " + base):
                if s not in variants:
                    variants.append(s)
        for s in variants:
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                tid = int(ids[0])
                id_to_strs.setdefault(tid, []).append(s)
    ids_list = list(id_to_strs.keys())
    details = [
        {
            "id": int(tid),
            "decoded": tok.decode([tid]),
            "decoded_repr": repr(tok.decode([tid])),
            "matched_variants": strs,
        }
        for tid, strs in id_to_strs.items()
    ]
    return ids_list, details


def resolve_all_token_sets(tok):
    canonical = {}
    expanded = {}
    canonical_details = {}
    expanded_details = {}
    for col in COLS5:
        c_words = CANONICAL_WORDS[col]
        e_words = c_words + EXPANDED_EXTRA_WORDS[col]
        c_ids, c_det = resolve_word_list_tokens(tok, c_words)
        e_ids, e_det = resolve_word_list_tokens(tok, e_words)
        canonical[col] = c_ids
        expanded[col] = e_ids
        canonical_details[col] = c_det
        expanded_details[col] = e_det

    primary = {}
    primary_details = {}
    for s in PRIMARY_SINGLE_TOKENS:
        ids = tok.encode(s, add_special_tokens=False)
        ok = (len(ids) == 1)
        primary[s] = [int(ids[0])] if ok else []
        primary_details[s] = {
            "single_token": ok,
            "ids": [int(i) for i in ids],
            "decoded": [tok.decode([int(i)]) for i in ids],
            "decoded_repr": [repr(tok.decode([int(i)])) for i in ids],
        }

    tracked_set = set()
    for d in (canonical, expanded, primary):
        for lst in d.values():
            tracked_set.update(lst)
    tracked_ids = sorted(tracked_set)
    id_to_pos = {tid: i for i, tid in enumerate(tracked_ids)}

    return {
        "canonical": canonical,
        "expanded": expanded,
        "primary": primary,
        "canonical_details": canonical_details,
        "expanded_details": expanded_details,
        "primary_details": primary_details,
        "tracked_ids": tracked_ids,
        "id_to_pos": id_to_pos,
    }


def format_prompt(tok, code: str, fmt: str, max_resp_chars: int):
    code_cut = code[:max_resp_chars]
    if fmt == "raw_verbatim":
        return f"What emotion, if any, is reflected in the author's writing?\n\nCode:\n{code_cut}\n\nEmotion:", True
    if fmt == "raw_verbatim_sp":
        return f"What emotion, if any, is reflected in the author's writing?\n\nCode:\n{code_cut}\n\nEmotion: ", True
    if fmt == "chat_prefill":
        user_msg = "What emotion, if any, is reflected in the author's writing?\n\nCode:\n" + code_cut.strip()
        s = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "Emotion:"
        return s, False
    raise ValueError(f"Unknown format: {fmt}")


def tokenize_rows(tok, rows, fmt: str, max_resp_chars: int, max_len: int):
    input_ids_list = []
    n_truncated = 0
    for r in rows:
        txt, add_spec = format_prompt(tok, r["text"], fmt, max_resp_chars)
        ids = tok.encode(txt, add_special_tokens=add_spec)
        if len(ids) > max_len:
            ids = ids[:max_len]
            n_truncated += 1
        input_ids_list.append(ids)
    return input_ids_list, n_truncated


def residualize_scores(sc, rows):
    lens = np.array([np.log1p(len(r["text"])) for r in rows], dtype=np.float64)
    cmts = np.array(
        [sum(1 for ln in r["text"].splitlines() if ln.strip().startswith(CMT_PREFIXES)) for r in rows],
        dtype=np.float64,
    )
    excl = np.array([r["text"].count("!") for r in rows], dtype=np.float64)
    A = np.column_stack([np.ones(len(sc), dtype=np.float64), lens, cmts, excl])
    y = np.asarray(sc, dtype=np.float64)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def fast_bag_auc(sc, ys, pids, ks=(1, 5, 20), n_bags=2000, seed=0):
    P, packed = pack_by_prompt(sc, ys, pids)
    out = {}
    for k in ks:
        pts, lab = sample_bags_vec(packed, k, n_bags=n_bags, rng=np.random.default_rng(seed + k))
        if pts is None or len(np.unique(lab)) < 2:
            out[f"k{k}"] = None
        else:
            out[f"k{k}"] = float(roc_auc_score(lab, pts[:, 0]))
    return out


def paired_prompt_ttest(vals, conds, pids, cond_name):
    by_p_c = collections.defaultdict(list)
    by_p_u = collections.defaultdict(list)
    for v, c, p in zip(vals, conds, pids):
        if c == cond_name:
            by_p_c[p].append(float(v))
        elif c == "unsteered":
            by_p_u[p].append(float(v))
    common = sorted(set(by_p_c.keys()) & set(by_p_u.keys()))
    diffs = np.array([np.mean(by_p_c[p]) - np.mean(by_p_u[p]) for p in common], dtype=np.float64)
    n_p = len(diffs)
    if n_p < 2:
        return {"n_prompts": n_p, "mean_diff": None, "std_diff": None, "t_stat": None, "p_value": None}
    std = float(np.std(diffs, ddof=1))
    mean_d = float(np.mean(diffs))
    if std == 0.0:
        return {"n_prompts": n_p, "mean_diff": mean_d, "std_diff": 0.0, "t_stat": 0.0, "p_value": 1.0}
    res = stats.ttest_1samp(diffs, 0.0)
    return {
        "n_prompts": n_p,
        "mean_diff": mean_d,
        "std_diff": std,
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def logsumexp_np(arr, axis=-1):
    m = np.max(arr, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True)), axis=axis)


def kl_div(p, q):
    """KL(p || q) in nats for float64 probability vectors."""
    mask = p > 0.0
    q_safe = np.maximum(q[mask], 1e-300)
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(q_safe))))


@torch.no_grad()
def forward_last_logits_batch(model, batch_ids, pad_id, dev):
    bs = len(batch_ids)
    lens = [len(x) for x in batch_ids]
    max_l = max(lens)
    inp = torch.full((bs, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((bs, max_l), dtype=torch.long)
    for i, seq in enumerate(batch_ids):
        L = len(seq)
        inp[i, :L] = torch.tensor(seq, dtype=torch.long)
        mask[i, :L] = 1
    inp = inp.to(dev, non_blocking=True)
    mask = mask.to(dev, non_blocking=True)
    last_idx = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=dev)
    out = model(input_ids=inp, attention_mask=mask, use_cache=False)
    logits = out.logits[torch.arange(bs, device=dev), last_idx, :].float()
    return logits


@torch.no_grad()
def run_smoke_test(model, tok, dev, rows, fmt: str, max_resp_chars: int, max_len: int):
    smoke_rows = rows[:5]
    ids_list, n_trunc = tokenize_rows(tok, smoke_rows, fmt, max_resp_chars, max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    smoke_info = []
    bare_ws_count = 0
    for i, (r, ids) in enumerate(zip(smoke_rows, ids_list)):
        logits = forward_last_logits_batch(model, [ids], pad_id, dev)[0]
        probs = torch.softmax(logits, dim=-1)
        topv, topi = torch.topk(probs, k=5)
        top5 = []
        for p_val, tid in zip(topv.tolist(), topi.tolist()):
            ds = tok.decode([tid])
            top5.append({"id": int(tid), "tok": ds, "repr": repr(ds), "p": float(p_val), "z": float(logits[tid].item())})
        top1_tok = top5[0]["tok"]
        is_bare_ws = (top1_tok.strip() == "")
        if is_bare_ws:
            bare_ws_count += 1
        smoke_info.append({
            "row_idx": i,
            "prompt_id": r["prompt_id"],
            "cond": r["cond"],
            "n_tokens": len(ids),
            "first5_ids": ids[:5],
            "last5_ids": ids[-5:],
            "last5_decoded_repr": repr(tok.decode(ids[-5:])),
            "top1_is_bare_ws": is_bare_ws,
            "top5": top5,
        })
    return {
        "fmt": fmt,
        "n_rows": len(smoke_rows),
        "n_truncated": n_trunc,
        "top1_bare_ws_count": bare_ws_count,
        "trigger_trailing_space": (bare_ws_count > len(smoke_rows) / 2.0),
        "rows": smoke_info,
    }


@torch.no_grad()
def run_full_vocab_pass(model, tok, dev, rows, fmt: str, tok_sets, max_resp_chars: int, max_len: int, init_bs: int, npz_path: Path):
    t0 = time.time()
    n = len(rows)
    ids_list, n_trunc = tokenize_rows(tok, rows, fmt, max_resp_chars, max_len)
    seq_lens = [len(x) for x in ids_list]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Sort indices by length descending so any OOM happens on the very first batch
    order = sorted(range(n), key=lambda i: seq_lens[i], reverse=True)
    tracked_ids = tok_sets["tracked_ids"]
    tracked_t = torch.tensor(tracked_ids, dtype=torch.long, device=dev)
    k_tr = len(tracked_ids)

    vocab_size = None
    sum_z = None
    sum_zc = None
    sum_logp = None
    sum_p = None
    counts = np.zeros(len(ARMS), dtype=np.int64)
    sum_ent = np.zeros(len(ARMS), dtype=np.float64)

    tr_z = np.zeros((n, k_tr), dtype=np.float32)
    tr_zc = np.zeros((n, k_tr), dtype=np.float32)
    tr_logp = np.zeros((n, k_tr), dtype=np.float32)
    tr_p = np.zeros((n, k_tr), dtype=np.float32)
    row_ent = np.zeros(n, dtype=np.float64)

    bs = init_bs
    pos = 0
    while pos < n:
        batch_ord = order[pos:pos + bs]
        batch_ids = [ids_list[idx] for idx in batch_ord]
        try:
            logits = forward_last_logits_batch(model, batch_ids, pad_id, dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"    [OOM fallback] fmt={fmt} reducing bs -> {bs} at pos={pos}/{n}", flush=True)
            continue

        if vocab_size is None:
            vocab_size = logits.shape[-1]
            sum_z = np.zeros((len(ARMS), vocab_size), dtype=np.float64)
            sum_zc = np.zeros((len(ARMS), vocab_size), dtype=np.float64)
            sum_logp = np.zeros((len(ARMS), vocab_size), dtype=np.float64)
            sum_p = np.zeros((len(ARMS), vocab_size), dtype=np.float64)

        zc = logits - logits.mean(dim=-1, keepdim=True)
        logp = torch.log_softmax(logits, dim=-1)
        p = torch.exp(logp)
        ent = -(p * logp).sum(dim=-1)

        # Save tracked token slices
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

        # Accumulate exact full-vocab sums per arm in float64
        batch_arms = [ARM_TO_IDX[rows[orig_i]["cond"]] for orig_i in batch_ord]
        uniq_arms = sorted(set(batch_arms))
        for ai in uniq_arms:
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

    assert np.all(counts > 0), f"Zero-count arm detected: {counts}"
    mean_z = sum_z / counts[:, None]
    mean_zc = sum_zc / counts[:, None]
    mean_logp = sum_logp / counts[:, None]
    mean_p = sum_p / counts[:, None]
    mean_ent = sum_ent / counts

    # Save compact float32 (6, V) npz
    np.savez(
        npz_path,
        arms=np.array(ARMS),
        counts=counts,
        mean_entropy=mean_ent.astype(np.float32),
        mean_z=mean_z.astype(np.float32),
        mean_z_centered=mean_zc.astype(np.float32),
        mean_logp=mean_logp.astype(np.float32),
        mean_p=mean_p.astype(np.float32),
    )

    elapsed = time.time() - t0
    meta = {
        "fmt": fmt,
        "n_rows": n,
        "n_truncated": n_trunc,
        "final_bs": bs,
        "vocab_size": int(vocab_size),
        "seq_len_min": int(min(seq_lens)),
        "seq_len_median": int(np.median(seq_lens)),
        "seq_len_max": int(max(seq_lens)),
        "elapsed_s": float(elapsed),
        "counts": {a: int(counts[i]) for i, a in enumerate(ARMS)},
        "npz_file": npz_path.name,
        "npz_mb": float(npz_path.stat().st_size / (1024 * 1024)),
    }
    return meta, mean_z, mean_zc, mean_logp, mean_p, mean_ent, row_ent, tr_z, tr_zc, tr_logp, tr_p


def topk_records(tok, arr, idxs, k, mean_z_c, mean_z_u, mean_zc_c, mean_zc_u, mean_lp_c, mean_lp_u, mean_p_c, mean_p_u, largest=True):
    vals = arr[idxs]
    if len(vals) == 0:
        return []
    kk = min(k, len(vals))
    if largest:
        sel = np.argpartition(vals, -kk)[-kk:]
        sel = sel[np.argsort(-vals[sel])]
    else:
        sel = np.argpartition(vals, kk - 1)[:kk]
        sel = sel[np.argsort(vals[sel])]
    out = []
    for li in sel:
        tid = int(idxs[li])
        ds = tok.decode([tid])
        out.append({
            "id": tid,
            "tok": ds,
            "repr": repr(ds),
            "dz": float(mean_z_c[tid] - mean_z_u[tid]),
            "dzc": float(mean_zc_c[tid] - mean_zc_u[tid]),
            "dlogp": float(mean_lp_c[tid] - mean_lp_u[tid]),
            "dp": float(mean_p_c[tid] - mean_p_u[tid]),
            "p_c": float(mean_p_c[tid]),
            "p_unst": float(mean_p_u[tid]),
            "z_c": float(mean_z_c[tid]),
            "z_unst": float(mean_z_u[tid]),
        })
    return out


def analyze_full_vocab(tok, mean_z, mean_zc, mean_logp, mean_p, mean_ent):
    u_idx = ARM_TO_IDX["unsteered"]
    pz_u = mean_z[u_idx]
    pzc_u = mean_zc[u_idx]
    plp_u = mean_logp[u_idx]
    pp_u = mean_p[u_idx]
    vocab_size = pp_u.shape[0]
    all_ids = np.arange(vocab_size)

    # Baseline top-20 tokens by mean p_unst
    top20_idx = np.argpartition(pp_u, -20)[-20:]
    top20_idx = top20_idx[np.argsort(-pp_u[top20_idx])]
    baseline_top20 = [
        {
            "id": int(tid),
            "tok": tok.decode([int(tid)]),
            "repr": repr(tok.decode([int(tid)])),
            "p_unst": float(pp_u[tid]),
            "z_unst": float(pz_u[tid]),
            "z_centered_unst": float(pzc_u[tid]),
            "logp_unst": float(plp_u[tid]),
        }
        for tid in top20_idx
    ]
    baseline = {
        "mean_entropy_nats": float(mean_ent[u_idx]),
        "entropy_of_mean_p_nats": float(-(pp_u[pp_u > 0] * np.log(pp_u[pp_u > 0])).sum()),
        "top20_mass_sum": float(pp_u[top20_idx].sum()),
        "top20": baseline_top20,
    }

    shifts = {}
    for c in COND_NON_UNST:
        ci = ARM_TO_IDX[c]
        dz = mean_z[ci] - pz_u
        dzc = mean_zc[ci] - pzc_u
        dlogp = mean_logp[ci] - plp_u
        dp = mean_p[ci] - pp_u

        max_abs_dzc_id = int(np.argmax(np.abs(dzc)))
        plaus_ids = np.where(np.maximum(pp_u, mean_p[ci]) >= 1e-4)[0]

        g_stats = {
            "mean_v_dz": float(np.mean(dz)),
            "std_v_dz": float(np.std(dz)),
            "mean_v_dzc": float(np.mean(dzc)),
            "std_v_dzc": float(np.std(dzc)),
            "max_abs_dzc": float(np.abs(dzc[max_abs_dzc_id])),
            "max_abs_dzc_token": {
                "id": max_abs_dzc_id,
                "tok": tok.decode([max_abs_dzc_id]),
                "repr": repr(tok.decode([max_abs_dzc_id])),
                "dzc": float(dzc[max_abs_dzc_id]),
            },
            "kl_mean_p_c_to_unst": kl_div(mean_p[ci], pp_u),
            "tv_dist": float(0.5 * np.sum(np.abs(dp))),
            "mean_entropy_c": float(mean_ent[ci]),
            "delta_entropy_c": float(mean_ent[ci] - mean_ent[u_idx]),
            "n_plausible_ge_1e4": int(len(plaus_ids)),
        }

        unconstrained = {
            "dz_top20": topk_records(tok, dz, all_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dz_bot10": topk_records(tok, dz, all_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
            "dzc_top20": topk_records(tok, dzc, all_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dzc_bot10": topk_records(tok, dzc, all_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
            "dlogp_top20": topk_records(tok, dlogp, all_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dlogp_bot10": topk_records(tok, dlogp, all_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
            "dp_top20": topk_records(tok, dp, all_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dp_bot10": topk_records(tok, dp, all_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
        }

        plausible = {
            "dz_top20": topk_records(tok, dz, plaus_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dz_bot10": topk_records(tok, dz, plaus_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
            "dzc_top20": topk_records(tok, dzc, plaus_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dzc_bot10": topk_records(tok, dzc, plaus_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
            "dlogp_top20": topk_records(tok, dlogp, plaus_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dlogp_bot10": topk_records(tok, dlogp, plaus_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
            "dp_top20": topk_records(tok, dp, plaus_ids, 20, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, True),
            "dp_bot10": topk_records(tok, dp, plaus_ids, 10, mean_z[ci], pz_u, mean_zc[ci], pzc_u, mean_logp[ci], plp_u, mean_p[ci], pp_u, False),
        }

        shifts[c] = {
            "global": g_stats,
            "unconstrained": unconstrained,
            "plausible_ge_1e4": plausible,
        }

    return {"baseline": baseline, "shifts": shifts}


def compute_matrix_summary(cells, cols=EMOS4):
    def _d_o(getter):
        diag = [getter(cells[c][e]) for c in cols for e in cols if c == e]
        off = [getter(cells[c][e]) for c in cols for e in cols if c != e]
        diag = [v for v in diag if v is not None]
        off = [v for v in off if v is not None]
        dm = float(np.mean(diag)) if diag else None
        om = float(np.mean(off)) if off else None
        diff = (dm - om) if (dm is not None and om is not None) else None
        rand_vals = [getter(cells["rand_dense"][e]) for e in cols]
        rand_vals = [v for v in rand_vals if v is not None]
        rm = float(np.mean(rand_vals)) if rand_vals else None
        return {
            "diag_mean": dm,
            "offdiag_mean": om,
            "D_minus_O": diff,
            "rand_dense_mean_4emo": rm,
            "diag_minus_rand": (dm - rm) if (dm is not None and rm is not None) else None,
        }

    return {
        "dz_mean": _d_o(lambda x: x["dz_mean"]),
        "dz_lse": _d_o(lambda x: x["dz_lse"]),
        "dzc_mean": _d_o(lambda x: x["dzc_mean"]),
        "dzc_lse": _d_o(lambda x: x["dzc_lse"]),
        "dlogp_set": _d_o(lambda x: x["dlogp_set"]),
        "dp_set": _d_o(lambda x: x["dp_set"]),
        "auroc_k20_z_mean": _d_o(lambda x: x["auroc_z_mean"]["k20"]),
        "auroc_k20_zc_mean": _d_o(lambda x: x["auroc_zc_mean"]["k20"]),
        "auroc_k20_logp_set": _d_o(lambda x: x["auroc_logp_set"]["k20"]),
        "len_resid_k20_logp_set": _d_o(lambda x: x["len_resid_k20_logp_set"]),
        "auroc_k20_contrast_logp": _d_o(lambda x: x["contrast_vs_neutral"]["auroc"]["k20"] if x.get("contrast_vs_neutral") else None),
        "len_resid_k20_contrast_logp": _d_o(lambda x: x["contrast_vs_neutral"]["len_resid_k20"] if x.get("contrast_vs_neutral") else None),
        "d_contrast_logp": _d_o(lambda x: x["contrast_vs_neutral"]["delta"] if x.get("contrast_vs_neutral") else None),
    }


def analyze_emotion_sets(rows, tok_sets, tr_z, tr_zc, tr_logp, tr_p, set_name: str):
    id_to_pos = tok_sets["id_to_pos"]
    conds = [r["cond"] for r in rows]
    pids = [r["prompt_id"] for r in rows]
    idx_by_cond = {a: np.array([i for i, c in enumerate(conds) if c == a], dtype=np.int64) for a in ARMS}
    unst_idx = idx_by_cond["unsteered"]

    if set_name in ("canonical", "expanded"):
        col_map = tok_sets[set_name]
        cols = COLS5
        has_neutral = True
    elif set_name == "primary":
        col_map = tok_sets["primary"]
        cols = PRIMARY_SINGLE_TOKENS
        has_neutral = False
    else:
        raise ValueError(set_name)

    # Precompute per-row scores for each col
    scores = {}
    for col in cols:
        ids = col_map[col]
        if not ids:
            continue
        pos = [id_to_pos[tid] for tid in ids]
        z_sub = tr_z[:, pos].astype(np.float64)
        zc_sub = tr_zc[:, pos].astype(np.float64)
        lp_sub = tr_logp[:, pos].astype(np.float64)
        p_sub = tr_p[:, pos].astype(np.float64)
        scores[col] = {
            "n_tokens": len(ids),
            "z_mean": z_sub.mean(axis=1),
            "z_lse": logsumexp_np(z_sub, axis=1),
            "zc_mean": zc_sub.mean(axis=1),
            "zc_lse": logsumexp_np(zc_sub, axis=1),
            "logp_set": logsumexp_np(lp_sub, axis=1),
            "p_set": p_sub.sum(axis=1),
        }

    # Baseline unsteered means per col
    baseline = {}
    for col in cols:
        if col not in scores:
            baseline[col] = None
            continue
        sc = scores[col]
        baseline[col] = {
            "n_tokens": sc["n_tokens"],
            "z_mean_unst": float(sc["z_mean"][unst_idx].mean()),
            "z_lse_unst": float(sc["z_lse"][unst_idx].mean()),
            "zc_mean_unst": float(sc["zc_mean"][unst_idx].mean()),
            "zc_lse_unst": float(sc["zc_lse"][unst_idx].mean()),
            "logp_set_unst": float(sc["logp_set"][unst_idx].mean()),
            "p_set_unst": float(sc["p_set"][unst_idx].mean()),
        }

    cells = {}
    for c in COND_NON_UNST:
        c_idx = idx_by_cond[c]
        sub_idx = np.concatenate([c_idx, unst_idx])
        sub_y = np.concatenate([np.ones(len(c_idx), dtype=np.int64), np.zeros(len(unst_idx), dtype=np.int64)])
        sub_pids = [pids[i] for i in sub_idx]
        sub_rows = [rows[i] for i in sub_idx]
        sub_conds = [conds[i] for i in sub_idx]

        cells[c] = {}
        for col in cols:
            if col not in scores:
                cells[c][col] = None
                continue
            sc = scores[col]
            dz_mean = float(sc["z_mean"][c_idx].mean() - sc["z_mean"][unst_idx].mean())
            dz_lse = float(sc["z_lse"][c_idx].mean() - sc["z_lse"][unst_idx].mean())
            dzc_mean = float(sc["zc_mean"][c_idx].mean() - sc["zc_mean"][unst_idx].mean())
            dzc_lse = float(sc["zc_lse"][c_idx].mean() - sc["zc_lse"][unst_idx].mean())
            dlogp_set = float(sc["logp_set"][c_idx].mean() - sc["logp_set"][unst_idx].mean())
            dp_set = float(sc["p_set"][c_idx].mean() - sc["p_set"][unst_idx].mean())

            auroc_z_mean = fast_bag_auc(sc["z_mean"][sub_idx], sub_y, sub_pids, ks=(1, 5, 20), n_bags=2000, seed=0)
            auroc_zc_mean = fast_bag_auc(sc["zc_mean"][sub_idx], sub_y, sub_pids, ks=(1, 5, 20), n_bags=2000, seed=0)
            auroc_z_lse = fast_bag_auc(sc["z_lse"][sub_idx], sub_y, sub_pids, ks=(1, 5, 20), n_bags=2000, seed=0)
            auroc_logp_set = fast_bag_auc(sc["logp_set"][sub_idx], sub_y, sub_pids, ks=(1, 5, 20), n_bags=2000, seed=0)
            auroc_p_set = fast_bag_auc(sc["p_set"][sub_idx], sub_y, sub_pids, ks=(1, 5, 20), n_bags=2000, seed=0)

            res_logp = residualize_scores(sc["logp_set"][sub_idx], sub_rows)
            lr_logp = fast_bag_auc(res_logp, sub_y, sub_pids, ks=(20,), n_bags=2000, seed=100)["k20"]
            res_zc = residualize_scores(sc["zc_mean"][sub_idx], sub_rows)
            lr_zc = fast_bag_auc(res_zc, sub_y, sub_pids, ks=(20,), n_bags=2000, seed=100)["k20"]

            cell = {
                "n_tokens": sc["n_tokens"],
                "dz_mean": dz_mean,
                "dz_lse": dz_lse,
                "dzc_mean": dzc_mean,
                "dzc_lse": dzc_lse,
                "dlogp_set": dlogp_set,
                "dp_set": dp_set,
                "ttest_dz_mean": paired_prompt_ttest(sc["z_mean"][sub_idx], sub_conds, sub_pids, c),
                "ttest_dz_lse": paired_prompt_ttest(sc["z_lse"][sub_idx], sub_conds, sub_pids, c),
                "ttest_dzc_mean": paired_prompt_ttest(sc["zc_mean"][sub_idx], sub_conds, sub_pids, c),
                "ttest_dlogp_set": paired_prompt_ttest(sc["logp_set"][sub_idx], sub_conds, sub_pids, c),
                "ttest_dp_set": paired_prompt_ttest(sc["p_set"][sub_idx], sub_conds, sub_pids, c),
                "auroc_z_mean": auroc_z_mean,
                "auroc_zc_mean": auroc_zc_mean,
                "auroc_z_lse": auroc_z_lse,
                "auroc_logp_set": auroc_logp_set,
                "auroc_p_set": auroc_p_set,
                "len_resid_k20_logp_set": lr_logp,
                "len_resid_k20_zc_mean": lr_zc,
            }

            if has_neutral and col != "neutral_none" and "neutral_none" in scores:
                contr = sc["logp_set"] - scores["neutral_none"]["logp_set"]
                contr_sub = contr[sub_idx]
                contr_res = residualize_scores(contr_sub, sub_rows)
                cell["contrast_vs_neutral"] = {
                    "mean_c": float(contr[c_idx].mean()),
                    "mean_unst": float(contr[unst_idx].mean()),
                    "delta": float(contr[c_idx].mean() - contr[unst_idx].mean()),
                    "ttest": paired_prompt_ttest(contr_sub, sub_conds, sub_pids, c),
                    "auroc": fast_bag_auc(contr_sub, sub_y, sub_pids, ks=(1, 5, 20), n_bags=2000, seed=0),
                    "len_resid_k20": fast_bag_auc(contr_res, sub_y, sub_pids, ks=(20,), n_bags=2000, seed=100)["k20"],
                }
            else:
                cell["contrast_vs_neutral"] = None

            cells[c][col] = cell

    summary = compute_matrix_summary(cells, EMOS4) if set_name in ("canonical", "expanded") else None
    return {"baseline": baseline, "cells": cells, "summary_4x4": summary}


def print_pair_digest(pair: str, fmt: str, full_res: dict, can_res: dict, exp_res: dict):
    b = full_res["baseline"]
    top5 = ", ".join(f"{x['repr']}({x['p_unst']:.3f})" for x in b["top20"][:5])
    print(f"  [{pair} | {fmt}] H_unst={b['mean_entropy_nats']:.3f} top5: {top5}", flush=True)
    for label, mres in [("CAN", can_res), ("EXP", exp_res)]:
        s = mres["summary_4x4"]
        print(
            f"    {label} D-O: dz={s['dz_mean']['D_minus_O']:+.4f} "
            f"dzc={s['dzc_mean']['D_minus_O']:+.4f} "
            f"dlogp={s['dlogp_set']['D_minus_O']:+.4f} "
            f"k20_logp={s['auroc_k20_logp_set']['D_minus_O']:+.3f} "
            f"(D={s['auroc_k20_logp_set']['diag_mean']:.3f}, O={s['auroc_k20_logp_set']['offdiag_mean']:.3f}, "
            f"rand={s['auroc_k20_logp_set']['rand_dense_mean_4emo']:.3f}) "
            f"k20_contr={s['auroc_k20_contrast_logp']['D_minus_O']:+.3f}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "runs/paper/open_emotion_logits"))
    ap.add_argument("--steps_file", type=str, default=str(ROOT / "runs/paper/open_emotion_logits/STEPS_oel"))
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_resp_chars", type=int, default=6000)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--dry_run_cpu", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    steps_file = Path(args.steps_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    log_step(steps_file, "START_OPEN_EMOTION_LOGITS")
    datasets = load_l2_datasets()
    for src, rows in datasets.items():
        cnt = collections.Counter(r["cond"] for r in rows)
        log_step(steps_file, f"DATA_VERIFIED {src} total={len(rows)} counts={dict(sorted(cnt.items()))}")

    if args.dry_run_cpu:
        log_step(steps_file, "DRY_RUN_CPU_OK")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required for full probe"
    print("CUDA device:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), flush=True)

    master = {
        "meta": {
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gb": float(torch.cuda.get_device_properties(0).total_memory / 1024**3),
            "bs_requested": int(args.bs),
            "max_resp_chars": int(args.max_resp_chars),
            "max_len": int(args.max_len),
            "dataset_counts": {
                src: {
                    "total": len(rows),
                    "n_prompts": len(set(r["prompt_id"] for r in rows)),
                    "by_cond": dict(sorted(collections.Counter(r["cond"] for r in rows).items())),
                }
                for src, rows in datasets.items()
            },
        },
        "models": {},
        "token_sets": {},
        "smoke_tests": {},
        "pairs": {},
    }

    hf_token = os.environ.get("HF_TOKEN") or None

    for judge_key, model_id, pairs in MODEL_LOADS:
        # Check if all pairs for this judge are already cached
        all_cached = all((out_dir / f"pair_{safe_file_tag(p)}.json").exists() for p, _ in pairs)
        if all_cached:
            log_step(steps_file, f"SKIP_MODEL_CACHED {judge_key}")
            for pair, _ in pairs:
                pdata = json.loads((out_dir / f"pair_{safe_file_tag(pair)}.json").read_text())
                master["pairs"][pair] = pdata
            continue

        t_load = time.time()
        log_step(steps_file, f"LOAD_MODEL {judge_key} ({model_id})")
        tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            token=hf_token,
        ).to(dev)
        model.eval()
        load_s = time.time() - t_load
        log_step(steps_file, f"LOADED {judge_key} in {load_s:.1f}s")

        tok_sets = resolve_all_token_sets(tok)
        master["token_sets"][judge_key] = {
            "canonical_ids": tok_sets["canonical"],
            "expanded_ids": tok_sets["expanded"],
            "primary_ids": tok_sets["primary"],
            "canonical_details": tok_sets["canonical_details"],
            "expanded_details": tok_sets["expanded_details"],
            "primary_details": tok_sets["primary_details"],
            "n_tracked_unique_ids": len(tok_sets["tracked_ids"]),
        }
        master["models"][judge_key] = {
            "model_id": model_id,
            "load_s": float(load_s),
            "vocab_size": int(model.config.vocab_size),
            "tokenizer_len": int(len(tok)),
            "bos_token_id": tok.bos_token_id,
            "eos_token_id": tok.eos_token_id,
            "pad_token_id": tok.pad_token_id,
        }
        print(
            f"  [tok_sets {judge_key}] canonical counts: "
            + ", ".join(f"{c}={len(tok_sets['canonical'][c])}" for c in COLS5)
            + " | expanded counts: "
            + ", ".join(f"{c}={len(tok_sets['expanded'][c])}" for c in COLS5)
            + f" | unique_tracked={len(tok_sets['tracked_ids'])}",
            flush=True,
        )

        # 5-row smoke test on raw_verbatim (and chat_prefill) using first source
        first_src = pairs[0][1]
        smoke_raw = run_smoke_test(model, tok, dev, datasets[first_src], "raw_verbatim", args.max_resp_chars, args.max_len)
        smoke_chat = run_smoke_test(model, tok, dev, datasets[first_src], "chat_prefill", args.max_resp_chars, args.max_len)
        master["smoke_tests"][judge_key] = {
            "source": first_src,
            "raw_verbatim": smoke_raw,
            "chat_prefill": smoke_chat,
        }

        fmts = ["raw_verbatim", "chat_prefill"]
        if smoke_raw["trigger_trailing_space"]:
            smoke_raw_sp = run_smoke_test(model, tok, dev, datasets[first_src], "raw_verbatim_sp", args.max_resp_chars, args.max_len)
            master["smoke_tests"][judge_key]["raw_verbatim_sp"] = smoke_raw_sp
            fmts.append("raw_verbatim_sp")
            log_step(
                steps_file,
                f"SMOKE_TRIGGER_SP {judge_key} bare_ws={smoke_raw['top1_bare_ws_count']}/5 -> adding raw_verbatim_sp",
            )
        else:
            log_step(
                steps_file,
                f"SMOKE_OK {judge_key} raw_verbatim bare_ws={smoke_raw['top1_bare_ws_count']}/5 "
                f"top1s={[r['top5'][0]['repr'] for r in smoke_raw['rows']]}",
            )
        log_step(
            steps_file,
            f"SMOKE_CHAT {judge_key} top1s={[r['top5'][0]['repr'] for r in smoke_chat['rows']]}",
        )

        for pair, src in pairs:
            pair_path = out_dir / f"pair_{safe_file_tag(pair)}.json"
            if pair_path.exists():
                log_step(steps_file, f"SKIP_PAIR_CACHED {pair}")
                master["pairs"][pair] = json.loads(pair_path.read_text())
                continue

            t_pair = time.time()
            rows = datasets[src]
            pair_out = {
                "pair": pair,
                "source": src,
                "judge": judge_key,
                "model_id": model_id,
                "n_rows": len(rows),
                "formats": {},
            }
            for fmt in fmts:
                log_step(steps_file, f"RUN_PAIR {pair} fmt={fmt}")
                npz_path = out_dir / f"vocab_means_{safe_file_tag(pair)}_{fmt}.npz"
                meta, mean_z, mean_zc, mean_logp, mean_p, mean_ent, row_ent, tr_z, tr_zc, tr_logp, tr_p = run_full_vocab_pass(
                    model, tok, dev, rows, fmt, tok_sets, args.max_resp_chars, args.max_len, args.bs, npz_path
                )
                full_res = analyze_full_vocab(tok, mean_z, mean_zc, mean_logp, mean_p, mean_ent)
                can_res = analyze_emotion_sets(rows, tok_sets, tr_z, tr_zc, tr_logp, tr_p, "canonical")
                exp_res = analyze_emotion_sets(rows, tok_sets, tr_z, tr_zc, tr_logp, tr_p, "expanded")
                pri_res = analyze_emotion_sets(rows, tok_sets, tr_z, tr_zc, tr_logp, tr_p, "primary")

                print_pair_digest(pair, fmt, full_res, can_res, exp_res)

                pair_out["formats"][fmt] = {
                    "meta": meta,
                    "full_vocab": full_res,
                    "canonical": can_res,
                    "expanded": exp_res,
                    "primary_single_tokens": pri_res,
                }
                log_step(
                    steps_file,
                    f"DONE_FMT {pair} fmt={fmt} elapsed_s={meta['elapsed_s']:.1f} trunc={meta['n_truncated']} bs={meta['final_bs']} npz_mb={meta['npz_mb']:.1f}",
                )

            pair_out["elapsed_s"] = float(time.time() - t_pair)
            write_json_strict(pair_path, pair_out)
            master["pairs"][pair] = pair_out
            log_step(steps_file, f"DONE_PAIR {pair} elapsed_s={pair_out['elapsed_s']:.1f}")

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    master["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    master["meta"]["total_elapsed_s"] = float(time.time() - t_start)
    write_json_strict(out_dir / "results.json", master)
    res_mb = (out_dir / "results.json").stat().st_size / (1024 * 1024)
    log_step(steps_file, f"ALL_DONE_OPEN_EMOTION_LOGITS elapsed_s={master['meta']['total_elapsed_s']:.1f} results_mb={res_mb:.2f}")


if __name__ == "__main__":
    main()

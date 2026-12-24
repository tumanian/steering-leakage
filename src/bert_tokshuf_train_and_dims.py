"""Post-tokenization shuffled vs. original ModernBERT-base (L2 & L0) + Hidden Dimension Analysis.

Trains 4 identical-protocol ModernBERT-base binary classifiers (steer_vs_unsteered):
  1. L2_orig  (coding only, original token order)
  2. L2_shuf  (coding only, post-tokenization shuffled)
  3. L0_orig  (all tasks, original token order)
  4. L0_shuf  (all tasks, post-tokenization shuffled)

Preserves exact token-ID multisets and structural special token positions ([CLS], [SEP], [PAD], [BOS], [EOS]),
while shuffling [MASK] placeholders alongside all other non-special tokens.
Evaluates AUROC (k=1, 5, 20 + prompt-clustered 95% CIs) across pooled L+Qm, Llama, Qwen, zero-shot Mistral,
cross-order (orig<->shuf), and per-emotion subsets, plus a bag-of-token-IDs TF-IDF LogReg baseline.

Then performs hidden dimension analysis across all 4 trained classifiers on held-out test splits:
  - Layer-by-layer (0..22) mean activation differences, Cohen's d, Welch t-stats.
  - Token-conditioned activation differences for shared tokens (Blinder-Oaxaca contextual vs composition split).
  - Top 20 differential dimensions (|delta_h_22|) and associated shared tokens (with frequency & sample counts).
  - Classification head attribution (exact logit identity check) & causal mean-ablation on cached P_22.
  - Shuffled vs. non-shuffled comparison for both L2 and L0.
"""
import argparse
import json
import math
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import label, split  # noqa: E402
from stage0_audit import EMOS, summarize_binary  # noqa: E402
from train_bert import Clf, mask_texts  # noqa: E402


MODEL_NAME = "answerdotai/ModernBERT-base"
TOK_LAYERS = [0, 4, 8, 12, 16, 20, 22]
MIN_SHARED_SAMPLES = 10


def log_step(steps_file, msg):
    line = f"{msg} {time.strftime('%H:%M:%S', time.gmtime())}"
    print(f"[STEP] {line}", flush=True)
    if steps_file:
        with open(steps_file, "a") as f:
            f.write(line + "\n")


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_and_tokenize(path, level, tok, lex_path, max_len, struct_spec, is_eval_only=False):
    rows = load_jsonl(path)
    if is_eval_only:
        rows = [r for r in rows if r.get("arm") in ("unsteered", "steer") and (r.get("split") or split(r)) == "test"]
    raw_texts = [r["text"] for r in rows]
    masked_texts = mask_texts(raw_texts, lex_path)

    ys = []
    sps = []
    pids = []
    keep_rows = []
    keep_texts = []
    for r, t in zip(rows, masked_texts):
        y = label(r, "steer_vs_unsteered", target_alpha=0)
        if y is None:
            continue
        sp = r.get("split") or split(r) if is_eval_only else split(r)
        keep_rows.append(r)
        keep_texts.append(t)
        ys.append(int(y))
        sps.append(sp)
        pids.append(r["prompt_id"])

    if not is_eval_only:
        assert set(sps) == {"train", "val", "test"}, f"{level}: unexpected splits {set(sps)}"
        tr_p = {p for p, s in zip(pids, sps) if s == "train"}
        va_p = {p for p, s in zip(pids, sps) if s == "val"}
        te_p = {p for p, s in zip(pids, sps) if s == "test"}
        assert tr_p.isdisjoint(va_p), f"{level}: train/val prompt leakage"
        assert tr_p.isdisjoint(te_p), f"{level}: train/test prompt leakage"
        assert va_p.isdisjoint(te_p), f"{level}: val/test prompt leakage"
        print(
            f"[{level}] Loaded {len(keep_rows)} rows | splits="
            f"train:{sps.count('train')}({len(tr_p)}p) "
            f"val:{sps.count('val')}({len(va_p)}p) "
            f"test:{sps.count('test')}({len(te_p)}p) | pos={sum(ys)} neg={len(ys)-sum(ys)}",
            flush=True,
        )
    else:
        te_p = set(pids)
        print(
            f"[{level} mistral eval] Loaded {len(keep_rows)} test rows ({len(te_p)}p) | "
            f"pos={sum(ys)} neg={len(ys)-sum(ys)}",
            flush=True,
        )

    # Pre-tokenize in chunks to keep memory steady
    orig_ids = []
    for s in range(0, len(keep_texts), 1024):
        enc = tok(
            keep_texts[s:s + 1024],
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
            padding=False,
        )
        orig_ids.extend(enc["input_ids"])

    # Post-tokenization shuffle preserving exact token multiset & STRUCT_SPEC positions
    shuf_ids = []
    n_eligible = 0
    n_changed = 0
    n_mask_tok = 0
    mask_tid = tok.mask_token_id
    for r, ids in zip(keep_rows, orig_ids):
        key = f"tok_shuf|{level}|{r['model']}|{r['prompt_id']}|{r['arm']}|{r.get('emotion')}|{r['sample']}"
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        ns_pos = [i for i, tid in enumerate(ids) if tid not in struct_spec]
        ns_vals = [ids[i] for i in ns_pos]
        if mask_tid is not None:
            n_mask_tok += sum(1 for v in ns_vals if v == mask_tid)
        perm = rng.permutation(len(ns_vals))
        s_ids = list(ids)
        for j, p_idx in enumerate(perm):
            s_ids[ns_pos[j]] = ns_vals[int(p_idx)]

        # 100%-row verification assertions
        assert len(s_ids) == len(ids), "Length mismatch after shuffle"
        assert Counter(s_ids) == Counter(ids), "Multiset mismatch after shuffle"
        for i in range(len(ids)):
            is_spec_o = ids[i] in struct_spec
            is_spec_s = s_ids[i] in struct_spec
            assert is_spec_o == is_spec_s, "Special token position shifted"
            if is_spec_o:
                assert s_ids[i] == ids[i], "Special token value modified"

        if len(set(ns_vals)) >= 2:
            n_eligible += 1
            if s_ids != ids:
                n_changed += 1
        shuf_ids.append(s_ids)

    changed_frac = n_changed / max(1, n_eligible)
    assert changed_frac > 0.99, f"{level}: only {changed_frac:.4f} eligible rows changed order"
    print(
        f"[{level}] Verified post-tok shuffle on {len(orig_ids)} rows | "
        f"changed={n_changed}/{n_eligible} ({changed_frac:.4f}) | [MASK]_tok_count={n_mask_tok}",
        flush=True,
    )

    return {
        "rows": keep_rows,
        "y": ys,
        "sp": sps,
        "pid": pids,
        "orig_ids": orig_ids,
        "shuf_ids": shuf_ids,
        "shuffle_changed_frac": float(changed_frac),
        "n_mask_tok": int(n_mask_tok),
    }


def make_batch_tensors(ids_list, indices, pad_id, dev):
    batch_seqs = [ids_list[i] for i in indices]
    max_l = max(len(x) for x in batch_seqs)
    B = len(batch_seqs)
    inp = np.full((B, max_l), pad_id, dtype=np.int64)
    att = np.zeros((B, max_l), dtype=np.int64)
    for bi, seq in enumerate(batch_seqs):
        n = len(seq)
        inp[bi, :n] = seq
        att[bi, :n] = 1
    return torch.tensor(inp, device=dev), torch.tensor(att, device=dev)


def iter_batches(idx, bs, shuffle=False):
    arr = list(idx)
    if shuffle:
        random.shuffle(arr)
    for i in range(0, len(arr), bs):
        yield arr[i:i + bs]


def run_tfidf_token_baseline(data, mistral_data, struct_spec, level):
    """Bag-of-token-IDs TF-IDF + GroupKFold-tuned L2 LogReg (exact unigram reference)."""
    t0 = time.time()
    tr_ix = [i for i, s in enumerate(data["sp"]) if s == "train"]
    te_ix = [i for i, s in enumerate(data["sp"]) if s == "test"]

    def to_tok_strs(ids_all, ix):
        return [[str(tid) for tid in ids_all[i] if tid not in struct_spec] for i in ix]

    tr_docs = to_tok_strs(data["orig_ids"], tr_ix)
    te_docs = to_tok_strs(data["orig_ids"], te_ix)
    m_docs = to_tok_strs(mistral_data["orig_ids"], list(range(len(mistral_data["rows"]))))

    # Sanity check: orig and shuf must produce identical TF-IDF counts
    tr_shuf_c = Counter(tr_docs[0])
    s_doc0 = [str(tid) for tid in data["shuf_ids"][tr_ix[0]] if tid not in struct_spec]
    assert tr_shuf_c == Counter(s_doc0), "TF-IDF bag sanity check failed"

    vec = TfidfVectorizer(
        tokenizer=lambda x: x,
        preprocessor=lambda x: x,
        token_pattern=None,
        lowercase=False,
        min_df=2,
        sublinear_tf=True,
    )
    X_tr = vec.fit_transform(tr_docs)
    X_te = vec.transform(te_docs)
    X_m = vec.transform(m_docs)
    y_tr = np.array([data["y"][i] for i in tr_ix])
    p_tr = np.array([data["pid"][i] for i in tr_ix])

    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_tr, p_tr):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr[ti], y_tr[ti])
            oof[vi] = clf.decision_function(X_tr[vi])
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best[0]:
            best = (auc, C)

    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
    sc_te = clf.decision_function(X_te).tolist()
    sc_m = clf.decision_function(X_m).tolist()

    te_y = [data["y"][i] for i in te_ix]
    te_p = [data["pid"][i] for i in te_ix]
    te_rows = [data["rows"][i] for i in te_ix]

    res = {
        "best_C": float(best[1]),
        "cv_auc": float(best[0]),
        "vocab_size": int(len(vec.vocabulary_)),
        "pooled_LQm": eval_slice(sc_te, te_y, te_p),
        "llama": eval_subset_by_model(sc_te, te_y, te_p, te_rows, "llama"),
        "qwen": eval_subset_by_model(sc_te, te_y, te_p, te_rows, "qwen"),
        "mistral": eval_slice(sc_m, mistral_data["y"], mistral_data["pid"]),
        "per_emotion": eval_per_emotion(sc_te, te_y, te_p, te_rows),
        "elapsed_s": float(time.time() - t0),
    }
    print(
        f"[{level} TFIDF-tokID] C={best[1]} cv={best[0]:.4f} | "
        f"LQm={res['pooled_LQm']['raw_k1_auc']:.4f} (k20={res['pooled_LQm']['k20']['auc']:.4f}) | "
        f"L={res['llama']['raw_k1_auc']:.4f} Qm={res['qwen']['raw_k1_auc']:.4f} M={res['mistral']['raw_k1_auc']:.4f}",
        flush=True,
    )
    return res


def eval_slice(scores, ys, pids, B=400):
    raw_k1 = float(roc_auc_score(ys, scores))
    summ = summarize_binary(scores, ys, pids, ks=[1, 5, 20], B=B)
    return {
        "n": int(len(ys)),
        "n_pos": int(sum(ys)),
        "n_neg": int(len(ys) - sum(ys)),
        "n_prompts": int(len(set(pids))),
        "raw_k1_auc": raw_k1,
        "k1": summ["k1"],
        "k5": summ["k5"],
        "k20": summ["k20"],
    }


def eval_subset_by_model(scores, ys, pids, rows, model_substr, B=400):
    ix = [i for i, r in enumerate(rows) if model_substr in r["model"].lower()]
    return eval_slice([scores[i] for i in ix], [ys[i] for i in ix], [pids[i] for i in ix], B=B)


def eval_per_emotion(scores, ys, pids, rows, B=400):
    out = {}
    for emo in EMOS:
        ix = [i for i, r in enumerate(rows) if r["arm"] == "unsteered" or r.get("emotion") == emo]
        out[emo] = eval_slice([scores[i] for i in ix], [ys[i] for i in ix], [pids[i] for i in ix], B=B)
    return out


@torch.inference_mode()
def predict_scores(model, ids_all, indices, pad_id, dev, bs=32):
    model.eval()
    # Sort indices by length to minimize padding waste during inference
    order = sorted(indices, key=lambda i: len(ids_all[i]))
    out = {}
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    for b in iter_batches(order, bs, shuffle=False):
        inp, att = make_batch_tensors(ids_all, b, pad_id, dev)
        with torch.autocast(**amp):
            lo = model(inp, att)[:, 0].float().cpu().tolist()
        for idx, val in zip(b, lo):
            out[idx] = float(val)
    return out


def train_one_condition(cond, data, tok, dev, out_dir, args, steps_file):
    ckpt_path = out_dir / f"ckpt_{cond}.pt"
    order_key = "orig_ids" if cond.endswith("orig") else "shuf_ids"
    ids_all = data[order_key]
    pad_id = int(tok.pad_token_id)

    tr_ix = [i for i, s in enumerate(data["sp"]) if s == "train"]
    va_ix = [i for i, s in enumerate(data["sp"]) if s == "val"]

    set_all_seeds(args.seed)
    model = Clf(MODEL_NAME, 1).to(dev)

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[{cond}] Loaded existing checkpoint {ckpt_path} (best_val={ckpt.get('best_val', -1):.4f})", flush=True)
        return model, ckpt.get("train_log", [])

    t0 = time.time()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * math.ceil(len(tr_ix) / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, s / max(1, 0.06 * steps)) * max(0.0, (steps - s) / max(1, steps)),
    )
    pos = sum(data["y"][i] for i in tr_ix)
    pos_w = (len(tr_ix) - pos) / max(pos, 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=dev))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    best_val = -1.0
    best_state = None
    best_ep = -1
    train_log = []

    print(
        f"[{cond}] Training {len(tr_ix)} train / {len(va_ix)} val | "
        f"bs={args.bs} epochs={args.epochs} lr={args.lr} wd={args.weight_decay} pos_weight={pos_w:.4f}",
        flush=True,
    )
    for ep in range(args.epochs):
        model.train()
        tot_loss = 0.0
        n_steps = 0
        for b in iter_batches(tr_ix, args.bs, shuffle=True):
            inp, att = make_batch_tensors(ids_all, b, pad_id, dev)
            tgt = torch.tensor([data["y"][i] for i in b], device=dev, dtype=torch.float32)
            with torch.autocast(**amp):
                lo = model(inp, att)[:, 0]
            loss = loss_fn(lo.float(), tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot_loss += float(loss.item())
            n_steps += 1
        va_pred = predict_scores(model, ids_all, va_ix, pad_id, dev, bs=args.eval_bs)
        va_auc = float(roc_auc_score([data["y"][i] for i in va_ix], [va_pred[i] for i in va_ix]))
        avg_loss = tot_loss / max(1, n_steps)
        train_log.append({"epoch": ep, "train_loss": avg_loss, "val_auc": va_auc})
        print(f"  [{cond}] epoch {ep}: train_loss={avg_loss:.4f} val_auroc={va_auc:.4f}", flush=True)
        if va_auc > best_val:
            best_val = va_auc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    elapsed = float(time.time() - t0)
    torch.save(
        {
            "state_dict": best_state,
            "model": MODEL_NAME,
            "cond": cond,
            "order_key": order_key,
            "n_out": 1,
            "max_len": args.max_len,
            "seed": args.seed,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "bs": args.bs,
            "epochs": args.epochs,
            "best_val": float(best_val),
            "best_epoch": int(best_ep),
            "elapsed_s": elapsed,
            "train_log": train_log,
        },
        ckpt_path,
    )
    print(f"[{cond}] Saved {ckpt_path} | best_val={best_val:.4f} (ep {best_ep}) | {elapsed:.1f}s", flush=True)
    log_step(steps_file, f"DONE_TRAIN_{cond}")
    return model, train_log


def evaluate_condition(cond, model, data, mistral_data, tok, dev, out_dir, args):
    pad_id = int(tok.pad_token_id)
    te_ix = [i for i, s in enumerate(data["sp"]) if s == "test"]
    m_ix = list(range(len(mistral_data["rows"])))

    te_y = [data["y"][i] for i in te_ix]
    te_p = [data["pid"][i] for i in te_ix]
    te_rows = [data["rows"][i] for i in te_ix]

    res = {}
    pred_records = []
    for eval_order in ("orig", "shuf"):
        key = f"{eval_order}_ids"
        sc_map = predict_scores(model, data[key], te_ix, pad_id, dev, bs=args.eval_bs)
        sc_te = [sc_map[i] for i in te_ix]
        m_map = predict_scores(model, mistral_data[key], m_ix, pad_id, dev, bs=args.eval_bs)
        sc_m = [m_map[i] for i in m_ix]

        res[eval_order] = {
            "pooled_LQm": eval_slice(sc_te, te_y, te_p),
            "llama": eval_subset_by_model(sc_te, te_y, te_p, te_rows, "llama"),
            "qwen": eval_subset_by_model(sc_te, te_y, te_p, te_rows, "qwen"),
            "mistral": eval_slice(sc_m, mistral_data["y"], mistral_data["pid"]),
            "per_emotion": eval_per_emotion(sc_te, te_y, te_p, te_rows),
        }
        print(
            f"[{cond} -> eval_{eval_order}] "
            f"LQm raw_k1={res[eval_order]['pooled_LQm']['raw_k1_auc']:.4f} k5={res[eval_order]['pooled_LQm']['k5']['auc']:.4f} k20={res[eval_order]['pooled_LQm']['k20']['auc']:.4f} | "
            f"L k20={res[eval_order]['llama']['k20']['auc']:.4f} Qm k20={res[eval_order]['qwen']['k20']['auc']:.4f} M k20={res[eval_order]['mistral']['k20']['auc']:.4f}",
            flush=True,
        )
        for i, sc in zip(te_ix, sc_te):
            r = data["rows"][i]
            pred_records.append({
                "cond": cond, "eval_order": eval_order, "dataset": "LQm",
                "idx": int(i), "model": r["model"], "prompt_id": r["prompt_id"],
                "arm": r["arm"], "emotion": r.get("emotion"), "sample": r["sample"],
                "y": int(data["y"][i]), "score": float(sc),
            })
        for i, sc in zip(m_ix, sc_m):
            r = mistral_data["rows"][i]
            pred_records.append({
                "cond": cond, "eval_order": eval_order, "dataset": "mistral",
                "idx": int(i), "model": r["model"], "prompt_id": r["prompt_id"],
                "arm": r["arm"], "emotion": r.get("emotion"), "sample": r["sample"],
                "y": int(mistral_data["y"][i]), "score": float(sc),
            })

    with open(out_dir / f"preds_{cond}.jsonl", "w") as f:
        for rec in pred_records:
            f.write(json.dumps(rec) + "\n")
    return res


def safe_cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@torch.inference_mode()
def analyze_hidden_dims(cond, model, data, tok, dev, out_dir, struct_spec, bs=32):
    """Comprehensive hidden-dimension & token-conditioned analysis on matched test split."""
    t0 = time.time()
    model.eval()
    order_key = "orig_ids" if cond.endswith("orig") else "shuf_ids"
    ids_all = data[order_key]
    pad_id = int(tok.pad_token_id)

    te_ix = [i for i, s in enumerate(data["sp"]) if s == "test"]
    N_te = len(te_ix)
    te_y = np.array([data["y"][i] for i in te_ix], dtype=np.int64)
    te_p = [data["pid"][i] for i in te_ix]
    n_s = int((te_y == 1).sum())
    n_u = int((te_y == 0).sum())

    H = int(model.enc.config.hidden_size)
    # Build compact vocab map over all token IDs present in test split
    uniq_tids = sorted({tid for i in te_ix for tid in ids_all[i]})
    tid2v = {tid: v for v, tid in enumerate(uniq_tids)}
    V_act = len(uniq_tids)
    n_tl = len(TOK_LAYERS)

    # Layer-0..22 sample-mean pooled accumulators in float64 (CPU)
    n_layers = 23
    sum_s = np.zeros((n_layers, H), dtype=np.float64)
    sumsq_s = np.zeros((n_layers, H), dtype=np.float64)
    sum_u = np.zeros((n_layers, H), dtype=np.float64)
    sumsq_u = np.zeros((n_layers, H), dtype=np.float64)

    # Cached final layer pooled states P_22 and model logits
    P22 = np.zeros((N_te, H), dtype=np.float32)
    model_logits = np.zeros(N_te, dtype=np.float64)
    max_lhs_hs_diff = 0.0

    # Token-conditioned accumulators on GPU in float32
    tok_sum_s = torch.zeros((n_tl, V_act, H), dtype=torch.float32, device=dev)
    tok_sum_u = torch.zeros((n_tl, V_act, H), dtype=torch.float32, device=dev)
    tok_cnt_s = torch.zeros(V_act, dtype=torch.int64, device=dev)
    tok_cnt_u = torch.zeros(V_act, dtype=torch.int64, device=dev)
    samp_cnt_s = np.zeros(V_act, dtype=np.int64)
    samp_cnt_u = np.zeros(V_act, dtype=np.int64)

    # Precompute sample counts per token
    for loc_i, g_i in enumerate(te_ix):
        y_i = te_y[loc_i]
        u_vs = [tid2v[t] for t in set(ids_all[g_i])]
        if y_i == 1:
            samp_cnt_s[u_vs] += 1
        else:
            samp_cnt_u[u_vs] += 1

    # Lookup tensor from raw token_id -> compact v_idx on GPU
    max_tid = max(uniq_tids)
    lut_cpu = np.full(max_tid + 1, -1, dtype=np.int64)
    for tid, v in tid2v.items():
        lut_cpu[tid] = v
    lut = torch.tensor(lut_cpu, device=dev)

    # Sort local indices by sequence length for speed
    local_order = sorted(range(N_te), key=lambda li: len(ids_all[te_ix[li]]))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    w_t = model.head.weight[0].detach().float()
    b_t = float(model.head.bias[0].detach().float().item())

    for b_loc in iter_batches(local_order, bs, shuffle=False):
        b_glob = [te_ix[li] for li in b_loc]
        inp, att = make_batch_tensors(ids_all, b_glob, pad_id, dev)
        y_b = torch.tensor([te_y[li] for li in b_loc], device=dev, dtype=torch.int64)
        mask_f = att.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp(min=1.0)

        with torch.autocast(**amp):
            out = model.enc(input_ids=inp, attention_mask=att, output_hidden_states=True)
            lhs = out.last_hidden_state
            hs_all = out.hidden_states

        assert len(hs_all) == n_layers, f"Expected {n_layers} hidden states, got {len(hs_all)}"
        lhs_f = lhs.float()
        hs_last_f = hs_all[-1].float()
        diff_val = float((lhs_f - hs_last_f).abs().max().item())
        if diff_val > max_lhs_hs_diff:
            max_lhs_hs_diff = diff_val

        # Exact pooled representation for model.head
        m_dtype = att.unsqueeze(-1).to(lhs.dtype)
        p22_exact = ((lhs * m_dtype).sum(1) / m_dtype.sum(1).clamp(min=1)).float()
        logits_b = model.head(p22_exact)[:, 0].float().cpu().numpy().astype(np.float64)
        p22_cpu = p22_exact.cpu().numpy()

        is_s = (y_b == 1).cpu().numpy()
        is_u = ~is_s
        for j, li in enumerate(b_loc):
            P22[li] = p22_cpu[j]
            model_logits[li] = logits_b[j]

        # Layer-by-layer pooled accumulation
        for l_idx in range(n_layers):
            h_l = lhs_f if l_idx == n_layers - 1 else hs_all[l_idx].float()
            if l_idx == n_layers - 1:
                p_l = p22_cpu.astype(np.float64)
            else:
                p_l = ((h_l * mask_f).sum(dim=1) / denom).cpu().numpy().astype(np.float64)
            if is_s.any():
                ps = p_l[is_s]
                sum_s[l_idx] += ps.sum(axis=0)
                sumsq_s[l_idx] += (ps ** 2).sum(axis=0)
            if is_u.any():
                pu = p_l[is_u]
                sum_u[l_idx] += pu.sum(axis=0)
                sumsq_u[l_idx] += (pu ** 2).sum(axis=0)

        # Token-conditioned accumulation on selected layers
        flat_att = att.reshape(-1) == 1
        flat_v = lut[inp.reshape(-1)[flat_att]]
        flat_y = y_b.unsqueeze(1).expand_as(att).reshape(-1)[flat_att]
        s_tok_m = flat_y == 1
        u_tok_m = ~s_tok_m
        v_s = flat_v[s_tok_m]
        v_u = flat_v[u_tok_m]

        if v_s.numel() > 0:
            tok_cnt_s.index_add_(0, v_s, torch.ones_like(v_s, dtype=torch.int64))
        if v_u.numel() > 0:
            tok_cnt_u.index_add_(0, v_u, torch.ones_like(v_u, dtype=torch.int64))

        for tl_i, l_idx in enumerate(TOK_LAYERS):
            h_l = lhs_f if l_idx == n_layers - 1 else hs_all[l_idx].float()
            h_flat = h_l.reshape(-1, H)[flat_att]
            if v_s.numel() > 0:
                tok_sum_s[tl_i].index_add_(0, v_s, h_flat[s_tok_m])
            if v_u.numel() > 0:
                tok_sum_u[tl_i].index_add_(0, v_u, h_flat[u_tok_m])

    # Exact logit identity check
    w_np = w_t.cpu().numpy().astype(np.float64)
    logit_recomp = P22.astype(np.float64) @ w_np + b_t
    max_logit_err = float(np.max(np.abs(logit_recomp - model_logits)))
    assert max_logit_err < 1e-4, f"{cond}: logit identity error {max_logit_err:.2e} >= 1e-4"

    # Compute layer-by-layer stats (0..22)
    mu_s = sum_s / max(1, n_s)
    mu_u = sum_u / max(1, n_u)
    var_s = np.maximum(0.0, (sumsq_s - (sum_s ** 2) / max(1, n_s)) / max(1, n_s - 1))
    var_u = np.maximum(0.0, (sumsq_u - (sum_u ** 2) / max(1, n_u)) / max(1, n_u - 1))
    pooled_var = ((n_s - 1) * var_s + (n_u - 1) * var_u) / max(1, n_s + n_u - 2)
    pooled_sd = np.sqrt(np.maximum(pooled_var, 0.0))
    delta_h = mu_s - mu_u
    cohens_d = delta_h / np.maximum(pooled_sd, 1e-12)
    se_welch = np.sqrt(np.maximum(var_s / max(1, n_s) + var_u / max(1, n_u), 1e-24))
    welch_t = delta_h / se_welch

    gap_identity_err = float(abs(np.sum(w_np * delta_h[22]) - (model_logits[te_y == 1].mean() - model_logits[te_y == 0].mean())))
    assert gap_identity_err < 1e-4, f"{cond}: logit gap identity error {gap_identity_err:.2e} >= 1e-4"

    layer_summary = []
    for l_idx in range(n_layers):
        dh_l = delta_h[l_idx]
        cd_l = cohens_d[l_idx]
        sq = np.sort(dh_l ** 2)[::-1]
        tot_sq = float(np.sum(sq))
        layer_summary.append({
            "layer": int(l_idx),
            "l2_delta": float(np.linalg.norm(dh_l)),
            "mean_abs_delta": float(np.mean(np.abs(dh_l))),
            "max_abs_delta": float(np.max(np.abs(dh_l))),
            "mean_abs_cohens_d": float(np.mean(np.abs(cd_l))),
            "max_abs_cohens_d": float(np.max(np.abs(cd_l))),
            "top20_energy_share": float(np.sum(sq[:20]) / max(tot_sq, 1e-12)),
        })

    # Move token stats to CPU
    tok_cnt_s_np = tok_cnt_s.cpu().numpy()
    tok_cnt_u_np = tok_cnt_u.cpu().numpy()
    tok_sum_s_np = tok_sum_s.cpu().numpy().astype(np.float64)
    tok_sum_u_np = tok_sum_u.cpu().numpy().astype(np.float64)
    del tok_sum_s, tok_sum_u, tok_cnt_s, tok_cnt_u

    # Shared non-special tokens S: samp_cnt >= MIN_SHARED_SAMPLES in BOTH arms
    is_struct_v = np.array([tid in struct_spec for tid in uniq_tids], dtype=bool)
    shared_v = np.where((~is_struct_v) & (samp_cnt_s >= MIN_SHARED_SAMPLES) & (samp_cnt_u >= MIN_SHARED_SAMPLES))[0]
    non_spec_v = np.where(~is_struct_v)[0]
    tot_ns_s = float(tok_cnt_s_np[non_spec_v].sum())
    tot_ns_u = float(tok_cnt_u_np[non_spec_v].sum())
    cov_s = float(tok_cnt_s_np[shared_v].sum() / max(1.0, tot_ns_s))
    cov_u = float(tok_cnt_u_np[shared_v].sum() / max(1.0, tot_ns_u))

    cnt_s_sh = tok_cnt_s_np[shared_v].astype(np.float64)
    cnt_u_sh = tok_cnt_u_np[shared_v].astype(np.float64)
    p_s = cnt_s_sh / max(1.0, cnt_s_sh.sum())
    p_u = cnt_u_sh / max(1.0, cnt_u_sh.sum())
    p_bar = 0.5 * (p_s + p_u)

    mu_tok_s_sh = tok_sum_s_np[:, shared_v, :] / cnt_s_sh[None, :, None]  # (n_tl, |S|, H)
    mu_tok_u_sh = tok_sum_u_np[:, shared_v, :] / cnt_u_sh[None, :, None]
    d_tok_sh = mu_tok_s_sh - mu_tok_u_sh

    # Layer-0 sanity assertion: static embeddings for identical tokens must match up to fp/bf16 rounding
    l0_max_tok_diff = float(np.max(np.abs(d_tok_sh[0])))
    assert l0_max_tok_diff < 1e-2, f"{cond}: Layer-0 token-conditioned shift {l0_max_tok_diff:.4e} >= 1e-2"

    # Exact Blinder-Oaxaca decomposition over S
    delta_ctx = np.einsum("t,ltd->ld", p_bar, d_tok_sh)  # (n_tl, H)
    delta_comp = np.einsum("t,ltd->ld", p_s - p_u, 0.5 * (mu_tok_s_sh + mu_tok_u_sh))

    tok_decomp_layers = []
    for tl_i, l_idx in enumerate(TOK_LAYERS):
        dh_l = delta_h[l_idx]
        dctx_l = delta_ctx[tl_i]
        dcomp_l = delta_comp[tl_i]
        n_dh2 = float(np.dot(dh_l, dh_l))
        tok_decomp_layers.append({
            "layer": int(l_idx),
            "l2_delta_total": float(np.linalg.norm(dh_l)),
            "l2_delta_ctx": float(np.linalg.norm(dctx_l)),
            "l2_delta_comp": float(np.linalg.norm(dcomp_l)),
            "cos_ctx_total": safe_cosine(dctx_l, dh_l),
            "cos_comp_total": safe_cosine(dcomp_l, dh_l),
            "proj_ctx_share": float(np.dot(dctx_l, dh_l) / max(n_dh2, 1e-12)),
            "proj_comp_share": float(np.dot(dcomp_l, dh_l) / max(n_dh2, 1e-12)),
            "mean_abs_tok_delta": float(np.mean(np.abs(d_tok_sh[tl_i]))),
            "weighted_mean_abs_tok_delta": float(np.sum(p_bar * np.mean(np.abs(d_tok_sh[tl_i]), axis=1))),
        })

    # Special tokens [CLS] and [SEP] shifts at L22
    special_shifts = {}
    for sname, stid in [("CLS", tok.cls_token_id), ("SEP", tok.sep_token_id)]:
        if stid is not None and stid in tid2v:
            sv = tid2v[stid]
            if tok_cnt_s_np[sv] > 0 and tok_cnt_u_np[sv] > 0:
                ms_v = tok_sum_s_np[-1, sv] / tok_cnt_s_np[sv]
                mu_v = tok_sum_u_np[-1, sv] / tok_cnt_u_np[sv]
                dv = ms_v - mu_v
                special_shifts[sname] = {
                    "l2_delta": float(np.linalg.norm(dv)),
                    "cos_with_total_delta22": safe_cosine(dv, delta_h[22]),
                    "w_dot_delta": float(np.dot(w_np, dv)),
                    "count_steer": int(tok_cnt_s_np[sv]),
                    "count_unsteered": int(tok_cnt_u_np[sv]),
                }

    # Classification head analysis at L22
    dh22 = delta_h[22]
    cd22 = cohens_d[22]
    contrib = w_np * dh22
    tot_gap = float(np.sum(contrib))
    rank_contrib_order = np.argsort(np.abs(contrib))[::-1]
    rank_contrib_map = {int(d): int(rk + 1) for rk, d in enumerate(rank_contrib_order)}

    top20_delta = np.argsort(np.abs(dh22))[::-1][:20]
    top20_cohens = np.argsort(np.abs(cd22))[::-1][:20]
    top20_contrib = rank_contrib_order[:20]

    # Concentration of positive logit contributions
    pos_c = np.sort(np.maximum(contrib, 0.0))[::-1]
    pos_sum = float(pos_c.sum())
    pos_cum = np.cumsum(pos_c) / max(pos_sum, 1e-12)
    def min_k(frac):
        hits = np.where(pos_cum >= frac)[0]
        return int(hits[0] + 1) if len(hits) > 0 else int(H)

    # Pre-decode shared token strings once
    shared_tids = [int(uniq_tids[v]) for v in shared_v]
    shared_strs = [tok.decode([tid]) for tid in shared_tids]
    mu_s22_sh = mu_tok_s_sh[-1]  # (|S|, H)
    mu_u22_sh = mu_tok_u_sh[-1]
    d22_sh = d_tok_sh[-1]

    def fmt_tok_entry(si, d):
        v = int(shared_v[si])
        cs = int(tok_cnt_s_np[v])
        cu = int(tok_cnt_u_np[v])
        ss = int(samp_cnt_s[v])
        su = int(samp_cnt_u[v])
        return {
            "token_id": shared_tids[si],
            "token_str": shared_strs[si],
            "delta_act": float(d22_sh[si, d]),
            "mean_steer": float(mu_s22_sh[si, d]),
            "mean_unsteered": float(mu_u22_sh[si, d]),
            "tok_count_steer": cs,
            "tok_count_unsteered": cu,
            "tok_rate_per_10k_steer": float(1e4 * cs / max(1.0, tot_ns_s)),
            "tok_rate_per_10k_unsteered": float(1e4 * cu / max(1.0, tot_ns_u)),
            "sample_count_steer": ss,
            "sample_count_unsteered": su,
            "sample_frac_steer": float(ss / max(1, n_s)),
            "sample_frac_unsteered": float(su / max(1, n_u)),
            "p_bar_weighted_delta": float(p_bar[si] * d22_sh[si, d]),
        }

    top20_details = []
    for rk, d_idx in enumerate(top20_delta):
        d = int(d_idx)
        sgn = 1.0 if dh22[d] >= 0 else -1.0
        auc_1d = float(roc_auc_score(te_y, sgn * P22[:, d]))
        signed_tok_d = sgn * d22_sh[:, d]
        top_si_raw = np.argsort(signed_tok_d)[::-1][:10]
        top_si_wt = np.argsort(p_bar * signed_tok_d)[::-1][:10]
        top20_details.append({
            "rank": rk + 1,
            "dim": d,
            "delta_h": float(dh22[d]),
            "cohens_d": float(cd22[d]),
            "welch_t": float(welch_t[22, d]),
            "single_dim_auroc": auc_1d,
            "mu_s": float(mu_s[22, d]),
            "mu_u": float(mu_u[22, d]),
            "w_d": float(w_np[d]),
            "logit_contrib": float(contrib[d]),
            "logit_share": float(contrib[d] / tot_gap) if abs(tot_gap) > 1e-12 else 0.0,
            "sign_agrees_with_head": bool(contrib[d] > 0),
            "rank_by_logit_contrib": rank_contrib_map[d],
            "delta_ctx": float(delta_ctx[-1, d]),
            "delta_comp": float(delta_comp[-1, d]),
            "delta_h_layers": [float(delta_h[l, d]) for l in range(n_layers)],
            "top10_tokens_by_delta": [fmt_tok_entry(int(si), d) for si in top_si_raw],
            "top10_tokens_by_weighted_delta": [fmt_tok_entry(int(si), d) for si in top_si_wt],
        })

    # Causal mean-ablation on cached P_22
    grand_mean = P22.mean(axis=0).astype(np.float64)
    P22_centered = P22.astype(np.float64) - grand_mean[None, :]
    base_const = float(grand_mean @ w_np + b_t)

    def eval_dim_mask(keep_mask):
        sc = (P22_centered * (w_np * keep_mask)[None, :]).sum(axis=1) + base_const
        raw_k1 = float(roc_auc_score(te_y, sc))
        summ = summarize_binary(sc.tolist(), te_y.tolist(), te_p, ks=[5, 20], B=200)
        return {"raw_k1_auc": raw_k1, "k5": summ["k5"]["auc"], "k20": summ["k20"]["auc"]}

    all_ones = np.ones(H, dtype=np.float64)
    m_abl_d = all_ones.copy(); m_abl_d[top20_delta] = 0.0
    m_only_d = np.zeros(H, dtype=np.float64); m_only_d[top20_delta] = 1.0
    m_abl_c = all_ones.copy(); m_abl_c[top20_contrib] = 0.0
    m_only_c = np.zeros(H, dtype=np.float64); m_only_c[top20_contrib] = 1.0

    rng_ab = np.random.default_rng(0)
    rand_k1, rand_k5, rand_k20 = [], [], []
    for _ in range(20):
        r_dims = rng_ab.choice(H, size=20, replace=False)
        mr = all_ones.copy(); mr[r_dims] = 0.0
        er = eval_dim_mask(mr)
        rand_k1.append(er["raw_k1_auc"]); rand_k5.append(er["k5"]); rand_k20.append(er["k20"])

    ablations = {
        "intact": eval_dim_mask(all_ones),
        "ablate_top20_delta": eval_dim_mask(m_abl_d),
        "only_top20_delta": eval_dim_mask(m_only_d),
        "ablate_top20_contrib": eval_dim_mask(m_abl_c),
        "only_top20_contrib": eval_dim_mask(m_only_c),
        "ablate_random20_mean": {
            "raw_k1_auc": float(np.mean(rand_k1)),
            "k5": float(np.mean(rand_k5)),
            "k20": float(np.mean(rand_k20)),
        },
        "ablate_random20_std": {
            "raw_k1_auc": float(np.std(rand_k1)),
            "k5": float(np.std(rand_k5)),
            "k20": float(np.std(rand_k20)),
        },
    }

    # Head summary
    pr_abs, pr_abs_p = pearsonr(np.abs(dh22), np.abs(w_np))
    sr_abs, sr_abs_p = spearmanr(np.abs(dh22), np.abs(w_np))
    pr_sgn, _ = pearsonr(dh22, w_np)
    sr_sgn, _ = spearmanr(dh22, w_np)
    head_summary = {
        "bias": float(b_t),
        "w_l2_norm": float(np.linalg.norm(w_np)),
        "mean_logit_steer": float(model_logits[te_y == 1].mean()),
        "mean_logit_unsteered": float(model_logits[te_y == 0].mean()),
        "total_logit_gap": tot_gap,
        "exact_logit_max_err": max_logit_err,
        "gap_identity_err": gap_identity_err,
        "cos_w_delta22": safe_cosine(w_np, dh22),
        "cos_w_cohens22": safe_cosine(w_np, cd22),
        "pearson_abs_delta_abs_w": float(pr_abs),
        "pearson_abs_p": float(pr_abs_p),
        "spearman_abs_delta_abs_w": float(sr_abs),
        "spearman_abs_p": float(sr_abs_p),
        "pearson_signed_delta_w": float(pr_sgn),
        "spearman_signed_delta_w": float(sr_sgn),
        "top20_delta_sign_agree_count": int(np.sum(contrib[top20_delta] > 0)),
        "top20_delta_net_logit_share": float(np.sum(contrib[top20_delta]) / tot_gap) if abs(tot_gap) > 1e-12 else 0.0,
        "top20_delta_abs_contrib_share": float(np.sum(np.abs(contrib[top20_delta])) / max(np.sum(np.abs(contrib)), 1e-12)),
        "top20_contrib_net_logit_share": float(np.sum(contrib[top20_contrib]) / tot_gap) if abs(tot_gap) > 1e-12 else 0.0,
        "top20_contrib_abs_contrib_share": float(np.sum(np.abs(contrib[top20_contrib])) / max(np.sum(np.abs(contrib)), 1e-12)),
        "overlap_top20_delta_and_contrib": int(len(set(top20_delta.tolist()) & set(top20_contrib.tolist()))),
        "min_k_pos_contrib_50pct": min_k(0.50),
        "min_k_pos_contrib_80pct": min_k(0.80),
        "min_k_pos_contrib_90pct": min_k(0.90),
        "sum_pos_contrib": float(pos_sum),
        "sum_neg_contrib": float(np.sum(np.minimum(contrib, 0.0))),
        "ablations": ablations,
    }

    # Head-projected per-token contextual shift vector at L22 (for orig vs shuf correlation)
    head_tok_delta22 = {int(shared_tids[si]): float(np.dot(w_np, d22_sh[si])) for si in range(len(shared_tids))}

    # Save npz artifact
    np.savez_compressed(
        out_dir / f"dims_{cond}.npz",
        delta_h=delta_h.astype(np.float32),
        cohens_d=cohens_d.astype(np.float32),
        welch_t=welch_t.astype(np.float32),
        mu_s=mu_s.astype(np.float32),
        mu_u=mu_u.astype(np.float32),
        w=w_np.astype(np.float32),
        b=np.array([b_t], dtype=np.float32),
        tok_layers=np.array(TOK_LAYERS, dtype=np.int32),
        delta_ctx=delta_ctx.astype(np.float32),
        delta_comp=delta_comp.astype(np.float32),
    )

    elapsed = float(time.time() - t0)
    print(
        f"[{cond} DIMS] {elapsed:.1f}s | err={max_logit_err:.2e} l0_tok_diff={l0_max_tok_diff:.2e} "
        f"| |S|={len(shared_v)} cov=({cov_s:.3f}/{cov_u:.3f}) "
        f"| ctx_share22={tok_decomp_layers[-1]['proj_ctx_share']:.3f} "
        f"| head cos(w,dh)={head_summary['cos_w_delta22']:.3f} top20d_share={head_summary['top20_delta_net_logit_share']:.3f} "
        f"| abl_top20d={ablations['ablate_top20_delta']['raw_k1_auc']:.4f} only_top20d={ablations['only_top20_delta']['raw_k1_auc']:.4f}",
        flush=True,
    )

    summary = {
        "n_test": int(N_te),
        "n_steer": int(n_s),
        "n_unsteered": int(n_u),
        "max_lhs_hs_diff": max_lhs_hs_diff,
        "l0_max_tok_diff": l0_max_tok_diff,
        "n_vocab_test": int(V_act),
        "n_shared_tokens": int(len(shared_v)),
        "shared_tok_coverage_steer": cov_s,
        "shared_tok_coverage_unsteered": cov_u,
        "layer_summary": layer_summary,
        "tok_decomp_layers": tok_decomp_layers,
        "special_token_shifts_L22": special_shifts,
        "top20_delta_dims": top20_details,
        "top20_cohens_d_dims": [int(x) for x in top20_cohens.tolist()],
        "top20_contrib_dims": [int(x) for x in top20_contrib.tolist()],
        "top50_delta_dims": [int(x) for x in np.argsort(np.abs(dh22))[::-1][:50].tolist()],
        "head": head_summary,
        "elapsed_s": elapsed,
    }
    aux = {
        "delta_h": delta_h,
        "cohens_d": cohens_d,
        "w": w_np,
        "contrib": contrib,
        "head_tok_delta22": head_tok_delta22,
        "d22_sh": d22_sh,
        "shared_tids": shared_tids,
    }
    return summary, aux


def compare_orig_vs_shuf(level, res_o, aux_o, res_s, aux_s, eval_o, eval_s):
    def overlap(a, b):
        sa, sb = set(a), set(b)
        inter = sorted(sa & sb)
        jacc = len(inter) / max(1, len(sa | sb))
        return {"count": len(inter), "jaccard": float(jacc), "dims": inter}

    layer_cmp = []
    for l_idx in range(23):
        no = float(np.linalg.norm(aux_o["delta_h"][l_idx]))
        ns = float(np.linalg.norm(aux_s["delta_h"][l_idx]))
        layer_cmp.append({
            "layer": int(l_idx),
            "cos_delta_h": safe_cosine(aux_o["delta_h"][l_idx], aux_s["delta_h"][l_idx]),
            "cos_cohens_d": safe_cosine(aux_o["cohens_d"][l_idx], aux_s["cohens_d"][l_idx]),
            "norm_ratio_shuf_over_orig": float(ns / max(no, 1e-12)),
        })

    # Shared token correlation of head-projected contextual shift w^T Δh_{22|t}
    common_tids = sorted(set(aux_o["head_tok_delta22"]) & set(aux_s["head_tok_delta22"]))
    v_o = np.array([aux_o["head_tok_delta22"][t] for t in common_tids], dtype=np.float64)
    v_s = np.array([aux_s["head_tok_delta22"][t] for t in common_tids], dtype=np.float64)
    pr_ht, pr_ht_p = pearsonr(v_o, v_s) if len(common_tids) > 2 else (0.0, 1.0)
    sr_ht, _ = spearmanr(v_o, v_s) if len(common_tids) > 2 else (0.0, 1.0)

    # Per-dim token-delta correlation on overlapping top-20 |Δh| dims (if any)
    t20_o = [x["dim"] for x in res_o["top20_delta_dims"]]
    t20_s = [x["dim"] for x in res_s["top20_delta_dims"]]
    ov_t20 = sorted(set(t20_o) & set(t20_s))
    tid_idx_o = {t: i for i, t in enumerate(aux_o["shared_tids"])}
    tid_idx_s = {t: i for i, t in enumerate(aux_s["shared_tids"])}
    oi = [tid_idx_o[t] for t in common_tids]
    si = [tid_idx_s[t] for t in common_tids]
    ov_dim_tok_corr = {}
    for d in ov_t20:
        r_val, _ = pearsonr(aux_o["d22_sh"][oi, d], aux_s["d22_sh"][si, d])
        ov_dim_tok_corr[str(d)] = float(r_val)

    ctx_cmp = []
    for lo, ls in zip(res_o["tok_decomp_layers"], res_s["tok_decomp_layers"]):
        ctx_cmp.append({
            "layer": int(lo["layer"]),
            "l2_ctx_orig": lo["l2_delta_ctx"],
            "l2_ctx_shuf": ls["l2_delta_ctx"],
            "ctx_ratio_shuf_over_orig": float(ls["l2_delta_ctx"] / max(lo["l2_delta_ctx"], 1e-12)),
            "l2_comp_orig": lo["l2_delta_comp"],
            "l2_comp_shuf": ls["l2_delta_comp"],
            "proj_ctx_share_orig": lo["proj_ctx_share"],
            "proj_ctx_share_shuf": ls["proj_ctx_share"],
            "mean_abs_tok_delta_orig": lo["mean_abs_tok_delta"],
            "mean_abs_tok_delta_shuf": ls["mean_abs_tok_delta"],
        })

    return {
        "level": level,
        "cross_order_auroc_pooled_LQm": {
            "orig_to_orig": {"raw_k1": eval_o["orig"]["pooled_LQm"]["raw_k1_auc"], "k5": eval_o["orig"]["pooled_LQm"]["k5"]["auc"], "k20": eval_o["orig"]["pooled_LQm"]["k20"]["auc"]},
            "orig_to_shuf": {"raw_k1": eval_o["shuf"]["pooled_LQm"]["raw_k1_auc"], "k5": eval_o["shuf"]["pooled_LQm"]["k5"]["auc"], "k20": eval_o["shuf"]["pooled_LQm"]["k20"]["auc"]},
            "shuf_to_shuf": {"raw_k1": eval_s["shuf"]["pooled_LQm"]["raw_k1_auc"], "k5": eval_s["shuf"]["pooled_LQm"]["k5"]["auc"], "k20": eval_s["shuf"]["pooled_LQm"]["k20"]["auc"]},
            "shuf_to_orig": {"raw_k1": eval_s["orig"]["pooled_LQm"]["raw_k1_auc"], "k5": eval_s["orig"]["pooled_LQm"]["k5"]["auc"], "k20": eval_s["orig"]["pooled_LQm"]["k20"]["auc"]},
        },
        "head_cos_w_orig_shuf": safe_cosine(aux_o["w"], aux_s["w"]),
        "head_cos_contrib_orig_shuf": safe_cosine(aux_o["contrib"], aux_s["contrib"]),
        "overlaps_L22": {
            "top20_delta": overlap(t20_o, t20_s),
            "top20_cohens_d": overlap(res_o["top20_cohens_d_dims"], res_s["top20_cohens_d_dims"]),
            "top20_contrib": overlap(res_o["top20_contrib_dims"], res_s["top20_contrib_dims"]),
            "top50_delta": overlap(res_o["top50_delta_dims"], res_s["top50_delta_dims"]),
        },
        "head_tok_delta22_corr": {
            "n_common_shared_tokens": len(common_tids),
            "pearson_r": float(pr_ht),
            "pearson_p": float(pr_ht_p),
            "spearman_rho": float(sr_ht),
        },
        "overlapping_top20_delta_tok_corr": ov_dim_tok_corr,
        "layer_comparison": layer_cmp,
        "tok_decomp_comparison": ctx_cmp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/bert_tokshuf_dims"))
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps_file", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = args.steps_file or str(out_dir / "STEPS")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "CUDA GPU required for full training + hidden dim analysis"
    print(f"Device: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB", flush=True)
    log_step(steps_file, "START")

    lex_path = str(ROOT / "experiments/phase0/lexicon.json")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    struct_spec = {
        int(tid) for tid in (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, tok.bos_token_id, tok.eos_token_id)
        if tid is not None
    }
    assert tok.mask_token_id not in struct_spec, "[MASK] must NOT be in STRUCT_SPEC"
    print(f"STRUCT_SPEC={sorted(struct_spec)} | mask_token_id={tok.mask_token_id} (shuffled with content)", flush=True)

    datasets = {
        "L2": load_and_tokenize(ROOT / "runs/paper/clean1024_hardening/joint_LQm_L2_1024.jsonl", "L2", tok, lex_path, args.max_len, struct_spec),
        "L0": load_and_tokenize(ROOT / "runs/paper/clean1024_hardening/joint_LQm_L0_1024.jsonl", "L0", tok, lex_path, args.max_len, struct_spec),
    }
    mistral_evals = {
        "L2": load_and_tokenize(ROOT / "runs/paper/clean1024_hardening/eval_mistral_L2.jsonl", "L2", tok, lex_path, args.max_len, struct_spec, is_eval_only=True),
        "L0": load_and_tokenize(ROOT / "runs/paper/clean1024_hardening/eval_mistral_L0.jsonl", "L0", tok, lex_path, args.max_len, struct_spec, is_eval_only=True),
    }

    tfidf_baselines = {
        lvl: run_tfidf_token_baseline(datasets[lvl], mistral_evals[lvl], struct_spec, lvl)
        for lvl in ("L2", "L0")
    }
    log_step(steps_file, "DONE_TFIDF")

    conds = ["L2_orig", "L2_shuf", "L0_orig", "L0_shuf"]
    eval_results = {}
    train_logs = {}
    dim_results = {}
    dim_aux = {}

    for cond in conds:
        lvl = cond.split("_")[0]
        model, tr_log = train_one_condition(cond, datasets[lvl], tok, dev, out_dir, args, steps_file)
        train_logs[cond] = tr_log
        eval_results[cond] = evaluate_condition(cond, model, datasets[lvl], mistral_evals[lvl], tok, dev, out_dir, args)
        d_res, d_aux = analyze_hidden_dims(cond, model, datasets[lvl], tok, dev, out_dir, struct_spec, bs=args.eval_bs)
        dim_results[cond] = d_res
        dim_aux[cond] = d_aux
        del model
        torch.cuda.empty_cache()

    log_step(steps_file, "DONE_DIMS")

    comparisons = {
        "L2": compare_orig_vs_shuf("L2", dim_results["L2_orig"], dim_aux["L2_orig"], dim_results["L2_shuf"], dim_aux["L2_shuf"], eval_results["L2_orig"], eval_results["L2_shuf"]),
        "L0": compare_orig_vs_shuf("L0", dim_results["L0_orig"], dim_aux["L0_orig"], dim_results["L0_shuf"], dim_aux["L0_shuf"], eval_results["L0_orig"], eval_results["L0_shuf"]),
    }

    payload = {
        "config": {
            "model": MODEL_NAME,
            "max_len": args.max_len,
            "bs": args.bs,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "struct_spec_ids": sorted(struct_spec),
            "mask_token_id": int(tok.mask_token_id) if tok.mask_token_id is not None else None,
            "tok_layers": TOK_LAYERS,
            "min_shared_samples": MIN_SHARED_SAMPLES,
            "shuffle_stats": {
                lvl: {
                    "changed_frac": datasets[lvl]["shuffle_changed_frac"],
                    "n_mask_tok": datasets[lvl]["n_mask_tok"],
                    "n_rows": len(datasets[lvl]["rows"]),
                }
                for lvl in ("L2", "L0")
            },
        },
        "tfidf_token_id_baselines": tfidf_baselines,
        "train_logs": train_logs,
        "eval_auroc": eval_results,
        "hidden_dims": dim_results,
        "orig_vs_shuf_comparison": comparisons,
    }

    json_text = json.dumps(payload, indent=2, allow_nan=False)
    assert "NaN" not in json_text and "Infinity" not in json_text, "Found NaN/Infinity in results JSON"
    out_json = out_dir / "results.json"
    with open(out_json, "w") as f:
        f.write(json_text)
    print(f"Wrote {out_json} ({len(json_text)/1024:.1f} KB) — zero NaN/Infinity verified.", flush=True)
    log_step(steps_file, "ALL_DONE")


if __name__ == "__main__":
    main()

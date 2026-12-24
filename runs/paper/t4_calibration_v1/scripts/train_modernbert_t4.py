"""Standalone ModernBERT-base trainer for t4_calibration_v1 (zero repo imports).

Protocol:
- Exact Clf architecture from src/train_bert.py (masked mean pooling + nn.Linear(hidden, 4))
- Exact hyperparameters from src/endstateA_supervised_decoding_ladder.py:
    max_len=1024, bs=16, eval_bs=32, epochs=3, AdamW(lr=3e-5, weight_decay=0.01),
    6% linear warmup + linear decay, grad_clip=1.0, class-weighted CrossEntropyLoss,
    bf16 autocast, megabatch length-bucketing (mega = bs * 16).
- For src in [Llama, Qwen] and seed in [0, 1, 2]:
    1. Inner model selection on inner_train (60p) -> inner_val (15p) over 3 epochs.
       Choose best_ep by inner_val macro_ovr_auroc (first maximum breaks ties).
    2. Refit from scratch on all 75 train prompts with same seed, preserving the
       3-epoch LR schedule (steps = 3 * ceil(len(tr_75)/16)), stopping after epoch best_ep.
    3. Predict raw 4-class logits on source cal (24p), test_Llama (28p), test_Qwen (28p).
- Prints SUCCESS on final line after all 6 files pass strict JSON and alignment checks.
"""
import gzip
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import model_info
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "answerdotai/ModernBERT-base"
EMOS = ["afraid", "calm", "desperation", "happy"]
SOURCES = ["Llama", "Qwen"]
SEEDS = [0, 1, 2]
MAX_LEN = 1024
BS = 16
EVAL_BS = 32
EPOCHS = 3
LR = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.06
GRAD_CLIP = 1.0


class Clf(nn.Module):
    def __init__(self, name, n_out=4, revision=None):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, revision=revision)
        hid = self.enc.config.hidden_size if hasattr(self.enc.config, "hidden_size") else self.enc.config.d_model
        self.head = nn.Linear(hid, n_out)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.head(((h * m).sum(1) / m.sum(1).clamp(min=1)).float())


def strict_json_dumps(obj):
    txt = json.dumps(obj, allow_nan=False)
    assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    return txt


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def iter_batches(idx, bs, shuffle=False, lengths=None):
    arr = list(idx)
    if shuffle:
        random.shuffle(arr)
        if lengths is not None:
            mega = bs * 16
            chunks = []
            for i in range(0, len(arr), mega):
                sub = sorted(arr[i:i + mega], key=lambda j: lengths[j])
                for k in range(0, len(sub), bs):
                    chunks.append(sub[k:k + bs])
            random.shuffle(chunks)
            for ch in chunks:
                yield ch
            return
    for i in range(0, len(arr), bs):
        yield arr[i:i + bs]


def make_batch_tensors(ids_list, indices, pad_id, dev):
    seqs = [ids_list[i] for i in indices]
    max_l = max(len(x) for x in seqs)
    b = len(seqs)
    inp = np.full((b, max_l), pad_id, dtype=np.int64)
    att = np.zeros((b, max_l), dtype=np.int64)
    for bi, seq in enumerate(seqs):
        n = len(seq)
        inp[bi, :n] = seq
        att[bi, :n] = 1
    return torch.tensor(inp, device=dev), torch.tensor(att, device=dev)


@torch.inference_mode()
def predict_logits(model, ids_list, indices, pad_id, dev, bs=EVAL_BS):
    model.eval()
    order = sorted(indices, key=lambda i: len(ids_list[i]))
    out = {}
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    for b in iter_batches(order, bs, shuffle=False):
        inp, att = make_batch_tensors(ids_list, b, pad_id, dev)
        with torch.autocast(**amp):
            lo = model(inp, att).float().cpu().numpy()
        for idx, val in zip(b, lo):
            out[idx] = val
    return np.stack([out[i] for i in indices], axis=0).astype(np.float64)


def make_optimizer_sched(model, n_train, epochs_for_sched=EPOCHS):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = epochs_for_sched * math.ceil(n_train / BS)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, s / max(1, WARMUP_FRAC * total_steps)) * max(0.0, (total_steps - s) / max(1, total_steps)),
    )
    return opt, sched, total_steps


def make_loss_fn(ys, dev):
    cnts = Counter(ys)
    tot = len(ys)
    ws = [tot / (4.0 * max(cnts[c], 1)) for c in range(4)]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(ws, dtype=torch.float32, device=dev))
    return loss_fn, {str(c): int(cnts[c]) for c in range(4)}, [float(w) for w in ws]


def main():
    t_all = time.time()
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[T4-BERT] device={dev} model={MODEL_NAME} seeds={SEEDS}", flush=True)

    # Pin and record exact HF model commit hash before training
    try:
        info = model_info(MODEL_NAME)
        model_rev = info.sha
    except Exception as e:
        print(f"[T4-BERT] WARN model_info failed: {e}", flush=True)
        model_rev = None

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=model_rev)
    pad_id = int(tok.pad_token_id)

    # Download weights once and confirm resolved commit hash
    tmp_model = AutoModel.from_pretrained(MODEL_NAME, revision=model_rev)
    cfg_commit = getattr(tmp_model.config, "_commit_hash", None)
    del tmp_model
    if model_rev is None:
        model_rev = cfg_commit

    rev_meta = {
        "model_name": MODEL_NAME,
        "hf_model_sha": model_rev,
        "config_commit_hash": cfg_commit,
        "tokenizer_class": tok.__class__.__name__,
        "tokenizer_vocab_size": len(tok),
        "pad_token_id": pad_id,
        "hyperparams": {
            "max_len": MAX_LEN,
            "bs": BS,
            "eval_bs": EVAL_BS,
            "epochs_inner": EPOCHS,
            "epochs_sched_refit": EPOCHS,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "warmup_frac": WARMUP_FRAC,
            "grad_clip": GRAD_CLIP,
            "seeds": SEEDS,
        },
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "model_revision.json").write_text(strict_json_dumps(rev_meta))
    print(f"[T4-BERT] Pinned model revision: {model_rev}", flush=True)

    # Load masked inputs
    with gzip.open("t4_masked_inputs.json.gz", "rt", encoding="utf-8") as gz:
        ds = json.load(gz)
    assert ds["label_order"] == EMOS
    rows = ds["rows"]

    # Partition rows cleanly and preserve exact row_idx order
    by_fam_sp = {}
    for fam in SOURCES:
        for sp in ("train", "val", "test"):
            sub = sorted(
                [r for r in rows if r["family"] == fam and r["split"] == sp],
                key=lambda x: x["row_idx"],
            )
            assert [r["row_idx"] for r in sub] == list(range(len(sub))), f"Bad row_idx for {fam}/{sp}"
            by_fam_sp[(fam, sp)] = sub

    # Pre-tokenize once
    tok_cache = {}
    for fam in SOURCES:
        for sp in ("train", "val", "test"):
            sub = by_fam_sp[(fam, sp)]
            texts = [r["masked_text"] for r in sub]
            ids = []
            for s in range(0, len(texts), 512):
                enc = tok(
                    texts[s:s + 512],
                    truncation=True,
                    max_length=MAX_LEN,
                    add_special_tokens=True,
                    padding=False,
                )
                ids.extend(enc["input_ids"])
            tok_cache[(fam, sp)] = ids
            lens = [len(x) for x in ids]
            print(
                f"[TOK] {fam}/{sp}: n={len(ids)} mean={np.mean(lens):.1f} p95={np.percentile(lens,95):.0f} "
                f"max={max(lens)} trunc={sum(1 for l in lens if l >= MAX_LEN)}",
                flush=True,
            )

    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    expected_files = []
    for src in SOURCES:
        tr_all_rows = by_fam_sp[(src, "train")]
        tr_all_ids = tok_cache[(src, "train")]
        tr_all_y = [int(r["y"]) for r in tr_all_rows]
        tr_all_lens = [len(x) for x in tr_all_ids]

        in_tr_ix = [i for i, r in enumerate(tr_all_rows) if r["inner_split"] == "inner_train"]
        in_va_ix = [i for i, r in enumerate(tr_all_rows) if r["inner_split"] == "inner_val"]
        assert len({tr_all_rows[i]["prompt_id"] for i in in_tr_ix}) == 60
        assert len({tr_all_rows[i]["prompt_id"] for i in in_va_ix}) == 15
        assert {tr_all_rows[i]["prompt_id"] for i in in_tr_ix}.isdisjoint(
            {tr_all_rows[i]["prompt_id"] for i in in_va_ix}
        )
        in_tr_ids = [tr_all_ids[i] for i in in_tr_ix]
        in_tr_y = [tr_all_y[i] for i in in_tr_ix]
        in_tr_lens = [len(x) for x in in_tr_ids]
        in_va_ids = [tr_all_ids[i] for i in in_va_ix]
        in_va_y = [tr_all_y[i] for i in in_va_ix]

        cal_rows = by_fam_sp[(src, "val")]
        cal_ids = tok_cache[(src, "val")]
        te_llama_rows = by_fam_sp[("Llama", "test")]
        te_llama_ids = tok_cache[("Llama", "test")]
        te_qwen_rows = by_fam_sp[("Qwen", "test")]
        te_qwen_ids = tok_cache[("Qwen", "test")]

        for seed in SEEDS:
            out_p = out_dir / f"modernbert_{src}_seed{seed}.json"
            expected_files.append(out_p)
            if out_p.exists():
                print(f"[T4-BERT] SKIP existing {out_p.name}", flush=True)
                continue

            t0 = time.time()
            # ---------------- Phase A: Inner model selection (60p -> 15p) ----------------
            set_all_seeds(seed)
            model = Clf(MODEL_NAME, 4, revision=model_rev).to(dev)
            opt, sched, inner_steps = make_optimizer_sched(model, len(in_tr_y), epochs_for_sched=EPOCHS)
            loss_fn, inner_cnts, inner_ws = make_loss_fn(in_tr_y, dev)

            best_val = -1.0
            best_ep = -1
            inner_log = []
            tr_idx_list = list(range(len(in_tr_y)))
            va_idx_list = list(range(len(in_va_y)))

            for ep in range(EPOCHS):
                model.train()
                tot_loss = 0.0
                n_steps = 0
                lr_start = float(sched.get_last_lr()[0])
                for b in iter_batches(tr_idx_list, BS, shuffle=True, lengths=in_tr_lens):
                    inp, att = make_batch_tensors(in_tr_ids, b, pad_id, dev)
                    tgt = torch.tensor([in_tr_y[i] for i in b], device=dev, dtype=torch.long)
                    with torch.autocast(**amp):
                        lo = model(inp, att)
                    loss = loss_fn(lo.float(), tgt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    tot_loss += float(loss.item())
                    n_steps += 1
                lr_end = float(sched.get_last_lr()[0])

                va_lo = predict_logits(model, in_va_ids, va_idx_list, pad_id, dev, bs=EVAL_BS)
                va_pr = softmax(va_lo, axis=-1)
                va_ovr = float(roc_auc_score(in_va_y, va_pr, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
                va_preds = np.argmax(va_pr, axis=1)
                va_acc = float(np.mean(va_preds == np.array(in_va_y)))
                va_f1 = float(f1_score(in_va_y, va_preds, average="macro", labels=[0, 1, 2, 3], zero_division=0))

                ep_rec = {
                    "epoch": ep,
                    "n_steps": n_steps,
                    "lr_start": lr_start,
                    "lr_end": lr_end,
                    "train_loss": tot_loss / max(1, n_steps),
                    "inner_val_macro_ovr_auroc": va_ovr,
                    "inner_val_acc": va_acc,
                    "inner_val_macro_f1": va_f1,
                }
                inner_log.append(ep_rec)
                print(
                    f"  [INNER {src} s={seed}] ep={ep} loss={ep_rec['train_loss']:.4f} "
                    f"ovr={va_ovr:.4f} acc={va_acc:.4f} f1={va_f1:.4f} lr_end={lr_end:.2e}",
                    flush=True,
                )
                if va_ovr > best_val:  # strict > => first max breaks ties
                    best_val = va_ovr
                    best_ep = ep

            del model, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # ---------------- Phase B: Refit from scratch on all 75 train prompts ----------------
            # Preserve exact 3-epoch LR schedule when stopping at epoch best_ep!
            set_all_seeds(seed)
            model = Clf(MODEL_NAME, 4, revision=model_rev).to(dev)
            opt, sched, refit_sched_steps = make_optimizer_sched(model, len(tr_all_y), epochs_for_sched=EPOCHS)
            loss_fn, full_cnts, full_ws = make_loss_fn(tr_all_y, dev)

            refit_log = []
            full_idx_list = list(range(len(tr_all_y)))
            n_refit_epochs = best_ep + 1
            for ep in range(n_refit_epochs):
                model.train()
                tot_loss = 0.0
                n_steps = 0
                lr_start = float(sched.get_last_lr()[0])
                for b in iter_batches(full_idx_list, BS, shuffle=True, lengths=tr_all_lens):
                    inp, att = make_batch_tensors(tr_all_ids, b, pad_id, dev)
                    tgt = torch.tensor([tr_all_y[i] for i in b], device=dev, dtype=torch.long)
                    with torch.autocast(**amp):
                        lo = model(inp, att)
                    loss = loss_fn(lo.float(), tgt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    tot_loss += float(loss.item())
                    n_steps += 1
                lr_end = float(sched.get_last_lr()[0])
                r_rec = {
                    "epoch": ep,
                    "n_steps": n_steps,
                    "lr_start": lr_start,
                    "lr_end": lr_end,
                    "train_loss": tot_loss / max(1, n_steps),
                }
                refit_log.append(r_rec)
                print(
                    f"  [REFIT {src} s={seed}] ep={ep}/{n_refit_epochs - 1} loss={r_rec['train_loss']:.4f} "
                    f"lr={lr_start:.2e}->{lr_end:.2e} (sched_steps={refit_sched_steps})",
                    flush=True,
                )

            # ---------------- Phase C: Predict cal + both test families ----------------
            splits_out = {}
            for sname, srows, sids in [
                (f"cal_{src}", cal_rows, cal_ids),
                ("test_Llama", te_llama_rows, te_llama_ids),
                ("test_Qwen", te_qwen_rows, te_qwen_ids),
            ]:
                ix = list(range(len(srows)))
                lo_arr = predict_logits(model, sids, ix, pad_id, dev, bs=EVAL_BS)
                assert lo_arr.shape == (len(srows), 4)
                assert np.isfinite(lo_arr).all(), f"Non-finite logits in {src}/s{seed}/{sname}"
                splits_out[sname] = [
                    {
                        "row_idx": r["row_idx"],
                        "prompt_id": r["prompt_id"],
                        "sample": r["sample"],
                        "y": r["y"],
                        "mask_count": r["mask_count"],
                        "logits": [float(x) for x in lo_arr[i]],
                    }
                    for i, r in enumerate(srows)
                ]

            payload = {
                "detector": "modernbert",
                "model_name": MODEL_NAME,
                "model_revision": model_rev,
                "train_source": src,
                "seed": int(seed),
                "class_order": EMOS,
                "n_train_inner": len(in_tr_y),
                "n_val_inner": len(in_va_y),
                "n_train_full": len(tr_all_y),
                "inner_class_counts": inner_cnts,
                "inner_class_weights": inner_ws,
                "full_class_counts": full_cnts,
                "full_class_weights": full_ws,
                "inner_sched_total_steps": int(inner_steps),
                "refit_sched_total_steps": int(refit_sched_steps),
                "best_epoch": int(best_ep),
                "n_refit_epochs": int(n_refit_epochs),
                "inner_val_best_macro_ovr_auroc": float(best_val),
                "inner_log": inner_log,
                "refit_log": refit_log,
                "elapsed_s": float(time.time() - t0),
                "splits": splits_out,
            }
            tmp_p = out_p.with_suffix(".json.tmp")
            tmp_p.write_text(strict_json_dumps(payload))
            tmp_p.replace(out_p)
            print(
                f"[DONE] {out_p.name} best_ep={best_ep} inner_ovr={best_val:.4f} elapsed={payload['elapsed_s']:.1f}s",
                flush=True,
            )

            del model, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for p in expected_files:
        assert p.exists(), f"Missing expected output: {p}"
    print(f"[T4-BERT] All 6 models finished in {time.time() - t_all:.1f}s", flush=True)
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()

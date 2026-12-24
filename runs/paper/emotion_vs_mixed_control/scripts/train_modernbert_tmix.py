#!/usr/bin/env python3
"""Standalone ModernBERT-base T_mix training & evaluation script (runs on Lambda A100).
Trains 32 models: {Llama, Qwen} x rotations 0..7 x {intact(0), shuffled(1)}.
Positive class: 4 emotions (1 each/prompt). Negative class: 4 unsteered + 4 Track C klrand.
Uses exact balanced BCEWithLogitsLoss(pos_weight = n_neg / n_pos = 2.0).
Saves per-example test logits + validation curves for all 32 models, and bf16 checkpoints
for all 16 intact models + rotation-0 shuffled controls ({Llama,Qwen}-0-1.pt).
"""
import gc
import gzip
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from transformers import AutoModel

start = time.time()
Path("out").mkdir(exist_ok=True)
Path("checkpoints").mkdir(exist_ok=True)

d = json.load(gzip.open("dataset_tmix.json.gz", "rt"))
allids = d["ids"]
shuffled = []
for i, seq in enumerate(allids):
    middle = list(seq[1:-1])
    random.Random(40000 + i).shuffle(middle)
    x = [seq[0]] + middle + [seq[-1]]
    assert Counter(x) == Counter(seq) and len(x) == len(seq)
    assert x[0] == 50281 and x[-1] == 50282
    shuffled.append(x)

print(
    f"Device {torch.cuda.get_device_name(0)} n_unique={len(allids)} "
    f"changed_by_shuffle={sum(a != b for a, b in zip(allids, shuffled))}",
    flush=True,
)


class Net(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.head = nn.Linear(768, 1)

    def forward(self, x, mask):
        h = self.enc(input_ids=x, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(2).to(h.dtype)
        return self.head(((h * m).sum(1) / m.sum(1)).float()).view(-1)


def tensors(rows):
    l = max(map(len, rows))
    a = torch.tensor([x + [50283] * (l - len(x)) for x in rows], device="cuda")
    return a, (a != 50283).long()


def batches(lengths, b, train):
    ix = list(range(len(lengths)))
    if train:
        random.shuffle(ix)
        chunks = []
        for i in range(0, len(ix), b * 16):
            t = sorted(ix[i : i + b * 16], key=lambda idx: lengths[idx])
            chunks.extend(t[j : j + b] for j in range(0, len(t), b))
        random.shuffle(chunks)
        return chunks
    ix.sort(key=lambda idx: lengths[idx])
    return [ix[j : j + b] for j in range(0, len(ix), b)]


@torch.no_grad()
def score(net, rows, labels=None):
    net.eval()
    s = np.zeros(len(rows), dtype=np.float64)
    contribution = Counter()
    maxerr = 0.0
    for batch in batches(list(map(len, rows)), 32, False):
        toks = [rows[i] for i in batch]
        x, m = tensors(toks)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(x, m)
        s[batch] = v.float().cpu().numpy()
        if labels is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = net.enc(input_ids=x, attention_mask=m).last_hidden_state
            val = (h.float() @ net.head.weight.float()[0]) * m / m.sum(1, keepdim=True)
            exact = (h.float() * m[:, :, None]).sum(1) / m.sum(1, keepdim=True) @ net.head.weight.float()[0] + net.head.bias
            maxerr = max(maxerr, float((exact - v.float()).abs().max().item()))
            for b, t, z in zip(batch, toks, val.tolist()):
                # Balanced sign weighting for T_mix logging
                sign = 1.0 if labels[b] == 1 else -1.0
                for token, a in zip(t, z):
                    contribution[token] += sign * a
    assert np.isfinite(s).all()
    return dict(s=s.tolist(), rounderr=maxerr, parts={str(k): float(v) for k, v in contribution.items()} if labels is not None else {})


def run_one(src, j, is_shuf):
    for fn in (random.seed, np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all):
        fn(0)
    enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base", attn_implementation="sdpa", reference_compile=False)
    net = Net(enc).to("cuda")
    group = d["items"][src][j]
    ids = shuffled if is_shuf else allids
    tr = [ids[i] for i, y in group["train"]]
    va = [ids[i] for i, y in group["val"]]
    ytr = [int(y) for _, y in group["train"]]
    yva = [int(y) for _, y in group["val"]]
    n_pos = sum(ytr)
    n_neg = len(ytr) - n_pos
    pos_weight = torch.tensor(float(n_neg / n_pos), device="cuda", dtype=torch.float32)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=0.01)
    steps = 3 * math.ceil(len(tr) / 16)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, st / max(1.0, 0.06 * steps)) * max(0.0, (steps - st) / max(1, steps))
    )
    best = -1.0
    best_ep = -1
    best_weights = None
    history = []

    for epoch in range(3):
        net.train()
        for b in batches(list(map(len, tr)), 16, True):
            x, mask = tensors([tr[i] for i in b])
            yb = torch.tensor([ytr[i] for i in b], device="cuda", dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = net(x, mask)
            loss = nn.functional.binary_cross_entropy_with_logits(v.float(), yb, pos_weight=pos_weight)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
        va_scores = score(net, va)["s"]
        valid = float(roc_auc_score(yva, va_scores))
        history.append(valid)
        if valid > best:
            best = valid
            best_ep = epoch
            best_weights = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_weights)
    del best_weights, opt, sch

    # Save bf16 checkpoint for all 16 intact models + rotation-0 shuffled controls
    save_ckpt = (not is_shuf) or (j == 0)
    ckpt_name = None
    if save_ckpt:
        ckpt_name = f"{src}-{j}-{is_shuf}.pt"
        ckpt_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in net.state_dict().items()}
        torch.save({"state_dict": ckpt_sd, "src": src, "rotation": j, "is_shuf": is_shuf, "best_epoch": best_ep, "best_val_auroc": best}, Path("checkpoints") / ckpt_name)

    result = {
        "src": src,
        "rotation": j,
        "is_shuf": is_shuf,
        "pos_weight": float(n_neg / n_pos),
        "n_train": len(ytr),
        "n_val": len(yva),
        "validation": history,
        "best_epoch": best_ep,
        "best_val_auroc": best,
        "checkpoint": ckpt_name,
        "test": {},
    }
    for tgt in ("Llama", "Qwen"):
        records = d["items"][tgt][j]["test"]
        test_intact = [allids[i] for i, _ in records]
        test_shuf = [shuffled[i] for i, _ in records]
        y_te = [int(y) for _, y in records]
        shuf_res = score(net, test_shuf)
        td = {"shuf": {"s": shuf_res["s"], "rounderr": shuf_res["rounderr"]}}
        if not is_shuf:
            intact_res = score(net, test_intact, y_te)
            td["intact"] = {"s": intact_res["s"], "rounderr": intact_res["rounderr"]}
        result["test"][tgt] = td

    print(
        f"{time.strftime('%T')} src={src} j={j} sh={is_shuf} ep={best_ep} "
        f"val={best:.4f} pw={float(n_neg/n_pos):.2f} ckpt={ckpt_name or '-'} t={time.time()-start:.1f}s",
        flush=True,
    )
    del net, enc
    torch.cuda.empty_cache()
    return result


for sh in (0, 1):
    for j in range(8):
        for f in ("Llama", "Qwen"):
            dst = Path("out") / f"{f}-{j}-{sh}.json"
            if dst.exists():
                continue
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(run_one(f, j, sh), allow_nan=False, separators=(",", ":")))
            tmp.replace(dst)
            gc.collect()

print("SUCCESS", flush=True)

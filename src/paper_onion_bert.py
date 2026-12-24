"""Standalone ModernBERT classifier for Stage 1.5 Pure-Code Onion-Peel Audit.

Trains on source --rollouts (train/val splits from splits.py), saves best-val test predictions
to --out, and evaluates zero-shot on target --eval_extra to --out_extra.
"""
import argparse
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModel, AutoTokenizer
from splits import N_CLASSES, label, split


class Clf(nn.Module):
    def __init__(self, name, n_out):
        super().__init__()
        AutoConfig.from_pretrained(name)
        self.enc = AutoModel.from_pretrained(name)
        self.head = nn.Linear(self.enc.config.hidden_size, n_out)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.head(((h * m).sum(1) / m.sum(1).clamp(min=1)).float())


def batches(idx, bs, shuffle):
    idx = list(idx)
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--eval_extra", required=True)
    ap.add_argument("--extra_alpha", type=float, default=0.08)
    ap.add_argument("--out_extra", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_out = N_CLASSES.get(a.task, 1)

    rows = [json.loads(l) for l in open(a.rollouts)]
    texts = [r["text"] for r in rows]
    y = {i: label(r, a.task, a.alpha) for i, r in enumerate(rows)}
    y = {i: v for i, v in y.items() if v is not None}
    sp = {i: split(rows[i]) for i in y}
    tr = [i for i in y if sp[i] == "train"]
    va = [i for i in y if sp[i] == "val"]
    ev = [i for i in y if sp[i] != "train"]

    ex_rows = [json.loads(l) for l in open(a.eval_extra)]
    ex_texts = [r["text"] for r in ex_rows]
    ex_y = {i: label(r, a.task, a.extra_alpha) for i, r in enumerate(ex_rows)}
    ex_y = {i: v for i, v in ex_y.items() if v is not None}
    ex_sp = {i: split(ex_rows[i]) for i in ex_y}
    ex_ev = [i for i in ex_y if ex_sp[i] in ("val", "test", "test_seen")]
    print(f"[{a.task}] src train={len(tr)} val={len(va)} ev={len(ev)} | extra ev={len(ex_ev)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = Clf(a.model, n_out).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, 0.06 * steps)) * max(0.0, (steps - s) / steps))
    pos = sum(y[i] for i in tr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / max(pos, 1), device=dev))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    def enc(ix, src):
        b = tok([src[i] for i in ix], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        return b["input_ids"].to(dev), b["attention_mask"].to(dev)

    @torch.no_grad()
    def predict(ix, src):
        model.eval(); out = {}
        for b in batches(ix, a.bs * 2, False):
            with torch.autocast(**amp):
                lo = model(*enc(b, src)).float().cpu().numpy()
            for i, l in zip(b, lo):
                out[i] = l
        model.train(); return out

    def metric(pred, ix, ymap):
        yy = [ymap[i] for i in ix]
        return roc_auc_score(yy, [pred[i][0] for i in ix]) if len(set(yy)) > 1 else float("nan")

    best, best_pred, best_ex = -1.0, None, None
    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for k, b in enumerate(batches(tr, a.bs, True)):
            with torch.autocast(**amp):
                lo = model(*enc(b, texts))
            t = torch.tensor([y[i] for i in b], device=dev)
            loss = loss_fn(lo[:, 0], t.float())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); tot += loss.item()
        pred = predict(ev, texts)
        m = metric(pred, va, y)
        print(f"  ep {ep}: loss={tot / max(1, k + 1):.4f} val_auroc={m:.4f}", flush=True)
        if m > best:
            best, best_pred = m, pred
            best_ex = predict(ex_ev, ex_texts)

    with open(a.out, "w") as f:
        for i, l in best_pred.items():
            f.write(json.dumps({"idx": i, "split": sp[i], "task": a.task, "score": float(l[0])}) + "\n")
    with open(a.out_extra, "w") as f:
        for i, l in best_ex.items():
            f.write(json.dumps({"idx": i, "split": ex_sp[i], "task": a.task, "score": float(l[0]), "cross_eval": True}) + "\n")

    for label_s, pmap, spmap, ymap in [("SRC", best_pred, sp, y), ("CROSS", best_ex, ex_sp, ex_y)]:
        ix = [i for i in pmap if spmap[i] == "test"]
        print(f"  {label_s} test k=1 auroc={metric(pmap, ix, ymap):.4f} (n={len(ix)})", flush=True)


if __name__ == "__main__":
    main()

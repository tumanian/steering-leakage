"""Classify Phase 1 responses from their per-token surprisal under the unsteered generator
(npz from surprisal_features.py, no --steer_emotion).

Two models per task, both trained on split `train` (model selection on `val`), scores written for all non-train rows:
  surp_stats : logistic regression (CV'd C) on summary stats — mean/var/quantiles of log p, entropy, rank stats, length
  surp_cnn   : small 1D-CNN over the per-token sequence [log p, entropy, log(1+rank)] (first --seq_len tokens)

Usage: python src/train_surprisal.py --rollouts runs/phase1/rollouts.jsonl --surprisal runs/phase1/surprisal.npz \
          --task steer_vs_unsteered --out runs/phase1/pred_surp_steer.jsonl
"""
import argparse, json
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from splits import split, label, N_CLASSES

Q = [0.05, 0.25, 0.5, 0.75, 0.95]


def per_row(npz):
    off = npz["offsets"]
    rows = npz["rows"]
    lp = npz["lp"]
    ent = npz["ent"]
    rank = npz["rank"]
    for k, r in enumerate(rows):
        s, e = off[k], off[k + 1]
        yield int(r), lp[s:e], ent[s:e], rank[s:e]


def stats(lp, ent, rank):
    lr = np.log1p(rank)
    f = [lp.mean(), lp.var(), *np.quantile(lp, Q), ent.mean(), ent.var(), *np.quantile(ent, Q),
         (rank == 0).mean(), (rank < 5).mean(), lr.mean(), lr.var(), (ent + lp).mean(), len(lp), np.log(len(lp))]
    return np.array(f, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--surprisal", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--no_cnn", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rollouts)]
    npz = np.load(a.surprisal)
    feats, seqs = {}, {}
    for i, lp, ent, rank in per_row(npz):
        feats[i] = stats(lp, ent, rank)
        x = np.stack([lp, ent, np.log1p(rank)], 0)[:, :a.seq_len]
        seqs[i] = np.pad(x, ((0, 0), (0, a.seq_len - x.shape[1])))
    y = {i: label(rows[i], a.task) for i in feats}
    y = {i: v for i, v in y.items() if v is not None}
    sp = {i: split(rows[i]) for i in y}
    tr = [i for i in y if sp[i] == "train"]; va = [i for i in y if sp[i] == "val"]; ev = [i for i in y if sp[i] != "train"]
    n_cls = N_CLASSES.get(a.task, 2)
    out = []

    # 1. summary-stat logistic regression
    sc = StandardScaler().fit(np.stack([feats[i] for i in tr]))
    X = lambda ix: sc.transform(np.stack([feats[i] for i in ix]))
    clf = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), max_iter=3000, scoring="neg_log_loss").fit(X(tr), [y[i] for i in tr])
    P = clf.decision_function(X(ev))
    for i, p in zip(ev, P):
        out.append({"idx": i, "split": sp[i], "task": a.task, "model": "surp_stats",
                    **({"score": float(p)} if n_cls == 2 else {"logits": [float(v) for v in p]})})

    # 2. 1D-CNN over the surprisal sequence
    if not a.no_cnn:
        import torch, torch.nn as nn
        torch.manual_seed(0)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mu = np.stack([seqs[i] for i in tr]).mean((0, 2), keepdims=True)[0]
        sd = np.stack([seqs[i] for i in tr]).std((0, 2), keepdims=True)[0] + 1e-6
        T = lambda ix: torch.tensor(np.stack([(seqs[i] - mu) / sd for i in ix]), dtype=torch.float32, device=dev)
        n_out = 1 if n_cls == 2 else n_cls
        net = nn.Sequential(nn.Conv1d(3, 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, padding=2), nn.GELU(),
                            nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.GELU(),
                            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, n_out)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        yt = torch.tensor([y[i] for i in tr], device=dev)
        lossf = nn.BCEWithLogitsLoss() if n_out == 1 else nn.CrossEntropyLoss()
        best, best_p = -1, None
        Xev = T(ev)
        for ep in range(a.epochs):
            net.train(); perm = np.random.permutation(len(tr))
            for b in range(0, len(tr), 256):
                bi = perm[b:b + 256]
                lo = net(T([tr[j] for j in bi]))
                loss = lossf(lo[:, 0], yt[bi].float()) if n_out == 1 else lossf(lo, yt[bi])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                p = net(Xev).cpu().numpy()
            pv = {i: p[k] for k, i in enumerate(ev)}
            if n_out == 1:
                yy = [y[i] for i in va]
                m = roc_auc_score(yy, [pv[i][0] for i in va]) if len(set(yy)) > 1 else 0
            else:
                m = np.mean([np.argmax(pv[i]) == y[i] for i in va])
            print(f"cnn epoch {ep}: val {m:.4f}", flush=True)
            if m > best:
                best, best_p = m, pv
        for i in ev:
            p = best_p[i]
            out.append({"idx": i, "split": sp[i], "task": a.task, "model": "surp_cnn",
                        **({"score": float(p[0])} if n_out == 1 else {"logits": [float(v) for v in p]})})
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("wrote", a.out, len(out))


if __name__ == "__main__":
    main()

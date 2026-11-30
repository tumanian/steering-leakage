"""Extract per-layer mean-difference emotion directions.

direction[e, l] = mean_resid(scenarios of e, layer l) - mean_resid(neutral scenarios, layer l)
Residuals are mean-pooled over the scenario tokens (after the first few, to skip BOS/attention-sink effects).
Also saves the mean residual norm per layer so steering doses can be given in units of that norm.

Usage: python src/extract.py --model meta-llama/Llama-3.1-8B-Instruct \
         --scenarios experiments/phase0/scenarios.jsonl --out runs/llama/directions.pt
"""
import argparse
from collections import defaultdict
import torch
from tqdm import tqdm
from common import load, read_jsonl

SKIP = 4  # leading tokens excluded from pooling


@torch.no_grad()
def pooled_hidden(model, tok, text):
    ids = tok(text, return_tensors="pt").to(model.device)
    hs = model(**ids, output_hidden_states=True).hidden_states  # (n_layers+1) x [1, T, d]
    # hidden_states[l+1] is the output of block l, which is what the steering hook modifies.
    return torch.stack([h[0, SKIP:].float().mean(0) for h in hs[1:]])  # [n_layers, d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model, tok = load(a.model)
    sums, counts, norm_sum = defaultdict(lambda: 0), defaultdict(int), 0
    rows = read_jsonl(a.scenarios)
    for r in tqdm(rows):
        h = pooled_hidden(model, tok, r["text"])
        sums[r["emotion"]] = sums[r["emotion"]] + h
        counts[r["emotion"]] += 1
        norm_sum = norm_sum + h.norm(dim=-1)
    assert "neutral" in counts, "scenarios must include emotion='neutral' rows"
    neutral = sums["neutral"] / counts["neutral"]
    emotions = sorted(e for e in counts if e != "neutral")
    dirs = torch.stack([sums[e] / counts[e] - neutral for e in emotions])  # [E, L, d]
    torch.save({
        "model": a.model, "emotions": emotions, "directions": dirs.cpu(),
        "resid_norm": (norm_sum / len(rows)).cpu(),  # [L]
        "counts": dict(counts),
    }, a.out)
    print("saved", a.out, "emotions:", emotions, "shape:", tuple(dirs.shape))


if __name__ == "__main__":
    main()

"""Run a READER model (unsteered; same or different family from the generator) over the generated
responses only (no prompt, no system prompt, so the prompted arms can't leak their instructions),
and save mean-pooled hidden states at a set of relative depths for probe training.

Usage: python src/reader_dump.py --reader Qwen/Qwen2.5-7B-Instruct \
          --rollouts runs/llama/rollouts_ppl.jsonl --out runs/llama/reader_qwen.npz
"""
import argparse
import numpy as np
import torch
from tqdm import tqdm
from common import load, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", type=float, nargs="+", default=[0.25, 0.4, 0.5, 0.65, 0.8])
    ap.add_argument("--max_len", type=int, default=512)
    a = ap.parse_args()
    model, tok = load(a.reader)
    L = len(model.model.layers)
    layers = sorted({min(L - 1, int(round(dp * L))) for dp in a.depths})
    rows = read_jsonl(a.rollouts)
    feats = np.zeros((len(rows), len(layers), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i, r in enumerate(tqdm(rows)):
            ids = tok(r["text"] or tok.eos_token, return_tensors="pt", truncation=True,
                      max_length=a.max_len).to(model.device)
            hs = model(**ids, output_hidden_states=True).hidden_states
            skip = 1 if ids.input_ids.shape[1] > 1 else 0  # drop BOS position
            for j, l in enumerate(layers):
                feats[i, j] = hs[l + 1][0, skip:].float().mean(0).cpu().numpy()
    np.savez_compressed(a.out, feats=feats, layers=np.array(layers), reader=a.reader)
    print("saved", a.out, feats.shape)


if __name__ == "__main__":
    main()

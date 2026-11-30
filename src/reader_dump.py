"""Run a READER model (unsteered; same or different family from the generator) over the generated
responses only (no prompt, no system prompt, so the prompted arms can't leak their instructions),
and save mean-pooled hidden states at a set of relative depths for probe training.

If --lexicon is given, also dumps activations on lexicon-ablated text in the same model load
to --out_ablated (default: <out stem>_ablated.npz), so reader vs text_ablated is apples-to-apples.

Usage: python src/reader_dump.py --reader Qwen/Qwen2.5-7B-Instruct \
          --rollouts runs/llama/rollouts_ppl.jsonl --lexicon experiments/phase0/lexicon.json \
          --out runs/llama/reader_qwen.npz
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from common import load, read_jsonl, decoder_layers


def ablate_texts(texts, lex):
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    if not words:
        return list(texts)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return [pat.sub("[MASK]", t) for t in texts]


@torch.no_grad()
def dump_texts(model, tok, texts, layers, max_len):
    feats = np.zeros((len(texts), len(layers), model.config.hidden_size), dtype=np.float32)
    for i, text in enumerate(tqdm(texts)):
        ids = tok(text or tok.eos_token, return_tensors="pt", truncation=True,
                  max_length=max_len).to(model.device)
        hs = model(**ids, output_hidden_states=True).hidden_states
        skip = 1 if ids.input_ids.shape[1] > 1 else 0  # drop BOS position
        for j, l in enumerate(layers):
            feats[i, j] = hs[l + 1][0, skip:].float().mean(0).cpu().numpy()
    return feats


def default_ablated_path(out_path):
    p = Path(out_path)
    return str(p.with_name(f"{p.stem}_ablated{p.suffix}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", help="optional lexicon.json; if set, also dumps ablated activations")
    ap.add_argument("--out_ablated", help="output npz for lexicon-ablated pass (default: <out>_ablated.npz)")
    ap.add_argument("--depths", type=float, nargs="+", default=[0.25, 0.4, 0.5, 0.65, 0.8])
    ap.add_argument("--max_len", type=int, default=512)
    a = ap.parse_args()

    model, tok = load(a.reader)
    L = len(decoder_layers(model))
    layers = sorted({min(L - 1, int(round(dp * L))) for dp in a.depths})
    rows = read_jsonl(a.rollouts)
    raw_texts = [r["text"] for r in rows]

    feats = dump_texts(model, tok, raw_texts, layers, a.max_len)
    np.savez_compressed(a.out, feats=feats, layers=np.array(layers), reader=a.reader, ablated=False)
    print("saved", a.out, feats.shape)

    if a.lexicon:
        lex = json.load(open(a.lexicon))
        abl_texts = ablate_texts(raw_texts, lex)
        out_abl = a.out_ablated or default_ablated_path(a.out)
        feats_abl = dump_texts(model, tok, abl_texts, layers, a.max_len)
        np.savez_compressed(out_abl, feats=feats_abl, layers=np.array(layers), reader=a.reader, ablated=True)
        print("saved", out_abl, feats_abl.shape)


if __name__ == "__main__":
    main()

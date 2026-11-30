"""Add `ppl` (perplexity of the response under the UNSTEERED model, conditioned on the plain user prompt)
to each rollout row. Used for the fluency gate (dPPL <= 10%) and for PPL-matching in the probe analysis.

Usage: python src/ppl.py --model meta-llama/Llama-3.1-8B-Instruct --prompts <prompt jsonls> \
          --rollouts runs/llama/rollouts.jsonl --out runs/llama/rollouts_ppl.jsonl
"""
import argparse, math
import torch
from tqdm import tqdm
from common import load, read_jsonl, write_jsonl, chat


@torch.no_grad()
def response_ppl(model, tok, prompt_text, response):
    pre = chat(tok, prompt_text)
    pre_ids = tok(pre, add_special_tokens=False, return_tensors="pt").input_ids
    resp_ids = tok(response, add_special_tokens=False, return_tensors="pt").input_ids
    if resp_ids.shape[1] == 0:
        return float("nan")
    ids = torch.cat([pre_ids, resp_ids], 1).to(model.device)
    logits = model(ids).logits[0, pre_ids.shape[1] - 1:-1].float()
    nll = torch.nn.functional.cross_entropy(logits, ids[0, pre_ids.shape[1]:])
    return math.exp(nll.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok = load(a.model)
    ptext = {p["id"]: p["text"] for path in a.prompts for p in read_jsonl(path)}
    rows = read_jsonl(a.rollouts)
    for r in tqdm(rows):
        r["ppl"] = response_ppl(model, tok, ptext[r["prompt_id"]], r["text"])
        r["n_tokens"] = len(tok(r["text"], add_special_tokens=False).input_ids)
    write_jsonl(a.out, rows)


if __name__ == "__main__":
    main()

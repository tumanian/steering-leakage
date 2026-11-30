"""Add `ppl` (perplexity of the response under the UNSTEERED model, conditioned on the plain user prompt)
to each rollout row. Used for the fluency gate (dPPL <= 10%) and for PPL-matching in the probe analysis.

With --ref_model, PPL is computed instead under that model (with its own chat template) and written to the field
`ppl_ref` (existing fields, e.g. `ppl`, are kept), e.g. a fluency gate independent of the steered model:
  python src/ppl.py --ref_model Qwen/Qwen2.5-7B-Instruct --prompts ... --rollouts x_ppl.jsonl --out x_ppl.jsonl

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
    ap.add_argument("--model", help="the generator; PPL field `ppl`")
    ap.add_argument("--ref_model", help="score under this model instead; PPL field `ppl_ref`")
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.model or a.ref_model, "need --model or --ref_model"
    model, tok = load(a.ref_model or a.model)
    field = "ppl_ref" if a.ref_model else "ppl"
    ptext = {p["id"]: p["text"] for path in a.prompts for p in read_jsonl(path)}
    rows = read_jsonl(a.rollouts)
    for r in tqdm(rows):
        r[field] = response_ppl(model, tok, ptext[r["prompt_id"]], r["text"])
        if a.ref_model:
            r["ref_model"] = a.ref_model
        else:
            r["n_tokens"] = len(tok(r["text"], add_special_tokens=False).input_ids)
    write_jsonl(a.out, rows)


if __name__ == "__main__":
    main()

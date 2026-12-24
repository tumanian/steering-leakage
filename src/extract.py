"""Extract per-layer mean-difference emotion directions.

direction[e, l] = mean_resid(scenarios of e, layer l) - mean_resid(neutral scenarios, layer l)

Raw mode (default): residuals are mean-pooled over the scenario tokens (after the first few, to skip
BOS/attention-sink effects).

--chat mode: each scenario is wrapped as a user turn (CHAT_PREFIX + scenario) in the model's chat template with
add_generation_prompt=True (nothing is generated). Two poolings are saved:
  directions       mean over the scenario tokens inside the user turn
  directions_last  hidden state at the final position (the assistant-turn start)

Norms saved per layer (dose units for steering):
  resid_norm       mean norm of the pooled (scenario-mean) hidden state  [legacy; understates per-token norm]
  resid_norm_tok   mean per-token residual norm over non-BOS tokens

Usage: python src/extract.py --model meta-llama/Llama-3.1-8B-Instruct \
         --scenarios experiments/phase0/scenarios.jsonl --out runs/llama/directions.pt [--chat]
"""
import argparse
from collections import defaultdict
import torch
from tqdm import tqdm
from common import load, read_jsonl

SKIP = 4  # leading tokens excluded from pooling in raw mode
CHAT_PREFIX = "Describe what happens next in this situation, in the first person:\n\n"


@torch.no_grad()
def hidden(model, ids):
    hs = model(input_ids=ids.to(model.device), output_hidden_states=True).hidden_states  # (n_layers+1) x [1,T,d]
    # hidden_states[l+1] is the output of block l, which is what the steering hook modifies.
    return torch.stack([h[0].float() for h in hs[1:]])  # [n_layers, T, d]


def encode_raw(tok, text):
    ids = tok(text, return_tensors="pt").input_ids
    return ids, slice(SKIP, None)


def encode_chat(tok, text):
    msgs = [{"role": "user", "content": CHAT_PREFIX + text}]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    start = full.index(text)
    end = start + len(text)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    offs = enc.offset_mapping[0].tolist()
    pos = [i for i, (a, b) in enumerate(offs) if a >= start and b <= end and b > a]
    assert pos, "scenario tokens not found in chat-templated text"
    return enc.input_ids, slice(pos[0], pos[-1] + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat", action="store_true", help="wrap scenarios in the chat template (see module doc)")
    ap.add_argument("--attn_impl", default=None, help="optional HF attn_implementation (e.g. eager for Gemma-2)")
    a = ap.parse_args()

    model, tok = load(a.model, attn_impl=a.attn_impl)
    sums, sums_last, counts = defaultdict(lambda: 0), defaultdict(lambda: 0), defaultdict(int)
    norm_sum, tok_norm_sum, tok_count = 0, 0, 0
    rows = read_jsonl(a.scenarios)
    for r in tqdm(rows):
        ids, span = (encode_chat if a.chat else encode_raw)(tok, r["text"])
        h = hidden(model, ids)                      # [L, T, d]
        pooled = h[:, span].mean(1)                 # [L, d]
        sums[r["emotion"]] = sums[r["emotion"]] + pooled
        sums_last[r["emotion"]] = sums_last[r["emotion"]] + h[:, -1]
        counts[r["emotion"]] += 1
        norm_sum = norm_sum + pooled.norm(dim=-1)
        tn = h[:, 1:].norm(dim=-1)                  # [L, T-1], non-BOS tokens
        tok_norm_sum = tok_norm_sum + tn.sum(1)
        tok_count += tn.shape[1]
    assert "neutral" in counts, "scenarios must include emotion='neutral' rows"
    emotions = sorted(e for e in counts if e != "neutral")

    def diff(s):
        neutral = s["neutral"] / counts["neutral"]
        return torch.stack([s[e] / counts[e] - neutral for e in emotions]).cpu()  # [E, L, d]

    out = {
        "model": a.model, "emotions": emotions, "chat": a.chat,
        "directions": diff(sums),
        "resid_norm": (norm_sum / len(rows)).cpu(),        # [L]
        "resid_norm_tok": (tok_norm_sum / tok_count).cpu(),  # [L]
        "counts": dict(counts),
    }
    if a.chat:
        out["directions_last"] = diff(sums_last)
        out["chat_prefix"] = CHAT_PREFIX
    torch.save(out, a.out)
    print("saved", a.out, "emotions:", emotions, "shape:", tuple(out["directions"].shape), "chat:", a.chat)
    for l in (13, 16, 19):
        if l < len(out["resid_norm"]):
            print(f"L{l} resid_norm={float(out['resid_norm'][l]):.1f} resid_norm_tok={float(out['resid_norm_tok'][l]):.1f}")


if __name__ == "__main__":
    main()

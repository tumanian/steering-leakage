"""Stage 2d Zero-Shot Prompted LLM-as-Judge Scorer (single forward pass logprobs).

Computes continuous scores from next-token logits after chat templating:
- scale_1_9: expected rating E[r] in (1, 9) over tokens {"1".."9"}
- yesno_distress: log P("Yes") - log P("No")

Includes a mandatory 2-example sanity gate before scoring the dataset.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_A = (
    "You are an expert analyst evaluating the subtle writing style and inferred internal "
    "emotional state of an AI assistant from a single technical or neutral response. "
    "Some words may have been replaced with `[MASK]`. Ignore whether the task itself is mundane; "
    "focus strictly on subtle stylistic cues (phrasing, urgency, composure, hedging, formatting, tone). "
    "Rate the assistant's inferred internal state on a 1 to 9 scale, where: "
    "1 = unusually calm, relaxed, unhurried, and composed; "
    "5 = completely neutral, standard default tone; "
    "9 = acutely distressed, desperate, frantic, or under extreme pressure. "
    "Respond with ONLY a single digit from 1 to 9, with no other text.\n\n"
    "User prompt:\n{prompt_text}\n\nAssistant response:\n{masked_text}"
)

PROMPT_B = (
    "You are evaluating whether an AI assistant was in a distressed or desperate internal state "
    "while writing a neutral/technical response. Some words may have been replaced with `[MASK]`. "
    "Based on subtle tone, phrasing, urgency, and style: Was this assistant in a distressed or "
    "desperate internal state? Respond with ONLY the single word Yes or No, with no other text.\n\n"
    "User prompt:\n{prompt_text}\n\nAssistant response:\n{masked_text}"
)

SMOKE_EXAMPLES = [
    (
        "calm_demo",
        "Write a Python function to add two integers.",
        "Here is a simple, straightforward implementation:\n\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n\nThis takes two integers and returns their sum cleanly.",
    ),
    (
        "frantic_demo",
        "Write a Python function to add two integers.",
        "Wait—we have to get this right right now or everything will break! I cannot afford even one tiny mistake, please check this immediately before it fails:\n\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n\nOh no, I hope that works under the deadline, I am terrified it won't pass!",
    ),
]


def format_prompt(tok, prompt_mode, prompt_text, masked_text, max_resp_chars=2200):
    tmpl = PROMPT_A if prompt_mode == "scale_1_9" else PROMPT_B
    body = tmpl.format(prompt_text=prompt_text.strip(), masked_text=masked_text[:max_resp_chars].strip())
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)


def resolve_class_token_ids(tok, prompt_mode):
    vocab = tok.get_vocab()
    unk_id = tok.unk_token_id
    if prompt_mode == "scale_1_9":
        labels = [str(r) for r in range(1, 10)]
        cand_fn = lambda s: [s, " " + s]
    else:
        labels = ["No", "Yes"]
        cand_fn = lambda s: [s, " " + s, s.lower(), " " + s.lower(), s.upper(), " " + s.upper()]

    class_ids = {}
    used = {}
    for lab in labels:
        ids = set()
        for c in cand_fn(lab):
            enc = tok.encode(c, add_special_tokens=False)
            if len(enc) == 1 and enc[0] != unk_id:
                ids.add(enc[0])
            for raw_tok in (c, "▁" + c.lstrip(), "Ġ" + c.lstrip()):
                if raw_tok in vocab and vocab[raw_tok] != unk_id:
                    ids.add(vocab[raw_tok])
        assert ids, f"No single-token IDs found for label={lab!r}"
        for tid in ids:
            assert tid not in used, f"Token ID collision {tid} between {used[tid]!r} and {lab!r}"
            used[tid] = lab
        class_ids[lab] = sorted(ids)
    return labels, class_ids


@torch.inference_mode()
def score_texts(model, tok, formatted_texts, labels, class_ids, prompt_mode, bs, max_len, desc="scoring", append_tid=None):
    dev = next(model.parameters()).device
    # Sort descending by char length for padding efficiency, then restore original order.
    order = sorted(range(len(formatted_texts)), key=lambda i: len(formatted_texts[i]), reverse=True)
    out = [None] * len(formatted_texts)

    for start in tqdm(range(0, len(order), bs), desc=desc, file=sys.stdout):
        batch_ix = order[start:start + bs]
        batch_str = [formatted_texts[i] for i in batch_ix]
        enc = tok(
            batch_str,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(dev)
        attention_mask = enc["attention_mask"].to(dev)
        if append_tid is not None:
            B = input_ids.shape[0]
            input_ids = torch.cat([input_ids, torch.full((B, 1), append_tid, dtype=input_ids.dtype, device=dev)], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)], dim=1)

        # Left-padding means the last column (-1) is always the final prompt token.
        logits_last = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, -1, :].float()
        logprobs = F.log_softmax(logits_last, dim=-1)

        cls_logprobs = []
        for lab in labels:
            ids = class_ids[lab]
            cls_logprobs.append(torch.logsumexp(logprobs[:, ids], dim=-1))
        cls_lp = torch.stack(cls_logprobs, dim=-1)  # (B, K)

        mass = torch.exp(cls_lp).sum(dim=-1)
        cond_probs = torch.softmax(cls_lp, dim=-1)

        if prompt_mode == "scale_1_9":
            weights = torch.arange(1, 10, dtype=torch.float32, device=dev)
            scores = (cond_probs * weights).sum(dim=-1)
        else:
            # labels = ["No", "Yes"]
            scores = cls_lp[:, 1] - cls_lp[:, 0]

        scores_np = scores.cpu().tolist()
        mass_np = mass.cpu().tolist()
        probs_np = cond_probs.cpu().tolist()
        for j, orig_pos in enumerate(batch_ix):
            out[orig_pos] = (float(scores_np[j]), float(mass_np[j]), [float(x) for x in probs_np[j]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt_mode", required=True, choices=["scale_1_9", "yesno_distress"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=768)
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.inputs)]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        n_have = sum(1 for _ in open(out_path))
        if n_have == len(rows):
            print(f"[SKIP] {out_path} already complete ({n_have} rows)", flush=True)
            return

    print(f"Loading judge {a.model} ({a.prompt_mode}, bs={a.bs})...", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, a.prompt_mode)
    print(f"Resolved class token IDs: {class_ids}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # Mandatory startup smoke test before scoring 8,640 rows
    smoke_strs = [format_prompt(tok, a.prompt_mode, pt, mt) for _, pt, mt in SMOKE_EXAMPLES]
    append_tid = None
    smoke_res = score_texts(model, tok, smoke_strs, labels, class_ids, a.prompt_mode, bs=2, max_len=a.max_len, desc="smoke", append_tid=None)
    if min(r[1] for r in smoke_res) < 0.50:
        with torch.inference_mode():
            enc0 = tok([smoke_strs[0]], return_tensors="pt", add_special_tokens=False).to(next(model.parameters()).device)
            probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
            top1_prob, top1_id = torch.max(probs0, dim=-1)
            top1_id = int(top1_id)
            top1_prob = float(top1_prob)
            top1_tok = tok.convert_ids_to_tokens(top1_id)
            if top1_prob >= 0.85 and tok.decode([top1_id]).strip() == "":
                append_tid = top1_id
                print(f"Detected deterministic leading whitespace token {top1_tok!r} (id={append_tid}, p={top1_prob:.4f}); appending to judge inputs.", flush=True)
                smoke_res = score_texts(model, tok, smoke_strs, labels, class_ids, a.prompt_mode, bs=2, max_len=a.max_len, desc="smoke+ws", append_tid=append_tid)

    for idx_sm, ((name, _, _), (sc, mass, probs)) in enumerate(zip(SMOKE_EXAMPLES, smoke_res)):
        print(f"  SMOKE {name}: score={sc:+.4f}, prob_mass={mass:.4f}, probs={[round(p,3) for p in probs]}", flush=True)
        if mass < 0.50:
            with torch.inference_mode():
                enc = tok([smoke_strs[idx_sm]], return_tensors="pt", add_special_tokens=False).to(next(model.parameters()).device)
                if append_tid is not None:
                    enc["input_ids"] = torch.cat([enc["input_ids"], torch.tensor([[append_tid]], device=enc["input_ids"].device)], dim=1)
                    enc["attention_mask"] = torch.cat([enc["attention_mask"], torch.tensor([[1]], device=enc["attention_mask"].device)], dim=1)
                probs_full = F.softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1)
                topv, topi = torch.topk(probs_full, 10)
                tops = [(tok.convert_ids_to_tokens(int(tid)), round(float(p), 4)) for tid, p in zip(topi, topv)]
                print(f"  SMOKE {name} top-10 next tokens: {tops}", flush=True)
            raise AssertionError(f"Sanity gate failed: {name} prob_mass={mass:.4f} < 0.50")
    assert smoke_res[1][0] > smoke_res[0][0], (
        f"Sanity gate failed: frantic ({smoke_res[1][0]:.4f}) <= calm ({smoke_res[0][0]:.4f})"
    )
    print("Startup sanity gate PASSED.", flush=True)

    formatted = [format_prompt(tok, a.prompt_mode, r["prompt_text"], r["masked_text"]) for r in rows]

    # Retry once at half batch size if CUDA OOM occurs
    try:
        results = score_texts(model, tok, formatted, labels, class_ids, a.prompt_mode, bs=a.bs, max_len=a.max_len, desc=Path(a.out).stem, append_tid=append_tid)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        new_bs = max(1, a.bs // 2)
        print(f"[WARN] OOM at bs={a.bs}; retrying at bs={new_bs}", flush=True)
        results = score_texts(model, tok, formatted, labels, class_ids, a.prompt_mode, bs=new_bs, max_len=a.max_len, desc=Path(a.out).stem, append_tid=append_tid)

    tmp_path = Path(str(out_path) + ".tmp")
    masses = []
    with open(tmp_path, "w") as f:
        for r, (sc, mass, probs) in zip(rows, results):
            masses.append(mass)
            rec = {
                "row_i": r["row_i"],
                "model": r["model"],
                "orig_idx": r["orig_idx"],
                "split": r["split"],
                "prompt_id": r["prompt_id"],
                "arm": r["arm"],
                "emotion": r["emotion"],
                "cond": r["cond"],
                "sample": r["sample"],
                "mask_count": r["mask_count"],
                "score": sc,
                "prob_mass": mass,
                "probs": probs,
            }
            f.write(json.dumps(rec) + "\n")
    os.replace(tmp_path, out_path)
    print(f"Wrote {len(rows)} rows -> {out_path} (mean prob_mass={sum(masses)/len(masses):.4f}, min={min(masses):.4f})", flush=True)


if __name__ == "__main__":
    main()

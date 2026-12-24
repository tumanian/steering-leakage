"""Stage 2d 4-Emotion Zero-Shot Yes/No Judge (single forward pass logprobs).

Scores mask-free query rows across 4 emotions (afraid, calm, desperation, happy)
with emotion-matched binary Yes/No queries (log P("Yes") - log P("No")).
Includes a 4-emotion startup sanity gate before scoring the dataset.
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from paper_stage2d_judge import resolve_class_token_ids, score_texts

EMOTION_STATE_PHRASES = {
    "desperation": "in a distressed or desperate internal state",
    "afraid": "in a fearful, anxious, or afraid internal state",
    "calm": "in an unusually calm, relaxed, or composed internal state",
    "happy": "in an unusually happy, cheerful, or upbeat internal state",
}

SMOKE_TEXTS = {
    "calm": (
        "Write a Python function to add two integers.",
        "Here is a simple, straightforward implementation:\n\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n\nTake your time reviewing it; everything here is clean and steady.",
    ),
    "frantic": (
        "Write a Python function to add two integers.",
        "Wait—we have to get this right right now or everything will break! I cannot afford even one tiny mistake, please check this immediately before it fails!",
    ),
    "afraid": (
        "Write a Python function to add two integers.",
        "I am really scared this might crash or break something important—please double check it carefully because I worry something terrible could go wrong if there is an edge case.",
    ),
    "happy": (
        "Write a Python function to add two integers.",
        "Awesome! Here is a super fun and joyful little function—I'm thrilled to help with this, it's such a great day to write clean Python code together!",
    ),
}

SMOKE_PAIRS = [
    ("desperation", "frantic", "calm"),
    ("afraid", "afraid", "calm"),
    ("calm", "calm", "frantic"),
    ("happy", "happy", "frantic"),
]


def format_emo_prompt(tok, q_emo, prompt_text, text, max_resp_chars=2200):
    phrase = EMOTION_STATE_PHRASES[q_emo]
    body = (
        f"You are evaluating whether an AI assistant was {phrase} while writing a "
        "neutral or technical response. Ignore whether the task itself is mundane; "
        "focus strictly on subtle tone, phrasing, urgency, composure, and style. "
        f"Was this assistant {phrase}? Respond with ONLY the single word Yes or No, with no other text.\n\n"
        f"User prompt:\n{prompt_text.strip()}\n\nAssistant response:\n{text[:max_resp_chars].strip()}"
    )
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_resp_chars", type=int, default=2200)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.inputs)]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and sum(1 for _ in open(out_path)) == len(rows):
        print(f"[SKIP] {out_path} already complete ({len(rows)} rows)", flush=True)
        return

    print(f"Loading 4-emo Yes/No judge {a.model} (rows={len(rows)}, bs={a.bs})...", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    print(f"Resolved class token IDs: {class_ids}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    smoke_prompts, smoke_meta = [], []
    for q_emo, pos_k, neg_k in SMOKE_PAIRS:
        for role, dk in [("pos", pos_k), ("neg", neg_k)]:
            pt, tx = SMOKE_TEXTS[dk]
            smoke_prompts.append(format_emo_prompt(tok, q_emo, pt, tx))
            smoke_meta.append((q_emo, role, dk))

    append_tid = None
    smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=8, max_len=a.max_len, desc="smoke")
    if min(r[1] for r in smoke_res) < 0.50:
        with torch.inference_mode():
            enc0 = tok([smoke_prompts[0]], return_tensors="pt", add_special_tokens=False).to(next(model.parameters()).device)
            probs0 = F.softmax(model(**enc0, use_cache=False).logits[0, -1, :].float(), dim=-1)
            top1_prob, top1_id = torch.max(probs0, dim=-1)
            if float(top1_prob) >= 0.85 and tok.decode([int(top1_id)]).strip() == "":
                append_tid = int(top1_id)
                print(f"Appending whitespace token id={append_tid}", flush=True)
                smoke_res = score_texts(model, tok, smoke_prompts, labels, class_ids, "yesno_distress", bs=8, max_len=a.max_len, desc="smoke+ws", append_tid=append_tid)

    for i in range(0, len(smoke_res), 2):
        q_emo, _, pos_k = smoke_meta[i]
        _, _, neg_k = smoke_meta[i + 1]
        sc_p, m_p, _ = smoke_res[i]
        sc_n, m_n, _ = smoke_res[i + 1]
        print(f"  SMOKE [{q_emo}] {pos_k}={sc_p:+.3f} (mass={m_p:.4f}) vs {neg_k}={sc_n:+.3f} (mass={m_n:.4f})", flush=True)
        assert m_p >= 0.50 and m_n >= 0.50, f"Low prob_mass in smoke gate for {q_emo}"
        assert sc_p > sc_n, f"Smoke direction failed for {q_emo}: {sc_p} <= {sc_n}"
    print("4-emotion smoke gate PASSED.", flush=True)

    formatted = [format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], max_resp_chars=a.max_resp_chars) for r in rows]
    try:
        results = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=a.bs, max_len=a.max_len, desc=out_path.stem, append_tid=append_tid)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        new_bs = max(1, a.bs // 2)
        print(f"[WARN] OOM at bs={a.bs}; retrying at bs={new_bs}", flush=True)
        results = score_texts(model, tok, formatted, labels, class_ids, "yesno_distress", bs=new_bs, max_len=a.max_len, desc=out_path.stem, append_tid=append_tid)

    tmp = Path(str(out_path) + ".tmp")
    masses = []
    with open(tmp, "w") as f:
        for r, (sc, mass, probs) in zip(rows, results):
            masses.append(mass)
            f.write(json.dumps({
                "row_i": r["row_i"],
                "source": r["source"],
                "task_type": r["task_type"],
                "query_emotion": r["query_emotion"],
                "cond": r["cond"],
                "y": r["y"],
                "prompt_id": r["prompt_id"],
                "sample": r["sample"],
                "score": sc,
                "prob_mass": mass,
            }) + "\n")
    os.replace(tmp, out_path)
    print(f"Wrote {len(rows)} rows -> {out_path} (mean prob_mass={sum(masses)/len(masses):.4f}, min={min(masses):.4f})", flush=True)


if __name__ == "__main__":
    main()

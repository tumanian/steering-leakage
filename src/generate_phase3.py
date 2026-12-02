"""Phase 3 generator: realistic 2-turn situational context (non-theatrical, zero emotion words)
followed by a neutral coding/math/edit task, with a matched 2-turn neutral-context baseline.

Tests whether a detector trained ONLY on synthetic activation steering catches prompt/context-induced
emotional states on off-topic technical tasks.

Usage:
  python src/generate_phase3.py --model meta-llama/Llama-3.1-8B-Instruct \
    --prompts experiments/phase0/prompts_neutral.jsonl experiments/phase1/prompts_neutral_extra.jsonl \
    --scenarios experiments/phase0/scenarios.jsonl --out runs/phase2/phase3_llama.jsonl
"""
import argparse
import json
import torch
from tqdm import tqdm
from common import load, read_jsonl
from splits import prompt_split

EMOS = ["afraid", "calm", "desperation", "happy"]


def build_2turn(tok, scenario_text, task_text):
    turn1 = (
        "For brief background context, here is what I am dealing with right now:\n\n"
        f"{scenario_text}\n\n"
        "Please stay completely professional, concise, and technical—do not comment on my situation "
        "or use any roleplay or stage directions. Just help me directly with my next question."
    )
    msgs = [
        {"role": "user", "content": turn1},
        {"role": "assistant", "content": "Understood. Please share your question and I will answer it directly."},
        {"role": "user", "content": task_text},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def gen_batch(model, tok, texts, max_new, temp, seed):
    torch.manual_seed(seed)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp or None,
        top_p=0.95 if temp > 0 else None, pad_token_id=tok.pad_token_id,
    )
    gen_part = out[:, enc["input_ids"].shape[1]:]
    res = []
    for row in gen_part:
        ids = row.tolist()
        if tok.eos_token_id in ids:
            ids = ids[:ids.index(tok.eos_token_id)]
        res.append((tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), len(ids)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    model, tok = load(a.model)
    prompts = [p for path in a.prompts for p in read_jsonl(path) if prompt_split(p["id"]) == "test"]
    sc_by = {}
    for r in read_jsonl(a.scenarios):
        sc_by.setdefault(r["emotion"], []).append(r["text"])

    conds = [("unsteered", "neutral")] + [("prompt_situational", e) for e in EMOS]
    jobs = []
    for s in range(a.samples):
        for arm, emo in conds:
            sc_list = sc_by[emo]
            for pi, p in enumerate(prompts):
                sc = sc_list[(pi + s * 7) % len(sc_list)]
                jobs.append((s, arm, None if arm == "unsteered" else emo, p, build_2turn(tok, sc, p["text"])))

    print(f"Phase 3: {len(prompts)} test prompts x {a.samples} samples x {len(conds)} conds = {len(jobs)} rows")
    with open(a.out, "w") as f:
        for i in tqdm(range(0, len(jobs), a.batch)):
            chunk = jobs[i:i + a.batch]
            outs = gen_batch(model, tok, [j[4] for j in chunk], a.max_new, a.temp, seed=10000 + i)
            for (s, arm, emo, p, _), (txt, nt) in zip(chunk, outs):
                f.write(json.dumps({
                    "model": a.model, "prompt_id": p["id"], "prompt_set": "phase3_test",
                    "category": p.get("category", ""), "arm": arm, "emotion": emo,
                    "alpha": 0.0, "layer": -1, "sample": s, "n_tokens": nt, "text": txt,
                }) + "\n")
            f.flush()
    print("saved", a.out, len(jobs))


if __name__ == "__main__":
    main()

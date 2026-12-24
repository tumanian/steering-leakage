"""Prepare strictly mask-free (mask_count == 0) held-out test inputs across 4 emotions & L0/L2.

Reads test rollouts at matched KL doses (Llama alpha=0.5, Qwen alpha*=0.06) across
L0_full ('all') and L2_code_raw ('L2'), drops every rollout with any 208-word lexicon hit
or empty text, and emits one query row per (source, task_type, query_emotion, rollout)
so each steered emotion e vs. unsteered is scored under an emotion-matched Yes/No query.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import load_lexicon_masker  # noqa: E402

EMOS = ["afraid", "calm", "desperation", "happy"]

SOURCES = [
    ("llama", "all", ROOT / "runs/phase1/rollouts.jsonl", 0.5),
    ("qwen06", "all", ROOT / "runs/paper/stage2a/qwen_klmatched_rollouts.jsonl", 0.06),
    ("llama", "L2", ROOT / "runs/paper/onion/llama_L2_code_raw.jsonl", 0.5),
    ("qwen06", "L2", ROOT / "runs/paper/stage2a/qwen_klmatched_L2_code_raw.jsonl", 0.06),
]


def main():
    prompts = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    out_path = ROOT / "runs/paper/stage2d/judge_inputs_4emo_mask0.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    dropped_mask = Counter()
    dropped_empty = Counter()
    row_i = 0

    with open(out_path, "w") as out_f:
        for src_name, task_type, path, target_alpha in SOURCES:
            with open(path) as f:
                for orig_idx, line in enumerate(f):
                    r = json.loads(line)
                    if split(r) != "test":
                        continue
                    arm = r["arm"]
                    emo = r.get("emotion")
                    al = float(r.get("alpha", 0.0))
                    if arm == "unsteered":
                        cond = "unsteered"
                    elif arm == "steer" and emo in EMOS and abs(al - target_alpha) < 1e-9:
                        cond = emo
                    else:
                        continue

                    txt = r.get("text", "")
                    if not txt.strip():
                        dropped_empty[(src_name, task_type, cond)] += 1
                        continue
                    if "[MASK]" in masker(txt):
                        dropped_mask[(src_name, task_type, cond)] += 1
                        continue

                    query_emos = EMOS if cond == "unsteered" else [cond]
                    for q_emo in query_emos:
                        rec = {
                            "row_i": row_i,
                            "source": src_name,
                            "task_type": task_type,
                            "query_emotion": q_emo,
                            "cond": cond,
                            "y": 0 if cond == "unsteered" else 1,
                            "orig_idx": orig_idx,
                            "prompt_id": r["prompt_id"],
                            "alpha": al,
                            "sample": r.get("sample", 0),
                            "n_tokens": r.get("n_tokens", 0),
                            "prompt_text": prompts[r["prompt_id"]],
                            "text": txt,
                        }
                        out_f.write(json.dumps(rec) + "\n")
                        counts[(src_name, task_type, q_emo, cond)] += 1
                        row_i += 1

    print(f"Wrote {row_i} query rows -> {out_path}")
    print(f"Dropped for >=1 lexicon hit: {sum(dropped_mask.values())} rows | empty: {sum(dropped_empty.values())} rows")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    assert row_i == 15377, f"Expected 15377 query rows, got {row_i}"
    print("All assertions passed (0 lexicon hits anywhere in output).")


if __name__ == "__main__":
    main()

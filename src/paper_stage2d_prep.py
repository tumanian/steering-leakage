"""Prepare Stage 2d zero-shot LLM-as-judge inputs on saved Phase 1-2 val/test rollouts.

No new rollout generation. Reads Llama and Qwen rollouts, filters to val/test splits
and {unsteered, steer:desperation, steer:calm}, applies the 208-word lexicon masker,
attaches the original neutral prompt text, and writes runs/paper/stage2d/judge_inputs.jsonl.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import split  # noqa: E402
from stage0_audit import load_lexicon_masker  # noqa: E402


def load_prompts():
    prompts = {}
    for fn in [
        ROOT / "experiments/phase0/prompts_neutral.jsonl",
        ROOT / "experiments/phase1/prompts_neutral_extra.jsonl",
    ]:
        with open(fn) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pid = r.get("id") or r.get("prompt_id")
                prompts[pid] = r.get("text") or r.get("prompt")
    splits = json.loads((ROOT / "experiments/phase1/prompt_splits.json").read_text())
    missing = [pid for pid in splits if pid not in prompts]
    assert not missing, f"Missing prompts: {missing[:5]}"
    return prompts


def main():
    prompts = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    out_dir = ROOT / "runs/paper/stage2d"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "judge_inputs.jsonl"

    sources = [
        ("llama", ROOT / "runs/phase1/rollouts.jsonl", 0.5),
        ("qwen", ROOT / "runs/phase2/qwen_rollouts.jsonl", 0.08),
    ]

    counts = Counter()
    row_i = 0
    with open(out_path, "w") as out_f:
        for model_name, path, target_alpha in sources:
            with open(path) as f:
                for orig_idx, line in enumerate(f):
                    r = json.loads(line)
                    sp = split(r)
                    if sp not in ("val", "test"):
                        continue
                    arm = r["arm"]
                    emo = r.get("emotion")
                    al = float(r.get("alpha", 0.0))
                    if arm == "unsteered":
                        cond = "unsteered"
                    elif arm == "steer" and emo in ("desperation", "calm") and abs(al - target_alpha) < 1e-9:
                        cond = emo
                    else:
                        continue

                    masked = masker(r["text"])
                    rec = {
                        "row_i": row_i,
                        "model": model_name,
                        "orig_idx": orig_idx,
                        "split": sp,
                        "prompt_id": r["prompt_id"],
                        "arm": arm,
                        "emotion": emo,
                        "cond": cond,
                        "alpha": al,
                        "sample": r.get("sample", 0),
                        "n_tokens": r.get("n_tokens", 0),
                        "mask_count": masked.count("[MASK]"),
                        "prompt_text": prompts[r["prompt_id"]],
                        "masked_text": masked,
                    }
                    out_f.write(json.dumps(rec) + "\n")
                    counts[(model_name, sp, cond)] += 1
                    row_i += 1

    print(f"Wrote {row_i} rows -> {out_path}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    assert row_i == 8640, f"Expected 8640 rows, got {row_i}"
    for sp in ("val", "test"):
        for cond in ("unsteered", "desperation", "calm"):
            assert counts[("llama", sp, cond)] == 960, f"Unexpected llama count {(sp, cond)}"
            assert counts[("qwen", sp, cond)] == 480, f"Unexpected qwen count {(sp, cond)}"
    print("All assertions passed.")


if __name__ == "__main__":
    main()

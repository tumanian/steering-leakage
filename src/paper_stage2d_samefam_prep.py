"""Prepare Stage 2d same-family & equal-KL (qwen_006) judge inputs ($0 CPU).

Writes:
1. runs/paper/stage2d/judge_inputs_plus_qm.jsonl (11,520 rows: 5,760 llama + 2,880 qwen + 2,880 qwen_006)
2. runs/paper/stage2d/judge_inputs_qm_only.jsonl (2,880 rows: qwen_006 only)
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


def main():
    prompts = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    stage2d_dir = ROOT / "runs/paper/stage2d"
    base_path = stage2d_dir / "judge_inputs.jsonl"
    qm_rollouts = ROOT / "runs/paper/stage2a/qwen_klmatched_rollouts.jsonl"

    out_all = stage2d_dir / "judge_inputs_plus_qm.jsonl"
    out_qm = stage2d_dir / "judge_inputs_qm_only.jsonl"

    counts = Counter()
    row_i = 0
    with open(out_all, "w") as fall, open(out_qm, "w") as fqm:
        with open(base_path) as fbase:
            for line in fbase:
                r = json.loads(line)
                assert r["row_i"] == row_i, f"row_i mismatch: {r['row_i']} != {row_i}"
                fall.write(json.dumps(r) + "\n")
                counts[(r["model"], r["split"], r["cond"])] += 1
                row_i += 1

        target_alpha = 0.06
        with open(qm_rollouts) as fsrc:
            for orig_idx, line in enumerate(fsrc):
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
                    "model": "qwen_006",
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
                s = json.dumps(rec) + "\n"
                fall.write(s)
                fqm.write(s)
                counts[("qwen_006", sp, cond)] += 1
                row_i += 1

    print(f"Wrote {row_i} rows -> {out_all}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    assert row_i == 11520, f"Expected 11520 rows, got {row_i}"
    for sp in ("val", "test"):
        for cond in ("unsteered", "desperation", "calm"):
            assert counts[("llama", sp, cond)] == 960
            assert counts[("qwen", sp, cond)] == 480
            assert counts[("qwen_006", sp, cond)] == 480
    print("All assertions passed.")


if __name__ == "__main__":
    main()

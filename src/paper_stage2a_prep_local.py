"""Prepare lightweight local inputs for Stage 2a KL-matched Qwen whisper replication ($0 CPU).

Writes to runs/paper/stage2a/:
  - prompts_val.jsonl: exact 60 validation prompts (zero test leakage)
  - qwen_unsteered_base.jsonl: exact 2,400 unsteered Qwen rows (with gen_ids for byte-exact KL audit)
  - llama_rollouts_textonly.jsonl: 28,800 main-alpha (0.0, 0.5) Llama rows stripped of gen_ids (~5 MB)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import prompt_split  # noqa: E402


def main():
    out_dir = ROOT / "runs/paper/stage2a"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact 60 val prompts
    n_val = 0
    with open(out_dir / "prompts_val.jsonl", "w") as out_f:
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
                    if prompt_split(pid) == "val":
                        out_f.write(json.dumps({"id": pid, "category": r.get("category", ""), "text": r["text"]}) + "\n")
                        n_val += 1
    assert n_val == 60, f"Expected 60 val prompts, got {n_val}"

    # 2. Exact 2,400 Qwen unsteered rows (keep gen_ids intact for surprisal_features.py)
    n_qu = 0
    with open(ROOT / "runs/phase2/qwen_rollouts.jsonl") as f, open(out_dir / "qwen_unsteered_base.jsonl", "w") as out_f:
        for line in f:
            r = json.loads(line)
            if r["arm"] == "unsteered":
                out_f.write(line)
                n_qu += 1
    assert n_qu == 2400, f"Expected 2400 unsteered Qwen rows, got {n_qu}"

    # 3. 28,800 main-alpha Llama rows stripped of gen_ids for fast rsync
    n_ll = 0
    with open(ROOT / "runs/phase1/rollouts.jsonl") as f, open(out_dir / "llama_rollouts_textonly.jsonl", "w") as out_f:
        for line in f:
            r = json.loads(line)
            if abs(float(r.get("alpha", 0.0))) < 1e-9 or abs(float(r.get("alpha", 0.0)) - 0.5) < 1e-9:
                r.pop("gen_ids", None)
                out_f.write(json.dumps(r) + "\n")
                n_ll += 1
    assert n_ll == 28800, f"Expected 28800 main-alpha Llama rows, got {n_ll}"
    print(f"Stage 2a local prep ok: prompts_val={n_val}, qwen_unsteered={n_qu}, llama_textonly={n_ll}")


if __name__ == "__main__":
    main()

"""Build L0_full..L3_pure_code views for KL-matched Qwen rollouts (Stage 2a)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_onion_prep import (  # noqa: E402
    extract_first_code,
    load_masker,
    strip_comments_and_docstrings,
    strip_prose,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()

    pids = set(json.loads((ROOT / "experiments/paper/onion_code_pids.json").read_text())["prompts"])
    assert len(pids) == 127
    masker = load_masker(ROOT / "experiments/phase0/lexicon.json")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = ["L0_full", "L1_prose", "L2_code_raw", "L3_pure_code"]
    writers = {lv: open(out_dir / f"qwen_klmatched_{lv}.jsonl", "w") for lv in levels}

    arm_tot, arm_kept = Counter(), Counter()
    with open(a.rollouts) as f:
        for line in f:
            r = json.loads(line)
            if r["prompt_id"] not in pids:
                continue
            arm = r["arm"]
            if arm in ("steer", "rand_dense") and abs(float(r["alpha"]) - a.alpha) > 1e-9:
                continue
            if arm not in ("unsteered", "steer", "rand_dense"):
                continue
            arm_tot[arm] += 1

            lang, code_raw = extract_first_code(r["text"])
            if not code_raw.strip():
                continue
            l3 = strip_comments_and_docstrings(code_raw, lang)
            if not l3.strip():
                continue
            l1 = strip_prose(r["text"])

            arm_kept[arm] += 1
            views = {
                "L0_full": masker(r["text"]),
                "L1_prose": masker(l1),
                "L2_code_raw": masker(code_raw.strip()),
                "L3_pure_code": l3,
            }
            base = {k: v for k, v in r.items() if k not in ("text", "gen_ids")}
            base["code_lang"] = lang or "unknown"
            for lv, txt in views.items():
                writers[lv].write(json.dumps({**base, "text": txt}) + "\n")

    for w in writers.values():
        w.close()
    ret = {k: f"{arm_kept[k]}/{arm_tot[k]} ({100*arm_kept[k]/max(1,arm_tot[k]):.1f}%)" for k in sorted(arm_tot)}
    print(f"qwen_klmatched onion retention (alpha={a.alpha}): {ret}", flush=True)


if __name__ == "__main__":
    main()

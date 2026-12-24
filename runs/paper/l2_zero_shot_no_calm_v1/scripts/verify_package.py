"""Step B1: Verify L2_zero_shot_no_calm.zip contents locally without modifying supplied files."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ZIP_PATH = Path("/Users/tumanian/Documents/Codex/2026-12-23/independent-scientific-audit-activation-steering-leakage/outputs/L2_zero_shot_no_calm.zip")
EXPECTED_ZIP_SHA = "d8c5c592de12824a0cae491a0d8286e63b6666f15f8fb1f97299348989128311"
REPO = Path("/Users/tumanian/steering_leakage")
OUT = REPO / "runs/paper/l2_zero_shot_no_calm_v1"
ARMS = ["happy", "afraid", "desperation", "unsteered", "rand_dense"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    zip_sha = sha256_file(ZIP_PATH)
    assert zip_sha == EXPECTED_ZIP_SHA, f"ZIP SHA mismatch: {zip_sha} != {EXPECTED_ZIP_SHA}"
    print(f"[OK] ZIP SHA-256 matches: {zip_sha}")

    supplied = [
        "README.txt",
        "reader/inputs.jsonl",
        "reader/prompts.py",
        "local/key.csv",
        "local/manifest.json",
        "local/prepare.py",
        "local/score.py",
    ]
    hashes = {rel: sha256_file(OUT / rel) for rel in supplied}
    hashes["__zip__"] = zip_sha
    (OUT / "analysis/supplied_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

    # Verify inputs.jsonl
    inputs_lines = (OUT / "reader/inputs.jsonl").read_text().splitlines()
    codes = [json.loads(l)["code"] for l in inputs_lines]
    assert len(codes) == 1306, f"Expected 1306 snippets, got {len(codes)}"
    assert len(set(codes)) == 1306, "Duplicate snippets in reader/inputs.jsonl"
    assert all(isinstance(c, str) and c.strip() for c in codes)
    for bad in ("[MASK]", "<|", "<snippet>", "</snippet>", "[INST]"):
        assert all(bad not in c for c in codes), f"Forbidden marker {bad} found in snippet"

    # Zero lexicon hits check
    lex = json.loads((REPO / "experiments/phase0/lexicon.json").read_text())
    terms = set(sum(lex.values(), []))
    mask_re = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(terms, key=lambda v: (-len(v), v)))) + r")\w*\b", re.I)
    lex_hits = sum(1 for c in codes if mask_re.search(c))
    assert lex_hits == 0, f"Found {lex_hits} snippets with lexicon hits!"
    print(f"[OK] reader/inputs.jsonl: 1,306 unique snippets, 0 lexicon hits, 0 forbidden markers")

    # Verify key.csv
    with (OUT / "local/key.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 1641, f"Expected 1641 records, got {len(records)}"
    assert set(int(r["index"]) for r in records) == set(range(1306)), "key.csv index coverage mismatch"
    prompts_by_ga = defaultdict(set)
    counts = defaultdict(Counter)
    for r in records:
        g, p, a = r["generator"], r["prompt"], r["condition"]
        assert g in ("Llama", "Qwen"), f"Unexpected generator: {g}"
        assert a in ARMS, f"Unexpected condition: {a}"
        assert a != "calm", "calm must be excluded!"
        prompts_by_ga[(g, a)].add(p)
        counts[g][a] += 1
    shared_prompts = set.intersection(*(prompts_by_ga[(g, a)] for g in ("Llama", "Qwen") for a in ARMS))
    union_prompts = set.union(*(prompts_by_ga[(g, a)] for g in ("Llama", "Qwen") for a in ARMS))
    assert len(shared_prompts) == 27 and shared_prompts == union_prompts, (
        f"Prompt mismatch: shared={len(shared_prompts)}, union={len(union_prompts)}"
    )
    assert "p1_085" not in shared_prompts
    print(f"[OK] local/key.csv: 1,641 records, 27 shared prompts, all 5 arms present for both generators")
    print(f"     Counts: { {g: dict(counts[g]) for g in ('Llama', 'Qwen')} }")

    # Verify manifest.json and repo input hashes
    man = json.loads((OUT / "local/manifest.json").read_text())
    assert man["shared_prompt_count"] == 27
    assert man["unique_code"] == 1306
    assert man["record_count"] == 1641
    assert man["excluded_prompt_ids"] == ["p1_085"]
    for rel, exp_h in man["inputs"].items():
        got_h = sha256_file(REPO / rel)
        assert got_h == exp_h, f"Repo input hash mismatch for {rel}: {got_h} != {exp_h}"
    print(f"[OK] All {len(man['inputs'])} repo input SHA-256 hashes match local/manifest.json")

    # Verify prompts.py yields 31,344 items
    import sys
    sys.path.insert(0, str(OUT / "reader"))
    import prompts
    assert len(prompts.ORDERS) == 24
    assert prompts.OPTIONS == ("Positive", "Negative", "None", "Not sure")
    n_items = sum(1 for _ in prompts.inputs())
    assert n_items == 1306 * 24 == 31344
    print(f"[OK] reader/prompts.py: 24 orders x 1,306 snippets = {n_items} items")
    print("[VERIFIED] Package verification complete.")


if __name__ == "__main__":
    main()

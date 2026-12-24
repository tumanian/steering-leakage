"""Build s4_rollouts.js bundle for interactive Slide 4 row click modal.

Reads judge_inputs_4emo_mask0.jsonl plus Llama-8B and Qwen-7B Yes/No scores,
pairs distinct held-out test prompts (unsteered vs. steered) per cell, selects
12 representative pairs (4 top delta, 4 typical/mid, 4 missed/lowest delta),
and writes window.S4_ROLLOUTS to static/steering_slides/s4_rollouts.js.
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/Users/tumanian/steering_leakage")
INPUTS_PATH = ROOT / "runs/paper/stage2d/judge_inputs_4emo_mask0.jsonl"
JUDGES = [
    ("llama8b", ROOT / "runs/paper/stage2d/judge_4emo_llama8b_yesno.jsonl"),
    ("qwen7b", ROOT / "runs/paper/stage2d/judge_4emo_qwen7b_yesno.jsonl"),
]
OUT_JS = Path("/Users/tumanian/experiments/mcp_blog/static/steering_slides/s4_rollouts.js")


def pick_pair_for_prompt(u_list, s_list):
    """Pick one clean pair for a prompt, preferring matching sample index near median."""
    by_s0 = {r["sample"]: r for r in u_list}
    by_s1 = {r["sample"]: r for r in s_list}
    common = sorted(set(by_s0) & set(by_s1))
    if common:
        cands = [(by_s0[smp], by_s1[smp]) for smp in common]
        cands.sort(key=lambda pair: pair[1]["score"] - pair[0]["score"])
        u_r, s_r = cands[len(cands) // 2]
        return u_r, s_r
    u_sorted = sorted(u_list, key=lambda r: r["score"])
    s_sorted = sorted(s_list, key=lambda r: r["score"])
    return u_sorted[len(u_sorted) // 2], s_sorted[len(s_sorted) // 2]


def main():
    inp = {}
    with open(INPUTS_PATH) as f:
        for line in f:
            r = json.loads(line)
            inp[r["row_i"]] = r

    bundle = {}
    total_pairs = 0
    for jkey, jpath in JUDGES:
        by_cell = defaultdict(lambda: defaultdict(lambda: {0: [], 1: []}))
        with open(jpath) as f:
            for line in f:
                p = json.loads(line)
                r = inp[p["row_i"]]
                rec = {
                    "prompt_id": r["prompt_id"],
                    "sample": r["sample"],
                    "score": float(p["score"]),
                    "prompt_text": r["prompt_text"],
                    "text": r["text"],
                }
                cell_key = f"{r['query_emotion']}|{r['source']}|{r['task_type']}|{jkey}"
                by_cell[cell_key][r["prompt_id"]][r["y"]].append(rec)

        for cell_key, pid_map in sorted(by_cell.items()):
            pairs = []
            for pid, arms in pid_map.items():
                if not arms[0] or not arms[1]:
                    continue
                u_r, s_r = pick_pair_for_prompt(arms[0], arms[1])
                pairs.append({
                    "pid": pid,
                    "su": round(u_r["score"], 3),
                    "ss": round(s_r["score"], 3),
                    "d": round(s_r["score"] - u_r["score"], 3),
                    "p": u_r["prompt_text"],
                    "u": u_r["text"],
                    "s": s_r["text"],
                })
            pairs.sort(key=lambda x: x["d"], reverse=True)
            n = len(pairs)
            assert n >= 12, f"Expected >= 12 distinct prompt pairs in {cell_key}, got {n}"

            top_ix = [0, 1, 2, 3]
            mid_start = max(4, min(n - 8, (n // 2) - 2))
            mid_ix = [mid_start, mid_start + 1, mid_start + 2, mid_start + 3]
            low_ix = [n - 4, n - 3, n - 2, n - 1]
            assert len(set(top_ix + mid_ix + low_ix)) == 12, f"Overlap in indices for {cell_key} (n={n})"

            selected = []
            for bname, idxs in [("top", top_ix), ("mid", mid_ix), ("low", low_ix)]:
                for ix in idxs:
                    item = dict(pairs[ix])
                    item["b"] = bname
                    selected.append(item)
            bundle[cell_key] = selected
            total_pairs += len(selected)

    assert len(bundle) == 32, f"Expected 32 cells, got {len(bundle)}"
    assert total_pairs == 384, f"Expected 384 pairs, got {total_pairs}"

    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    js = "window.S4_ROLLOUTS = " + json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + ";\n"
    OUT_JS.write_text(js, encoding="utf-8")
    size_kb = OUT_JS.stat().st_size / 1024.0
    print(f"Wrote {len(bundle)} cells ({total_pairs} pairs) -> {OUT_JS} ({size_kb:.1f} KB)")
    assert size_kb < 3072, f"Bundle unexpectedly large: {size_kb:.1f} KB"


if __name__ == "__main__":
    main()

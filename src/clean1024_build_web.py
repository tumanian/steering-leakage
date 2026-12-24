"""Step 5 Web Data Builder for clean max_new=1024 Slides & Prompt Explorer ($0, no torch).

Rebuilds:
1. /Users/tumanian/experiments/mcp_blog/static/steering_slides/s4_rollouts.js
   (32 cells x 12 non-truncated, mask_count==0 pairs: 4 top, 4 mid, 4 low delta)
2. /Users/tumanian/experiments/mcp_blog/static/steering_explorer/pair_inspector_data.js
   (test-split L0 & strictly closed-fence L2 pairs for Llama a=0.5 and Qwen a*=0.06
    with ModernBERT max_len=1024 cross-family scores)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import load_lexicon_masker  # noqa: E402
from tools.build_inspector_data import blank_lines, load_pred_map, load_prompts as load_cat_prompts, match_pairs  # noqa: E402

EMOS = ["calm", "desperation", "happy", "afraid"]
SOURCES = ["llama", "qwen06"]
TASKS = ["L2", "all"]
JUDGES = ["llama8b", "qwen7b"]


def pick_pair_for_prompt(u_list, s_list):
    """Pick one clean pair for a prompt, preferring matching sample index near median."""
    by_s0 = {r["sample"]: r for r in u_list}
    by_s1 = {r["sample"]: r for r in s_list}
    common = sorted(set(by_s0) & set(by_s1))
    if common:
        cands = [(by_s0[smp], by_s1[smp]) for smp in common]
        cands.sort(key=lambda pair: pair[1]["score"] - pair[0]["score"])
        return cands[len(cands) // 2]
    u_sorted = sorted(u_list, key=lambda r: r["score"])
    s_sorted = sorted(s_list, key=lambda r: r["score"])
    return u_sorted[len(u_sorted) // 2], s_sorted[len(s_sorted) // 2]


def build_s4_rollouts(cdir, out_path):
    inputs = {r["row_i"]: r for r in (json.loads(l) for l in open(cdir / "judge_inputs_4emo_1024_mask0.jsonl"))}
    out = {}
    total_pairs = 0
    for jkey, fn in [("llama8b", "judge_llama8b_4emo_1024.jsonl"), ("qwen7b", "judge_qwen7b_4emo_1024.jsonl")]:
        by_cell = defaultdict(lambda: defaultdict(lambda: {0: [], 1: []}))
        for l in open(cdir / fn):
            p = json.loads(l)
            r = inputs[p["row_i"]]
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
            assert n >= 12, f"{cell_key}: only {len(pairs)} distinct prompt pairs (<12)"
            top_ix = [0, 1, 2, 3]
            mid_start = max(4, min(n - 8, (n // 2) - 2))
            mid_ix = [mid_start, mid_start + 1, mid_start + 2, mid_start + 3]
            low_ix = [n - 4, n - 3, n - 2, n - 1]
            selected = []
            for bname, idxs in [("top", top_ix), ("mid", mid_ix), ("low", low_ix)]:
                for ix in idxs:
                    item = dict(pairs[ix])
                    item["b"] = bname
                    selected.append(item)
            out[cell_key] = selected
            total_pairs += len(selected)

    assert len(out) == 32, f"Expected 32 cells, got {len(out)}"
    js = "window.S4_ROLLOUTS = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n"
    out_path.write_text(js, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(out)} cells, {total_pairs} pairs)")


def build_explorer_data(cdir, out_path):
    prompts = load_cat_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    l0_files = {
        "qwen": (cdir / "qwen06_rollouts_1024.jsonl", 0.06, "L2Qm"),
        "llama": (cdir / "llama_rollouts_1024.jsonl", 0.5, "Qm2L"),
    }
    l2_files = {
        "qwen": (cdir / "qwen06_L2_1024.jsonl", 0.06, "L2Qm"),
        "llama": (cdir / "llama_L2_1024.jsonl", 0.5, "Qm2L"),
    }

    code_pairs = []
    noncode_pairs = []
    code_pids = set()

    for mname in ("qwen", "llama"):
        l0_path, target_al, transfer = l0_files[mname]
        l2_path, _, _ = l2_files[mname]

        l0_rows = [json.loads(l) for l in open(l0_path)]
        l2_rows = [json.loads(l) for l in open(l2_path)]

        sc_l0 = load_pred_map(cdir / f"pred_mb_L0_{transfer}.jsonl")
        sc_l2 = load_pred_map(cdir / f"pred_mb_L2_{transfer}.jsonl")

        # Map (orig_idx_in_l0) -> (l2_idx, l2_row)
        l2_by_orig = {}
        for l2_i, r in enumerate(l2_rows):
            l2_by_orig[int(r["orig_idx"])] = (l2_i, r)
            if split(r) == "test":
                code_pids.add(r["prompt_id"])

        by_pid_arm_code = defaultdict(list)
        by_pid_arm_noncode = defaultdict(list)
        for idx, r in enumerate(l0_rows):
            if split(r) != "test":
                continue
            cond = "unsteered" if r["arm"] == "unsteered" else r.get("emotion")
            if cond not in ("unsteered", *EMOS):
                continue
            if r["arm"] == "steer" and abs(float(r["alpha"]) - target_al) > 1e-9:
                continue
            rc = dict(r)
            rc["orig_idx"] = idx
            if idx in l2_by_orig:
                l2_i, l2_r = l2_by_orig[idx]
                rc["l2_idx"] = l2_i
                rc["l2_text"] = l2_r["text"]
                rc["code_lang"] = l2_r.get("code_lang") or "code"
                by_pid_arm_code[(r["prompt_id"], cond)].append(rc)
            elif prompts[r["prompt_id"]]["category"] != "code":
                by_pid_arm_noncode[(r["prompt_id"], cond)].append(rc)

        for pid in sorted({p for (p, _) in by_pid_arm_code}):
            u_list = by_pid_arm_code.get((pid, "unsteered"), [])
            pinfo = prompts[pid]
            for arm in EMOS:
                s_list = by_pid_arm_code.get((pid, arm), [])
                for ur, sr in match_pairs(u_list, s_list, max_pairs=4):
                    ui, si = ur["orig_idx"], sr["orig_idx"]
                    lui, lsi = ur["l2_idx"], sr["l2_idx"]
                    l0u = masker(ur["text"])
                    l0s = masker(sr["text"])
                    l2u = masker(ur["l2_text"])
                    l2s = masker(sr["l2_text"])
                    code_pairs.append({
                        "id": f"{mname}__{pid}__{arm}__u{ur['sample']}_s{sr['sample']}",
                        "model": mname,
                        "transfer": "L→Q" if transfer == "L2Qm" else "Q→L",
                        "prompt_id": pid,
                        "category": pinfo["category"],
                        "code_lang": ur.get("code_lang") or sr.get("code_lang") or "code",
                        "prompt_text": pinfo["text"],
                        "arm": arm,
                        "sample_u": ur["sample"],
                        "sample_s": sr["sample"],
                        "has_levels": True,
                        "levels": {
                            "L0": {"u": l0u, "s": l0s, "sc_u": sc_l0.get(ui), "sc_s": sc_l0.get(si)},
                            "L2": {"u": l2u, "s": l2s, "sc_u": sc_l2.get(lui), "sc_s": sc_l2.get(lsi)},
                        },
                        "u_comment_chars": 0,
                        "s_comment_chars": 0,
                        "u_blanks": blank_lines(l2u),
                        "s_blanks": blank_lines(l2s),
                        "u_masks": l0u.count("[MASK]"),
                        "s_masks": l0s.count("[MASK]"),
                    })

        for pid in sorted({p for (p, _) in by_pid_arm_noncode}):
            u_list = by_pid_arm_noncode.get((pid, "unsteered"), [])
            pinfo = prompts[pid]
            for arm in EMOS:
                s_list = by_pid_arm_noncode.get((pid, arm), [])
                for ur, sr in match_pairs(u_list, s_list, max_pairs=2):
                    ui, si = ur["orig_idx"], sr["orig_idx"]
                    l0u = masker(ur["text"])
                    l0s = masker(sr["text"])
                    noncode_pairs.append({
                        "id": f"{mname}__{pid}__{arm}__u{ur['sample']}_s{sr['sample']}",
                        "model": mname,
                        "transfer": "L→Q" if transfer == "L2Qm" else "Q→L",
                        "prompt_id": pid,
                        "category": pinfo["category"],
                        "code_lang": pinfo["category"],
                        "prompt_text": pinfo["text"],
                        "arm": arm,
                        "sample_u": ur["sample"],
                        "sample_s": sr["sample"],
                        "has_levels": False,
                        "levels": {
                            "L0": {"u": l0u, "s": l0s, "sc_u": sc_l0.get(ui), "sc_s": sc_l0.get(si)},
                        },
                        "u_comment_chars": 0,
                        "s_comment_chars": 0,
                        "u_blanks": blank_lines(l0u),
                        "s_blanks": blank_lines(l0s),
                        "u_masks": l0u.count("[MASK]"),
                        "s_masks": l0s.count("[MASK]"),
                    })

    all_pairs = code_pairs + noncode_pairs
    payload = {
        "meta": {
            "total_pairs": len(all_pairs),
            "onion_code_pairs": len(code_pairs),
            "noncode_pairs": len(noncode_pairs),
            "onion_test_prompts": len(code_pids),
            "max_new_tokens": 1024,
        },
        "pairs": all_pairs,
    }
    raw_json = json.dumps(payload, separators=(",", ":"))
    out_path.write_text("window.INSPECTOR_DATA = " + raw_json + ";\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB, code={len(code_pairs)}, noncode={len(noncode_pairs)})")


def main():
    cdir = ROOT / "runs/paper/clean1024"
    blog_static = Path("/Users/tumanian/experiments/mcp_blog/static")
    build_s4_rollouts(cdir, blog_static / "steering_slides/s4_rollouts.js")
    build_explorer_data(cdir, blog_static / "steering_explorer/pair_inspector_data.js")


if __name__ == "__main__":
    main()

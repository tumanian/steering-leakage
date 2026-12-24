"""Build side-by-side steered vs. unsteered pair payload for tools/pair_inspector.html.

Outputs tools/pair_inspector_data.js (`window.INSPECTOR_DATA = ...;`) from held-out `test`
prompts only (no server required; opens directly via file://).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import split  # noqa: E402
from stage0_audit import load_lexicon_masker  # noqa: E402

ONION_LEVELS = [
    ("L0", "L0_full"),
    ("L1", "L1_prose"),
    ("L2", "L2_code_raw"),
    ("L3", "L3_pure_code"),
    ("L4", "L4_pure_nostr"),
]
ARMS = ["desperation", "afraid", "calm", "happy", "rand_dense"]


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
                prompts[pid] = {
                    "category": r.get("category", "unknown"),
                    "text": r.get("text") or r.get("prompt"),
                }
    return prompts


def load_pred_map(path):
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[int(r["idx"])] = round(float(r["score"]), 4)
    return out


def arm_key(r, target_alpha):
    arm = r["arm"]
    if arm == "unsteered":
        return "unsteered"
    al = float(r.get("alpha", 0.0))
    if abs(al - target_alpha) > 1e-9:
        return None
    if arm == "rand_dense":
        return "rand_dense"
    if arm == "steer":
        return r.get("emotion")
    return None


def match_pairs(u_list, s_list, max_pairs):
    """Match steered items to unsteered items by sample index first, then remaining order."""
    u_by_s = {r["sample"]: r for r in u_list}
    used_u = set()
    used_s = set()
    pairs = []
    for sr in sorted(s_list, key=lambda x: x["sample"]):
        ur = u_by_s.get(sr["sample"])
        if ur is not None and ur["orig_idx"] not in used_u:
            pairs.append((ur, sr))
            used_u.add(ur["orig_idx"])
            used_s.add(sr["orig_idx"])
            if len(pairs) >= max_pairs:
                return pairs
    rem_u = [u for u in sorted(u_list, key=lambda x: x["sample"]) if u["orig_idx"] not in used_u]
    rem_s = [s for s in sorted(s_list, key=lambda x: x["sample"]) if s["orig_idx"] not in used_s]
    for ur, sr in zip(rem_u, rem_s):
        pairs.append((ur, sr))
        if len(pairs) >= max_pairs:
            break
    return pairs


def blank_lines(txt):
    return sum(1 for ln in txt.splitlines() if not ln.strip())


def build_onion_pairs(prompts, max_per_arm=4):
    onion_dir = ROOT / "runs/paper/onion"
    pairs = []
    onion_pids = set()

    for model, transfer, target_alpha in [("qwen", "L2Q", 0.08), ("llama", "Q2L", 0.5)]:
        lv_rows = {}
        lv_steer_sc = {}
        lv_rand_sc = {}
        for short_lv, full_lv in ONION_LEVELS:
            with open(onion_dir / f"{model}_{full_lv}.jsonl") as f:
                lv_rows[short_lv] = [json.loads(line) for line in f]
            lv_steer_sc[short_lv] = load_pred_map(
                onion_dir / f"pred_{transfer}_{full_lv}_steer_vs_unsteered.jsonl"
            )
            lv_rand_sc[short_lv] = load_pred_map(
                onion_dir / f"pred_{transfer}_{full_lv}_rand_vs_unsteered.jsonl"
            )

        by_pid_arm = {}
        for idx, r in enumerate(lv_rows["L0"]):
            if split(r) != "test":
                continue
            ak = arm_key(r, target_alpha)
            if ak is None:
                continue
            rc = dict(r)
            rc["orig_idx"] = idx
            by_pid_arm.setdefault((r["prompt_id"], ak), []).append(rc)

        pids = sorted({pid for (pid, _) in by_pid_arm})
        onion_pids.update(pids)

        for pid in pids:
            u_list = by_pid_arm.get((pid, "unsteered"), [])
            pinfo = prompts[pid]
            for arm in ARMS:
                s_list = by_pid_arm.get((pid, arm), [])
                matched = match_pairs(u_list, s_list, max_per_arm)
                sc_map = lv_rand_sc if arm == "rand_dense" else lv_steer_sc
                for ur, sr in matched:
                    ui, si = ur["orig_idx"], sr["orig_idx"]
                    levels = {}
                    for short_lv, _ in ONION_LEVELS:
                        ut = lv_rows[short_lv][ui]["text"]
                        st = lv_rows[short_lv][si]["text"]
                        levels[short_lv] = {
                            "u": ut,
                            "s": st,
                            "sc_u": sc_map[short_lv].get(ui),
                            "sc_s": sc_map[short_lv].get(si),
                        }
                    l2u, l2s = levels["L2"]["u"], levels["L2"]["s"]
                    l3u, l3s = levels["L3"]["u"], levels["L3"]["s"]
                    l0u, l0s = levels["L0"]["u"], levels["L0"]["s"]
                    pairs.append({
                        "id": f"{model}__{pid}__{arm}__u{ur['sample']}_s{sr['sample']}",
                        "model": model,
                        "transfer": transfer,
                        "prompt_id": pid,
                        "category": pinfo["category"],
                        "code_lang": ur.get("code_lang") or sr.get("code_lang") or "code",
                        "prompt_text": pinfo["text"],
                        "arm": arm,
                        "sample_u": ur["sample"],
                        "sample_s": sr["sample"],
                        "has_levels": True,
                        "levels": levels,
                        "u_comment_chars": len(l2u) - len(l3u),
                        "s_comment_chars": len(l2s) - len(l3s),
                        "u_blanks": blank_lines(l2u),
                        "s_blanks": blank_lines(l2s),
                        "u_masks": l0u.count("[MASK]"),
                        "s_masks": l0s.count("[MASK]"),
                    })
    return pairs, onion_pids


def build_noncode_pairs(prompts, onion_pids, masker, max_per_arm=2):
    p2_dir = ROOT / "runs/phase2"
    s2d_dir = ROOT / "runs/paper/stage2d"
    judge_yn = {"llama": {}, "qwen": {}}
    yn_path = s2d_dir / "judge_mistral7b_yesno.jsonl"
    if yn_path.exists():
        with open(yn_path) as f:
            for line in f:
                r = json.loads(line)
                if r["split"] == "test":
                    judge_yn[r["model"]][int(r["orig_idx"])] = round(float(r["score"]), 4)

    pairs = []
    sources = [
        ("qwen", "L2Q", ROOT / "runs/phase2/qwen_rollouts.jsonl", 0.08),
        ("llama", "Q2L", ROOT / "runs/phase1/rollouts.jsonl", 0.5),
    ]
    for model, transfer, path, target_alpha in sources:
        steer_sc = load_pred_map(p2_dir / f"pred_{transfer}_steer_vs_unsteered.jsonl")
        rand_sc = load_pred_map(p2_dir / f"pred_{transfer}_rand_vs_unsteered.jsonl")
        by_pid_arm = {}
        with open(path) as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                if split(r) != "test":
                    continue
                if r["prompt_id"] in onion_pids:
                    continue
                ak = arm_key(r, target_alpha)
                if ak is None:
                    continue
                rc = dict(r)
                rc["orig_idx"] = idx
                rc["masked_text"] = masker(r["text"])
                by_pid_arm.setdefault((r["prompt_id"], ak), []).append(rc)

        for pid in sorted({p for (p, _) in by_pid_arm}):
            u_list = by_pid_arm.get((pid, "unsteered"), [])
            pinfo = prompts[pid]
            for arm in ARMS:
                s_list = by_pid_arm.get((pid, arm), [])
                matched = match_pairs(u_list, s_list, max_per_arm)
                sc_map = rand_sc if arm == "rand_dense" else steer_sc
                for ur, sr in matched:
                    ui, si = ur["orig_idx"], sr["orig_idx"]
                    ut, st = ur["masked_text"], sr["masked_text"]
                    rec = {
                        "id": f"{model}__{pid}__{arm}__u{ur['sample']}_s{sr['sample']}",
                        "model": model,
                        "transfer": transfer,
                        "prompt_id": pid,
                        "category": pinfo["category"],
                        "code_lang": pinfo["category"],
                        "prompt_text": pinfo["text"],
                        "arm": arm,
                        "sample_u": ur["sample"],
                        "sample_s": sr["sample"],
                        "has_levels": False,
                        "levels": {
                            "L0": {
                                "u": ut,
                                "s": st,
                                "sc_u": sc_map.get(ui),
                                "sc_s": sc_map.get(si),
                            }
                        },
                        "u_comment_chars": 0,
                        "s_comment_chars": 0,
                        "u_blanks": blank_lines(ut),
                        "s_blanks": blank_lines(st),
                        "u_masks": ut.count("[MASK]"),
                        "s_masks": st.count("[MASK]"),
                    }
                    if ui in judge_yn[model] and si in judge_yn[model]:
                        rec["yn_u"] = judge_yn[model][ui]
                        rec["yn_s"] = judge_yn[model][si]
                    pairs.append(rec)
    return pairs


def main():
    prompts = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    onion_pairs, onion_pids = build_onion_pairs(prompts, max_per_arm=4)
    noncode_pairs = build_noncode_pairs(prompts, onion_pids, masker, max_per_arm=2)
    all_pairs = onion_pairs + noncode_pairs

    payload = {
        "meta": {
            "total_pairs": len(all_pairs),
            "onion_code_pairs": len(onion_pairs),
            "noncode_pairs": len(noncode_pairs),
            "onion_test_prompts": len(onion_pids),
        },
        "pairs": all_pairs,
    }
    raw_json = json.dumps(payload, separators=(",", ":"))
    # Round-trip sanity check
    parsed = json.loads(raw_json)
    assert len(parsed["pairs"]) == len(all_pairs)

    out_path = ROOT / "tools/pair_inspector_data.js"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("window.INSPECTOR_DATA = " + raw_json + ";\n")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.2f} MB)")
    print(f"Counts: total={len(all_pairs)}, onion_code={len(onion_pairs)}, noncode={len(noncode_pairs)}")


if __name__ == "__main__":
    main()

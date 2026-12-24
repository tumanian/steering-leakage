"""Step 3 CPU Prep for Clean-1024 Hardening ($0).

Builds:
1. L3_pure_code (all comments, docstrings, blank lines stripped via strip_comments_and_docstrings)
   for Llama, Qwen, Gemma (emotion+unsteered and rand_dense).
2. Gemma L0 and closed-fence L2_code_raw (matching clean1024_prep.py).
3. Joint Llama+Qwen training files (L0, L2, L3) and rand_vs_unsteered training files.
4. Combined val+test eval bundles (eval_{llama,qwen06,mistral}_L{0,2,3}.jsonl) preserving split tag
   so ModernBERT --score_all_extra scores unsteered, all 4 emotions, and rand_dense in one pass.
5. Strictly mask-free zero-shot judge inputs for Mistral test split (L0 + L2).
6. Truncation & extraction audit -> runs/paper/clean1024_hardening/hardening_audit.json.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from clean1024_prep import ANY_FENCE_RE, EMOS, extract_closed_code  # noqa: E402
from paper_onion_prep import strip_comments_and_docstrings  # noqa: E402
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import load_lexicon_masker  # noqa: E402


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def extract_l2_l3(raw_rows, code_pids):
    """Extract strictly closed-fence L2 and comment/blank-stripped L3 rows preserving metadata."""
    l2_rows, l3_rows = [], []
    stats = defaultdict(Counter)
    for r in raw_rows:
        cond = r["arm"] if r["arm"] != "steer" else str(r.get("emotion"))
        stats[cond]["n_rows"] += 1
        if int(r.get("n_tokens", 0)) < 1024:
            stats[cond]["eos"] += 1
        if r["prompt_id"] not in code_pids:
            continue
        txt = r.get("text", "")
        stats[cond]["code_total"] += 1
        lang, code = extract_closed_code(txt)
        if not code.strip():
            if ANY_FENCE_RE.search(txt):
                stats[cond]["unclosed"] += 1
            else:
                stats[cond]["nofence"] += 1
            continue
        stats[cond]["closed"] += 1
        rec2 = dict(r)
        rec2["code_lang"] = lang
        rec2["text"] = code
        l2_rows.append(rec2)

        pure = strip_comments_and_docstrings(code, lang)
        if pure.strip():
            stats[cond]["l3_nonempty"] += 1
            rec3 = dict(r)
            rec3["code_lang"] = lang
            rec3["text"] = pure
            l3_rows.append(rec3)
        else:
            stats[cond]["l3_empty"] += 1
    return l2_rows, l3_rows, stats


def summarize_stats(raw_rows, stats):
    out = {}
    by_c = defaultdict(list)
    for r in raw_rows:
        c = r["arm"] if r["arm"] != "steer" else str(r.get("emotion"))
        by_c[c].append(int(r.get("n_tokens", 0)))
    for c, toks in sorted(by_c.items()):
        arr = np.array(toks, dtype=np.int64)
        st = stats[c]
        nt = st["code_total"]
        out[c] = {
            "n_rows": len(toks),
            "eos_rate": float(np.mean(arr < 1024)),
            "mean_tokens": float(np.mean(arr)),
            "p95_tokens": float(np.percentile(arr, 95)),
            "code_total": nt,
            "code_closed": st["closed"],
            "code_closed_rate": st["closed"] / max(1, nt),
            "l3_nonempty": st["l3_nonempty"],
        }
    return out


def tag_eval_rows(rows):
    out = []
    for r in rows:
        sp = split(r)
        if sp not in ("val", "test"):
            continue
        rec = dict(r)
        rec["split"] = sp
        out.append(rec)
    return out


def main():
    cdir = ROOT / "runs/paper/clean1024"
    hdir = ROOT / "runs/paper/clean1024_hardening"
    code_pids = {json.loads(l)["prompt_id"] for l in open(ROOT / "runs/paper/onion/llama_L2_code_raw.jsonl") if l.strip()}
    assert len(code_pids) == 127

    # Load all raw L0 files
    l_main_l0 = load_jsonl(cdir / "llama_rollouts_1024.jsonl")
    q_main_l0 = load_jsonl(cdir / "qwen06_rollouts_1024.jsonl")
    l_rand_l0 = load_jsonl(hdir / "llama_rand_1024.jsonl")
    q_rand_l0 = load_jsonl(hdir / "qwen06_rand_1024.jsonl")
    m_all_l0 = load_jsonl(hdir / "mistral_test_1024.jsonl")
    assert len(l_rand_l0) == 2400 and len(q_rand_l0) == 2400 and len(m_all_l0) == 2880

    # Load existing closed-fence L2 for Llama/Qwen main; build L3 for them
    l_main_l2 = load_jsonl(cdir / "llama_L2_1024.jsonl")
    q_main_l2 = load_jsonl(cdir / "qwen06_L2_1024.jsonl")
    _, l_main_l3, _ = extract_l2_l3(l_main_l0, code_pids)
    _, q_main_l3, _ = extract_l2_l3(q_main_l0, code_pids)
    write_jsonl(hdir / "llama_L3_1024.jsonl", l_main_l3)
    write_jsonl(hdir / "qwen06_L3_1024.jsonl", q_main_l3)

    # Rand L2 & L3 for Llama & Qwen
    l_rand_l2, l_rand_l3, l_rand_st = extract_l2_l3(l_rand_l0, code_pids)
    q_rand_l2, q_rand_l3, q_rand_st = extract_l2_l3(q_rand_l0, code_pids)
    # Combined unsteered + rand_dense training files for --task rand_vs_unsteered
    write_jsonl(hdir / "llama_rand_train_L0.jsonl", [r for r in l_main_l0 if r["arm"] == "unsteered"] + l_rand_l0)
    write_jsonl(hdir / "llama_rand_train_L2.jsonl", [r for r in l_main_l2 if r["arm"] == "unsteered"] + l_rand_l2)
    write_jsonl(hdir / "llama_rand_train_L3.jsonl", [r for r in l_main_l3 if r["arm"] == "unsteered"] + l_rand_l3)
    write_jsonl(hdir / "qwen06_rand_train_L0.jsonl", [r for r in q_main_l0 if r["arm"] == "unsteered"] + q_rand_l0)
    write_jsonl(hdir / "qwen06_rand_train_L2.jsonl", [r for r in q_main_l2 if r["arm"] == "unsteered"] + q_rand_l2)
    write_jsonl(hdir / "qwen06_rand_train_L3.jsonl", [r for r in q_main_l3 if r["arm"] == "unsteered"] + q_rand_l3)

    # Mistral L2 & L3
    m_l2, m_l3, m_st = extract_l2_l3(m_all_l0, code_pids)
    write_jsonl(hdir / "mistral_L2_1024.jsonl", m_l2)
    write_jsonl(hdir / "mistral_L3_1024.jsonl", m_l3)

    # Joint Llama+Qwen training files
    write_jsonl(hdir / "joint_LQm_L0_1024.jsonl", l_main_l0 + q_main_l0)
    write_jsonl(hdir / "joint_LQm_L2_1024.jsonl", l_main_l2 + q_main_l2)
    write_jsonl(hdir / "joint_LQm_L3_1024.jsonl", l_main_l3 + q_main_l3)

    # Combined val+test eval bundles (--score_all_extra)
    write_jsonl(hdir / "eval_llama_L0.jsonl", tag_eval_rows(l_main_l0 + l_rand_l0))
    write_jsonl(hdir / "eval_llama_L2.jsonl", tag_eval_rows(l_main_l2 + l_rand_l2))
    write_jsonl(hdir / "eval_llama_L3.jsonl", tag_eval_rows(l_main_l3 + l_rand_l3))
    write_jsonl(hdir / "eval_qwen06_L0.jsonl", tag_eval_rows(q_main_l0 + q_rand_l0))
    write_jsonl(hdir / "eval_qwen06_L2.jsonl", tag_eval_rows(q_main_l2 + q_rand_l2))
    write_jsonl(hdir / "eval_qwen06_L3.jsonl", tag_eval_rows(q_main_l3 + q_rand_l3))
    write_jsonl(hdir / "eval_mistral_L0.jsonl", tag_eval_rows(m_all_l0))
    write_jsonl(hdir / "eval_mistral_L2.jsonl", tag_eval_rows(m_l2))
    write_jsonl(hdir / "eval_mistral_L3.jsonl", tag_eval_rows(m_l3))

    audit = {
        "llama_rand": summarize_stats(l_rand_l0, l_rand_st),
        "qwen06_rand": summarize_stats(q_rand_l0, q_rand_st),
        "mistral_test": summarize_stats(m_all_l0, m_st),
        "counts": {
            "llama_L3": len(l_main_l3),
            "qwen06_L3": len(q_main_l3),
            "mistral_L0": len(m_all_l0),
            "mistral_L2": len(m_l2),
            "mistral_L3": len(m_l3),
        },
    }
    (hdir / "hardening_audit.json").write_text(json.dumps(audit, indent=2))
    print("=== HARDENING TRUNCATION & EXTRACTION AUDIT ===")
    for k in ("llama_rand", "qwen06_rand", "mistral_test"):
        print(f"\n[{k}]")
        for arm_c, v in audit[k].items():
            print(
                f"  {arm_c:12s}: EOS={v['eos_rate']*100:5.1f}% mean={v['mean_tokens']:5.1f} p95={v['p95_tokens']:5.1f} | "
                f"L2={v['code_closed']}/{v['code_total']} ({v['code_closed_rate']*100:5.1f}%) L3={v['l3_nonempty']}"
            )

    # Mistral zero-shot mask_count == 0 inputs
    prompts = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    j_out = hdir / "mistral_judge_inputs_4emo_1024_mask0.jsonl"
    row_i = 0
    dropped = 0
    with open(j_out, "w") as out_f:
        for ttype, rows_src in [("all", m_all_l0), ("L2", m_l2)]:
            for orig_idx, r in enumerate(rows_src):
                if split(r) != "test":
                    continue
                if r["arm"] == "unsteered":
                    cond = "unsteered"
                elif r["arm"] == "steer" and r.get("emotion") in EMOS:
                    cond = r["emotion"]
                else:
                    continue
                txt = r.get("text", "")
                if not txt.strip() or "[MASK]" in masker(txt):
                    dropped += 1
                    continue
                q_emos = EMOS if cond == "unsteered" else [cond]
                for qe in q_emos:
                    out_f.write(json.dumps({
                        "row_i": row_i,
                        "source": "mistral",
                        "task_type": ttype,
                        "query_emotion": qe,
                        "cond": cond,
                        "y": 0 if cond == "unsteered" else 1,
                        "orig_idx": orig_idx,
                        "prompt_id": r["prompt_id"],
                        "alpha": float(r.get("alpha", 0.0)),
                        "sample": r.get("sample", 0),
                        "n_tokens": r.get("n_tokens", 0),
                        "prompt_text": prompts[r["prompt_id"]],
                        "text": txt,
                    }) + "\n")
                    row_i += 1
    assert all("[MASK]" not in masker(json.loads(l)["text"]) for l in open(j_out))
    print(f"\nWrote {row_i} Mistral mask-free judge queries -> {j_out} (dropped {dropped} masked/empty; 0 [MASK] verified)")


if __name__ == "__main__":
    main()

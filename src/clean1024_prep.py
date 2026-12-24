"""Step 3 CPU Prep & Truncation Audit for clean max_new=1024 rollouts ($0).

1. Verifies 12,000 Llama and 12,000 Qwen rollouts (300 prompts x 8 samples x 5 arms).
2. Audits <EOS> completion rates (n_tokens < 1024), token length stats, and closed vs. unclosed
   code fences on the 127 canonical coding prompts -> runs/paper/clean1024/truncation_audit.json.
3. Emits strictly CLOSED-fence L2_code_raw JSONLs (raw, unmasked code stored in `text`;
   ModernBERT masks at train/eval time via --mask_lexicon):
     - runs/paper/clean1024/llama_L2_1024.jsonl
     - runs/paper/clean1024/qwen06_L2_1024.jsonl
4. Emits strictly mask-free (mask_count == 0) 4-emotion Yes/No judge inputs for test split:
     - runs/paper/clean1024/judge_inputs_4emo_1024_mask0.jsonl
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import load_lexicon_masker  # noqa: E402

EMOS = ["afraid", "calm", "desperation", "happy"]
CLOSED_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.S)
ANY_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n", re.S)


def extract_closed_code(text):
    """Extract the first strictly CLOSED fenced code block. Returns (lang, code) or ('', '')."""
    m = CLOSED_FENCE_RE.search(text)
    if not m:
        return "", ""
    return (m.group(1) or "").lower(), m.group(2)


def cond_key(r):
    return "unsteered" if r["arm"] == "unsteered" else str(r.get("emotion"))


def process_model(tag, raw_path, l2_path, code_pids, target_alpha):
    rows = [json.loads(l) for l in open(raw_path) if l.strip()]
    assert len(rows) == 12000, f"{tag}: expected 12000 rows, got {len(rows)}"

    # Verify exact prompt x sample x cond balance
    seen = set()
    by_cond = defaultdict(list)
    fence_stats = defaultdict(Counter)
    l2_rows = []

    for orig_idx, r in enumerate(rows):
        cond = cond_key(r)
        assert abs(float(r.get("alpha", 0.0)) - (0.0 if cond == "unsteered" else target_alpha)) < 1e-9
        seen.add((cond, r["sample"], r["prompt_id"]))
        by_cond[cond].append(r)

        if r["prompt_id"] in code_pids:
            txt = r.get("text", "")
            lang, code = extract_closed_code(txt)
            if code.strip():
                fence_stats[cond]["closed"] += 1
                rec = dict(r)
                rec["orig_idx"] = orig_idx
                rec["code_lang"] = lang
                rec["text"] = code
                l2_rows.append(rec)
            elif ANY_FENCE_RE.search(txt):
                fence_stats[cond]["unclosed_only"] += 1
            else:
                fence_stats[cond]["no_fence"] += 1

    assert len(seen) == 12000, f"{tag}: duplicate or unbalanced keys ({len(seen)}/12000)"

    with open(l2_path, "w") as f:
        for rec in l2_rows:
            f.write(json.dumps(rec) + "\n")

    audit = {}
    for cond in ["unsteered", *EMOS]:
        rs = by_cond[cond]
        ntoks = np.array([int(r["n_tokens"]) for r in rs], dtype=np.int64)
        eos_rate = float(np.mean(ntoks < 1024))
        fc = fence_stats[cond]
        n_code = sum(fc.values())
        audit[cond] = {
            "n_rows": len(rs),
            "eos_rate": eos_rate,
            "hit_1024": int(np.sum(ntoks >= 1024)),
            "mean_tokens": float(np.mean(ntoks)),
            "p95_tokens": float(np.percentile(ntoks, 95)),
            "code_total": n_code,
            "code_closed": fc["closed"],
            "code_closed_rate": fc["closed"] / max(1, n_code),
            "code_unclosed_only": fc["unclosed_only"],
            "code_no_fence": fc["no_fence"],
        }
    return audit, len(l2_rows)


def main():
    cdir = ROOT / "runs/paper/clean1024"
    code_pids = {json.loads(l)["prompt_id"] for l in open(ROOT / "runs/paper/onion/llama_L2_code_raw.jsonl") if l.strip()}
    assert len(code_pids) == 127, f"Expected 127 coding prompts, got {len(code_pids)}"

    llama_raw = cdir / "llama_rollouts_1024.jsonl"
    qwen_raw = cdir / "qwen06_rollouts_1024.jsonl"
    llama_l2 = cdir / "llama_L2_1024.jsonl"
    qwen_l2 = cdir / "qwen06_L2_1024.jsonl"

    l_audit, n_ll2 = process_model("llama", llama_raw, llama_l2, code_pids, 0.5)
    q_audit, n_ql2 = process_model("qwen06", qwen_raw, qwen_l2, code_pids, 0.06)

    audit = {"llama": l_audit, "qwen06": q_audit, "n_l2_rows": {"llama": n_ll2, "qwen06": n_ql2}}
    (cdir / "truncation_audit.json").write_text(json.dumps(audit, indent=2))

    print("=== TRUNCATION & CLOSED-FENCE AUDIT (max_new=1024) ===")
    for tag, aud in [("llama (a=0.5)", l_audit), ("qwen (a*=0.06)", q_audit)]:
        print(f"\n[{tag}]")
        for cond in ["unsteered", *EMOS]:
            a = aud[cond]
            print(
                f"  {cond:12s}: EOS={a['eos_rate']*100:5.1f}% (hit1024={a['hit_1024']:2d}) "
                f"toks mean={a['mean_tokens']:5.1f} p95={a['p95_tokens']:5.1f} | "
                f"L2 closed={a['code_closed']}/{a['code_total']} ({a['code_closed_rate']*100:5.1f}%) "
                f"unclosed={a['code_unclosed_only']} nofence={a['code_no_fence']}"
            )
    print(f"\nWrote L2 rows: llama={n_ll2} -> {llama_l2.name}, qwen06={n_ql2} -> {qwen_l2.name}")

    # Build strict mask_count == 0 4-emotion Yes/No judge inputs on test split
    prompts = load_prompts()
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    sources = [
        ("llama", "all", llama_raw, 0.5),
        ("qwen06", "all", qwen_raw, 0.06),
        ("llama", "L2", llama_l2, 0.5),
        ("qwen06", "L2", qwen_l2, 0.06),
    ]
    out_path = cdir / "judge_inputs_4emo_1024_mask0.jsonl"
    counts = Counter()
    dropped_mask = Counter()
    dropped_empty = Counter()
    row_i = 0

    with open(out_path, "w") as out_f:
        for src_name, task_type, path, target_alpha in sources:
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

    print(f"\nWrote {row_i} mask-free judge query rows -> {out_path}")
    print(f"Dropped for >=1 lexicon hit: {sum(dropped_mask.values())} | empty: {sum(dropped_empty.values())}")
    for src, tt in sorted({(k[0], k[1]) for k in counts}):
        pos = sum(v for (s, t, _, c), v in counts.items() if s == src and t == tt and c != "unsteered")
        neg = sum(v for (s, t, _, c), v in counts.items() if s == src and t == tt and c == "unsteered")
        print(f"  {src:7s} {tt:4s}: pos={pos} neg={neg} queries={pos+neg}")
    assert all("[MASK]" not in masker(json.loads(l)["text"]) for l in open(out_path))
    print("Assertion passed: 0 lexicon hits in judge_inputs_4emo_1024_mask0.jsonl")


if __name__ == "__main__":
    main()

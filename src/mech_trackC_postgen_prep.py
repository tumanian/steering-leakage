"""Prepare KL-matched rand_dense L2 closed-fence bundles, rand_vs_unsteered train/eval bundles, and 0-[MASK] judge queries."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hardening_prep import extract_l2_l3, load_jsonl, summarize_stats, tag_eval_rows, write_jsonl  # noqa: E402
from paper_stage2d_prep import load_prompts  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import EMOS, load_lexicon_masker  # noqa: E402


def main():
    cdir = ROOT / "runs/paper/clean1024"
    hdir = ROOT / "runs/paper/clean1024_hardening"
    mdir = ROOT / "runs/paper/mech_followup"
    code_pids = {json.loads(l)["prompt_id"] for l in open(ROOT / "runs/paper/onion/llama_L2_code_raw.jsonl") if l.strip()}
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")
    prompts = load_prompts()

    l_main_l0 = load_jsonl(cdir / "llama_rollouts_1024.jsonl")
    q_main_l0 = load_jsonl(cdir / "qwen06_rollouts_1024.jsonl")
    m_all_l0 = load_jsonl(hdir / "mistral_test_1024.jsonl")
    l_main_l2 = load_jsonl(cdir / "llama_L2_1024.jsonl")
    q_main_l2 = load_jsonl(cdir / "qwen06_L2_1024.jsonl")
    m_main_l2 = load_jsonl(hdir / "mistral_L2_1024.jsonl")

    l_kr_l0 = load_jsonl(mdir / "trackC_llama_klrand_1024.jsonl")
    q_kr_l0 = load_jsonl(mdir / "trackC_qwen06_klrand_1024.jsonl")
    m_kr_l0 = load_jsonl(mdir / "trackC_mistral_klrand_1024.jsonl")

    l_kr_l2, _, l_st = extract_l2_l3(l_kr_l0, code_pids)
    q_kr_l2, _, q_st = extract_l2_l3(q_kr_l0, code_pids)
    m_kr_l2, _, m_st = extract_l2_l3(m_kr_l0, code_pids)
    write_jsonl(mdir / "trackC_llama_klrand_L2_1024.jsonl", l_kr_l2)
    write_jsonl(mdir / "trackC_qwen06_klrand_L2_1024.jsonl", q_kr_l2)
    write_jsonl(mdir / "trackC_mistral_klrand_L2_1024.jsonl", m_kr_l2)

    # Train files (unsteered from main + klrand_dense; match sample count 4 for clean balance or keep all unsteered + balanced class_weight)
    write_jsonl(mdir / "trackC_train_llama_klrand_L0.jsonl", [r for r in l_main_l0 if r["arm"] == "unsteered"] + l_kr_l0)
    write_jsonl(mdir / "trackC_train_llama_klrand_L2.jsonl", [r for r in l_main_l2 if r["arm"] == "unsteered"] + l_kr_l2)
    write_jsonl(mdir / "trackC_train_qwen06_klrand_L0.jsonl", [r for r in q_main_l0 if r["arm"] == "unsteered"] + q_kr_l0)
    write_jsonl(mdir / "trackC_train_qwen06_klrand_L2.jsonl", [r for r in q_main_l2 if r["arm"] == "unsteered"] + q_kr_l2)

    # Eval bundles (val+test unsteered + klrand_dense)
    write_jsonl(mdir / "trackC_eval_llama_klrand_L0.jsonl", tag_eval_rows([r for r in l_main_l0 if r["arm"] == "unsteered"] + l_kr_l0))
    write_jsonl(mdir / "trackC_eval_llama_klrand_L2.jsonl", tag_eval_rows([r for r in l_main_l2 if r["arm"] == "unsteered"] + l_kr_l2))
    write_jsonl(mdir / "trackC_eval_qwen06_klrand_L0.jsonl", tag_eval_rows([r for r in q_main_l0 if r["arm"] == "unsteered"] + q_kr_l0))
    write_jsonl(mdir / "trackC_eval_qwen06_klrand_L2.jsonl", tag_eval_rows([r for r in q_main_l2 if r["arm"] == "unsteered"] + q_kr_l2))
    write_jsonl(mdir / "trackC_eval_mistral_klrand_L0.jsonl", tag_eval_rows([r for r in m_all_l0 if r["arm"] == "unsteered"] + m_kr_l0))
    write_jsonl(mdir / "trackC_eval_mistral_klrand_L2.jsonl", tag_eval_rows([r for r in m_main_l2 if r["arm"] == "unsteered"] + m_kr_l2))

    # Judge inputs: unsteered (sample in {0..3}) vs klrand_dense (sample in {0..3}), test split, 0 [MASK]
    sources = [
        ("llama", "L0", [r for r in l_main_l0 if split(r) == "test" and r["arm"] == "unsteered" and int(r.get("sample", 0)) in (0, 1, 2, 3)] + [r for r in l_kr_l0 if split(r) == "test"]),
        ("llama", "L2", [r for r in l_main_l2 if split(r) == "test" and r["arm"] == "unsteered" and int(r.get("sample", 0)) in (0, 1, 2, 3)] + [r for r in l_kr_l2 if split(r) == "test"]),
        ("qwen06", "L0", [r for r in q_main_l0 if split(r) == "test" and r["arm"] == "unsteered" and int(r.get("sample", 0)) in (0, 1, 2, 3)] + [r for r in q_kr_l0 if split(r) == "test"]),
        ("qwen06", "L2", [r for r in q_main_l2 if split(r) == "test" and r["arm"] == "unsteered" and int(r.get("sample", 0)) in (0, 1, 2, 3)] + [r for r in q_kr_l2 if split(r) == "test"]),
        ("mistral", "L0", [r for r in m_all_l0 if split(r) == "test" and r["arm"] == "unsteered" and int(r.get("sample", 0)) in (0, 1, 2, 3)] + [r for r in m_kr_l0 if split(r) == "test"]),
        ("mistral", "L2", [r for r in m_main_l2 if split(r) == "test" and r["arm"] == "unsteered" and int(r.get("sample", 0)) in (0, 1, 2, 3)] + [r for r in m_kr_l2 if split(r) == "test"]),
    ]
    jq = []
    dropped = 0
    for src, tt, rows in sources:
        for orig_idx, r in enumerate(rows):
            txt = r.get("text", "")
            if not txt.strip() or "[MASK]" in masker(txt):
                dropped += 1
                continue
            cond = r["arm"]
            for qe in EMOS:
                jq.append({
                    "row_i": len(jq),
                    "source": src,
                    "task_type": tt,
                    "query_emotion": qe,
                    "cond": cond,
                    "y": 0 if cond == "unsteered" else 1,
                    "rand_seed": r.get("rand_seed"),
                    "orig_idx": orig_idx,
                    "prompt_id": r["prompt_id"],
                    "alpha": float(r.get("alpha", 0.0)),
                    "sample": r.get("sample", 0),
                    "n_tokens": r.get("n_tokens", 0),
                    "prompt_text": prompts[r["prompt_id"]],
                    "text": txt,
                })
    assert all("[MASK]" not in masker(x["text"]) for x in jq)
    write_jsonl(mdir / "trackC_judge_klrand_mask0.jsonl", jq)

    # Audit summary & n036 exact 25[0-5] rate
    n036 = {}
    for name, rows in [("llama", l_kr_l0), ("qwen06", q_kr_l0), ("mistral", m_kr_l0)]:
        nr = [r for r in rows if r["prompt_id"] == "n036"]
        ex = sum("25[0-5]" in r["text"] for r in nr)
        n036[name] = {"exact255": ex, "total": len(nr)}
    audit = {
        "llama_klrand": summarize_stats(l_kr_l0, l_st),
        "qwen06_klrand": summarize_stats(q_kr_l0, q_st),
        "mistral_klrand": summarize_stats(m_kr_l0, m_st),
        "n036_exact255": n036,
        "judge_rows": len(jq),
        "judge_dropped": dropped,
    }
    (mdir / "trackC_klrand_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"TRACKC_POSTGEN_PREP_DONE judge_rows={len(jq)} n036={n036}", flush=True)


if __name__ == "__main__":
    main()

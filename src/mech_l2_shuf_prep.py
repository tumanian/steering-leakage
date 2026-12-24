"""Local CPU prep ($0) for L2 coding word-shuffled train, eval, and 0-[MASK] judge datasets."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mech_track0_prep_and_ngram import (  # noqa: E402
    deterministic_shuffle,
    load_jsonl,
    row_key,
    write_jsonl,
)
from stage0_audit import load_lexicon_masker  # noqa: E402


def main():
    cdir = ROOT / "runs/paper/clean1024"
    hdir = ROOT / "runs/paper/clean1024_hardening"
    mdir = ROOT / "runs/paper/mech_followup"
    masker = load_lexicon_masker(ROOT / "experiments/phase0/lexicon.json")

    # 1. Word-shuffled L2 train files
    for tag, src_p in [
        ("llama", cdir / "llama_L2_1024.jsonl"),
        ("qwen06", cdir / "qwen06_L2_1024.jsonl"),
    ]:
        out_rows = []
        for idx, r in enumerate(load_jsonl(src_p)):
            nr = dict(r)
            nr["text"] = deterministic_shuffle(r["text"], f"{tag}|{row_key(r, idx)}", "word_shuf")
            assert nr["text"].strip(), f"Empty text at {tag} {idx}"
            out_rows.append(nr)
        out_p = mdir / f"track0_train_{tag}_L2_word_shuf.jsonl"
        write_jsonl(out_p, out_rows)
        print(f"wrote {len(out_rows)} -> {out_p.name}", flush=True)

    # 2. Word-shuffled L2 eval bundles
    for tag in ("llama", "qwen06", "mistral"):
        out_rows = []
        for idx, r in enumerate(load_jsonl(hdir / f"eval_{tag}_L2.jsonl")):
            nr = dict(r)
            nr["text"] = deterministic_shuffle(r["text"], f"{tag}|{row_key(r, idx)}", "word_shuf")
            assert nr["text"].strip(), f"Empty eval text at {tag} {idx}"
            out_rows.append(nr)
        out_p = mdir / f"track0_eval_{tag}_L2_word_shuf.jsonl"
        write_jsonl(out_p, out_rows)
        print(f"wrote {len(out_rows)} -> {out_p.name}", flush=True)

    # 3. Word-shuffled L2 0-[MASK] judge inputs (Llama + Qwen + Mistral)
    j_lq = [r for r in load_jsonl(cdir / "judge_inputs_4emo_1024_mask0.jsonl") if r["task_type"] == "L2"]
    j_m = [r for r in load_jsonl(hdir / "mistral_judge_inputs_4emo_1024_mask0.jsonl") if r["task_type"] == "L2"]
    j_all = j_lq + j_m
    out_j = []
    for i, r in enumerate(j_all):
        nr = dict(r)
        nr["row_i"] = i
        k = f"{r['source']}|{r['prompt_id']}|{r['cond']}|{r['sample']}"
        nr["text"] = deterministic_shuffle(r["text"], k, "word_shuf")
        assert nr["text"].strip(), f"Empty judge text at {i}"
        assert "[MASK]" not in masker(nr["text"]), f"MASK leak at {i}"
        out_j.append(nr)
    out_p = mdir / "track0_judge_L2_word_shuf.jsonl"
    write_jsonl(out_p, out_j)
    print(f"wrote {len(out_j)} -> {out_p.name} (0 [MASK] verified)", flush=True)


if __name__ == "__main__":
    main()

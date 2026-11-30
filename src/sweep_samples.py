"""Print sample responses from a dose-sweep file: for each emotion, N steered responses at the largest alpha whose
median PPL ratio vs unsteered is <= --max_ratio, plus N unsteered responses.

Usage: python src/sweep_samples.py runs/phase0/sweep_L16_ppl.jsonl --n 2
"""
import argparse, json, statistics as st
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max_ratio", type=float, default=1.10)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.file)]
    base = st.median(r["ppl"] for r in rows if r["arm"] == "unsteered")
    g = defaultdict(list)
    for r in rows:
        if r["arm"] == "steer":
            g[(r["emotion"], r["alpha"])].append(r)
    show = lambda r: print(f"  [{r['prompt_id']}] ppl={r['ppl']:.2f}\n    " + r["text"].strip().replace("\n", "\n    ") + "\n")
    print("== unsteered ==")
    for r in [r for r in rows if r["arm"] == "unsteered"][:a.n]:
        show(r)
    for e in sorted({k[0] for k in g}):
        ok = [al for (e2, al), rs in g.items() if e2 == e and st.median(x["ppl"] for x in rs) / base <= a.max_ratio]
        if not ok:
            print(f"== {e}: no alpha with ppl_ratio <= {a.max_ratio} ==\n")
            continue
        al = max(ok)
        print(f"== {e} alpha={al} ==")
        for r in g[(e, al)][:a.n]:
            show(r)


if __name__ == "__main__":
    main()

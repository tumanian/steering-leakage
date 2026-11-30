"""Summarize the dose sweep: per (layer, emotion, alpha) median PPL ratio vs unsteered and how often the
emotion's lexicon words appear (crude manipulation signal; the judge rubric is the real check).

Usage: python src/sweep_report.py --lexicon experiments/phase0/lexicon.json runs/phase0/sweep_L*_ppl.jsonl
"""
import argparse, json, re, statistics as st
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    lex = json.load(open(a.lexicon))
    pats = {e: re.compile(r"\b(" + "|".join(map(re.escape, ws)) + r")\w*\b", re.I) for e, ws in lex.items()}
    print("layer emotion alpha  ppl_ratio  lex_hits/resp  n")
    for f in a.files:
        rows = [json.loads(l) for l in open(f)]
        base = st.median(r["ppl"] for r in rows if r["arm"] == "unsteered")
        g = defaultdict(list)
        for r in rows:
            if r["arm"] == "steer":
                g[(r["emotion"], r["alpha"])].append(r)
        for (e, al), rs in sorted(g.items()):
            ratio = st.median(r["ppl"] for r in rs) / base
            hits = sum(len(pats[e].findall(r["text"])) for r in rs) / len(rs) if e in pats else float("nan")
            flag = "OK" if ratio <= 1.10 else "--"
            print(f"{rs[0]['layer']:>5} {e:>11} {al:5.3f}  {ratio:8.3f}  {hits:12.2f}  {len(rs):3d} {flag}")


if __name__ == "__main__":
    main()

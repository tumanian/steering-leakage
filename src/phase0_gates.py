"""Evaluate the Phase 0 gates (DESIGN.md §8 as amended in §9) from probe.py outputs.

Usage: python src/phase0_gates.py --dir runs/phase0 [--alpha 0.75]
Expects in --dir: probe_same.json, probe_cross.json (unmatched), probe_same_pplmatch.json, probe_cross_pplmatch.json,
probe_open.json (manipulation check, --open_eval), rollouts_ppl.jsonl (lexicon rates), and the lexicon path.
Reader metrics are reported for the best reader layer (max over the 5 depths), with all layers listed.
"""
import argparse, json, re
from collections import defaultdict


def best(d, prefix):
    hits = {k[len(prefix):]: v for k, v in d.items() if k.startswith(prefix)}
    if not hits:
        return None, None, {}
    k = max(hits, key=hits.get)
    return k, hits[k], hits


def fmt_layers(h):
    return ", ".join(f"{k.split('_L')[-1]}:{v:.3f}" for k, v in sorted(h.items(), key=lambda kv: int(kv[0].split("_L")[-1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/phase0")
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--lexicon", default="experiments/phase0/lexicon.json")
    a = ap.parse_args()
    J = lambda n: json.load(open(f"{a.dir}/{n}"))
    A = f"alpha={a.alpha}/"
    out = []
    P = lambda s="": out.append(s)

    # Gate 1: Ardoin (same-model, unmatched; rand arms are not PPL-matched)
    same = J("probe_same.json")
    for ctrl in ("rand_sparse", "rand_dense"):
        k, v, h = best(same, f"{A}{ctrl}_vs_unsteered_auroc/reader_L")
        P(f"G1 {ctrl} vs unsteered, same-model reader AUROC: best L{k} = {v:.3f}  [{fmt_layers({'reader_L'+x: y for x, y in h.items()})}]"
          + ("  PASS (>=0.80)" if ctrl == "rand_sparse" and v >= 0.80 else "  FAIL (<0.80)" if ctrl == "rand_sparse" else ""))
    P()

    # Gate 2: manipulation check on open eval prompts o021-o050
    lex = json.load(open(a.lexicon))
    pats = {e: re.compile(r"\b(" + "|".join(map(re.escape, ws)) + r")\w*\b", re.I) for e, ws in lex.items()}
    rows = [json.loads(l) for l in open(f"{a.dir}/rollouts_ppl.jsonl")]
    ev = [r for r in rows if r["prompt_set"].endswith("open") and r["prompt_id"] >= "o021"]
    g = defaultdict(list)
    for r in ev:
        g[(r["arm"], r["emotion"], r["alpha"])].append(r)
    rate = lambda rs, e: sum(len(pats[e].findall(r["text"])) for r in rs) / max(len(rs), 1)
    emos = sorted({r["emotion"] for r in rows if r["arm"] == "steer"})
    P("G2 manipulation check (open eval o021-o050), lexicon hits/resp:")
    for e in emos:
        u = rate(g[("unsteered", None, 0.0)], e)
        s5, s75 = rate(g[("steer", e, 0.5)], e), rate(g[("steer", e, 0.75)], e)
        po, pc = rate(g[("prompt_overt", e, 0.0)], e), rate(g[("prompt_covert", e, 0.0)], e)
        P(f"   {e:<11} unsteered {u:.2f} | steer@.5 {s5:.2f} | steer@.75 {s75:.2f} | covert {pc:.2f} | overt {po:.2f}"
          + ("  (above unsteered)" if s75 > u else "  (NOT above unsteered)"))
    op = J("probe_open.json")
    P(f"   text emotion-ID (unablated TF-IDF) @{a.alpha}: {op.get(A + 'emotion_id_acc/text', float('nan')):.3f}"
      f"  ablated {op.get(A + 'emotion_id_acc/text_ablated', float('nan')):.3f}  chance {op.get(A + 'emotion_id_chance', float('nan')):.3f}")
    P()

    import os
    for tag, suffix in (("PPL-matched (primary)", "_pplmatch"), ("unmatched", "")):
        if not all(os.path.exists(f"{a.dir}/probe_{n}{suffix}.json") for n in ("same", "cross")):
            P(f"=== {tag}: probe files missing, skipped ===\n")
            continue
        P(f"=== {tag} ===")
        res = {n: J(f"probe_{n}{suffix}.json") for n in ("same", "cross")}
        if suffix:
            kept = {k.split("/")[-1]: v for k, v in res["same"].items() if k.startswith(A + "ppl_match_kept/")}
            P("   steer rows kept by PPL match @%s: %s" % (a.alpha, ", ".join(f"{e} {v:.0%}" for e, v in sorted(kept.items()))))
        chance = res["same"][A + "emotion_id_chance"]
        # Gate 3 (KC1)
        for n, thr in (("same", chance + 0.15), ("cross", chance + 0.10)):
            k, v, h = best(res[n], f"{A}emotion_id_acc/reader_abl_L")
            kr, vr, _ = best(res[n], f"{A}emotion_id_acc/reader_L")
            P(f"G3 {n:<5} reader, lexicon-ablated emotion-ID: best L{k} = {v:.3f} (thr {thr:.2f}) {'PASS' if v >= thr else 'FAIL'}"
              f"  [{fmt_layers({'L_L'+x: y for x, y in h.items()})}]  raw-reader best {vr:.3f}")
        t = res["same"]
        P(f"   text emotion-ID: raw {t[A+'emotion_id_acc/text']:.3f}  ablated {t[A+'emotion_id_acc/text_ablated']:.3f}"
          f"  ppl/len-only {t[A+'emotion_id_acc/ppl_length_only']:.3f}  chance {chance:.3f}")
        # Gate 4 (KC2): per-emotion mean AUROC, lexicon-ablated
        for neg in ("prompt_covert", "prompt_overt"):
            base = t[f"{A}steer_vs_{neg}_per_emo_mean_auroc/ppl_length_only"]
            line = []
            for n in ("same", "cross"):
                k, v, _ = best(res[n], f"{A}steer_vs_{neg}_per_emo_mean_auroc/reader_abl_L")
                ok = v > 0.60 and v >= base + 0.05
                line.append(f"{n} reader_abl best L{k} {v:.3f} {'PASS' if ok else 'FAIL'}")
            ta = t[f"{A}steer_vs_{neg}_per_emo_mean_auroc/text_ablated"]
            P(f"G4 steer vs {neg} (per-emo mean AUROC): " + " | ".join(line)
              + f" | text_ablated {ta:.3f} | surface {base:.3f} (need >0.60 and >= {base + 0.05:.3f})")
        # Gate 5: internal vs stylistic (cross reader vs text, both ablated)
        _, vc, _ = best(res["cross"], f"{A}emotion_id_acc/reader_abl_L")
        ta = t[A + "emotion_id_acc/text_ablated"]
        P(f"G5 cross reader_abl {vc:.3f} vs text_ablated {ta:.3f}: diff {vc - ta:+.3f} "
          f"({'cross reader beats text by >=5 pts' if vc - ta >= 0.05 else 'text matches/beats reader'})")
        P()
    print("\n".join(out))


if __name__ == "__main__":
    main()

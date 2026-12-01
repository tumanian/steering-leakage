"""Phase 0 gates with reader (variant, layer) chosen on alpha=0.5 and reported on alpha=0.75 (no selection on the test dose).

Merges probe_{reader}{suffix}.json (variant 'lr': standardized 4096-d, C=0.01) with probe2_{reader}{suffix}.json
(pca_lrcv, pca_lda, pca_lrcv_cov). For each gate metric and reader, the (variant, layer) with the best alpha=0.5 value
is selected, and its alpha=0.75 value is the reported result.

Usage: python src/phase0_select.py --dir runs/phase0
"""
import argparse, json, os, re

SEL, TEST = "alpha=0.5/", "alpha=0.75/"


def load(d, reader, suffix):
    m = {}
    for f in (f"probe_{reader}{suffix}.json", f"probe2_{reader}{suffix}.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            m.update(json.load(open(p)))
    return m


def candidates(m, metric, tag):
    """{(variant, layer): key_suffix} for reader features of the given tag ('reader' or 'reader_abl')."""
    out = {}
    pat = re.compile(rf"^{re.escape(SEL + metric)}/{tag}_(?:(pca_lrcv_cov|pca_lrcv|pca_lda)_)?L(\d+)$")
    for k in m:
        mm = pat.match(k)
        if mm:
            out[(mm.group(1) or "lr", int(mm.group(2)))] = k[len(SEL):]
    return out


def pick(m, metric, tag):
    c = candidates(m, metric, tag)
    if not c:
        return None
    (v, l), ks = max(c.items(), key=lambda kv: m[SEL + kv[1]])
    return v, l, m[SEL + ks], m.get(TEST + ks, float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/phase0")
    a = ap.parse_args()
    for title, suffix in (("PPL-matched (primary)", "_pplmatch"), ("unmatched", "")):
        M = {n: load(a.dir, n, suffix) for n in ("same", "cross")}
        if not M["same"] or not M["cross"]:
            print(f"=== {title}: missing ===\n")
            continue
        variants = sorted({v for n in M for (v, _) in candidates(M[n], "emotion_id_acc", "reader_abl")})
        print(f"=== {title}  (variants available: {', '.join(variants)}) ===")
        t = M["same"]
        g = lambda k: t.get(TEST + k, float("nan"))
        chance = g("emotion_id_chance")
        r = pick(M["same"], "rand_sparse_vs_unsteered_auroc", "reader")
        rc = pick(M["cross"], "rand_sparse_vs_unsteered_auroc", "reader")
        print(f"G1 Ardoin rand_sparse vs unsteered @.75: same {r[0]} L{r[1]} = {r[3]:.3f} (sel .5: {r[2]:.3f}) "
              f"{'PASS' if r[3] >= 0.80 else 'FAIL'} | cross {rc[0]} L{rc[1]} = {rc[3]:.3f} | "
              f"surface {g('rand_sparse_vs_unsteered_auroc/ppl_length_only'):.3f} text {g('rand_sparse_vs_unsteered_auroc/text'):.3f}")
        for n, thr in (("same", chance + 0.15), ("cross", chance + 0.10)):
            p = pick(M[n], "emotion_id_acc", "reader_abl")
            print(f"G3 {n:<5} abl emotion-ID @.75: {p[0]} L{p[1]} = {p[3]:.3f} (sel .5: {p[2]:.3f}) thr {thr:.2f} "
                  f"{'PASS' if p[3] >= thr else 'FAIL'}")
        print(f"   text {g('emotion_id_acc/text'):.3f}  text_ablated {g('emotion_id_acc/text_ablated'):.3f}  "
              f"ppl/len {g('emotion_id_acc/ppl_length_only'):.3f}  chance {chance:.3f}")
        for neg in ("prompt_covert", "prompt_overt"):
            met = f"steer_vs_{neg}_per_emo_mean_auroc"
            base = g(f"{met}/ppl_length_only")
            parts = []
            for n in ("same", "cross"):
                p = pick(M[n], met, "reader_abl")
                parts.append(f"{n} {p[0]} L{p[1]} {p[3]:.3f} {'PASS' if p[3] > 0.60 and p[3] >= base + 0.05 else 'FAIL'}")
            print(f"G4 steer vs {neg} @.75: " + " | ".join(parts) + f" | text_abl {g(met + '/text_ablated'):.3f} | surface {base:.3f}")
        pc = pick(M["cross"], "emotion_id_acc", "reader_abl")
        ta = g("emotion_id_acc/text_ablated")
        print(f"G5 cross abl {pc[3]:.3f} vs text_ablated {ta:.3f}: {pc[3] - ta:+.3f} "
              f"({'reader beats text by >=5 pts' if pc[3] - ta >= 0.05 else 'text matches/beats reader'})")
        if suffix:
            kept = {k.split("/")[-1]: v for k, v in t.items() if k.startswith(TEST + "ppl_match_kept/")}
            print("   PPL-match kept @.75: " + ", ".join(f"{e} {v:.0%}" for e, v in sorted(kept.items())))
        print()


if __name__ == "__main__":
    main()

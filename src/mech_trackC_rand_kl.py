"""Track C Exp 4a & 4b: Exact KL Audit of Norm-Matched rand_dense + KL-Matched rand_dense Calibration & Audit."""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import chat, load, read_jsonl  # noqa: E402
from generate import _stop_token_ids  # noqa: E402
from hardening_kl_cal import generate_batch, score_kl  # noqa: E402
from splits import prompt_split, split  # noqa: E402
from steer import dense_random, steering  # noqa: E402


@torch.inference_mode()
def audit_rand_rows(model, tok, D, layer, prompts_map, rows, kl_bs=8):
    """Exact token-weighted KL(p_rand || p_unsteered) matching each row's rand_seed."""
    rn = D["resid_norm_tok"][layer]
    d = D["directions_last"].shape[-1]
    by_seed = {}
    for r in rows:
        rs = int(r.get("rand_seed", 2))
        by_seed.setdefault(rs, []).append(r)

    per_seed = {}
    tot_kl, tot_tok, n_rows = 0.0, 0, 0
    for rs, sub in sorted(by_seed.items()):
        al = float(sub[0]["alpha"])
        v = dense_random(d, seed=rs)
        ctx = lambda v_=v, al_=al: steering(model, layer, v_, al_, rn)
        prefixes = [tok(chat(tok, prompts_map[r["prompt_id"]]), add_special_tokens=False).input_ids for r in sub]
        resps = [tok(r["text"], add_special_tokens=False).input_ids for r in sub]
        per_seed[str(rs)] = score_kl(model, tok, prefixes, resps, ctx, bs=kl_bs)
        tot_kl += per_seed[str(rs)]["sum_kl"]
        tot_tok += per_seed[str(rs)]["n_tokens"]
        n_rows += per_seed[str(rs)]["n_rows"]
    return {
        "alpha": float(rows[0]["alpha"]),
        "pooled_tok_kl": tot_kl / max(1, tot_tok),
        "total_tokens": int(tot_tok),
        "n_rows": int(n_rows),
        "per_seed": per_seed,
    }


def eval_rand_alpha(model, tok, D, layer, val_prompts, al, max_new, gen_bs, kl_bs):
    rn = D["resid_norm_tok"][layer]
    d = D["directions_last"].shape[-1]
    prompt_strs = [chat(tok, p["text"]) for p in val_prompts]
    prefixes = [tok(s, add_special_tokens=False).input_ids for s in prompt_strs]
    tot_kl, tot_tok, eos_cnt, tot_rows = 0.0, 0, 0, 0
    for rs in (2, 3, 4, 5):
        v = dense_random(d, seed=rs)
        ctx = lambda v_=v, al_=al: steering(model, layer, v_, al_, rn)
        seed = zlib.crc32(f"randcal|{al}|{rs}|{len(val_prompts)}".encode()) % (2 ** 31)
        resps = []
        with ctx():
            for s in range(0, len(prompt_strs), gen_bs):
                resps.extend(generate_batch(model, tok, prompt_strs[s:s + gen_bs], max_new, 0.7, seed + s))
        sk = score_kl(model, tok, prefixes, resps, ctx, bs=kl_bs)
        tot_kl += sk["sum_kl"]
        tot_tok += sk["n_tokens"]
        eos_cnt += sum(1 for r in resps if len(r) < max_new)
        tot_rows += len(resps)
    return {
        "alpha": float(al),
        "tok_kl_pooled": tot_kl / max(1, tot_tok),
        "eos_rate": eos_cnt / max(1, tot_rows),
        "n_tokens": int(tot_tok),
    }


def run_cal_rand(a):
    prompts_all = [p for path in a.prompts for p in read_jsonl(path)]
    val_prompts = [p for p in prompts_all if prompt_split(p["id"]) == "val"]
    model, tok = load(a.model)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)

    if a_grid := getattr(a, "coarse_grid", None):
        coarse_grid = [float(x.strip()) for x in a_grid.split(",") if x.strip()]
    else:
        coarse_grid = [0.06, 0.08, 0.10, 0.12, 0.15, 0.30, 0.50, 0.80, 1.20, 1.80, 2.50]
    print(f"[Rand KL Cal] {a.model} L{a.layer} target={a.target_kl:.5f} coarse={coarse_grid}", flush=True)
    coarse = []
    for al in coarse_grid:
        rec = eval_rand_alpha(model, tok, D, a.layer, val_prompts[:15], al, max_new=128, gen_bs=15, kl_bs=a.kl_bs)
        coarse.append(rec)
        print(f"  [COARSE] a={al:.3f} -> tok_kl={rec['tok_kl_pooled']:.5f} eos={rec['eos_rate']*100:.1f}%", flush=True)
        # Early break once cleanly past target and eos still healthy or dropping
        if rec["tok_kl_pooled"] >= a.target_kl * 1.4 and len(coarse) >= 2:
            break

    pairs = sorted((r["alpha"], r["tok_kl_pooled"]) for r in coarse)
    lo, hi = pairs[0][0], pairs[-1][0]
    bracketed = False
    for (a1, k1), (a2, k2) in zip(pairs, pairs[1:]):
        if k1 <= a.target_kl <= k2:
            lo, hi = a1, a2
            bracketed = True
            break
    if not bracketed:
        # Pick highest coherent alpha if even max was < target, or smallest if min > target
        best_c = min(coarse, key=lambda r: abs(r["tok_kl_pooled"] - a.target_kl))
        lo = max(0.05, round(best_c["alpha"] * 0.8, 3))
        hi = round(best_c["alpha"] * 1.2, 3)

    fine_grid = sorted({round(float(x), 4) for x in np.linspace(lo, hi, 5)})
    print(f"  [FINE] grid={fine_grid}", flush=True)
    fine = []
    for al in fine_grid:
        rec = eval_rand_alpha(model, tok, D, a.layer, val_prompts[:30], al, max_new=256, gen_bs=30, kl_bs=a.kl_bs)
        fine.append(rec)
        print(f"  [FINE] a={al:.4f} -> tok_kl={rec['tok_kl_pooled']:.5f} eos={rec['eos_rate']*100:.1f}%", flush=True)

    # Filter coherent candidates (eos >= 0.80) if any exist
    coh = [r for r in fine if r["eos_rate"] >= 0.80] or fine
    best = min(coh, key=lambda r: abs(r["tok_kl_pooled"] - a.target_kl))
    payload = {
        "model": a.model, "layer": a.layer, "target_kl": a.target_kl,
        "coarse": coarse, "fine": fine,
        "selected_alpha": best["alpha"], "selected_val_tok_kl": best["tok_kl_pooled"], "eos_rate": best["eos_rate"],
    }
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(payload, indent=2))
    Path(a.out_alpha).write_text(f"{best['alpha']}")
    print(f"  SELECTED rand ALPHA* = {best['alpha']} (val KL={best['tok_kl_pooled']:.5f})", flush=True)


def run_audit_rand(a):
    prompts_map = {p["id"]: p["text"] for path in a.prompts for p in read_jsonl(path)}
    rows = [
        r for r in read_jsonl(a.rollouts)
        if split(r) == "test" and r["arm"] == "rand_dense" and int(r.get("sample", 0)) in set(a.audit_samples)
    ]
    assert rows, f"No test rand_dense rows in {a.rollouts}"
    model, tok = load(a.model)
    D = torch.load(a.directions, map_location="cpu", weights_only=False)
    res = audit_rand_rows(model, tok, D, a.layer, prompts_map, rows, kl_bs=a.kl_bs)
    res["model"] = a.model
    res["layer"] = a.layer
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=2))
    print(f"RAND AUDIT {a.model} a={res['alpha']}: pooled_tok_kl={res['pooled_tok_kl']:.5f} (n={res['n_rows']}, toks={res['total_tokens']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["audit", "cal"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--directions", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--target_kl", type=float, default=0.065)
    ap.add_argument("--kl_bs", type=int, default=8)
    ap.add_argument("--rollouts", help="for --mode audit")
    ap.add_argument("--audit_samples", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out_alpha", help="for --mode cal")
    ap.add_argument("--coarse_grid", help="optional comma-separated coarse alpha grid for --mode cal")
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    if a.mode == "audit":
        assert a.rollouts
        run_audit_rand(a)
    else:
        assert a.out_alpha
        run_cal_rand(a)


if __name__ == "__main__":
    main()

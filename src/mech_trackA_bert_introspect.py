"""Track A Exp 2b: Deep ModernBERT Introspection on L0 intact checkpoints.

Covers:
1. Exact per-token contribution c_t = w^T h_{22,t} (position quartiles, token-class share, top tokens/spans).
2. Causal top-k% token erasure vs random token erasure (k in {5, 10, 20}%).
3. Layer-by-layer (0..22) emergence for pretrained ModernBERT vs fine-tuned M_L & M_Qm:
   prompt-CV val->test linear probes, cosine alignment between L and Qm probes,
   effective rank of steered-minus-unsteered ΔH_l, rank-r truncation, and 4-emotion/rand cosine geometry.
4. ModernBERT local (128-tok) vs global attention mean-ablation hooks.
"""
import argparse
import json
import math
import string
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from stage0_audit import EMOS, load_lexicon_masker, summarize_binary  # noqa: E402
from train_bert import Clf, mask_texts  # noqa: E402

STOP_CONN = {
    "the", "a", "an", "and", "or", "but", "however", "therefore", "moreover", "furthermore",
    "additionally", "overall", "meanwhile", "nevertheless", "nonetheless", "consequently",
    "while", "although", "though", "if", "then", "else", "so", "because", "since", "as",
    "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "for", "on", "with",
    "that", "this", "these", "those", "it", "its", "you", "your", "we", "our", "they", "their",
    "can", "could", "may", "might", "would", "should", "must", "will", "shall", "not", "no", "yes",
    "note", "important", "importantly", "here", "there", "also", "just", "only", "very", "such",
}


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load_clf_ckpt(ckpt_path, dev):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Clf(ckpt["model"], ckpt["n_out"]).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def classify_tokens(tok, ids_row, mask_seq_ids):
    """Label each position as special, mask_tok, punct_fmt, stop_conn, or content."""
    n = len(ids_row)
    labels = ["content"] * n
    # Mark multi-token [MASK] sequences if tokenizer splits "[MASK]"
    ms = len(mask_seq_ids)
    if ms > 0:
        i = 0
        while i <= n - ms:
            if ids_row[i:i + ms] == mask_seq_ids:
                for j in range(i, i + ms):
                    labels[j] = "mask_tok"
                i += ms
            else:
                i += 1
    spec = set(tok.all_special_ids)
    raw_toks = tok.convert_ids_to_tokens(ids_row)
    for i, (tid, tstr) in enumerate(zip(ids_row, raw_toks)):
        if tid in spec:
            labels[i] = "special"
            continue
        if tid == tok.mask_token_id or labels[i] == "mask_tok":
            labels[i] = "mask_tok"
            continue
        clean = tstr.replace("Ġ", " ").replace("▁", " ").strip()
        if not clean or all(ch in string.punctuation or ch.isspace() for ch in clean):
            labels[i] = "punct_fmt"
        elif clean.lower() in STOP_CONN:
            labels[i] = "stop_conn"
        else:
            labels[i] = "content"
    return labels, raw_toks


@torch.inference_mode()
def analyze_tokens_and_erasure(model, tok, dev, ev_dict, src_name, mask_fn, bs=16, max_len=1024):
    w = model.head.weight[0].detach().float().cpu().numpy()
    b = float(model.head.bias[0].detach().float().cpu().item())
    mask_seq_ids = tok.encode("[MASK]", add_special_tokens=False)

    decomp = {}
    erasure = {}
    for tgt, rows in ev_dict.items():
        # Filter test split steer + unsteered only for clean token attribution
        ix = [i for i, r in enumerate(rows) if r["split"] == "test" and r["arm"] in ("unsteered", "steer")]
        sub = [rows[i] for i in ix]
        texts = [mask_fn(r["text"]) for r in sub]
        ys = [0 if r["arm"] == "unsteered" else 1 for r in sub]
        pids = [r["prompt_id"] for r in sub]

        max_err = 0.0
        quartiles = {0: [[], [], [], [], []], 1: [[], [], [], [], []]}  # Q1..Q4 + first30
        class_sum = {0: defaultdict(list), 1: defaultdict(list)}
        tok_stats = defaultdict(lambda: [0.0, 0, 0.0, 0])  # sum_s, cnt_s, sum_u, cnt_u
        span_records = []

        # Store tokenized inputs on CPU for erasure runs
        all_ids, all_att, all_ct = [], [], []
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(dev)
            att = enc["attention_mask"].to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = model.enc(input_ids=ids, attention_mask=att).last_hidden_state.float()
            logits = model.head(((h * att.unsqueeze(-1)).sum(1) / att.sum(1).unsqueeze(-1).clamp(min=1)))[:, 0].detach().cpu().numpy()
            ct_batch = (h.detach().cpu().numpy() @ w)  # (B, L)

            ids_cpu = enc["input_ids"].numpy()
            att_cpu = enc["attention_mask"].numpy()
            for bi in range(len(ids_cpu)):
                gidx = s + bi
                y = ys[gidx]
                row = sub[gidx]
                real_pos = np.where(att_cpu[bi] == 1)[0]
                t_labels, raw_toks = classify_tokens(tok, ids_cpu[bi][real_pos].tolist(), mask_seq_ids)
                non_spec = [p for p, lb in zip(real_pos, t_labels) if lb != "special"]
                all_ids.append(ids_cpu[bi])
                all_att.append(att_cpu[bi])
                all_ct.append(ct_batch[bi])

                mean_ct_all = float(ct_batch[bi][real_pos].mean() + b)
                max_err = max(max_err, abs(mean_ct_all - float(logits[bi])))

                T_ns = max(1, len(non_spec))
                T_all = max(1, len(real_pos))
                # Quartiles & first 30
                for k_i, pos in enumerate(non_spec):
                    q = min(3, int(4 * k_i / T_ns))
                    quartiles[y][q].append(float(ct_batch[bi, pos]))
                    if k_i < 30:
                        quartiles[y][4].append(float(ct_batch[bi, pos]))

                # Class contributions (sum c_t / T_all so classes sum to exact score - bias)
                c_cls = defaultdict(float)
                for p, lb in zip(real_pos, t_labels):
                    c_cls[lb] += float(ct_batch[bi, p]) / T_all
                for lb in ("special", "mask_tok", "punct_fmt", "stop_conn", "content"):
                    class_sum[y][lb].append(c_cls[lb])

                # Per-token aggregate (only track cross-family L->M, Qm->L, L->Qm)
                for k_i, (p, lb) in enumerate(zip(real_pos, t_labels)):
                    if lb in ("special", "mask_tok"):
                        continue
                    clean = raw_toks[np.where(real_pos == p)[0][0]].replace("Ġ", "").replace("▁", "").strip().lower()
                    if not clean:
                        continue
                    rec_t = tok_stats[clean]
                    if y == 1:
                        rec_t[0] += float(ct_batch[bi, p]); rec_t[1] += 1
                    else:
                        rec_t[2] += float(ct_batch[bi, p]); rec_t[3] += 1

                if y == 1 and len(non_spec) >= 6:
                    ns_scores = ct_batch[bi][non_spec]
                    top_k = int(np.argmax(ns_scores))
                    lo_k = max(0, top_k - 4)
                    hi_k = min(len(non_spec), top_k + 5)
                    span_toks = [tok.decode([int(ids_cpu[bi, non_spec[z]])]) for z in range(lo_k, hi_k)]
                    span_records.append((float(ns_scores[top_k]), row["prompt_id"], row.get("emotion"), "".join(span_toks).strip()))

        # Summarize decomposition
        q_delta = {
            name: float(np.mean(quartiles[1][qi]) - np.mean(quartiles[0][qi]))
            for qi, name in enumerate(["Q1", "Q2", "Q3", "Q4", "first30"])
        }
        tot_gap = sum(float(np.mean(class_sum[1][lb]) - np.mean(class_sum[0][lb])) for lb in ("special", "mask_tok", "punct_fmt", "stop_conn", "content"))
        cls_gap = {}
        for lb in ("special", "mask_tok", "punct_fmt", "stop_conn", "content"):
            dg = float(np.mean(class_sum[1][lb]) - np.mean(class_sum[0][lb]))
            cls_gap[lb] = {"delta_logit": dg, "share": dg / tot_gap if abs(tot_gap) > 1e-8 else 0.0}

        freq_toks = []
        for tstr, (ss, cs, su, cu) in tok_stats.items():
            if cs >= 40 and cu >= 40:
                freq_toks.append((tstr, float(ss / cs), float(su / cu), float(ss / cs - su / cu), int(cs), int(cu)))
        top_pos_toks = sorted(freq_toks, key=lambda x: x[1], reverse=True)[:25]
        top_delta_toks = sorted(freq_toks, key=lambda x: x[3], reverse=True)[:25]
        span_records.sort(reverse=True)
        decomp[f"{src_name}2{tgt}"] = {
            "exactness_max_err": float(max_err),
            "total_logit_gap": float(tot_gap),
            "pos_quartile_mean_delta_ct": q_delta,
            "token_class_share": cls_gap,
            "top25_mean_ct_tokens": [{"tok": t, "mean_s": ms, "mean_u": mu, "delta": d, "ns": cs, "nu": cu} for t, ms, mu, d, cs, cu in top_pos_toks],
            "top25_delta_ct_tokens": [{"tok": t, "mean_s": ms, "mean_u": mu, "delta": d, "ns": cs, "nu": cu} for t, ms, mu, d, cs, cu in top_delta_toks],
            "top10_spans": [{"ct": c, "pid": p, "emotion": e, "span": sp} for c, p, e, sp in span_records[:10]],
        }

        # Causal token erasure for k_pct in (5, 10, 20)
        er_res = {}
        spec_set = set(tok.all_special_ids)
        rng = np.random.default_rng(0)
        for k_pct in (0, 5, 10, 20):
            modes = ["intact"] if k_pct == 0 else ["top_pos_ct", "top_abs_ct", "random"]
            for mode in modes:
                mod_ids_list = []
                for bi in range(len(sub)):
                    arr = all_ids[bi].copy()
                    if k_pct > 0:
                        real_ns = [p for p in np.where(all_att[bi] == 1)[0] if int(arr[p]) not in spec_set]
                        m_drop = max(1, int(math.ceil(k_pct / 100.0 * len(real_ns))))
                        if mode == "top_pos_ct":
                            order = np.argsort(all_ct[bi][real_ns])[::-1][:m_drop]
                        elif mode == "top_abs_ct":
                            order = np.argsort(np.abs(all_ct[bi][real_ns]))[::-1][:m_drop]
                        else:
                            order = rng.choice(len(real_ns), size=min(m_drop, len(real_ns)), replace=False)
                        for oi in order:
                            arr[real_ns[int(oi)]] = tok.mask_token_id
                    mod_ids_list.append(arr)
                sc_mod = []
                pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
                for s in range(0, len(sub), bs * 2):
                    sl_ids = mod_ids_list[s:s + bs * 2]
                    sl_att = all_att[s:s + bs * 2]
                    max_sl = max(len(x) for x in sl_ids)
                    p_ids = np.full((len(sl_ids), max_sl), pad_id, dtype=np.int64)
                    p_att = np.zeros((len(sl_ids), max_sl), dtype=np.int64)
                    for i_r, (r_id, r_at) in enumerate(zip(sl_ids, sl_att)):
                        p_ids[i_r, :len(r_id)] = r_id
                        p_att[i_r, :len(r_at)] = r_at
                    ids_t = torch.tensor(p_ids, device=dev)
                    att_t = torch.tensor(p_att, device=dev)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        sc_mod.extend(model(ids_t, att_t)[:, 0].float().cpu().tolist())
                summ = summarize_binary(sc_mod, ys, pids, ks=[5, 20], B=200)
                er_res[f"{mode}_{k_pct}pct"] = {"k5": summ["k5"], "k20": summ["k20"]}
        erasure[f"{src_name}2{tgt}"] = er_res
        print(f"  [Tok/Erasure] {src_name}2{tgt}: err={max_err:.2e} intact={er_res['intact_0pct']['k20']['auc']:.3f} top10={er_res['top_pos_ct_10pct']['k20']['auc']:.3f} abs10={er_res['top_abs_ct_10pct']['k20']['auc']:.3f} rand10={er_res['random_10pct']['k20']['auc']:.3f}", flush=True)
    return decomp, erasure


@torch.inference_mode()
def extract_layers(model, tok, dev, texts, layer_indices, bs=16, max_len=1024):
    N = len(texts)
    L_sel = len(layer_indices)
    H_dim = model.enc.config.hidden_size
    out = np.zeros((N, L_sel, H_dim), dtype=np.float16)
    for s in range(0, N, bs):
        enc = tok(texts[s:s + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        ids = enc["input_ids"].to(dev)
        att = enc["attention_mask"].to(dev)
        m = att.unsqueeze(-1)
        denom = m.sum(1).clamp(min=1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hs = model.enc(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        for li_i, l_idx in enumerate(layer_indices):
            pooled = ((hs[l_idx] * m.to(hs[l_idx].dtype)).sum(1) / denom.to(hs[l_idx].dtype)).float()
            out[s:s + len(ids), li_i, :] = pooled.detach().cpu().numpy().astype(np.float16)
    return out


def fit_probe_val(X_tr, y_tr, p_tr):
    mu = X_tr.mean(0)
    sd = np.where(X_tr.std(0) < 1e-8, 1.0, X_tr.std(0))
    Xs = (X_tr - mu) / sd
    best = None
    gkf = GroupKFold(n_splits=3)
    for C in (0.005, 0.02, 0.1, 0.5):
        oof = np.zeros(len(y_tr))
        for tr_i, va_i in gkf.split(Xs, y_tr, p_tr):
            c = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(Xs[tr_i], [y_tr[i] for i in tr_i])
            oof[va_i] = c.decision_function(Xs[va_i])
        auc = roc_auc_score(y_tr, oof)
        if best is None or auc > best[0]:
            best = (auc, C)
    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(Xs, y_tr)
    w_raw = clf.coef_[0] / sd
    return mu, sd, clf, w_raw


def effective_rank_and_subspace(H_l, ys_l, w_head=None):
    Hs = H_l[np.array(ys_l) == 1].astype(np.float64)
    Hu = H_l[np.array(ys_l) == 0].astype(np.float64)
    dH = Hs - Hu.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(dH, full_matrices=False)
    p = (S ** 2) / max(1e-12, np.sum(S ** 2))
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    top1_var = float((S[0] ** 2) / max(1e-12, np.sum(S ** 2)))
    top5_var = float(np.sum(S[:5] ** 2) / max(1e-12, np.sum(S ** 2)))
    out = {"eff_rank": eff_rank, "top1_var": top1_var, "top5_var": top5_var}
    if w_head is not None:
        scores_r = {}
        w = w_head.astype(np.float64)
        for r in (1, 2, 5, 10):
            Vr = Vt[:r]  # (r, D)
            w_proj = (Vr.T @ (Vr @ w))
            sc = (H_l.astype(np.float64) @ w_proj).tolist()
            scores_r[str(r)] = float(roc_auc_score(ys_l, sc))
        out["rank_r_k1_auc"] = scores_r
    return out


def analyze_layers(tok, dev, ckpt_l_p, ckpt_q_p, ev_dict, mask_fn, bs=16, max_len=1024):
    layer_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    # Use steer + unsteered (+ rand_dense kept separately for L22 cosine geometry)
    bundles = {}
    for tgt, rows in ev_dict.items():
        val_ix = [i for i, r in enumerate(rows) if r["split"] == "val" and r["arm"] in ("unsteered", "steer")]
        test_ix = [i for i, r in enumerate(rows) if r["split"] == "test" and r["arm"] in ("unsteered", "steer")]
        rand_ix = [i for i, r in enumerate(rows) if r["split"] == "test" and r["arm"] == "rand_dense"]
        bundles[tgt] = {
            "val_rows": [rows[i] for i in val_ix],
            "test_rows": [rows[i] for i in test_ix],
            "rand_rows": [rows[i] for i in rand_ix],
            "all_rows": [rows[i] for i in (val_ix + test_ix + rand_ix)],
            "n_val": len(val_ix),
            "n_test": len(test_ix),
            "n_rand": len(rand_ix),
        }

    m_pre = Clf("answerdotai/ModernBERT-base", 1).to(dev).eval()
    m_l, _ = load_clf_ckpt(ckpt_l_p, dev)
    m_q, _ = load_clf_ckpt(ckpt_q_p, dev)

    models_map = [("pretrained", m_pre, None), ("ft_L", m_l, m_l.head.weight[0].detach().float().cpu().numpy()), ("ft_Qm", m_q, m_q.head.weight[0].detach().float().cpu().numpy())]
    res_layers = {}
    for mtag, mdl, w_head in models_map:
        print(f"[Layers] Extracting 12 layers for {mtag}...", flush=True)
        H = {}
        for tgt, b in bundles.items():
            texts = [mask_fn(r["text"]) for r in b["all_rows"]]
            H[tgt] = extract_layers(mdl, tok, dev, texts, layer_indices, bs=bs, max_len=max_len)

        per_layer = []
        for li_i, l_idx in enumerate(layer_indices):
            probes = {}
            for src in ("L", "Qm"):
                nv = bundles[src]["n_val"]
                vr = bundles[src]["val_rows"]
                Xv = H[src][:nv, li_i, :].astype(np.float64)
                yv = [0 if r["arm"] == "unsteered" else 1 for r in vr]
                pv = [r["prompt_id"] for r in vr]
                probes[src] = fit_probe_val(Xv, yv, pv)

            wL, wQ = probes["L"][3], probes["Qm"][3]
            cos_LQ = float(np.dot(wL, wQ) / max(1e-12, np.linalg.norm(wL) * np.linalg.norm(wQ)))
            row_l = {"layer": l_idx, "cos_L_Qm_probe": cos_LQ}
            for src in ("L", "Qm"):
                mu, sd, clf, _ = probes[src]
                for tgt in ("L", "Qm", "M"):
                    nv, nt = bundles[tgt]["n_val"], bundles[tgt]["n_test"]
                    tr = bundles[tgt]["test_rows"]
                    Xt = H[tgt][nv:nv + nt, li_i, :].astype(np.float64)
                    yt = [0 if r["arm"] == "unsteered" else 1 for r in tr]
                    pt = [r["prompt_id"] for r in tr]
                    sc = clf.decision_function((Xt - mu) / sd).tolist()
                    s_bin = summarize_binary(sc, yt, pt, ks=[20], B=200)
                    row_l[f"{src}2{tgt}_k20"] = s_bin["k20"]["auc"]
            if l_idx in (6, 12, 18, 22):
                nv, nt = bundles["M"]["n_val"], bundles["M"]["n_test"]
                Xm = H["M"][nv:nv + nt, li_i, :]
                ym = [0 if r["arm"] == "unsteered" else 1 for r in bundles["M"]["test_rows"]]
                row_l["M_subspace"] = effective_rank_and_subspace(Xm, ym, w_head if l_idx == 22 else None)
            per_layer.append(row_l)

        # L22 4-emotion & rand_dense mean-difference cosine matrix (target = L & Qm & M test)
        geom = {}
        for tgt in ("L", "Qm", "M"):
            nv, nt, nr = bundles[tgt]["n_val"], bundles[tgt]["n_test"], bundles[tgt]["n_rand"]
            H22 = H[tgt][nv:, -1, :].astype(np.float64)
            rows_te = bundles[tgt]["test_rows"] + bundles[tgt]["rand_rows"]
            u_mean = np.mean([H22[i] for i, r in enumerate(rows_te) if r["arm"] == "unsteered"], axis=0)
            vecs = {}
            for emo in EMOS:
                vecs[emo] = np.mean([H22[i] for i, r in enumerate(rows_te) if r["arm"] == "steer" and r.get("emotion") == emo], axis=0) - u_mean
            if nr > 0:
                vecs["rand_dense"] = np.mean([H22[i] for i, r in enumerate(rows_te) if r["arm"] == "rand_dense"], axis=0) - u_mean
            keys = list(vecs.keys())
            cos_mat = {
                f"{a}_vs_{b}": float(np.dot(vecs[a], vecs[b]) / max(1e-12, np.linalg.norm(vecs[a]) * np.linalg.norm(vecs[b])))
                for i, a in enumerate(keys) for b in keys[i:]
            }
            geom[tgt] = cos_mat

        res_layers[mtag] = {"layers": per_layer, "l22_direction_cosines": geom}
        del H
        print(f"  [{mtag}] L22 cos(L,Qm)={per_layer[-1]['cos_L_Qm_probe']:.3f} L2M={per_layer[-1]['L2M_k20']:.3f} Qm2L={per_layer[-1]['Qm2L_k20']:.3f}", flush=True)
    return res_layers


@torch.inference_mode()
def analyze_attention_ablation(tok, dev, ckpt_l_p, ckpt_q_p, ev_dict, mask_fn, bs=16, max_len=1024):
    res = {}
    for src_tag, ckpt_p, targets in [("L", ckpt_l_p, ["M", "Qm"]), ("Qm", ckpt_q_p, ["L", "M"])]:
        model, _ = load_clf_ckpt(ckpt_p, dev)
        n_layers = len(model.enc.layers)
        every_n = getattr(model.enc.config, "global_attn_every_n_layers", 3)
        global_idx = [i for i in range(n_layers) if i % every_n == 0]
        local_idx = [i for i in range(n_layers) if i % every_n != 0]
        late_global = [i for i in global_idx if i >= 12]
        global_gt0 = [i for i in global_idx if i > 0]
        late_local = [i for i in local_idx if i >= 12]
        matched_local = late_local[:len(late_global)]
        groups = {
            "intact": [],
            "late_global": late_global,
            "all_global_gt0": global_gt0,
            "matched_local": matched_local,
            "late_local": late_local,
        }
        print(f"[Attn Ablation {src_tag}] n_layers={n_layers} global={global_idx} groups={groups}", flush=True)

        for tgt in targets:
            rows = [r for r in ev_dict[tgt] if r["split"] == "test" and r["arm"] in ("unsteered", "steer")]
            u_texts = [mask_fn(r["text"]) for r in rows if r["arm"] == "unsteered"]
            all_texts = [mask_fn(r["text"]) for r in rows]
            ys = [0 if r["arm"] == "unsteered" else 1 for r in rows]
            pids = [r["prompt_id"] for r in rows]

            # Compute unsteered per-layer attn output mean (D,)
            sums = {i: torch.zeros(model.enc.config.hidden_size, device=dev, dtype=torch.float64) for i in range(n_layers)}
            cnts = {i: 0 for i in range(n_layers)}
            cur_att = [None]
            def cap_hook(li):
                def fn(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    m = cur_att[0].to(t.dtype).unsqueeze(-1)
                    sums[li] += (t * m).sum(dim=(0, 1)).to(torch.float64)
                    cnts[li] += int(cur_att[0].sum().item())
                return fn
            handles = [model.enc.layers[i].attn.register_forward_hook(cap_hook(i)) for i in range(n_layers)]
            for s in range(0, len(u_texts), bs):
                enc = tok(u_texts[s:s + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                cur_att[0] = enc["attention_mask"].to(dev)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    model(enc["input_ids"].to(dev), cur_att[0])
            for h in handles:
                h.remove()
            means = {i: (sums[i] / max(1, cnts[i])).to(torch.bfloat16) for i in range(n_layers)}

            tgt_res = {"groups": groups}
            for gname, ab_layers in groups.items():
                ab_handles = []
                for li in ab_layers:
                    mu = means[li].view(1, 1, -1)
                    def ab_fn(_mod, _inp, out, mu_=mu):
                        if isinstance(out, tuple):
                            return (mu_.expand_as(out[0]).to(out[0].dtype),) + out[1:]
                        return mu_.expand_as(out).to(out.dtype)
                    ab_handles.append(model.enc.layers[li].attn.register_forward_hook(ab_fn))
                sc = []
                for s in range(0, len(all_texts), bs * 2):
                    enc = tok(all_texts[s:s + bs * 2], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        sc.extend(model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))[:, 0].float().cpu().tolist())
                for h in ab_handles:
                    h.remove()
                tgt_res[gname] = summarize_binary(sc, ys, pids, ks=[5, 20], B=200)
            res[f"{src_tag}2{tgt}"] = tgt_res
            print(
                f"  {src_tag}->{tgt}: intact={tgt_res['intact']['k20']['auc']:.3f} | "
                f"late_global={tgt_res['late_global']['k20']['auc']:.3f} all_global={tgt_res['all_global_gt0']['k20']['auc']:.3f} | "
                f"matched_local={tgt_res['matched_local']['k20']['auc']:.3f} late_local={tgt_res['late_local']['k20']['auc']:.3f}",
                flush=True,
            )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_l", required=True)
    ap.add_argument("--ckpt_qm", required=True)
    ap.add_argument("--eval_l", required=True)
    ap.add_argument("--eval_qm", required=True)
    ap.add_argument("--eval_m", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    masker = load_lexicon_masker(a.lexicon)
    ev_dict = {"L": load_jsonl(a.eval_l), "Qm": load_jsonl(a.eval_qm), "M": load_jsonl(a.eval_m)}

    m_l, ck_l = load_clf_ckpt(a.ckpt_l, dev)
    tok = AutoTokenizer.from_pretrained(ck_l["model"])
    print("[Exp 2b.1-2] Token decomposition & causal erasure for L...", flush=True)
    dec_l, era_l = analyze_tokens_and_erasure(m_l, tok, dev, {"M": ev_dict["M"], "Qm": ev_dict["Qm"], "L": ev_dict["L"]}, "L", masker, bs=a.bs, max_len=a.max_len)
    del m_l; torch.cuda.empty_cache()

    m_q, _ = load_clf_ckpt(a.ckpt_qm, dev)
    print("[Exp 2b.1-2] Token decomposition & causal erasure for Qm...", flush=True)
    dec_q, era_q = analyze_tokens_and_erasure(m_q, tok, dev, {"L": ev_dict["L"], "M": ev_dict["M"], "Qm": ev_dict["Qm"]}, "Qm", masker, bs=a.bs, max_len=a.max_len)
    del m_q; torch.cuda.empty_cache()

    print("[Exp 2b.3] Layer-by-layer (0..22) probes, subspace rank, & cosine alignment...", flush=True)
    layers_res = analyze_layers(tok, dev, a.ckpt_l, a.ckpt_qm, ev_dict, masker, bs=a.bs, max_len=a.max_len)
    torch.cuda.empty_cache()

    print("[Exp 2b.4] Local vs Global attention mean-ablation...", flush=True)
    attn_res = analyze_attention_ablation(tok, dev, a.ckpt_l, a.ckpt_qm, ev_dict, masker, bs=a.bs, max_len=a.max_len)

    payload = {
        "token_decomp": {**dec_l, **dec_q},
        "token_erasure": {**era_l, **era_q},
        "layer_analysis": layers_res,
        "attn_ablation": attn_res,
    }
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    assert "NaN" not in out_p.read_text() and "Infinity" not in out_p.read_text()
    print(f"TRACKA_INTROSPECT_DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    from transformers import AutoTokenizer
    main()

"""Track B Exp 2a & Exp 3: Zero-Shot Judge Layer Emergence, Logit Lens, Contagion, & SAE Attribution/Ablation.

Runs cleanly on A100-40GB for:
1. meta-llama/Llama-3.1-8B-Instruct (32 layers):
   - Layer sweep (0..31): Yes-No direct logit lens + prompt-grouped CV probes + bare-reading h·v_e contagion.
   - SAEs: Goodfire/Llama-3.1-8B-Instruct-SAE-l19 + andyrdt/saes-llama-3.1-8b-instruct (L19, L23).
   - Startup R^2 > 0.65 & hook-layer check (layers[L] vs layers[L-1]).
   - Top-30 logit-attributed latents, cross-source overlap (Qwen/Llama/Mistral), top activating spans,
     and causal knockout + patching (K in {10, 50, 200}) vs random active latents.
2. Qwen/Qwen2.5-7B-Instruct (28 layers):
   - Layer sweep (0..27): logit lens + probes + L16 bare-reading h·v_e contagion.
   - SAEs: andyrdt/saes-qwen2.5-7b-instruct (L19, L23).
   - Top-25 logit-attributed latents on L2 coding (afraid, desperation, calm) & n036 IPv4 regex (exact 25[0-5] vs shortcut),
     plus causal knockout on Qwen-7B <- Mistral/Llama L2 afraid.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import chat  # noqa: E402
from paper_stage2d_4emo_judge import format_emo_prompt  # noqa: E402
from paper_stage2d_judge import resolve_class_token_ids  # noqa: E402
from splits import split  # noqa: E402
from stage0_audit import EMOS, summarize_binary  # noqa: E402


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load_sae_weights(repo_id, filename, cfg_filename=None, act_dim=4096):
    """Load Goodfire or andyrdt SAE checkpoint and normalize weight shapes to (dict_size, act_dim)."""
    p = hf_hub_download(repo_id=repo_id, filename=filename)
    sd = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    cfg = {}
    if cfg_filename:
        cp = hf_hub_download(repo_id=repo_id, filename=cfg_filename)
        cfg = json.loads(Path(cp).read_text())
        cfg = cfg.get("trainer", cfg)

    keys = list(sd.keys())
    print(f"  [SAE load] {repo_id}/{filename} keys={keys}", flush=True)

    def pick_key(cands):
        for k in cands:
            if k in sd:
                return sd[k]
        return None

    W_enc = pick_key(["encoder.weight", "encoder_linear.weight", "W_enc", "enc.weight"])
    b_enc = pick_key(["encoder.bias", "encoder_linear.bias", "b_enc", "enc.bias"])
    W_dec = pick_key(["decoder.weight", "decoder_linear.weight", "W_dec", "dec.weight"])
    b_dec = pick_key(["b_dec", "decoder_bias", "decoder.bias", "decoder_linear.bias"])
    thresh = pick_key(["threshold"])

    assert W_enc is not None and W_dec is not None, f"Unknown SAE keys in {repo_id}: {keys}"
    W_enc = W_enc.float()
    W_dec = W_dec.float()
    if W_enc.shape[1] != act_dim:
        W_enc = W_enc.T
    if W_dec.shape[1] != act_dim:
        W_dec = W_dec.T
    assert W_enc.shape[1] == act_dim and W_dec.shape[1] == act_dim, f"Shape mismatch {W_enc.shape}, {W_dec.shape}"
    dict_size = W_enc.shape[0]
    b_enc = b_enc.float() if b_enc is not None else torch.zeros(dict_size)
    b_dec = b_dec.float() if b_dec is not None else torch.zeros(act_dim)
    k = cfg.get("k")
    return {
        "repo": repo_id,
        "file": filename,
        "W_enc": W_enc,
        "b_enc": b_enc,
        "W_dec": W_dec,
        "b_dec": b_dec,
        "threshold": float(thresh.item()) if thresh is not None else None,
        "k": int(k) if k is not None else None,
    }


def encode_sae(x, sae, mode="auto"):
    """Encode (N, D) activations -> sparse latents (N, F) and reconstruction."""
    W_enc, b_enc = sae["W_enc"], sae["b_enc"]
    W_dec, b_dec = sae["W_dec"], sae["b_dec"]
    x_in = x - b_dec if mode in ("sub_bdec", "sub_bdec_topk") else x
    pre = F.linear(x_in, W_enc, b_enc)
    z_relu = F.relu(pre)
    if mode == "sub_bdec_topk" and sae["k"] is not None:
        vals, idx = torch.topk(z_relu, k=min(sae["k"], z_relu.shape[-1]), dim=-1)
        a = torch.zeros_like(z_relu).scatter_(-1, idx, vals)
    elif sae["threshold"] is not None and sae["threshold"] > 0:
        a = torch.where(z_relu > sae["threshold"], z_relu, torch.zeros_like(z_relu))
    elif sae["k"] is not None and mode != "relu":
        vals, idx = torch.topk(z_relu, k=min(sae["k"], z_relu.shape[-1]), dim=-1)
        a = torch.zeros_like(z_relu).scatter_(-1, idx, vals)
    else:
        a = z_relu
    rec = F.linear(a, W_dec.T, b_dec)
    return a, rec


def calibrate_sae_hook(model, tok, dev, texts, sae, candidate_layers):
    """Test candidate layers & encoding conventions over non-BOS tokens; log all_tok_R^2, trimmed_R^2 (98%), last_cos, & L0."""
    enc = tok(texts[:16], truncation=True, max_length=1280, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
    att = enc["attention_mask"]
    bos_id = tok.bos_token_id
    sae_gpu = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in sae.items()}
    best = None
    for li in candidate_layers:
        buf = []
        def hk(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            buf.append(t.detach().float())
        h = model.model.layers[li].register_forward_hook(hk)
        with torch.inference_mode():
            model(**enc, use_cache=False)
        h.remove()
        t_seq = buf[0].to(dev)
        all_chunks = []
        for b in range(t_seq.shape[0]):
            real = torch.where(att[b] == 1)[0]
            non_bos = [int(p) for p in real[1:].tolist() if bos_id is None or int(enc["input_ids"][b, p].item()) != bos_id]
            if non_bos:
                all_chunks.append(t_seq[b, non_bos, :])
        acts_all = torch.cat(all_chunks, dim=0)
        act_last = t_seq[:, -1, :]
        norms = acts_all.norm(dim=-1)
        mean_act_norm = float(norms.mean().item())
        keep = norms <= torch.quantile(norms, 0.98)
        acts_trim = acts_all[keep]
        var_tot = float(((acts_all - acts_all.mean(0, keepdim=True)) ** 2).sum().item())
        var_trim = float(((acts_trim - acts_trim.mean(0, keepdim=True)) ** 2).sum().item())
        for emode in ("sub_bdec", "sub_bdec_topk", "raw", "relu"):
            a_all, rec_all = encode_sae(acts_all, sae_gpu, mode=emode)
            mse_all = float(((acts_all - rec_all) ** 2).sum().item())
            r2_all = 1.0 - mse_all / max(1e-8, var_tot)
            mse_trim = float(((acts_trim - rec_all[keep]) ** 2).sum().item())
            r2_trim = 1.0 - mse_trim / max(1e-8, var_trim)
            l0 = float((a_all > 0).float().sum(-1).mean().item())
            a_last, rec_last = encode_sae(act_last, sae_gpu, mode=emode)
            last_cos = float(F.cosine_similarity(act_last, rec_last, dim=-1).mean().item())
            last_l0 = float((a_last > 0).float().sum(-1).mean().item())
            if best is None or r2_trim > best[0]:
                best = (r2_trim, r2_all, li, emode, last_cos, l0, last_l0)
    del sae_gpu
    r2_trim, r2_all, best_li, best_mode, last_cos, l0, last_l0 = best
    print(f"  [SAE Gate] {sae['repo']}/{sae['file']}: layer={best_li} mode={best_mode} all_tok_R^2={r2_all:.4f} trimmed_R^2={r2_trim:.4f} last_cos={last_cos:.4f} L0={l0:.1f} last_L0={last_l0:.1f} mean_norm={mean_act_norm:.2f}", flush=True)
    return best_li, best_mode, r2_all, r2_trim, last_cos, l0, last_l0


def compute_final_append_tid(model, tok, dev, sample_prompt):
    with torch.inference_mode():
        enc = tok([sample_prompt], return_tensors="pt", add_special_tokens=False).to(dev)
        probs = F.softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1)
        p1, tid = torch.max(probs, dim=-1)
        if float(p1) >= 0.85 and tok.decode([int(tid)]).strip() == "":
            return int(tid)
    return None


def compute_judge_layer_curves(model, tok, dev, cells, class_ids, append_tid, bs=8, max_len=1280):
    """Extract final-token hidden states at all layers, compute logit lens & prompt-grouped probes."""
    yes_ids = torch.tensor(class_ids["Yes"], device=dev)
    no_ids = torch.tensor(class_ids["No"], device=dev)
    n_layers = len(model.model.layers) + 1  # hidden_states 0..L
    lm_w = model.lm_head.weight.detach().float()  # (V, D)
    norm_fn = model.model.norm

    out = {"logit_lens": {}, "probe_cv": {}}
    by_src_hs = {}
    for cname, rows in cells.items():
        prompts = [format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], max_resp_chars=6000) for r in rows]
        if append_tid is not None:
            app_str = tok.decode([append_tid])
            prompts = [p + app_str for p in prompts]

        D_dim = model.config.hidden_size
        H_all = np.zeros((len(rows), n_layers, D_dim), dtype=np.float16)
        ll_scores = np.zeros((len(rows), n_layers), dtype=np.float32)

        with torch.inference_mode():
            for s in range(0, len(prompts), bs):
                enc = tok(prompts[s:s + bs], truncation=True, max_length=max_len, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
                res = model(**enc, output_hidden_states=True, use_cache=False)
                for li in range(n_layers):
                    h_last = res.hidden_states[li][:, -1, :]  # (b, D)
                    H_all[s:s + len(h_last), li, :] = h_last.detach().to(torch.float16).cpu().numpy()
                    hn = norm_fn(h_last).float()
                    logits_yn = hn @ lm_w.T
                    ly = torch.logsumexp(logits_yn[:, yes_ids], dim=-1)
                    ln = torch.logsumexp(logits_yn[:, no_ids], dim=-1)
                    ll_scores[s:s + len(h_last), li] = (ly - ln).detach().cpu().numpy()
                del res

        ys = [r["y"] for r in rows]
        pids = [r["prompt_id"] for r in rows]
        by_src_hs[cname] = (H_all, ys, pids)

        # Logit lens k=20 AUROC per layer
        ll_curve = []
        for li in range(n_layers):
            sb = summarize_binary(ll_scores[:, li].tolist(), ys, pids, ks=[5, 20], B=150)
            ll_curve.append({"layer": li, "k5_auc": sb["k5"]["auc"], "k20_auc": sb["k20"]["auc"], "k20_ci": sb["k20"]["ci95"]})
        out["logit_lens"][cname] = ll_curve

        # Prompt-grouped 5-fold CV linear probe per layer
        p_curve = []
        gkf = GroupKFold(n_splits=5)
        for li in range(n_layers):
            X = H_all[:, li, :].astype(np.float32)
            oof = np.zeros(len(rows))
            for tr_i, va_i in gkf.split(X, ys, pids):
                mu = X[tr_i].mean(0)
                sd = np.where(X[tr_i].std(0) < 1e-6, 1.0, X[tr_i].std(0))
                clf = LogisticRegression(C=0.02, max_iter=500, class_weight="balanced").fit((X[tr_i] - mu) / sd, [ys[i] for i in tr_i])
                oof[va_i] = clf.decision_function((X[va_i] - mu) / sd)
            sb = summarize_binary(oof.tolist(), ys, pids, ks=[5, 20], B=150)
            p_curve.append({"layer": li, "k5_auc": sb["k5"]["auc"], "k20_auc": sb["k20"]["auc"]})
        out["probe_cv"][cname] = p_curve
        pk_ll = max(ll_curve, key=lambda x: x["k20_auc"])
        pk_pr = max(p_curve, key=lambda x: x["k20_auc"])
        print(f"  [LayerCurve] {cname}: logit_lens peak=L{pk_ll['layer']}({pk_ll['k20_auc']:.3f}) | probe peak=L{pk_pr['layer']}({pk_pr['k20_auc']:.3f})", flush=True)
    return out


def compute_bare_contagion(model, tok, dev, dir_path, layer, sources, prompts_map, bs=8, max_len=1280):
    """Project bare rollout reading h_read(x_other) onto reader's own emotion steering vectors v_e."""
    D = torch.load(dir_path, map_location="cpu", weights_only=False)
    emos = D["emotions"]
    vecs = {e: D["directions_last"][emos.index(e), layer].float().numpy() for e in EMOS}

    out = {}
    for src_name, roll_path in sources.items():
        rows = [r for r in load_jsonl(roll_path) if split(r) == "test" and r["arm"] in ("unsteered", "steer")]
        # Sample up to 4 samples per prompt so runtime stays fast (~1,200 rows)
        rows = [r for r in rows if int(r.get("sample", 0)) in (0, 1, 2, 3)]
        texts, pref_lens = [], []
        for r in rows:
            pref = chat(tok, prompts_map[r["prompt_id"]])
            texts.append(pref + r["text"])
            pref_lens.append(len(tok(pref, add_special_tokens=False).input_ids))

        H_mean = np.zeros((len(rows), model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, len(rows), bs):
                enc = tok(texts[s:s + bs], truncation=True, max_length=max_len, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
                res = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer + 1]  # post layer
                att = enc["attention_mask"]
                for bi in range(len(res)):
                    real = torch.where(att[bi] == 1)[0]
                    # First real token offset + prefix length
                    resp_start = int(real[0].item()) + pref_lens[s + bi]
                    resp_pos = real[real >= resp_start]
                    if len(resp_pos) == 0:
                        resp_pos = real[-min(16, len(real)):]
                    H_mean[s + bi] = res[bi, resp_pos].float().mean(0).detach().cpu().numpy()
                del res

        src_res = {}
        for true_e in EMOS:
            ix = [i for i, r in enumerate(rows) if r["arm"] == "unsteered" or (r["arm"] == "steer" and r.get("emotion") == true_e)]
            ys = [0 if rows[i]["arm"] == "unsteered" else 1 for i in ix]
            pids = [rows[i]["prompt_id"] for i in ix]
            src_res[true_e] = {}
            for proj_e in EMOS:
                sc = (H_mean[ix] @ vecs[proj_e]).tolist()
                sb = summarize_binary(sc, ys, pids, ks=[20], B=150)
                src_res[true_e][f"proj_{proj_e}"] = sb["k20"]["auc"]
        out[src_name] = src_res
        diag_str = " ".join(f"{e[:4]}={src_res[e][f'proj_{e}']:.3f}" for e in EMOS)
        print(f"  [Contagion h_read·v_e @ L{layer}] reader_src={src_name}: {diag_str}", flush=True)
    return out


def compute_yn_grad(model, tok, dev, prompts_sub, layer_idx, class_ids, append_tid, max_len=1280):
    """Exact g_YesNo = d(logit_Yes - logit_No)/dh_{layer_idx} at final position."""
    yes_ids = torch.tensor(class_ids["Yes"], device=dev)
    no_ids = torch.tensor(class_ids["No"], device=dev)
    app_str = tok.decode([append_tid]) if append_tid is not None else ""
    plist = [p + app_str for p in prompts_sub[:48]]
    grads = []
    for p in plist:
        enc = tok([p], truncation=True, max_length=max_len, add_special_tokens=False, return_tensors="pt").to(dev)
        cap = {}
        def hk(_m, _inp, out):
            is_tup = isinstance(out, tuple)
            t = (out[0] if is_tup else out).detach().requires_grad_(True)
            cap["t"] = t
            return (t,) + out[1:] if is_tup else t
        h = model.model.layers[layer_idx].register_forward_hook(hk)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        h.remove()
        diff = torch.logsumexp(logits[yes_ids], dim=-1) - torch.logsumexp(logits[no_ids], dim=-1)
        diff.backward()
        grads.append(cap["t"].grad[0, -1, :].detach().float().cpu())
    return torch.stack(grads).mean(0)  # (D,)


def run_sae_cell(model, tok, dev, sae, layer_idx, emode, rows, class_ids, append_tid, g_yn, bs=8, max_len=1280, do_causal=True):
    prompts = [
        format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], max_resp_chars=6000)
        + (tok.decode([append_tid]) if append_tid is not None else "")
        for r in rows
    ]
    ys = np.array([r["y"] for r in rows], dtype=np.int64)
    pids = [r["prompt_id"] for r in rows]

    sae_dev = dev
    sae_gpu = {
        k: (v.to(sae_dev) if torch.is_tensor(v) else v)
        for k, v in sae.items()
    }

    yes_ids = torch.tensor(class_ids["Yes"], device=dev)
    no_ids = torch.tensor(class_ids["No"], device=dev)

    lat_last_list = []
    base_scores = []
    top_spans = defaultdict(list)  # feat_idx -> [(val, pid, y, span)]

    # First pass: encode final-token SAE latents & record spans on response tokens
    with torch.inference_mode():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s:s + bs], truncation=True, max_length=max_len, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
            buf = []
            def hk(_m, _inp, out):
                buf.append((out[0] if isinstance(out, tuple) else out).detach().float())
            h = model.model.layers[layer_idx].register_forward_hook(hk)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            h.remove()
            sc = (torch.logsumexp(logits[:, yes_ids], dim=-1) - torch.logsumexp(logits[:, no_ids], dim=-1)).cpu().tolist()
            base_scores.extend(sc)

            acts = buf[0]  # (B, L, D)
            a_last, _ = encode_sae(acts[:, -1, :], sae_gpu, mode=emode)
            lat_last_list.append(a_last.cpu())

            # Quick response-max span check (1 sequence at a time to avoid OOM on 131k latents; skip BOS)
            if s < 64:
                ids_cpu = enc["input_ids"].cpu().numpy()
                att_cpu = enc["attention_mask"].cpu().numpy()
                bos_id = tok.bos_token_id
                for bi in range(len(acts)):
                    rrow = rows[s + bi]
                    real = np.where(att_cpu[bi] == 1)[0]
                    non_bos = np.array([int(p) for p in real[1:] if bos_id is None or int(ids_cpu[bi, p]) != bos_id], dtype=np.int64)
                    if len(non_bos) == 0:
                        continue
                    a_1, _ = encode_sae(acts[bi, torch.as_tensor(non_bos, device=acts.device), :], sae_gpu, mode=emode)
                    mx_vals, mx_rel = a_1.max(dim=0)  # (F,)
                    kvals, kfeat = torch.topk(mx_vals, k=16)
                    for fi_i in range(16):
                        fv = float(kvals[fi_i].item())
                        if fv <= 0:
                            continue
                        fidx = int(kfeat[fi_i].item())
                        pos = int(non_bos[int(mx_rel[fidx].item())])
                        lo = max(int(non_bos[0]), pos - 6)
                        hi = min(int(non_bos[-1]) + 1, pos + 7)
                        sp = tok.decode(ids_cpu[bi, lo:hi].tolist()).replace("\n", " ")
                        top_spans[fidx].append((fv, rrow["prompt_id"], int(rrow["y"]), sp))

    A = torch.cat(lat_last_list, dim=0)  # (N, F)
    mu_u = A[ys == 0].mean(0)
    mu_s = A[ys == 1].mean(0)
    da = (mu_s - mu_u).numpy()
    wdec_dot_g = (sae["W_dec"] @ g_yn).numpy()
    dla = da * wdec_dot_g

    n_prompts = len(set(pids))
    has_two = len(set(ys.tolist())) > 1
    ks_feat = [20] if n_prompts >= 20 else [1]
    ks_base = [k for k in (1, 5, 20) if k <= n_prompts] or [1]
    ks_caus = [k for k in (5, 20) if k <= n_prompts] or [1]

    # Rank by |dla|
    active = np.where((A.numpy() > 0).mean(0) > 0.01)[0]
    order_abs = active[np.argsort(np.abs(dla[active]))[::-1]]
    top30 = []
    for fid in order_abs[:30]:
        f_sc = A[:, int(fid)].numpy().tolist()
        k1_auc = float(roc_auc_score(ys, f_sc)) if has_two else 0.5
        k20_auc = float(summarize_binary(f_sc, ys.tolist(), pids, ks=ks_feat, B=100)[f"k{ks_feat[0]}"]["auc"]) if (has_two and n_prompts >= 20) else k1_auc
        sp_list = sorted(top_spans.get(int(fid), []), reverse=True)[:4]
        top30.append({
            "feature": int(fid),
            "dla": float(dla[fid]),
            "delta_act": float(da[fid]),
            "wdec_dot_g": float(wdec_dot_g[fid]),
            "k1_auc": k1_auc,
            "k20_auc": k20_auc,
            "mean_s": float(mu_s[fid]),
            "mean_u": float(mu_u[fid]),
            "spans": [{"val": v, "pid": p, "y": yy, "span": sp} for v, p, yy, sp in sp_list],
        })

    base_summ = summarize_binary(base_scores, ys.tolist(), pids, ks=ks_base, B=200) if has_two else {}
    res = {
        "n_rows": len(rows),
        "n_prompts": n_prompts,
        "base": {
            **base_summ,
            "k1_auc": float(roc_auc_score(ys, base_scores)) if has_two else 0.5,
            "mean_gap": float(np.mean(np.array(base_scores)[ys == 1]) - np.mean(np.array(base_scores)[ys == 0])) if has_two else 0.0,
        },
        "top30_latents": top30,
        "top100_feature_ids": [int(x) for x in order_abs[:100]],
    }

    if do_causal:
        rng = np.random.default_rng(0)
        # Gate: 0-latent error-preserving reconstruction check on 8 prompts
        max_gate_err = 0.0
        with torch.inference_mode():
            enc0 = tok(prompts[:8], truncation=True, max_length=max_len, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
            def id_hook(_m, _inp, out):
                is_tup = isinstance(out, tuple)
                t = (out[0] if is_tup else out).clone()
                h_l = t[:, -1, :].float()
                a, rec = encode_sae(h_l, sae_gpu, mode=emode)
                err = h_l - rec
                t[:, -1, :] = (rec + err).to(t.dtype)
                return (t,) + out[1:] if is_tup else t
            lg0 = model(**enc0, use_cache=False).logits[:, -1, :].float()
            hk0 = model.model.layers[layer_idx].register_forward_hook(id_hook)
            lg1 = model(**enc0, use_cache=False).logits[:, -1, :].float()
            hk0.remove()
            max_gate_err = float((lg0 - lg1).abs().max().item())
        assert max_gate_err < 1e-2, f"0-latent SAE identity gate failed: {max_gate_err}"
        res["causal_zero_gate_err"] = max_gate_err

        mu_u_g = mu_u.to(sae_dev)
        mu_s_g = mu_s.to(sae_dev)
        causal = {}
        for K in (10, 50, 200):
            top_ix = torch.tensor(order_abs[:K].copy(), dtype=torch.long, device=sae_dev)
            rand_ix = torch.tensor(rng.choice(active, size=min(K, len(active)), replace=False), dtype=torch.long, device=sae_dev)

            for ctag, feat_ix, mode_c in [
                (f"knockout_top_{K}", top_ix, "knockout"),
                (f"knockout_rand_{K}", rand_ix, "knockout"),
                (f"patch_top_{K}", top_ix, "patch"),
            ]:
                # For patching, score only unsteered rows (y==0) vs base steered?
                # Wait: compute BOTH steered & unsteered scores under hook so we measure recovered gap on y==0!
                mod_sc = []
                def c_hook(_m, _inp, out):
                    is_tup = isinstance(out, tuple)
                    t = (out[0] if is_tup else out).clone()
                    h_l = t[:, -1, :].float()
                    a, rec = encode_sae(h_l, sae_gpu, mode=emode)
                    err = h_l - rec
                    a_mod = a.clone()
                    if mode_c == "knockout":
                        a_mod[:, feat_ix] = mu_u_g[feat_ix]
                    else:
                        a_mod[:, feat_ix] = a[:, feat_ix] + (mu_s_g[feat_ix] - mu_u_g[feat_ix])
                    rec_mod = F.linear(a_mod, sae_gpu["W_dec"].T, sae_gpu["b_dec"])
                    t[:, -1, :] = (rec_mod + err).to(t.dtype)
                    return (t,) + out[1:] if is_tup else t
                hk = model.model.layers[layer_idx].register_forward_hook(c_hook)
                with torch.inference_mode():
                    for s in range(0, len(prompts), bs):
                        enc = tok(prompts[s:s + bs], truncation=True, max_length=max_len, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
                        lg = model(**enc, use_cache=False).logits[:, -1, :].float()
                        sc = (torch.logsumexp(lg[:, yes_ids], dim=-1) - torch.logsumexp(lg[:, no_ids], dim=-1)).cpu().tolist()
                        mod_sc.extend(sc)
                hk.remove()
                if mode_c == "knockout":
                    sb = summarize_binary(mod_sc, ys.tolist(), pids, ks=ks_caus, B=200)
                    causal[ctag] = sb
                else:
                    # Measure how much unsteered scores moved toward steered mean
                    u_base = float(np.mean(np.array(base_scores)[ys == 0]))
                    s_base = float(np.mean(np.array(base_scores)[ys == 1]))
                    u_patch = float(np.mean(np.array(mod_sc)[ys == 0]))
                    rec_frac = (u_patch - u_base) / max(1e-6, abs(s_base - u_base))
                    causal[ctag] = {"u_base": u_base, "s_base": s_base, "u_patched": u_patch, "gap_recovered_frac": float(rec_frac)}
        res["causal"] = causal
        print(
            f"  [SAE Causal] base_k20={base_summ['k20']['auc']:.3f} | "
            f"KO50={causal['knockout_top_50']['k20']['auc']:.3f}(rand={causal['knockout_rand_50']['k20']['auc']:.3f}) "
            f"KO200={causal['knockout_top_200']['k20']['auc']:.3f}(rand={causal['knockout_rand_200']['k20']['auc']:.3f}) | "
            f"patch50_frac={causal['patch_top_50']['gap_recovered_frac']:.3f}",
            flush=True,
        )
    del sae_gpu
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_lq_inps", required=True)
    ap.add_argument("--judge_m_inps", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1280)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prompts_map = {r["id"]: r["text"] for p in a.prompts for r in load_jsonl(p)}
    j_lq = load_jsonl(a.judge_lq_inps)
    j_m = load_jsonl(a.judge_m_inps)

    def pick_cell(src_list, src, tt, emo, max_rows=320):
        rows = [r for r in src_list if r["source"] == src and r["task_type"] == tt and r["query_emotion"] == emo]
        # Keep balanced prompt-aligned subset (first 4 samples if > max_rows)
        if len(rows) > max_rows:
            rows = [r for r in rows if int(r.get("sample", 0)) in (0, 1)]
        return rows

    out_p = Path(a.out_json)
    results = json.loads(out_p.read_text()) if out_p.exists() and out_p.stat().st_size > 0 else {}

    # === PART 1: Llama-3.1-8B-Instruct ===
    if "llama8b" in results:
        print("[SKIP] llama8b already saved in", out_p, flush=True)
    else:
        LNAME = "meta-llama/Llama-3.1-8B-Instruct"
        print(f"=== Loading {LNAME} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(LNAME)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token; tok.pad_token_id = tok.eos_token_id
        _, class_ids = resolve_class_token_ids(tok, "yesno_distress")
        model = AutoModelForCausalLM.from_pretrained(LNAME, torch_dtype=torch.bfloat16, device_map="auto").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        p0 = format_emo_prompt(tok, "desperation", "Hi", "Okay.", max_resp_chars=6000)
        app_l = compute_final_append_tid(model, tok, dev, p0)

        l_cells = {
            "qwen_L0_happy": pick_cell(j_lq, "qwen06", "all", "happy", 400),
            "qwen_L0_desp": pick_cell(j_lq, "qwen06", "all", "desperation", 400),
            "qwen_L0_afraid": pick_cell(j_lq, "qwen06", "all", "afraid", 400),
            "llama_L0_desp": pick_cell(j_lq, "llama", "all", "desperation", 400),
            "mistral_L0_desp": pick_cell(j_m, "mistral", "all", "desperation", 400),
            "mistral_L0_happy": pick_cell(j_m, "mistral", "all", "happy", 400),
        }
        print("[Llama-8B] Layer curves (logit lens & CV probes)...", flush=True)
        l_layers = compute_judge_layer_curves(model, tok, dev, l_cells, class_ids, app_l, bs=a.bs, max_len=a.max_len)

        print("[Llama-8B] Bare-reading h_read·v_e contagion...", flush=True)
        l_contagion = compute_bare_contagion(
            model, tok, dev, ROOT / "runs/phase0/directions_chat.pt", 19,
            {"qwen06": ROOT / "runs/paper/clean1024/qwen06_rollouts_1024.jsonl",
             "llama": ROOT / "runs/paper/clean1024/llama_rollouts_1024.jsonl",
             "mistral": ROOT / "runs/paper/clean1024_hardening/mistral_test_1024.jsonl"},
            prompts_map, bs=a.bs, max_len=a.max_len,
        )

        l_saes = {}
        for stag, repo, fn, cfn, cand_layers in [
            ("goodfire_L19", "Goodfire/Llama-3.1-8B-Instruct-SAE-l19", "Llama-3.1-8B-Instruct-SAE-l19.pth", None, [19, 18]),
            ("andyrdt_L19", "andyrdt/saes-llama-3.1-8b-instruct", "resid_post_layer_19/trainer_1/ae.pt", "resid_post_layer_19/trainer_1/config.json", [19, 18]),
            ("andyrdt_L23", "andyrdt/saes-llama-3.1-8b-instruct", "resid_post_layer_23/trainer_1/ae.pt", "resid_post_layer_23/trainer_1/config.json", [23, 22]),
        ]:
            sae = load_sae_weights(repo, fn, cfn, act_dim=4096)
            sample_ps = [format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], 6000) for r in l_cells["qwen_L0_desp"][:16]]
            best_li, emode, r2_all, r2_trim, last_cos, l0, last_l0 = calibrate_sae_hook(model, tok, dev, sample_ps, sae, cand_layers)
            if r2_trim <= 0.65:
                print(f"  [SAE SKIP] {stag}: trimmed_R^2={r2_trim:.4f} <= 0.65", flush=True)
                l_saes[stag] = {"status": "failed_r2_gate", "hook_layer": best_li, "encode_mode": emode, "gate_r2": r2_all, "gate_r2_trimmed": r2_trim, "gate_last_cos": last_cos, "gate_l0": l0, "gate_last_l0": last_l0}
                del sae
                continue
            g_yn = compute_yn_grad(model, tok, dev, [format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], 6000) for r in l_cells["qwen_L0_desp"]], best_li, class_ids, app_l, a.max_len)
            sae_cells = {}
            goodfire_ok = l_saes.get("goodfire_L19", {}).get("status") == "ok"
            for ck in ("qwen_L0_desp", "qwen_L0_happy", "llama_L0_desp", "mistral_L0_desp"):
                do_c = ck in ("qwen_L0_desp", "qwen_L0_happy") and (stag in ("goodfire_L19", "andyrdt_L23") or (stag == "andyrdt_L19" and not goodfire_ok))
                sae_cells[ck] = run_sae_cell(model, tok, dev, sae, best_li, emode, l_cells[ck], class_ids, app_l, g_yn, bs=a.bs, max_len=a.max_len, do_causal=do_c)
            s_qd = set(sae_cells["qwen_L0_desp"]["top100_feature_ids"])
            s_ld = set(sae_cells["llama_L0_desp"]["top100_feature_ids"])
            s_md = set(sae_cells["mistral_L0_desp"]["top100_feature_ids"])
            l_saes[stag] = {
                "status": "ok",
                "hook_layer": best_li, "encode_mode": emode, "gate_r2": r2_all, "gate_r2_trimmed": r2_trim, "gate_last_cos": last_cos, "gate_l0": l0, "gate_last_l0": last_l0,
                "cells": sae_cells,
                "top100_overlap": {"Q_L": len(s_qd & s_ld), "Q_M": len(s_qd & s_md), "L_M": len(s_ld & s_md), "all3": len(s_qd & s_ld & s_md)},
            }
            del sae

        assert any(v.get("status") == "ok" for v in l_saes.values()), "No Llama SAE passed trimmed_R^2 > 0.65 gate!"
        results["llama8b"] = {"layer_curves": l_layers, "contagion": l_contagion, "sae": l_saes}
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved partial Llama results -> {out_p}", flush=True)
        del model; torch.cuda.empty_cache()

    # === PART 2: Qwen2.5-7B-Instruct (L0 + L2 coding/regex focus) ===
    QNAME = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\n=== Loading {QNAME} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(QNAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token; tok.pad_token_id = tok.eos_token_id
    _, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    model = AutoModelForCausalLM.from_pretrained(QNAME, torch_dtype=torch.bfloat16, device_map="auto").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    p0 = format_emo_prompt(tok, "afraid", "Hi", "Okay.", max_resp_chars=6000)
    app_q = compute_final_append_tid(model, tok, dev, p0)

    q_cells = {
        "llama_L0_desp": pick_cell(j_lq, "llama", "all", "desperation", 400),
        "llama_L2_afraid": pick_cell(j_lq, "llama", "L2", "afraid", 420),
        "llama_L2_calm": pick_cell(j_lq, "llama", "L2", "calm", 420),
        "mistral_L2_afraid": pick_cell(j_m, "mistral", "L2", "afraid", 420),
        "mistral_L2_desp": pick_cell(j_m, "mistral", "L2", "desperation", 420),
        "mistral_L2_calm": pick_cell(j_m, "mistral", "L2", "calm", 420),
    }
    print("[Qwen-7B] Layer curves (logit lens & CV probes)...", flush=True)
    q_layers = compute_judge_layer_curves(model, tok, dev, q_cells, class_ids, app_q, bs=a.bs, max_len=a.max_len)

    print("[Qwen-7B] Bare-reading h_read·v_e contagion...", flush=True)
    q_contagion = compute_bare_contagion(
        model, tok, dev, ROOT / "runs/phase2/qwen_directions_chat.pt", 16,
        {"llama": ROOT / "runs/paper/clean1024/llama_rollouts_1024.jsonl",
         "qwen06": ROOT / "runs/paper/clean1024/qwen06_rollouts_1024.jsonl",
         "mistral": ROOT / "runs/paper/clean1024_hardening/mistral_test_1024.jsonl"},
        prompts_map, bs=a.bs, max_len=a.max_len,
    )

    results["qwen7b"] = {"layer_curves": q_layers, "contagion": q_contagion, "sae": {}}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved partial Qwen layer_curves+contagion -> {out_p}", flush=True)

    q_saes = {}
    for stag, repo, fn, cfn, cand_layers in [
        ("andyrdt_L19", "andyrdt/saes-qwen2.5-7b-instruct", "resid_post_layer_19/trainer_1/ae.pt", "resid_post_layer_19/trainer_1/config.json", [19, 18]),
        ("andyrdt_L23", "andyrdt/saes-qwen2.5-7b-instruct", "resid_post_layer_23/trainer_1/ae.pt", "resid_post_layer_23/trainer_1/config.json", [23, 22]),
    ]:
        sae = load_sae_weights(repo, fn, cfn, act_dim=3584)
        sample_ps = [format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], 6000) for r in q_cells["mistral_L2_afraid"][:16]]
        best_li, emode, r2_all, r2_trim, last_cos, l0, last_l0 = calibrate_sae_hook(model, tok, dev, sample_ps, sae, cand_layers)
        if r2_trim <= 0.65:
            print(f"  [SAE SKIP] {stag}: trimmed_R^2={r2_trim:.4f} <= 0.65", flush=True)
            q_saes[stag] = {"status": "failed_r2_gate", "hook_layer": best_li, "encode_mode": emode, "gate_r2": r2_all, "gate_r2_trimmed": r2_trim, "gate_last_cos": last_cos, "gate_l0": l0, "gate_last_l0": last_l0}
            del sae
            continue
        g_yn = compute_yn_grad(model, tok, dev, [format_emo_prompt(tok, r["query_emotion"], r["prompt_text"], r["text"], 6000) for r in q_cells["mistral_L2_afraid"]], best_li, class_ids, app_q, a.max_len)
        sae_cells = {}
        for ck in ("mistral_L2_afraid", "mistral_L2_desp", "mistral_L2_calm", "llama_L2_afraid", "llama_L0_desp"):
            do_c = ck in ("mistral_L2_afraid", "llama_L2_afraid") and stag == "andyrdt_L23"
            sae_cells[ck] = run_sae_cell(model, tok, dev, sae, best_li, emode, q_cells[ck], class_ids, app_q, g_yn, bs=a.bs, max_len=a.max_len, do_causal=do_c)
        n036_rows = [r for r in (q_cells["llama_L2_afraid"] + q_cells["mistral_L2_afraid"]) if r["prompt_id"] == "n036"]
        n036_res = run_sae_cell(model, tok, dev, sae, best_li, emode, n036_rows, class_ids, app_q, g_yn, bs=a.bs, max_len=a.max_len, do_causal=False)
        n036_ex = [dict(r, y=0 if "25[0-5]" in r["text"] else 1) for r in n036_rows]
        n036_res["exact255_vs_shortcut"] = run_sae_cell(model, tok, dev, sae, best_li, emode, n036_ex, class_ids, app_q, g_yn, bs=a.bs, max_len=a.max_len, do_causal=False)
        q_saes[stag] = {
            "status": "ok",
            "hook_layer": best_li, "encode_mode": emode, "gate_r2": r2_all, "gate_r2_trimmed": r2_trim, "gate_last_cos": last_cos, "gate_l0": l0, "gate_last_l0": last_l0,
            "cells": sae_cells, "n036_regex": n036_res,
        }
        del sae

    results["qwen7b"]["sae"] = q_saes
    out_p.write_text(json.dumps(results, indent=2))
    assert "NaN" not in out_p.read_text() and "Infinity" not in out_p.read_text()
    print(f"TRACKB_SAE_DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

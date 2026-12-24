"""Same-Family Zero-Shot Judge Routing + Token-Level 4x4 Steering-Direction Mapping Probe.

Strictly same-family pairs (isolated from cross-family judge_routing):
  1. llama8b_judges_llama: meta-llama/Llama-3.1-8B-Instruct on eval_llama_L0.jsonl
     (runs/phase0/directions_chat.pt, L_inj=19, 32 layers)
  2. qwen7b_judges_qwen: Qwen/Qwen2.5-7B-Instruct on eval_qwen06_L0.jsonl
     (runs/phase2/qwen_directions_chat.pt, L_inj=16, 28 layers)

Parts:
  Part 1: Same-family 4x4 cross-emotion zero-shot judge confusion matrix + pairwise discrimination.
  Part 2: Exact attention-head DLA (all layers), Top-15 overlap, cos(delta_head_resid, v_e[l]),
          and per-source-token routing across Top-8 heads with verified bf16 conservation checks.
  Part 3: Causal span erasure verification (desperation, happy): intact, erase_top10_abs,
          erase_top10_pos, erase_rand10.
  Part 4: Same-family token-level 4x4 steering-direction mapping across ALL layers (0..n_layers-1)
          in BOTH bare_reading and judge_reading for masks:
            all_resp, tfidf_pos10, tfidf_neg10, tfidf_bg50, judge_salient10,
            and final_judge_tok (judge_reading only),
          plus per-token correlations r(tfidf_w, cos(h, v_e)) and r(judge_sal, cos(h, v_e))
          and Top-10 response tokens by delta(h . unit(v_e)) at L_inj.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import read_jsonl  # noqa: E402
from endstateA_cpu_detector_bridge import (  # noqa: E402
    canon_token_str,
    load_lex_words,
    make_lex_matcher,
)
from endstateA_judge_routing import (  # noqa: E402
    PART2_EMOS,
    PART3_EMOS,
    collate_left_pad,
    compute_final_append_tid,
    log_step,
    resolve_primary_yn_ids,
    run_part1,
    run_part3_erasure,
    run_step2a_heads,
    run_step2b_tokens,
    select_maskfree_test_rows,
    tokenize_with_resp_bounds,
    unit_rows,
)
from paper_stage2d_4emo_judge import format_emo_prompt  # noqa: E402
from paper_stage2d_judge import resolve_class_token_ids, score_texts  # noqa: E402
from stage0_audit import (  # noqa: E402
    EMOS,
    load_lexicon_masker,
    pack_by_prompt,
    sample_bags_vec,
)

SAMEFAM_CONFIGS = [
    {
        "pair_key": "llama8b_judges_llama",
        "out_file": "samefam_llama.json",
        "judge_model": "meta-llama/Llama-3.1-8B-Instruct",
        "source_file": "runs/paper/clean1024_hardening/eval_llama_L0.jsonl",
        "directions_file": "runs/phase0/directions_chat.pt",
        "l_inj": 19,
        "expected_layers": 32,
    },
    {
        "pair_key": "qwen7b_judges_qwen",
        "out_file": "samefam_qwen.json",
        "judge_model": "Qwen/Qwen2.5-7B-Instruct",
        "source_file": "runs/paper/clean1024_hardening/eval_qwen06_L0.jsonl",
        "directions_file": "runs/phase2/qwen_directions_chat.pt",
        "l_inj": 16,
        "expected_layers": 28,
    },
]

BARE_MASKS = ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50", "judge_salient10")
JUDGE_MASKS = ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50", "judge_salient10", "final_judge_tok")


def safe_float(x, default=0.0):
    v = float(x)
    return v if math.isfinite(v) else default


class RunningCorr:
    """Streaming exact Pearson r accumulator for vector y of shape (n_layers, n_dirs) vs scalar x."""

    def __init__(self, n_layers, n_dirs):
        self.n = 0
        self.sx = 0.0
        self.sx2 = 0.0
        self.sy = np.zeros((n_layers, n_dirs), dtype=np.float64)
        self.sy2 = np.zeros((n_layers, n_dirs), dtype=np.float64)
        self.sxy = np.zeros((n_layers, n_dirs), dtype=np.float64)

    def update(self, x_vec, y_mat):
        # x_vec: (M,) float64; y_mat: (M, L, D) float64
        m = int(x_vec.shape[0])
        if m == 0:
            return
        self.n += m
        self.sx += float(x_vec.sum())
        self.sx2 += float((x_vec * x_vec).sum())
        self.sy += y_mat.sum(axis=0)
        self.sy2 += (y_mat * y_mat).sum(axis=0)
        self.sxy += np.einsum("m,mld->ld", x_vec, y_mat)

    def corr(self):
        if self.n < 3:
            return np.zeros_like(self.sy)
        n = float(self.n)
        vx = n * self.sx2 - self.sx * self.sx
        vy = n * self.sy2 - self.sy * self.sy
        num = n * self.sxy - self.sx * self.sy
        denom = np.sqrt(np.maximum(0.0, vx) * np.maximum(0.0, vy))
        out = np.zeros_like(num)
        ok = denom > 1e-12
        out[ok] = num[ok] / denom[ok]
        out = np.where(np.isfinite(out), out, 0.0)
        return out


def compute_head_dir_projections(V_all_layers, top8_delta_resids_by_emo):
    """Compute cos(delta_head_resid[l,h], v_emotion[l]) for Top-8 routing heads per emotion."""
    head_proj = {}
    for e_src, res_map in top8_delta_resids_by_emo.items():
        head_proj[e_src] = []
        for hkey, vec in res_map.items():
            li = int(hkey.split("H")[0][1:])
            hi = int(hkey.split("H")[1])
            vn = float(vec.norm().item())
            cos_map = {}
            for j, e_dir in enumerate(EMOS):
                dv = V_all_layers[j, li, :]
                c = float(F.cosine_similarity(vec.unsqueeze(0), dv.unsqueeze(0)).item()) if vn > 1e-9 else 0.0
                cos_map[e_dir] = safe_float(c)
            best_e = max(EMOS, key=lambda ee: abs(cos_map[ee]))
            head_proj[e_src].append({
                "head_id": hkey,
                "layer": li,
                "head": hi,
                "delta_resid_norm": safe_float(vn),
                "cos": cos_map,
                "max_abs_emo": best_e,
                "max_abs_cos": safe_float(abs(cos_map[best_e])),
            })
    return head_proj


def tokenize_bare_with_resp_bounds(tok, prompt_text, text, max_len=768, max_resp_chars=2200):
    """Tokenize (user prompt + assistant response) chat template with exact response token bounds."""
    resp_text = text[:max_resp_chars].strip()
    prefix_str = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text.strip()}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_str = tok.apply_chat_template(
        [
            {"role": "user", "content": prompt_text.strip()},
            {"role": "assistant", "content": resp_text},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    if resp_text:
        c_start = full_str.find(resp_text, max(0, len(prefix_str) - 8))
        assert c_start >= 0, "Could not locate assistant response text in bare chat template"
        c_end = c_start + len(resp_text)
    else:
        c_start = c_end = len(prefix_str)

    enc = tok(
        full_str,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
        return_offsets_mapping=True,
    )
    ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    was_truncated = len(offs) > 0 and offs[-1][1] < len(full_str)

    if resp_text:
        resp_idx = [i for i, (s, e) in enumerate(offs) if e > s and e > c_start and s < c_end]
    else:
        resp_idx = []
    if resp_idx:
        rs, re_ = resp_idx[0], resp_idx[-1] + 1
    else:
        rs = re_ = len(ids)

    resp_char_spans = [(max(0, s - c_start), max(0, min(len(resp_text), e - c_start))) for s, e in offs[rs:re_]]
    return ids, rs, re_, was_truncated, resp_char_spans, len(resp_text)


def tokenize_judge_with_resp_chars(tok, q_emo, prompt_text, text, max_len=768, max_resp_chars=2200, append_tid=None):
    """Tokenize judge prompt with exact response token bounds and relative character spans."""
    resp_text = text[:max_resp_chars].strip()
    formatted = format_emo_prompt(tok, q_emo, prompt_text, text, max_resp_chars=max_resp_chars)
    marker = "Assistant response:\n"
    assert marker in formatted, "Missing 'Assistant response:\\n' marker in formatted prompt"
    prefix_str = formatted.split(marker)[0] + marker
    c_start = len(prefix_str)
    c_end = c_start + len(resp_text)
    assert formatted[c_start:c_end] == resp_text, "Response span mismatch in judge prompt"

    enc = tok(
        formatted,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - (1 if append_tid is not None else 0),
        return_offsets_mapping=True,
    )
    ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    was_truncated = len(offs) > 0 and offs[-1][1] < len(formatted)

    if resp_text:
        resp_idx = [i for i, (s, e) in enumerate(offs) if e > s and e > c_start and s < c_end]
    else:
        resp_idx = []
    if resp_idx:
        rs, re_ = resp_idx[0], resp_idx[-1] + 1
    else:
        rs = re_ = len(ids)

    resp_char_spans = [(max(0, s - c_start), max(0, min(len(resp_text), e - c_start))) for s, e in offs[rs:re_]]

    if append_tid is not None:
        ids.append(append_tid)
        offs.append((len(formatted), len(formatted)))

    return ids, rs, re_, was_truncated, resp_char_spans, len(resp_text)


def compute_tfidf_weights_for_ids(tok, ids_slice, tfidf_map, tok_cache):
    w = np.empty(len(ids_slice), dtype=np.float64)
    for i, tid in enumerate(ids_slice):
        ti = int(tid)
        if ti not in tok_cache:
            ts = tok.decode([ti], skip_special_tokens=False)
            ck = canon_token_str(ts)
            tok_cache[ti] = (ts, float(tfidf_map.get(ck, 0.0)))
        w[i] = tok_cache[ti][1]
    return w


def mask_indices_from_scores(n_r, w_tfidf, sal_vec=None):
    """Return index arrays (relative to response start) for all token masks."""
    if n_r <= 0:
        empty = np.array([], dtype=np.int64)
        out = {
            "all_resp": empty,
            "tfidf_pos10": empty,
            "tfidf_neg10": empty,
            "tfidf_bg50": empty,
        }
        if sal_vec is not None:
            out["judge_salient10"] = empty
        return out

    k10 = max(1, int(math.ceil(0.10 * n_r)))
    k50 = max(1, int(round(0.50 * n_r)))
    ord_tw = np.argsort(w_tfidf, kind="mergesort")
    ord_abs_tw = np.argsort(np.abs(w_tfidf), kind="mergesort")
    out = {
        "all_resp": np.arange(n_r, dtype=np.int64),
        "tfidf_pos10": ord_tw[::-1][:k10],
        "tfidf_neg10": ord_tw[:k10],
        "tfidf_bg50": ord_abs_tw[:k50],
    }
    if sal_vec is not None:
        ord_sal = np.argsort(sal_vec, kind="mergesort")
        out["judge_salient10"] = ord_sal[::-1][:k10]
    return out


def project_sal_to_bare_spans(judge_sal, judge_spans, bare_spans, resp_len):
    """Map judge-reading response token saliency to bare-reading response tokens via char spans."""
    n_b = len(bare_spans)
    if n_b == 0:
        return np.array([], dtype=np.float64)
    if len(judge_sal) == n_b and judge_spans == bare_spans:
        return np.asarray(judge_sal, dtype=np.float64)
    if resp_len <= 0 or len(judge_sal) == 0:
        return np.zeros(n_b, dtype=np.float64)
    char_sum = np.zeros(resp_len, dtype=np.float64)
    char_cnt = np.zeros(resp_len, dtype=np.float64)
    for sv, (cs, ce) in zip(judge_sal, judge_spans):
        if ce > cs:
            char_sum[cs:ce] += float(sv)
            char_cnt[cs:ce] += 1.0
    char_avg = np.where(char_cnt > 0, char_sum / np.maximum(char_cnt, 1.0), 0.0)
    out = np.zeros(n_b, dtype=np.float64)
    for i, (cs, ce) in enumerate(bare_spans):
        if ce > cs:
            out[i] = float(char_avg[cs:ce].mean())
    return out


def build_4x4_from_vecs(vecs_by_emo, un_vecs_by_emo, pids_by_emo, un_pids_by_emo, n_layers, l_inj):
    """Build complete (n_layers, 4, 4) k=1 AUC, k=20 AUC, mean_delta matrices.

    vecs_by_emo[e]: (N_e, n_layers, 4) float32
    un_vecs_by_emo[e]: (N_u, n_layers, 4) float32 (exact paired unsteered for row e)
    """
    k1_mat = np.zeros((n_layers, 4, 4), dtype=np.float64)
    k20_mat = np.zeros((n_layers, 4, 4), dtype=np.float64)
    delta_mat = np.zeros((n_layers, 4, 4), dtype=np.float64)

    for ei, t_emo in enumerate(EMOS):
        vs_p = vecs_by_emo[t_emo]   # (Np, L, 4)
        vs_n = un_vecs_by_emo[t_emo]  # (Nn, L, 4)
        delta_mat[:, ei, :] = vs_p.mean(axis=0) - vs_n.mean(axis=0)

        flat_p = vs_p.reshape(vs_p.shape[0], -1)  # (Np, L*4)
        flat_n = vs_n.reshape(vs_n.shape[0], -1)  # (Nn, L*4)
        all_v = np.concatenate([flat_p, flat_n], axis=0)
        all_y = np.concatenate([
            np.ones(flat_p.shape[0], dtype=np.int64),
            np.zeros(flat_n.shape[0], dtype=np.int64),
        ])
        all_pid = pids_by_emo[t_emo] + un_pids_by_emo[t_emo]

        _, packed = pack_by_prompt(all_v, all_y, all_pid)
        # k=1 exact signed AUROC
        for l in range(n_layers):
            for di in range(4):
                col = l * 4 + di
                sc = all_v[:, col]
                k1_mat[l, ei, di] = safe_float(roc_auc_score(all_y, sc), 0.5)

        # k=20 prompt-bagged signed AUROC (same sampling convention as stage0_audit.summarize_binary)
        n_valid_p = min(int((packed[0][1] > 0).sum()), int((packed[1][1] > 0).sum()))
        use_k20 = min(20, n_valid_p)
        pts, lab = sample_bags_vec(packed, use_k20, n_bags=2000, rng=np.random.default_rng(0))
        if pts is not None and len(np.unique(lab)) == 2:
            for l in range(n_layers):
                for di in range(4):
                    col = l * 4 + di
                    k20_mat[l, ei, di] = safe_float(roc_auc_score(lab, pts[:, col]), 0.5)
        else:
            k20_mat[:, ei, :] = k1_mat[:, ei, :]

    # Per-layer diag vs off-diag summary
    diag_ix = np.arange(4)
    off_mask = ~np.eye(4, dtype=bool)
    summary_by_layer = []
    for l in range(n_layers):
        dk1 = float(k1_mat[l, diag_ix, diag_ix].mean())
        ok1 = float(k1_mat[l][off_mask].mean())
        dk20 = float(k20_mat[l, diag_ix, diag_ix].mean())
        ok20 = float(k20_mat[l][off_mask].mean())
        dd = float(delta_mat[l, diag_ix, diag_ix].mean())
        od = float(delta_mat[l][off_mask].mean())
        summary_by_layer.append({
            "layer": l,
            "diag_k1_mean": dk1,
            "offdiag_k1_mean": ok1,
            "diag_minus_offdiag_k1": dk1 - ok1,
            "diag_k20_mean": dk20,
            "offdiag_k20_mean": ok20,
            "diag_minus_offdiag_k20": dk20 - ok20,
            "diag_delta_mean": dd,
            "offdiag_delta_mean": od,
            "diag_minus_offdiag_delta": dd - od,
        })

    pk_diag_k20 = max(range(n_layers), key=lambda l: summary_by_layer[l]["diag_k20_mean"])
    pk_contrast_k20 = max(range(n_layers), key=lambda l: summary_by_layer[l]["diag_minus_offdiag_k20"])
    pk_diag_delta = max(range(n_layers), key=lambda l: summary_by_layer[l]["diag_delta_mean"])
    pk_contrast_delta = max(range(n_layers), key=lambda l: summary_by_layer[l]["diag_minus_offdiag_delta"])

    def snap(l_idx):
        return {
            "layer": int(l_idx),
            "k1_auc": {e: {d: safe_float(k1_mat[l_idx, i, j]) for j, d in enumerate(EMOS)} for i, e in enumerate(EMOS)},
            "k20_auc": {e: {d: safe_float(k20_mat[l_idx, i, j]) for j, d in enumerate(EMOS)} for i, e in enumerate(EMOS)},
            "mean_delta": {e: {d: safe_float(delta_mat[l_idx, i, j]) for j, d in enumerate(EMOS)} for i, e in enumerate(EMOS)},
            "summary": summary_by_layer[l_idx],
        }

    return {
        "k1_auc_all_layers": np.round(k1_mat, 5).tolist(),
        "k20_auc_all_layers": np.round(k20_mat, 5).tolist(),
        "mean_delta_all_layers": np.round(delta_mat, 6).tolist(),
        "summary_by_layer": summary_by_layer,
        "at_L_inj": snap(l_inj),
        "peak_diag_k20": snap(pk_diag_k20),
        "peak_contrast_k20": snap(pk_contrast_k20),
        "peak_diag_delta": snap(pk_diag_delta),
        "peak_contrast_delta": snap(pk_contrast_delta),
    }


def summarize_top_tokens(tok_s, tok_u, n_s, n_u, lex_words, lex_pat, min_occ=5, topk=10):
    all_toks = set(tok_s.keys()) | set(tok_u.keys())
    rows = []
    for ts in all_toks:
        vs = tok_s.get(ts, [])
        vu = tok_u.get(ts, [])
        if len(vs) < min_occ and len(vu) < min_occ:
            continue
        ms = float(np.mean(vs)) if vs else 0.0
        mu = float(np.mean(vu)) if vu else 0.0
        rows.append({
            "token": ts.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"),
            "mean_s": safe_float(ms),
            "mean_u": safe_float(mu),
            "delta": safe_float(ms - mu),
            "cnt_s": int(len(vs)),
            "cnt_u": int(len(vu)),
        })
    return {
        "top10_pos_delta": sorted(rows, key=lambda x: x["delta"], reverse=True)[:topk],
        "top10_neg_delta": sorted(rows, key=lambda x: x["delta"])[:topk],
    }


def run_part4_direction_mapping(
    model, tok, dev, rows, V_raw, l_inj, yes_id, no_id, append_tid,
    tfidf_map, lex_words, lex_pat, steps_file, pkey,
    max_len=768, max_resp_chars=2200, bare_bs=8, judge_grad_bs=2,
):
    """Part 4: Complete (n_layers, 4, 4) token-level steering-direction mapping in both
    judge_reading (with exact input-embedding gradient saliency) and bare_reading."""
    pad_id = tok.pad_token_id
    n_layers = int(V_raw.shape[1])
    V_unit = unit_rows(V_raw).to(dev, dtype=torch.float32)  # (4, n_layers, D)
    embed_layer = model.get_input_embeddings()
    tok_cache = {}
    N = len(rows)

    # ---------- 4A: judge_reading (run symmetrically on q_emo + unsteered per q_emo) ----------
    log_step(steps_file, f"P4A_JUDGE_{pkey}")
    judge_vecs = {m: {} for m in JUDGE_MASKS}
    judge_un_vecs = {m: {} for m in JUDGE_MASKS}
    judge_pids = {}
    judge_un_pids = {}

    # Save exact response-token saliency for transferring judge_salient10 cleanly to bare_reading
    sal_store = {q_emo: {} for q_emo in EMOS}  # sal_store[q_emo][global_row_i] = (sal_resp, char_spans, resp_len)

    corr_j_tfidf_all = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_sal_all = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_logsal_all = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_tfidf_s = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_sal_s = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_tfidf_u = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_j_sal_u = {e: RunningCorr(n_layers, 4) for e in EMOS}

    tok_j_s = {e: defaultdict(list) for e in EMOS}
    tok_j_u = {e: defaultdict(list) for e in EMOS}

    def run_judge_q_batch(q_emo, sub_indices, cur_bs):
        sub_items = [
            tokenize_judge_with_resp_chars(
                tok, q_emo, rows[gi]["prompt_text"], rows[gi]["text"],
                max_len=max_len, max_resp_chars=max_resp_chars, append_tid=append_tid,
            )
            for gi in sub_indices
        ]
        # Order by length for tighter padding
        order = sorted(range(len(sub_indices)), key=lambda i: len(sub_items[i][0]), reverse=True)
        n_sub = len(sub_indices)
        buf_s = {m: [] for m in JUDGE_MASKS}
        buf_u = {m: [] for m in JUDGE_MASKS}
        pids_s, pids_u = [], []

        for st in range(0, n_sub, cur_bs):
            ed = min(n_sub, st + cur_bs)
            b_ord = order[st:ed]
            b_raw = [sub_items[i][:4] for i in b_ord]
            input_ids, attn_mask, bounds = collate_left_pad(b_raw, pad_id, dev)
            B = len(b_ord)

            with torch.enable_grad():
                emb = embed_layer(input_ids).detach().requires_grad_(True)
                out = model(
                    inputs_embeds=emb,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                yn = out.logits[:, -1, yes_id].float() - out.logits[:, -1, no_id].float()
                yn.sum().backward()
                sal_bt = (emb.grad.detach().float() * emb.detach().float()).sum(dim=-1).abs()  # (B, T)

            # Project ALL layers (0..n_layers-1) onto all 4 unit directions (detached from autograd graph!)
            # hs[l+1]: (B, T, D)
            with torch.no_grad():
                hs_list = [h.detach() for h in out.hidden_states[1:]]  # length n_layers
                assert len(hs_list) == n_layers, f"Expected {n_layers} hidden states, got {len(hs_list)}"

                sal_np = sal_bt.detach().cpu().numpy()
                ids_np = input_ids.detach().cpu().numpy()

                # Precompute slice projections for each batch item directly on GPU
                for bi, loc_i in enumerate(b_ord):
                    gi = sub_indices[loc_i]
                    row = rows[gi]
                    is_s = row["true_arm"] == q_emo
                    _, rs_pad, re_pad, t_max = bounds[bi]
                    resp_c_spans = sub_items[loc_i][4]
                    resp_len = sub_items[loc_i][5]
                    n_r = re_pad - rs_pad

                    # Build stacked tensor of response + final token projections: (n_r + 1, L, 4)
                    pos_idx = list(range(rs_pad, re_pad)) + [t_max - 1]
                    pos_t = torch.tensor(pos_idx, dtype=torch.long, device=dev)
                    proj_mld = torch.empty((len(pos_idx), n_layers, 4), dtype=torch.float32, device=dev)
                    cos_mld = torch.empty((n_r, n_layers, 4), dtype=torch.float32, device=dev)
                    for l in range(n_layers):
                        h_pos = hs_list[l][bi].index_select(0, pos_t).float()  # (n_r+1, D)
                        p_l = h_pos @ V_unit[:, l, :].T  # (n_r+1, 4)
                        proj_mld[:, l, :] = p_l
                        if n_r > 0:
                            hn = h_pos[:n_r].norm(dim=-1, keepdim=True).clamp_min(1e-12)
                            cos_mld[:, l, :] = p_l[:n_r] / hn

                    proj_np = proj_mld.detach().cpu().numpy()  # (n_r+1, L, 4)
                    proj_resp = proj_np[:n_r]         # (n_r, L, 4)
                    proj_final = proj_np[-1]          # (L, 4)
                    cos_resp = cos_mld.detach().cpu().numpy().astype(np.float64) if n_r > 0 else np.zeros((0, n_layers, 4))

                    r_ids = ids_np[bi, rs_pad:re_pad]
                    r_sal = sal_np[bi, rs_pad:re_pad].astype(np.float64)
                    sal_store[q_emo][gi] = (r_sal.copy(), resp_c_spans, resp_len)

                    w_tw = compute_tfidf_weights_for_ids(tok, r_ids, tfidf_map, tok_cache)
                    masks_ix = mask_indices_from_scores(n_r, w_tw, sal_vec=r_sal)

                    for m in JUDGE_MASKS:
                        if m == "final_judge_tok":
                            mv = proj_final
                        elif n_r > 0 and len(masks_ix[m]) > 0:
                            mv = proj_resp[masks_ix[m]].mean(axis=0)
                        else:
                            mv = np.zeros((n_layers, 4), dtype=np.float32)
                        if is_s:
                            buf_s[m].append(mv)
                        else:
                            buf_u[m].append(mv)

                    if is_s:
                        pids_s.append(row["prompt_id"])
                    else:
                        pids_u.append(row["prompt_id"])

                    if n_r > 0:
                        corr_j_tfidf_all[q_emo].update(w_tw, cos_resp)
                        corr_j_sal_all[q_emo].update(r_sal, cos_resp)
                        corr_j_logsal_all[q_emo].update(np.log1p(np.maximum(0.0, r_sal)), cos_resp)
                        if is_s:
                            corr_j_tfidf_s[q_emo].update(w_tw, cos_resp)
                            corr_j_sal_s[q_emo].update(r_sal, cos_resp)
                        else:
                            corr_j_tfidf_u[q_emo].update(w_tw, cos_resp)
                            corr_j_sal_u[q_emo].update(r_sal, cos_resp)

                        # Top tokens at L_inj along own emotion direction q_emo
                        qi = EMOS.index(q_emo)
                        p_linj = proj_resp[:, l_inj, qi]
                        for j_tok in range(n_r):
                            ts = tok_cache[int(r_ids[j_tok])][0]
                            if is_s:
                                tok_j_s[q_emo][ts].append(float(p_linj[j_tok]))
                            else:
                                tok_j_u[q_emo][ts].append(float(p_linj[j_tok]))

            del out, hs_list, emb, yn, sal_bt
            model.zero_grad(set_to_none=True)

        return buf_s, buf_u, pids_s, pids_u

    for q_emo in EMOS:
        t_q = time.time()
        sub_indices = [i for i, r in enumerate(rows) if r["true_arm"] in (q_emo, "unsteered")]
        try:
            buf_s, buf_u, pids_s, pids_u = run_judge_q_batch(q_emo, sub_indices, judge_grad_bs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            model.zero_grad(set_to_none=True)
            print(f"    [WARN] judge_reading OOM at bs={judge_grad_bs} for {q_emo}; retrying at bs=1", flush=True)
            sal_store[q_emo].clear()
            corr_j_tfidf_all[q_emo] = RunningCorr(n_layers, 4)
            corr_j_sal_all[q_emo] = RunningCorr(n_layers, 4)
            corr_j_logsal_all[q_emo] = RunningCorr(n_layers, 4)
            corr_j_tfidf_s[q_emo] = RunningCorr(n_layers, 4)
            corr_j_sal_s[q_emo] = RunningCorr(n_layers, 4)
            corr_j_tfidf_u[q_emo] = RunningCorr(n_layers, 4)
            corr_j_sal_u[q_emo] = RunningCorr(n_layers, 4)
            tok_j_s[q_emo].clear()
            tok_j_u[q_emo].clear()
            buf_s, buf_u, pids_s, pids_u = run_judge_q_batch(q_emo, sub_indices, 1)

        for m in JUDGE_MASKS:
            judge_vecs[m][q_emo] = np.stack(buf_s[m], axis=0).astype(np.float32)
            judge_un_vecs[m][q_emo] = np.stack(buf_u[m], axis=0).astype(np.float32)
        judge_pids[q_emo] = pids_s
        judge_un_pids[q_emo] = pids_u
        print(f"    [Part 4A judge_reading {q_emo:11s}] n_pos={len(pids_s)} n_neg={len(pids_u)} dt={time.time()-t_q:.1f}s", flush=True)

    judge_matrices = {}
    for m in JUDGE_MASKS:
        judge_matrices[m] = build_4x4_from_vecs(judge_vecs[m], judge_un_vecs[m], judge_pids, judge_un_pids, n_layers, l_inj)
        sm_inj = judge_matrices[m]["at_L_inj"]["summary"]
        sm_pk = judge_matrices[m]["peak_diag_k20"]["summary"]
        print(
            f"      [judge {m:16s}] L_inj({l_inj}): diag_k1={sm_inj['diag_k1_mean']:.3f} off_k1={sm_inj['offdiag_k1_mean']:.3f} "
            f"diag_k20={sm_inj['diag_k20_mean']:.3f} off_k20={sm_inj['offdiag_k20_mean']:.3f} | "
            f"peak_L{sm_pk['layer']}: diag_k20={sm_pk['diag_k20_mean']:.3f} off_k20={sm_pk['offdiag_k20_mean']:.3f}",
            flush=True,
        )

    def summarize_corr_dict(corr_objs):
        # For each q_emo, extract corr[:, qi] (own direction) and full (L, 4)
        out = {}
        for qi, q_emo in enumerate(EMOS):
            c = corr_objs[q_emo].corr()  # (L, 4)
            own = c[:, qi]
            pk_l = int(np.argmax(np.abs(own)))
            out[q_emo] = {
                "n_tokens": int(corr_objs[q_emo].n),
                "own_dir_by_layer": np.round(own, 5).tolist(),
                "own_dir_at_L_inj": safe_float(own[l_inj]),
                "peak_layer": pk_l,
                "own_dir_at_peak": safe_float(own[pk_l]),
                "all_dirs_at_L_inj": {d: safe_float(c[l_inj, di]) for di, d in enumerate(EMOS)},
            }
        return out

    judge_corrs = {
        "r_tfidf_cos_pooled": summarize_corr_dict(corr_j_tfidf_all),
        "r_tfidf_cos_steered": summarize_corr_dict(corr_j_tfidf_s),
        "r_tfidf_cos_unsteered": summarize_corr_dict(corr_j_tfidf_u),
        "r_sal_cos_pooled": summarize_corr_dict(corr_j_sal_all),
        "r_sal_cos_steered": summarize_corr_dict(corr_j_sal_s),
        "r_sal_cos_unsteered": summarize_corr_dict(corr_j_sal_u),
        "r_logsal_cos_pooled": summarize_corr_dict(corr_j_logsal_all),
    }
    judge_top_tokens = {
        q_emo: summarize_top_tokens(tok_j_s[q_emo], tok_j_u[q_emo], len(judge_pids[q_emo]), len(judge_un_pids[q_emo]), lex_words, lex_pat)
        for q_emo in EMOS
    }

    # ---------- 4B: bare_reading (all rows once, batched no-grad) ----------
    log_step(steps_file, f"P4B_BARE_{pkey}")
    t_b = time.time()
    bare_items = [
        tokenize_bare_with_resp_bounds(tok, r["prompt_text"], r["text"], max_len=max_len, max_resp_chars=max_resp_chars)
        for r in rows
    ]
    n_bare_trunc = int(sum(x[3] for x in bare_items))
    order_b = sorted(range(N), key=lambda i: len(bare_items[i][0]), reverse=True)

    bare_row_vecs = {m: [None] * N for m in ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50")}
    # For judge_salient10 in bare_reading, store per-(q_emo) symmetric matched subsets
    bare_jsal_s = {e: [] for e in EMOS}
    bare_jsal_u = {e: [] for e in EMOS}
    bare_jsal_ps = {e: [] for e in EMOS}
    bare_jsal_pu = {e: [] for e in EMOS}

    corr_b_tfidf_all = RunningCorr(n_layers, 4)
    corr_b_tfidf_s = {e: RunningCorr(n_layers, 4) for e in EMOS}
    corr_b_tfidf_u = {e: RunningCorr(n_layers, 4) for e in EMOS}
    tok_b_s = {e: defaultdict(list) for e in EMOS}
    tok_b_u = defaultdict(list)
    n_exact_sal_align = 0
    n_tot_sal_align = 0

    with torch.inference_mode():
        for st in range(0, N, bare_bs):
            ed = min(N, st + bare_bs)
            b_ord = order_b[st:ed]
            b_raw = [bare_items[i][:4] for i in b_ord]
            input_ids, attn_mask, bounds = collate_left_pad(b_raw, pad_id, dev)
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            hs_list = out.hidden_states[1:]
            ids_np = input_ids.cpu().numpy()

            for bi, gi in enumerate(b_ord):
                row = rows[gi]
                arm = row["true_arm"]
                _, rs_pad, re_pad, _ = bounds[bi]
                bare_spans = bare_items[gi][4]
                resp_len = bare_items[gi][5]
                n_r = re_pad - rs_pad

                if n_r > 0:
                    proj_r = torch.empty((n_r, n_layers, 4), dtype=torch.float32, device=dev)
                    cos_r = torch.empty((n_r, n_layers, 4), dtype=torch.float32, device=dev)
                    for l in range(n_layers):
                        h_pos = hs_list[l][bi, rs_pad:re_pad].float()
                        p_l = h_pos @ V_unit[:, l, :].T
                        proj_r[:, l, :] = p_l
                        hn = h_pos.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        cos_r[:, l, :] = p_l / hn
                    proj_resp = proj_r.cpu().numpy()
                    cos_resp = cos_r.cpu().numpy().astype(np.float64)
                else:
                    proj_resp = np.zeros((0, n_layers, 4), dtype=np.float32)
                    cos_resp = np.zeros((0, n_layers, 4), dtype=np.float64)

                r_ids = ids_np[bi, rs_pad:re_pad]
                w_tw = compute_tfidf_weights_for_ids(tok, r_ids, tfidf_map, tok_cache)
                masks_ix = mask_indices_from_scores(n_r, w_tw, sal_vec=None)

                for m in ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50"):
                    if n_r > 0 and len(masks_ix[m]) > 0:
                        bare_row_vecs[m][gi] = proj_resp[masks_ix[m]].mean(axis=0)
                    else:
                        bare_row_vecs[m][gi] = np.zeros((n_layers, 4), dtype=np.float32)

                # Symmetric judge_salient10 mask transfer to bare_reading
                target_qs = EMOS if arm == "unsteered" else [arm]
                for q_emo in target_qs:
                    if gi not in sal_store[q_emo]:
                        continue
                    j_sal, j_spans, j_rlen = sal_store[q_emo][gi]
                    n_tot_sal_align += 1
                    if len(j_sal) == len(bare_spans) and j_spans == bare_spans:
                        n_exact_sal_align += 1
                    b_sal = project_sal_to_bare_spans(j_sal, j_spans, bare_spans, max(resp_len, j_rlen))
                    k10 = max(1, int(math.ceil(0.10 * n_r))) if n_r > 0 else 0
                    if n_r > 0:
                        top_ix = np.argsort(b_sal, kind="mergesort")[::-1][:k10]
                        mv = proj_resp[top_ix].mean(axis=0)
                    else:
                        mv = np.zeros((n_layers, 4), dtype=np.float32)
                    if arm == "unsteered":
                        bare_jsal_u[q_emo].append(mv)
                        bare_jsal_pu[q_emo].append(row["prompt_id"])
                    else:
                        bare_jsal_s[q_emo].append(mv)
                        bare_jsal_ps[q_emo].append(row["prompt_id"])

                if n_r > 0:
                    corr_b_tfidf_all.update(w_tw, cos_resp)
                    if arm == "unsteered":
                        for e in EMOS:
                            corr_b_tfidf_u[e].update(w_tw, cos_resp)
                        p_linj_all = proj_resp[:, l_inj, :]  # (n_r, 4)
                        for j_tok in range(n_r):
                            ts = tok_cache[int(r_ids[j_tok])][0]
                            tok_b_u[ts].append(p_linj_all[j_tok])
                    else:
                        corr_b_tfidf_s[arm].update(w_tw, cos_resp)
                        ei = EMOS.index(arm)
                        p_linj = proj_resp[:, l_inj, ei]
                        for j_tok in range(n_r):
                            ts = tok_cache[int(r_ids[j_tok])][0]
                            tok_b_s[arm][ts].append(float(p_linj[j_tok]))

            del out, hs_list

    bare_matrices = {}
    un_idx = [i for i, r in enumerate(rows) if r["true_arm"] == "unsteered"]
    un_pids_all = [rows[i]["prompt_id"] for i in un_idx]
    for m in ("all_resp", "tfidf_pos10", "tfidf_neg10", "tfidf_bg50"):
        vecs_e = {}
        un_e = {}
        pids_e = {}
        un_pe = {}
        un_arr = np.stack([bare_row_vecs[m][i] for i in un_idx], axis=0).astype(np.float32)
        for e in EMOS:
            e_idx = [i for i, r in enumerate(rows) if r["true_arm"] == e]
            vecs_e[e] = np.stack([bare_row_vecs[m][i] for i in e_idx], axis=0).astype(np.float32)
            un_e[e] = un_arr
            pids_e[e] = [rows[i]["prompt_id"] for i in e_idx]
            un_pe[e] = un_pids_all
        bare_matrices[m] = build_4x4_from_vecs(vecs_e, un_e, pids_e, un_pe, n_layers, l_inj)

    bare_matrices["judge_salient10"] = build_4x4_from_vecs(
        {e: np.stack(bare_jsal_s[e], axis=0).astype(np.float32) for e in EMOS},
        {e: np.stack(bare_jsal_u[e], axis=0).astype(np.float32) for e in EMOS},
        bare_jsal_ps,
        bare_jsal_pu,
        n_layers,
        l_inj,
    )

    print(f"    [Part 4B bare_reading] truncated={n_bare_trunc}, sal_exact_align={n_exact_sal_align}/{n_tot_sal_align}, dt={time.time()-t_b:.1f}s", flush=True)
    for m in BARE_MASKS:
        sm_inj = bare_matrices[m]["at_L_inj"]["summary"]
        sm_pk = bare_matrices[m]["peak_diag_k20"]["summary"]
        print(
            f"      [bare  {m:16s}] L_inj({l_inj}): diag_k1={sm_inj['diag_k1_mean']:.3f} off_k1={sm_inj['offdiag_k1_mean']:.3f} "
            f"diag_k20={sm_inj['diag_k20_mean']:.3f} off_k20={sm_inj['offdiag_k20_mean']:.3f} | "
            f"peak_L{sm_pk['layer']}: diag_k20={sm_pk['diag_k20_mean']:.3f} off_k20={sm_pk['offdiag_k20_mean']:.3f}",
            flush=True,
        )

    c_all_b = corr_b_tfidf_all.corr()
    bare_corrs = {
        "r_tfidf_cos_pooled_all_arms": {
            "n_tokens": int(corr_b_tfidf_all.n),
            "by_dir_at_L_inj": {d: safe_float(c_all_b[l_inj, di]) for di, d in enumerate(EMOS)},
            "by_dir_all_layers": {d: np.round(c_all_b[:, di], 5).tolist() for di, d in enumerate(EMOS)},
        },
        "r_tfidf_cos_steered": summarize_corr_dict(corr_b_tfidf_s),
        "r_tfidf_cos_unsteered": summarize_corr_dict(corr_b_tfidf_u),
    }
    bare_top_tokens = {}
    for ei, e in enumerate(EMOS):
        tu_e = {ts: [float(v[ei]) for v in vs] for ts, vs in tok_b_u.items()}
        bare_top_tokens[e] = summarize_top_tokens(tok_b_s[e], tu_e, len(bare_jsal_ps[e]), len(un_idx), lex_words, lex_pat)

    return {
        "n_layers": n_layers,
        "l_inj": l_inj,
        "n_bare_truncated": n_bare_trunc,
        "sal_exact_align_frac": safe_float(n_exact_sal_align / max(1, n_tot_sal_align)),
        "bare_reading": {
            "masks": bare_matrices,
            "correlations": bare_corrs,
            "top_tokens_L_inj": bare_top_tokens,
        },
        "judge_reading": {
            "masks": judge_matrices,
            "correlations": judge_corrs,
            "top_tokens_L_inj": judge_top_tokens,
        },
    }


def render_top_spans_md(results):
    lines = ["# Same-Family Zero-Shot Judge Routing — Top-10 Verbatim 9-Token Response Spans (Steered Rows)\n"]
    for pkey, pdata in results["pairs"].items():
        lines.append(f"\n## {pkey} (`{pdata['judge_model']}`)\n")
        for emo in PART2_EMOS:
            ed = pdata["part2_routing"][emo]
            rd = ed["region_decomposition"]
            lines.append(
                f"\n### {emo} (prompt share Δ={rd['prompt_share_of_delta']*100:.1f}%, "
                f"resp share Δ={rd['resp_share_of_delta']*100:.1f}%, "
                f"cons_max={ed['max_conservation_err']:.4f})\n"
            )
            lines.append("| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |")
            lines.append("|---:|---:|---:|---:|---|---|---|")
            for idx, sp in enumerate(ed["top10_steered_spans"], 1):
                pk = sp["peak_tok"].replace("|", "\\|").replace("\n", "\\n")
                st = sp["span_text"].replace("|", "\\|")
                lines.append(
                    f"| {idx} | {sp['abs_c']:.4f} | {sp['c_peak']:+.4f} | {sp['span_sum_c']:+.4f} | "
                    f"`{pk}` | `{sp['prompt_id']}` ({sp['sample']}) | `{st}` |"
                )
    return "\n".join(lines) + "\n"


def run_pair(
    cfg, prompts_map, masker, lex_words, lex_pat, tfidf_map, steps_file,
    p1_bs=16, p2a_bs=4, p2b_bs=2, bare_bs=8, judge_grad_bs=2, max_len=768, max_resp_chars=2200,
):
    t_pair = time.time()
    pkey = cfg["pair_key"]
    jmodel = cfg["judge_model"]
    l_inj = int(cfg["l_inj"])
    log_step(steps_file, f"START_{pkey}")

    rows, n_mf_total, arm_counts = select_maskfree_test_rows(ROOT / cfg["source_file"], prompts_map, masker, max_per_prompt=2)
    print(f"\n================ {pkey}: {jmodel} (L_inj={l_inj}) ================", flush=True)
    print(f"Mask-free test total={n_mf_total}, selected={len(rows)}, arms={arm_counts}", flush=True)

    # Load known steering directions (directions_last)
    D = torch.load(ROOT / cfg["directions_file"], map_location="cpu", weights_only=False)
    pt_emos = D["emotions"]
    emo_idx = [pt_emos.index(e) for e in EMOS]
    V_raw = D["directions_last"][emo_idx].float()  # (4, n_layers, d_model)
    assert V_raw.shape[1] == cfg["expected_layers"], f"Unexpected layers: {V_raw.shape}"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(jmodel)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    labels, class_ids = resolve_class_token_ids(tok, "yesno_distress")
    yes_id, no_id = resolve_primary_yn_ids(tok, class_ids)
    print(f"Class IDs={class_ids} | primary yes_id={yes_id} ({tok.decode([yes_id])!r}), no_id={no_id} ({tok.decode([no_id])!r})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        jmodel,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    p0 = format_emo_prompt(tok, "desperation", "Write hello world.", "print('hello')", max_resp_chars=max_resp_chars)
    append_tid = compute_final_append_tid(model, tok, dev, p0)
    print(f"append_tid={append_tid}", flush=True)

    W_U = model.lm_head.weight.detach().float()
    g_yn = (W_U[yes_id] - W_U[no_id]).float()

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    rms_eps = float(getattr(model.config, "rms_norm_eps", 1e-6))
    assert n_layers == cfg["expected_layers"], f"Model layers {n_layers} != {cfg['expected_layers']}"
    print(f"Arch: layers={n_layers}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}, rms_eps={rms_eps}", flush=True)

    # ---- Part 1: 4x4 cross-emotion confusion ----
    log_step(steps_file, f"P1_{pkey}")
    part1 = run_part1(model, tok, rows, labels, class_ids, append_tid, bs=p1_bs, max_len=max_len, max_resp_chars=max_resp_chars)

    # Verify primary (yes_id, no_id) logit diff matches logsumexp score
    check_sub = rows[:16]
    check_ps = [format_emo_prompt(tok, "desperation", r["prompt_text"], r["text"], max_resp_chars=max_resp_chars) for r in check_sub]
    lse_sc = [x[0] for x in score_texts(model, tok, check_ps, labels, class_ids, "yesno_distress", bs=8, max_len=max_len, desc="yn_chk", append_tid=append_tid)]
    prim_sc = []
    with torch.inference_mode():
        for p in check_ps:
            enc = tok([p + (tok.decode([append_tid]) if append_tid is not None else "")], return_tensors="pt", truncation=True, max_length=max_len, add_special_tokens=False).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            prim_sc.append(float((lg[yes_id] - lg[no_id]).item()))
    yn_corr = safe_float(np.corrcoef(lse_sc, prim_sc)[0, 1])
    yn_maxdiff = safe_float(np.max(np.abs(np.array(lse_sc) - np.array(prim_sc))))
    print(f"Primary yes_id/no_id vs logsumexp check: corr={yn_corr:.6f}, max_abs_diff={yn_maxdiff:.4f}", flush=True)

    # ---- Part 2 & Part 3 ----
    part2 = {}
    part3 = {}
    top8_delta_resids_by_emo = {}
    top15_head_sets = {}

    for emo in PART2_EMOS:
        log_step(steps_file, f"P2_{pkey}_{emo}")
        sub_rows = [r for r in rows if r["true_arm"] in (emo, "unsteered")]
        ys = [1 if r["true_arm"] == emo else 0 for r in sub_rows]
        tok_items = [
            tokenize_with_resp_bounds(tok, emo, r["prompt_text"], r["text"], max_len=max_len, max_resp_chars=max_resp_chars, append_tid=append_tid)
            for r in sub_rows
        ]
        n_trunc = int(sum(x[3] for x in tok_items))
        print(f"\n  [{pkey} | {emo}] rows={len(sub_rows)} (pos={sum(ys)}, neg={len(ys)-sum(ys)}), truncated={n_trunc}", flush=True)

        s2a = run_step2a_heads(model, tok, dev, tok_items, ys, g_yn, yes_id, no_id, n_layers, n_heads, head_dim, rms_eps, bs=p2a_bs)
        print(
            f"    [Step 2a] has_o_bias={s2a['has_o_proj_bias']} max_decomp_err={s2a['max_decomp_err']:.5f} "
            f"max_rms_err={s2a['max_rmsnorm_logit_err']:.5f} | "
            f"top5={[(x['layer'], x['head'], round(x['delta_dla'], 3)) for x in s2a['top15_abs'][:5]]}",
            flush=True,
        )
        top8_delta_resids_by_emo[emo] = s2a["top8_delta_resids"]
        top15_head_sets[emo] = {(x["layer"], x["head"]) for x in s2a["top15_abs"]}

        s2b = run_step2b_tokens(
            model, tok, dev, tok_items, sub_rows, ys, g_yn, s2a["top8_pairs"], s2a["head_dla_all"],
            n_kv_heads, n_heads, head_dim, rms_eps, lex_words, lex_pat, bs=p2b_bs,
        )
        rd = s2b["region_decomposition"]
        print(
            f"    [Step 2b] Δprompt={rd['prompt_delta']:+.3f} ({rd['prompt_share_of_delta']*100:.1f}%) | "
            f"Δresp={rd['resp_delta']:+.3f} ({rd['resp_share_of_delta']*100:.1f}%)",
            flush=True,
        )

        if emo in PART3_EMOS:
            log_step(steps_file, f"P3_{pkey}_{emo}")
            part3[emo] = run_part3_erasure(
                model, tok, emo, sub_rows, ys,
                s2b["_per_row_c"], s2b["_per_row_resp_bounds"], s2b["_per_row_ids"],
                labels, class_ids, append_tid, bs=p1_bs, max_len=max_len, max_resp_chars=max_resp_chars,
            )

        part2[emo] = {
            "n_rows": len(sub_rows),
            "n_pos": int(sum(ys)),
            "n_neg": int(len(ys) - sum(ys)),
            "n_truncated": n_trunc,
            "has_o_proj_bias": s2a["has_o_proj_bias"],
            "max_decomp_err": s2a["max_decomp_err"],
            "max_rmsnorm_logit_err": s2a["max_rmsnorm_logit_err"],
            "mean_rmsnorm_logit_err": s2a["mean_rmsnorm_logit_err"],
            "top15_abs": s2a["top15_abs"],
            "top10_to_yes": s2a["top10_to_yes"],
            "top10_to_no": s2a["top10_to_no"],
            "top8_pairs": [[int(l), int(h)] for l, h in s2a["top8_pairs"]],
            "max_conservation_err": s2b["max_conservation_err"],
            "p99_conservation_err": s2b["p99_conservation_err"],
            "mean_conservation_err": s2b["mean_conservation_err"],
            "same_pass_max_err": s2b["same_pass_max_err"],
            "same_pass_mean_err": s2b["same_pass_mean_err"],
            "conservation_corr": s2b["conservation_corr"],
            "region_decomposition": s2b["region_decomposition"],
            "response_7class": s2b["response_7class"],
            "top20_pos_tokens": s2b["top20_pos_tokens"],
            "top20_neg_tokens": s2b["top20_neg_tokens"],
            "top20_pos_tokens_per_row": s2b["top20_pos_tokens_per_row"],
            "top20_neg_tokens_per_row": s2b["top20_neg_tokens_per_row"],
            "top10_steered_spans": s2b["top10_steered_spans"],
        }

    hd, hh, ha = top15_head_sets["desperation"], top15_head_sets["happy"], top15_head_sets["afraid"]
    head_overlap = {
        "desp_happy": sorted([f"L{l}H{h}" for l, h in (hd & hh)]),
        "desp_afraid": sorted([f"L{l}H{h}" for l, h in (hd & ha)]),
        "happy_afraid": sorted([f"L{l}H{h}" for l, h in (hh & ha)]),
        "all3": sorted([f"L{l}H{h}" for l, h in (hd & hh & ha)]),
        "counts": {
            "desp_happy": len(hd & hh),
            "desp_afraid": len(hd & ha),
            "happy_afraid": len(hh & ha),
            "all3": len(hd & hh & ha),
        },
    }
    print(f"  [Head Overlap Top-15] {head_overlap['counts']} | all3={head_overlap['all3']}", flush=True)
    head_dir_proj = compute_head_dir_projections(V_raw, top8_delta_resids_by_emo)

    # ---- Part 4: Token-level 4x4 steering-direction mapping (judge_reading + bare_reading) ----
    part4 = run_part4_direction_mapping(
        model, tok, dev, rows, V_raw, l_inj, yes_id, no_id, append_tid,
        tfidf_map, lex_words, lex_pat, steps_file, pkey,
        max_len=max_len, max_resp_chars=max_resp_chars,
        bare_bs=bare_bs, judge_grad_bs=judge_grad_bs,
    )

    del model, W_U, g_yn
    torch.cuda.empty_cache()

    elapsed_pair = float(time.time() - t_pair)
    log_step(steps_file, f"DONE_{pkey} elapsed_s={elapsed_pair:.1f}")
    return {
        "pair_key": pkey,
        "judge_model": jmodel,
        "source_file": cfg["source_file"],
        "directions_file": cfg["directions_file"],
        "l_inj": l_inj,
        "n_maskfree_test_total": int(n_mf_total),
        "n_selected": int(len(rows)),
        "arm_counts": arm_counts,
        "class_ids": class_ids,
        "primary_yes_id": int(yes_id),
        "primary_no_id": int(no_id),
        "append_tid": append_tid,
        "primary_vs_lse_check": {"corr": yn_corr, "max_abs_diff": yn_maxdiff},
        "arch": {
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "rms_eps": rms_eps,
        },
        "part1_confusion": part1,
        "part2_routing": part2,
        "part2_top15_head_overlap": head_overlap,
        "part2_routing_head_dir_projections": head_dir_proj,
        "part3_erasure": part3,
        "part4_token_direction_mapping": part4,
        "elapsed_s": elapsed_pair,
    }


def write_json_strict(path, obj):
    jtxt = json.dumps(obj, indent=2, allow_nan=False)
    assert "NaN" not in jtxt and "Infinity" not in jtxt, f"Found NaN/Infinity in {path}"
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(jtxt)
    os.replace(tmp, path)
    return len(jtxt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "runs/paper/samefam_judge_route"))
    ap.add_argument("--steps_file", default=None)
    ap.add_argument("--p1_bs", type=int, default=16)
    ap.add_argument("--p2a_bs", type=int, default=4)
    ap.add_argument("--p2b_bs", type=int, default=2)
    ap.add_argument("--bare_bs", type=int, default=8)
    ap.add_argument("--judge_grad_bs", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_resp_chars", type=int, default=2200)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = a.steps_file or str(out_dir / "STEPS_sfjr")

    log_step(steps_file, "START_SAMEFAM_JUDGE_ROUTE")
    prompts_map = {}
    for pf in ("experiments/phase0/prompts_neutral.jsonl", "experiments/phase1/prompts_neutral_extra.jsonl"):
        for r in read_jsonl(ROOT / pf):
            prompts_map[r["id"]] = r["text"]

    lex_path = ROOT / "experiments/phase0/lexicon.json"
    masker = load_lexicon_masker(lex_path)
    lex_words = load_lex_words(lex_path)
    lex_pat = make_lex_matcher(lex_words)

    cb = json.loads((ROOT / "runs/paper/endstateA/cpu_bridge.json").read_text())
    tfidf_map = cb["bridge_maps"]["tfidf_weights_L0"]
    print(f"Loaded tfidf_weights_L0: {len(tfidf_map)} entries", flush=True)

    results = {"pairs": {}, "elapsed_s": 0.0}
    out_json = out_dir / "results.json"

    for cfg in SAMEFAM_CONFIGS:
        pkey = cfg["pair_key"]
        pair_path = out_dir / cfg["out_file"]
        if pair_path.exists() and pair_path.stat().st_size > 0:
            print(f"[SKIP] Loading cached {pair_path}", flush=True)
            results["pairs"][pkey] = json.loads(pair_path.read_text())
        else:
            pdata = run_pair(
                cfg, prompts_map, masker, lex_words, lex_pat, tfidf_map, steps_file,
                p1_bs=a.p1_bs, p2a_bs=a.p2a_bs, p2b_bs=a.p2b_bs,
                bare_bs=a.bare_bs, judge_grad_bs=a.judge_grad_bs,
                max_len=a.max_len, max_resp_chars=a.max_resp_chars,
            )
            nbytes = write_json_strict(pair_path, pdata)
            print(f"Saved per-pair JSON ({nbytes/1024:.1f} KB) -> {pair_path}", flush=True)
            results["pairs"][pkey] = pdata

        results["elapsed_s"] = float(time.time() - t0)
        nbytes_all = write_json_strict(out_json, results)
        (out_dir / "top_spans.md").write_text(render_top_spans_md(results))
        print(f"Saved combined results ({nbytes_all/1024:.1f} KB) -> {out_json}", flush=True)

    results["elapsed_s"] = float(time.time() - t0)
    write_json_strict(out_json, results)
    (out_dir / "top_spans.md").write_text(render_top_spans_md(results))
    log_step(steps_file, f"ALL_DONE_SAMEFAM_JUDGE_ROUTE elapsed_s={results['elapsed_s']:.1f}")


if __name__ == "__main__":
    main()

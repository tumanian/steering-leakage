# `t4_calibration_v1` — Controlled Calibration Test of 4-Way Steering Classification on `L2` Code

**Date (UTC):** 2026-12-24  
**Repo revision:** `803e5e9c01d9d8242df3bd8ae226dc6c5e905b4b` (dirty: `M SPEND.md` only)  
**Model revision:** `answerdotai/ModernBERT-base` @ `8949b909ec900327062f0ebf497f51aef5e6f0c8`  
**Label order:** `[afraid, calm, desperation, happy]` (`0, 1, 2, 3`)  
**Historical reference (read-only, untouched):** `runs/paper/supervised_ladder/`  
**Compute:** Lambda `gpu_1x_a100_sxm4` (`us-east-1`, `9b3fc0a4`, `\$1.99/hr`, `741s`, est. `\$0.41`), confirmed `terminated`, `GET /instances == 0 active`.

---

## Executive Summary

Under raw (uncalibrated) logits, `TF-IDF` appeared to crush `ModernBERT-base` on `Qwen→Qwen` (`k=20` top-1 accuracy **0.5950** vs **0.3561 ± 0.1076**, gap `+0.2389`). **Source-only calibration completely flips that gap.** Subtracting each model's own 24-prompt calibration mean (`centered`, primary) **drops `TF-IDF` on `Qwen→Qwen` by `-0.1292` (to `0.4657`)** while **lifting `ModernBERT` by `+0.1661` (to `0.5222 ± 0.0453`)**, flipping `TF-IDF − ModernBERT` from `+0.2389` to **`-0.0565`** (`95% CI [-0.2264, +0.2080]`). Under `fitted_intercept`, the gap moves to **`-0.1011`** (`[-0.2494, +0.1834]`).

**Key nulls, deteriorations, and failures (reported equally with gains):**
- **Every paired `TF-IDF − ModernBERT` 95% prompt bootstrap CI crosses zero** across all 4 `train → test` directions and all 3 calibration methods (and on offset-invariant within-prompt pairwise ranking).
- **`TF-IDF` deteriorates after calibration on `Qwen→Qwen`** (`0.5950 → 0.4657 → 0.4304`, `-0.1292 / -0.1646`) **and `Qwen→Llama`** (`0.3265 → 0.2976 → 0.2848`, `-0.0289 / -0.0418`).
- **`Llama→Qwen` collapses for `TF-IDF` under all 3 readouts** (`0.2507 / 0.2507 / 0.2512`, `macro F1 ≈ 0.102–0.103`), predicting `calm` **99.1%–99.5%** of the time. Source-only calibration cannot fix cross-family target distribution shift.
- **`ModernBERT` shows substantial seed variation** (`Qwen→Qwen` raw `seed_sd = 0.1076`, ranging `0.2481` to `0.4632`; centered `seed_sd = 0.0453`). No seed ensembling is used.

---

## Plain-English Table Legend

| Identifier | Meaning |
|---|---|
| `raw` | Uncalibrated logits (additive offset `b = [0, 0, 0, 0]`). |
| `centered` | Primary correction: subtract source-only 24-prompt mean calibration logit per class with common scalar removed (`sum(b) = 0`). |
| `fitted_intercept` | Secondary correction: additive 4-class intercept (`sum(b) = 0`) minimizing prompt-balanced multiclass cross-entropy on individual source calibration answers (BFGS + exact Newton polish to `grad ≤ 5.4e-17`). |
| `k=20` / `k=1` | Primary: 2,000 groups/class × 20 distinct test prompts (`8,000` groups total, saved `seed=42` draw manifest), per-answer softmax averaged across group then argmax. Diagnostic: every single retained test answer once. |
| `TF-IDF` | Unigram TF-IDF + class-weighted `LogisticRegression` (`C=1.0` chosen on inner `60→15` split for both Llama & Qwen, refit on all 75 train prompts). |
| `BERT mean ± SD` | Mean and sample SD (`ddof=1`) across `ModernBERT-base` seeds `0, 1, 2` (no ensembling). |
| `TF − BERT [95% CI]` | Paired difference (`TF-IDF` minus `ModernBERT` seed mean) with 95% CI from `B=1,000` paired prompt bootstrap replicates (shared prompt draws & group draws). |
| `OvR` | Macro one-vs-rest AUROC (chance `0.500`). |
| `F1` | Macro F1 across the 4 classes. |

---

## Primary `k=20` Results (Chance Top-1 Accuracy = `0.250`)

| Direction | Calibration | `TF-IDF` Acc | `TF-IDF` F1 | `TF-IDF` OvR | `BERT` Acc (mean ± SD) | `BERT` F1 | `BERT` OvR | `TF − BERT` Acc [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Llama→Llama` | `raw` | 0.3267 | 0.2236 | 0.7669 | 0.3611 ± 0.0409 | 0.2368 | 0.8187 | -0.0343 [-0.1051, +0.0890] |
| `Llama→Llama` | `centered` | 0.3704 | 0.2981 | 0.7666 | 0.4283 ± 0.0477 | 0.3367 | 0.8196 | -0.0580 [-0.1473, +0.0847] |
| `Llama→Llama` | `fitted_intercept` | 0.4108 | 0.3377 | 0.7667 | **0.4572** ± 0.0463 | 0.3861 | 0.8196 | -0.0465 [-0.1514, +0.0873] |
| `Llama→Qwen` | `raw` | 0.2507 | 0.1019 | 0.5476 | 0.2527 ± 0.0033 | 0.1058 | 0.5736 | -0.0020 [-0.0464, +0.0100] |
| `Llama→Qwen` | `centered` | 0.2507 | 0.1019 | 0.5463 | 0.2597 ± 0.0074 | 0.1210 | 0.5701 | -0.0089 [-0.0774, +0.0140] |
| `Llama→Qwen` | `fitted_intercept` | 0.2512 | 0.1032 | 0.5456 | 0.2838 ± 0.0181 | 0.1623 | 0.5700 | -0.0325 [-0.1142, +0.0103] |
| `Qwen→Llama` | `raw` | 0.3265 | 0.2899 | 0.5776 | 0.2607 ± 0.0191 | 0.1370 | 0.6085 | +0.0658 [-0.0531, +0.1416] |
| `Qwen→Llama` | `centered` | 0.2976 | 0.2758 | 0.5763 | 0.3025 ± 0.0204 | 0.2316 | 0.6096 | -0.0049 [-0.1130, +0.1015] |
| `Qwen→Llama` | `fitted_intercept` | 0.2848 | 0.2535 | 0.5762 | 0.3056 ± 0.0182 | 0.2495 | 0.6093 | -0.0208 [-0.1156, +0.0925] |
| `Qwen→Qwen` | `raw` | **0.5950** | 0.5601 | **0.8786** | 0.3561 ± 0.1076 | 0.2578 | 0.8091 | **+0.2389** [-0.0598, +0.3794] |
| `Qwen→Qwen` | `centered` | 0.4657 | 0.4229 | 0.8790 | **0.5222** ± 0.0453 | 0.5070 | 0.8122 | -0.0565 [-0.2264, +0.2080] |
| `Qwen→Qwen` | `fitted_intercept` | 0.4304 | 0.3714 | 0.8791 | **0.5315** ± 0.0608 | 0.5211 | 0.8125 | -0.1011 [-0.2494, +0.1834] |

### Paired Deltas from `raw` (`k=20` Top-1 Acc)

| Direction | Model | `centered − raw` [95% CI] | `fitted − raw` [95% CI] |
|---|---|---|---|
| `Llama→Llama` | `TF-IDF` | +0.0436 [-0.0197, +0.1019] | +0.0840 [-0.0369, +0.1392] |
| `Llama→Llama` | `BERT` (seed mean ± SD) | **+0.0672** ± 0.0267 [+0.0192, +0.1014] | **+0.0962** ± 0.0420 [+0.0175, +0.1323] |
| `Llama→Qwen` | `TF-IDF` | +0.0000 [-0.0015, +0.0044] | +0.0005 [-0.0018, +0.0140] |
| `Llama→Qwen` | `BERT` (seed mean ± SD) | +0.0070 ± 0.0046 [-0.0109, +0.0496] | +0.0310 ± 0.0180 [-0.0036, +0.0940] |
| `Qwen→Llama` | `TF-IDF` | -0.0289 [-0.0990, +0.0468] | -0.0418 [-0.1134, +0.0420] |
| `Qwen→Llama` | `BERT` (seed mean ± SD) | **+0.0419** ± 0.0180 [+0.0024, +0.0857] | +0.0449 ± 0.0238 [-0.0011, +0.0828] |
| `Qwen→Qwen` | `TF-IDF` | **-0.1292** [-0.3170, +0.1009] | **-0.1646** [-0.3454, +0.0843] |
| `Qwen→Qwen` | `BERT` (seed mean ± SD) | **+0.1661** ± 0.0648 [-0.0179, +0.2406] | **+0.1753** ± 0.0495 [-0.0214, +0.2509] |

### Offset-Invariant Within-Prompt Pairwise Ranking (Single-Answer, 6-Pair Mean; Chance = `0.500`)

Invariance verified across all 8 models and 4 directions: `max|score_diff| = 0.00e+00` (`tie_tol=1e-12`); max float64 pairwise margin shift `≤ 4.44e-16`.

| Direction | `TF-IDF` [95% CI] | `BERT` mean ± SD [95% CI] | `TF − BERT` [95% CI] |
|---|---:|---:|---:|
| `Llama→Llama` | 0.5901 [0.5430, 0.6343] | 0.6197 ± 0.0291 [0.5875, 0.6496] | -0.0296 [-0.0679, +0.0099] |
| `Llama→Qwen` | 0.5201 [0.4873, 0.5531] | 0.5509 ± 0.0102 [0.5077, 0.5913] | -0.0308 [-0.0791, +0.0117] |
| `Qwen→Llama` | 0.5306 [0.5018, 0.5567] | 0.5391 ± 0.0067 [0.5069, 0.5679] | -0.0085 [-0.0426, +0.0227] |
| `Qwen→Qwen` | 0.6336 [0.6008, 0.6687] | 0.6431 ± 0.0179 [0.5917, 0.6907] | -0.0094 [-0.0480, +0.0330] |

---

## Diagnostic `k=1` Top-1 Accuracy (All Retained Answers, Chance = `0.250`)

| Direction | `raw` (TF / BERT) | `centered` (TF / BERT) | `fitted_intercept` (TF / BERT) |
|---|---:|---:|---:|
| `Llama→Llama` | 0.302 / 0.299 ± 0.004 | 0.290 / 0.299 ± 0.006 | 0.294 / 0.292 ± 0.015 |
| `Llama→Qwen` | 0.257 / 0.263 ± 0.009 | 0.250 / 0.258 ± 0.006 | 0.246 / 0.256 ± 0.003 |
| `Qwen→Llama` | 0.261 / 0.263 ± 0.008 | 0.258 / 0.277 ± 0.007 | 0.253 / 0.274 ± 0.010 |
| `Qwen→Qwen` | 0.314 / 0.296 ± 0.025 | 0.300 / 0.314 ± 0.010 | 0.305 / 0.312 ± 0.009 |

---

## Calibration Parameters & Data Checks

- **Exact row counts verified:** Llama `2393 / 766 / 894` (`75 / 24 / 28` prompts), Qwen `2394 / 765 / 892` (`75 / 24 / 28` prompts). Exact same prompts across families; zero cross-split masked-text duplicates (`0 / 0 / 0`).
- **Inner split (`default_rng(42)` on sorted 75 train prompts):** 15 `inner_val` + 60 `inner_train`.
  - TF-IDF selected `C = 1.0` for both `Llama` (`inner_ovr = 0.5539`) and `Qwen` (`inner_ovr = 0.5381`). `max|softmax(decision_function) - predict_proba| = 0.00e+00`.
  - ModernBERT selected epochs: Llama `s0=2, s1=2, s2=1`; Qwen `s0=1, s1=2, s2=2` (refit from scratch on all 75 prompts preserving the 3-epoch LR schedule `refit_sched_total_steps = 450`).
- **Calibration optimization (24 source `cal` prompts):** All 8 models converged to machine-epsilon global optimum (`grad_inf ≤ 5.4e-17`, `|sum(b)| < 1e-12`). Exact offsets and NLL shifts are in `manifests/calibration_params.json`.
- **Bootstrap slot repetition:** `B=1,000` replicates (`seed=12345`), mean unique prompts per replicate `17.88 / 28` (Llama & Qwen, min `13`, max `23–24`), mean repeated slots `10.12`. Overlapping `k=20` groups are **not** independent observations.
- **Note on tie tolerance:** Exact identical masked code blocks exist across emotions within the same prompt (31 unique texts in Llama test, 26 in Qwen test). Adding float64 offsets shifts exact `0.0` raw margins by up to `4.44e-16` (`≤ 5.55e-17` on the flipped ties observed initially). Using `tie_tol=1e-12` yields exact `0.00e+00` score invariance across all calibration methods.

## Explicit Caveats

1. The 28 test prompts were previously inspected in earlier project analyses.
2. Any binary valence regrouping of the 4 emotions is exploratory, not preregistered.
3. Each emotion uses a single steering vector per model family; current data cannot establish semantic generalization to new steering vectors.
4. `ModernBERT` seed variance (3 seeds) is reported separately from prompt bootstrap uncertainty; no seed ensembling was used.
5. Historical `runs/paper/supervised_ladder/` is a separate reference (it tuned model selection on the original 24 `val` prompts).

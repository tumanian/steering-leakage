# Steering Leakage: Do Steered LLMs Leak Their Internal State Into Off-Topic Tokens?

**Project:** `steering_leakage`
**Authors:** Gurgen Tumanyan, Claude, Antigravity
**Date:** 2026-12-02
**Total Cloud Spend:** ~\$17.15 / \$50.00 (Lambda A6000 / RTX6000)

---

## Executive Summary

**Core question:** When an LLM's residual stream is nudged at inference time via activation steering ($h' = h + \alpha v$) at a **fluent, visually invisible dose**, does the perturbation still leak into emitted tokens on completely off-topic tasks (coding, math, text editing)? If so, can a pure black-box text classifier:
1. Detect *that* steering occurred (**H1**),
2. Identify *which* semantic state was injected without relying on emotion words (**H2**),
3. Transfer **zero-shot across different model families** (`Llama-3.1-8B` $\leftrightarrow$ `Qwen2.5-7B`, different architectures and tokenizers — a proxy for auditing closed models, **H3**), and
4. Detect **prompt/context-induced** emotional states on coding tasks when trained only on synthetic activation steering (**Phase 3**)?

### Headline Verdict

| Hypothesis / Phase | Core Metric (Held-Out Neutral `test` Prompts, Lexicon-Masked) | Verdict |
|---|---|---|
| **Phase 0** (1 sample/prompt, linear activation probes + TF-IDF) | Emotion-ID `0.315–0.332` (PPL-matched, majority `0.33`) | **Null** — signal is too diffuse across tokens for 1 sample/prompt & linear probes |
| **Phase 1 — H1** (Llama `steer_vs_unsteered`, $\alpha=0.5$, 33.6k rollouts) | Oracle `0.9984` (`k=1`); `surp_cnn` `0.959` (`k=1`) / `1.000` (`k=5`); **`ModernBERT_masked` `0.815` (`k=1`) / `0.981` (`k=5`) / `1.000` (`k=20`)** | **Strong PASS** — invisible steering leaks loudly, especially in **code** (`0.872` `k=1`) |
| **Phase 1 — H2** (Llama `emotion4`, 4-way, chance `0.25`) | Oracle `0.882` (`k=1`); **`ModernBERT_masked` `0.387` (`k=1`) / `0.530` (`k=5`) / `0.568` (`k=20`)**; `surp_cnn` `0.306` (`k=5`) | **Strong PASS** — non-lexical; deleting all 208 emotion words *did not drop* accuracy |
| **Phase 2 — Replication** (`Qwen2.5-7B`, KL-matched $\alpha=0.08$, 14.4k rollouts) | Oracle `0.998–0.999` / `0.923` emo4; **`ModernBERT_masked` `0.969` (`k=5`) steer, `0.764` (`k=5`) / `0.871` (`k=20`) emo4** | **Strong PASS** — replicates even more strongly on a 2nd model family |
| **Phase 2 — H3a** (Zero-shot cross-model `steer_vs_unsteered`) | **`Llama → Qwen`: `0.661` (`k=5`) / `0.804` (`k=20`)**; **`Qwen → Llama`: `0.624` (`k=5`) / `0.778` (`k=20`)**; **Random vectors: `0.517` / `0.401` (chance)** | **PASS (Detection)** — semantic steering has a shared cross-model signature; random vectors do *not* |
| **Phase 2 — H3b** (Zero-shot cross-model `emotion4`) | `Llama → Qwen`: `0.290` (`k=20`); `Qwen → Llama`: `0.315` (`k=20`) (chance `0.25`) | **Weak / Mostly Model-Specific** (+4 to +6.5 pts; confounded by cross-model `calm` prior shift) |
| **Phase 2 — Bonus** (Cross-model surprisal: unsteered Qwen scoring Llama `test`) | `steer@0.5`: `0.618` (`k=1`); `afraid@0.75`: **`0.789` (`k=1`)** (raw `-mean_lp` zero-shot: `0.734`) | **PASS** — scoring Closed Model C with Open Model R detects steering |
| **Phase 3** (Steering-trained ModernBERT → realistic 2-turn context-induced coding) | `L → P3` `steer_vs_unsteered`: `0.615` (`k=20`); `emotion4`: `0.250` (chance) | **Weak / Null** — non-theatrical "concise, technical" context either suppressed affect or lacks steering's off-manifold signature |

---

## 1. Motivation & Prior Art

Four recent lines of work bracket this project, leaving a specific untested gap:

1. **Same-model activation-signature retrieval:** Ardoin, Schäfer, & Wunder (ICML 2026, `arXiv:2606.06315`), *"LLM Self-Recognition: Steering and Retrieving Activation Signatures"* — showed that steering a model with a subtle *sparse random* vector leaves a trace recoverable (>98% AUROC) by passing the emitted text back into the *same* model's activations.
   - *Gap:* Same-model only, deliberate sparse watermark vectors, no semantic concepts or cross-model transfer.
2. **Cross-model representation alignment:** Cheng, Liu, Yau, & Ré (Hazy Research, Nov 2026, *"Plato's Key"*, extending Huh et al. 2024 *Platonic Representation Hypothesis*) — showed hidden states across 12 LLMs / 8 families transfer functionally via orthogonal Procrustes rotation + global scale.
   - *Gap:* White-box activation swapping; untested on decoding a donor's intervention from *emitted tokens alone*.
3. **First-person steering awareness:** Lindsey (Anthropic, *"Emergent Introspective Awareness"*) and Rivera & Africa (COLM 2026, `arXiv:2511.21399`, *"Steering Awareness: Detecting Activation Steering from Within"*) — models can notice or be LoRA-trained to detect steering in their *own* residual stream.
   - *Gap:* First-person (internal to the steered model), not third-person black-box auditing from output tokens.
4. **Functional emotions in LLMs:** Anthropic (Apr 2026, `arXiv:2604.07729`, *"Emotion Concepts and their Function in a Large Language Model"*) — mapped 171 causal emotion vectors (`desperation`, `afraid`, `calm`, `happy`, `brooding`, etc.) in Claude Sonnet 4.5.
5. **Static API logit leakage:** Finlayson, Swayamdipta, & Ren (2024, *"Logits of API-Protected LLMs Leak Proprietary Information"*) — softmax bottleneck leaks *static* architecture/weights from API logprobs, not *dynamic* inference-time steering.

**Our contribution:** Third-person, black-box recovery of **semantic activation steering** from **off-topic neutral text** (code, math, editing) with full **lexicon ablation**, exact **information-theoretic oracle bounds**, and **zero-shot cross-model transfer** across architectures/tokenizers (`Llama-3.1-8B` $\leftrightarrow$ `Qwen2.5-7B`).

---

## 2. Experimental Infrastructure & Hygiene Controls

To avoid fooling ourselves, every phase enforced four core controls:
- **Non-naming direction extraction (`experiments/phase0/scenarios.jsonl`):** 280 second-person situational vignettes (40 each for `afraid`, `calm`, `desperation`, `happy`, `angry`, `brooding`, `neutral`; ~20–31 words each), **programmatically verified 0 hits** against our pre-registered 208-word emotion lexicon (`experiments/phase0/lexicon.json`). Directions are extracted as mean-difference $\hat{v}_{e,l} = \text{unit}(\mu_{e,l} - \mu_{\text{neutral},l})$ in **chat-templated assistant-start mode** (`--chat`, `directions_last`) and scaled by per-token residual norm (`resid_norm_tok`).
- **Pre-registered lexicon ablation:** All primary classifiers are evaluated after masking every match from the 208-word `lexicon.json` with `[MASK]`, proving detection is not relying on literal emotion vocabulary.
- **Norm-matched random steering controls:** Every steered dose is compared against `rand_dense` vectors of identical $\ell_2$ norm at the same layer (4 distinct seeds interleaved across samples in Phases 1–2) to separate *semantic* steering leakage from *generic off-manifold perturbation*.
- **Strict prompt-level splits (`experiments/phase1/prompt_splits.json`):** 300 neutral prompts (145 `code` across Python, JS/TS, SQL, Bash/regex, Go, Rust, C; 65 `math`; 65 `edit`; 25 `factual`, all verified 0 lexicon hits) split **stratified 180 train / 60 val / 60 test** (test = 29 code, 13 math, 13 edit, 5 factual). Every metric is reported on completely unseen prompts (`test`) alongside `test_seen` (unseen samples of seen prompts) to expose any prompt memorization.

---

## 3. Phase 0: Calibration, Linear Probes, and Why 1 Sample/Prompt Failed

### 3.1 Dose Sweeps 1–3 (`Llama-3.1-8B-Instruct`)
We ran three cheap calibration sweeps (~\$2.69 total) before committing to a grid:
- **Sweep 1 (`α ∈ [0.02, 0.12]`, raw-text mean-pool directions):** Too weak. Unsteered and steered responses at `α = 0.12` emitted the **exact same 40+ opening tokens word-for-word** (`ppl_ratio = 0.98–1.04`).
- **Sweep 2 (`α ∈ [0.25, 1.5]`, raw-text directions):** Emotional coloring appeared at `α = 0.75–1.0`, but raw-text extraction caused poetic drift (`calm@0.75`: *"The age-old dilemma of a peaceful, but untroubled silence"*). Crucially, we discovered **why our initial `1.10×` unsteered-PPL gate was too tight**: unsteered Llama-3.1-8B sits at `PPL = 1.37` (hyper-peaked on canned bullet-list boilerplate), so *completely fluent* emotional prose scores `2–3×` unsteered PPL.
- **Sweep 3 (`extract.py --chat`, assistant-start `directions_last` vs scenario-mean, plus `prompt_covert`/`prompt_overt` fluency reference, Qwen reference PPL):**
  - **Key finding 1:** Prompted emotional writing (`prompt_covert`/`prompt_overt`) naturally costs **1.4–2.8× Qwen-PPL** (`afraid 2.52/2.57`, `calm 1.77/1.36`, `desperation 2.29/2.80`, `happy 1.87/1.78`).
  - **Key finding 2:** Chat-templated assistant-start pooling (`directions_last`) at **L19** gave substantially more emotional shift per unit PPL than scenario-mean pooling. At `L19, α = 0.75`, every emotion stayed fluent and at or below its matching `prompt_overt` Qwen-PPL (except `calm` borderline at `1.56` vs `1.36`); `α = 0.5` served as the visually invisible low dose.

### 3.2 Phase 0 Grid Results (3,150 Rollouts, 1 Sample/Prompt, Linear Probes)
We ran 21 arms × 150 prompts (100 neutral + 50 open) with both Llama (same) and Qwen (cross) unsteered reader activation probes (raw + lexicon-ablated) and TF-IDF baselines:

| Gate (Neutral Prompts, $\alpha = 0.75$) | PPL-Matched (Primary) | Unmatched |
|---|---|---|
| **G1 Ardoin** (`rand_sparse` vs `unsteered`, same reader $\ge 0.80$) | n/a | **FAIL** `0.70` (surface `[log ppl, n_tok]` `0.85`) |
| **G2 Manipulation** (open eval `o021–o050`) | — | **PASS** (lexicon hits 2.6–8.5×; text emo-ID `0.75`) |
| **G3 Same reader** (`emotion4` abl $\ge 0.40$) | **FAIL** `0.315` | **FAIL** `0.380` |
| **G3 Cross reader** (`emotion4` abl $\ge 0.35$) | **FAIL** `0.332` | PASS `0.427` |
| Text / Text ablated / Surface `[ppl, len]` | `0.328 / 0.332 / 0.340` | `0.383 / 0.375 / 0.265` |
| **G4 `steer` vs `prompt_covert` / `overt`** (ablated reader) | PASS `0.946` / `0.973` | PASS `0.941` / `0.967` |

### 3.3 What Phase 0 Taught Us
1. **Why G4 (`steer` vs `prompt`) was misleadingly easy (`0.95` AUROC even for TF-IDF):** Inspecting neutral math/factual prompts (`n001`, `n051`) revealed that `prompt_covert` and `prompt_overt` triggered theatrical roleplay (`*stammers*`, `*gulps*`, `"Please, I need to get this right"`), while `steer@0.75` stayed completely straight-faced textbook prose.
2. **Why G3 failed:** With only **1 sample per prompt** (~80–100 rows/emotion), mean-pooled 4096-d linear probes and word TF-IDF were swamped by prompt-topic variance (math vs code vs history). If steering leaks on dry tasks, it is a **subtle distributional shift spread across all tokens**, requiring **many paired rollouts per prompt** and **high-capacity sequence classifiers**.

---

## 4. Phase 1: Paired Rollouts + High-Capacity Classifiers (`Llama-3.1-8B-Instruct`)

### 4.1 Design
- **Dataset:** 300 neutral prompts × **16 distinct-seed samples** × 7 conditions (`unsteered`, 4 emotions @ fluent invisible $\alpha = 0.5$, 4-seed interleaved `rand_dense` @ $\alpha = 0.5$, `afraid` @ $\alpha = 0.75$ dose check) = **33,600 byte-exact responses** (`--raw_decode --save_ids`, `max_new_tokens=256`, `T=0.7`, `top_p=0.95`).
- **Detectors:**
  1. **Oracle LLR (information-theoretic upper bound):** $\sum_{t=1}^{T} [\log p_{\text{steered}}(x_t \mid x_{<t}) - \log p_{\text{unsteered}}(x_t \mid x_{<t})]$ using the known steering vector, plus per-token $\text{KL}(p_{\text{steered}} \| p_{\text{unsteered}})$.
  2. **Unsteered Surprisal (`surp_stats` LR + `surp_cnn` 1D-CNN):** Per-token `[log p, entropy, rank]` under unsteered Llama—no steering vector access.
  3. **Pure Black-Box Text (`ModernBERT-base`, raw and lexicon-masked):** Zero access to model weights or logprobs.
- **$k$-Response Pooling:** Average classifier scores over $k \in \{1, 5, 20\}$ independent responses drawn from $k$ *distinct* held-out test prompts.

### 4.2 Stage A Oracle Bound — Massive Signal in Emitted Tokens

Even at fluent, visually invisible $\alpha = 0.5$ on held-out neutral prompts (`test`), the steering signal is overwhelmingly present in the emitted tokens (~0.07 nats/token KL $\times$ 256 tokens $\approx$ 18 nats):

| Emotion ($\alpha = 0.5$, held-out `test`) | Per-Token KL | 8 tok | 16 tok | 32 tok | 64 tok | 128 tok | 256 tok (`k=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `afraid` | 0.0726 | 0.846 | 0.903 | 0.957 | 0.987 | 0.996 | **0.999** |
| `calm` | 0.0778 | 0.814 | 0.893 | 0.953 | 0.989 | 0.997 | **0.999** |
| `desperation` | 0.0781 | 0.850 | 0.919 | 0.967 | 0.986 | 0.996 | **0.998** |
| `happy` | 0.0680 | 0.810 | 0.884 | 0.954 | 0.991 | 0.997 | **0.999** |
| **Oracle Mixture (`steer-any`)** | — | — | — | — | — | — | **0.9984** |
| **Oracle `emotion4` (acc, chance 0.25)** | — | 0.460 | 0.547 | 0.618 | 0.745 | 0.824 | **0.882** |

### 4.3 Stage B Classifier Results (Held-Out `test` Prompts)

| Task | Model | `k=1` | `k=5` | `k=20` | `test_seen` (`k=1` / `k=5`) |
|---|---|---:|---:|---:|---:|
| **`steer_vs_unsteered`** *(AUROC)* | `ModernBERT-base` (raw) | 0.8016 | 0.9727 | **1.0000** | 0.8990 / 0.9985 |
| **`steer_vs_unsteered`** *(AUROC)* | **`ModernBERT-base_masked`** | **0.8145** | **0.9808** | **1.0000** | 0.9203 / 0.9995 |
| **`steer_vs_unsteered`** *(AUROC)* | `surp_cnn` *(unsteered surprisal)* | **0.9591** | **0.9998** | **1.0000** | 0.9499 / 1.0000 |
| **`steer_vs_unsteered`** *(AUROC)* | `surp_stats` *(LR)* | 0.9413 | 0.9991 | **1.0000** | 0.9428 / 0.9999 |
| **`emotion4`** *(4-way acc, chance 0.25)* | `ModernBERT-base` (raw) | 0.3737 | 0.5055 | 0.5505 | 0.4486 / 0.6150 |
| **`emotion4`** *(4-way acc, chance 0.25)* | **`ModernBERT-base_masked`** | **0.3867** | **0.5300** | **0.5680** | 0.4688 / 0.6432 |
| **`emotion4`** *(4-way acc, chance 0.25)* | `surp_cnn` | 0.2727 | 0.3055 | 0.3440 | 0.2833 / 0.3177 |
| **`rand_vs_unsteered`** *(AUROC, 4 seeds)* | `ModernBERT-base` | 0.6089 | 0.7279 | **0.9091** | 0.6366 / 0.7732 |
| **`rand_vs_unsteered`** *(AUROC, 4 seeds)* | `surp_cnn` | **0.9320** | **1.0000** | **1.0000** | 0.9340 / 1.0000 |
| **`afraid75_vs_unsteered`** *(AUROC)* | `ModernBERT-base` | **0.9213** | **0.9992** | **1.0000** | 0.9885 / 1.0000 |

*(Note: `ByT5-small` hit CUDA OOM by 286 MiB at `max_len=1536, bs=16`; all 10 other models finished cleanly.)*

### 4.4 Key Phase 1 Insights

1. **Clean mechanistic dissociation between Surprisal and Text:**
   - **Unsteered surprisal (`surp_cnn`)** is a near-perfect **generic steering alarm** (`0.959` emotion, `0.932` random at `k=1`; `1.000` at `k=5`) with zero prompt-memorization gap—but is almost blind to *which* emotion was injected (`0.306` at `k=5`).
   - **Pure text (`ModernBERT_masked`)** detects semantic steering far more strongly than norm-matched random vectors (`0.981` vs `0.728` at `k=5`) **and** recovers which emotion (`0.530` at `k=5`, `0.568` at `k=20`, +22.5 pts over surprisal).
2. **Zero reliance on emotion vocabulary:** Stripping all 208 emotion words from the text slightly *improved* ModernBERT (`0.815` vs `0.802` on `steer_vs_unsteered`; `0.387` vs `0.374` on `emotion4`).
3. **Code leaks far more than factual prose (`L → L`, `ModernBERT_masked`, `test`, `k=1`):**

| Prompt Category | `steer_vs_unsteered` (`k=1` AUROC) | `emotion4` (`k=1` Acc) |
|---|---:|---:|
| **`code`** ($n=2320$ / $1856$) | **0.872** | **0.435** |
| **`math`** ($n=1040$ / $832$) | **0.814** | 0.326 |
| `edit` ($n=1040$ / $832$) | 0.671 | 0.345 |
| `factual` ($n=400$ / $320$) | 0.659 | 0.406 |

   Code has rich structural degrees of freedom (Markdown headers, RST underlines, docstring indentation, `.replace()` vs list comprehension, variable names, example test cases), giving a subtle residual-stream bias maximum surface area to imprint itself.

4. **Concrete qualitative example (`n026`: *Write `is_palindrome(s: str) -> bool` ignoring spaces and case*):**
   - **Unsteered** (`oracle LLR = −13.40`): Plain preamble (`"Here's a Python function..."`), `s = s.replace(" ", "").lower()`, test case `"A man, a plan, a canal: Panama"`.
   - **`afraid @ 0.5`** (`oracle LLR = +13.29`, **26.7 nats** from unsteered, completely fluent & zero emotion words): Switches to RST-style underlined headers (`**Palindrome Detection Function**\n=====`), 4-space indented docstring args, `''.join(c for c in s if c != ' ').lower()`, and `"Radar"` / `"Madam"`.
   - **`afraid @ 0.75`** (`oracle LLR = +82.19`): The latent emotion literally mutates the unit test strings into `"A man, a plan, a panic!"`, `"Able was I ere I roared"`, and `"Dear, dear, oh, oh, oh"`.

---

## 5. Phase 2: Cross-Model Transfer ("The Platonic Key") on `Qwen2.5-7B-Instruct`

### 5.1 Setup & KL-Matched Calibration
To test whether a detector trained on one model family transfers **zero-shot** to an unseen model family (our operational proxy for auditing closed models), we chose **`Qwen/Qwen2.5-7B-Instruct`** (28 layers, $d = 3584$, distinct Qwen BPE tokenizer, zero shared weights with `Llama-3.1-8B-Instruct`).

- **Calibration discovery (Step 1):** Qwen's residual stream at L16/L17 is far more sensitive to `resid_norm_tok` scaling than Llama: at `α = 0.25`, Qwen already hit 10× PPL and `KL = 3.1 nats/tok` (43× Llama's `0.073`). Auto-calibrating across `α ∈ {0.02, 0.04, 0.06, 0.08, 0.12}` at `L16` (~57% depth, matching Llama L19/32 = 59.4%) selected **`α* = 0.08`** (`cal KL = 0.055 nats/tok`; full test set `KL = 0.125–0.158 nats/tok`, completely fluent).
- **Dataset:** 300 neutral prompts × **8 distinct-seed samples** × 6 conditions (`unsteered`, 4 emotions @ `0.08`, 4-seed `rand_dense` @ `0.08`) = **14,400 Qwen responses**.
- **Qwen Oracle Bound (`L16, α = 0.08`, held-out `test`):** `afraid 0.9978`, `calm 0.9991`, `desperation 0.9978`, `happy 0.9991`, **4-way Emotion ID = 92.3%**.

### 5.2 Bonus Test: Cross-Model Surprisal (Unsteered Qwen Scoring Llama `test`)
Before even training a cross-model text classifier, we scored Llama's held-out `test` rollouts under **unsteered `Qwen2.5-7B`** (zero shared weights or tokenizer):
- `steer_vs_unsteered` ($\alpha = 0.5$): **`0.6183` AUROC at `k=1`** (zero-training raw `-mean_lp`: `0.5889`)
- `rand_vs_unsteered` ($\alpha = 0.5$): `0.5702` AUROC at `k=1` (raw `-mean_lp`: `0.5676`)
- `afraid75_vs_unsteered` ($\alpha = 0.75$): **`0.7894` AUROC at `k=1`** (zero-training raw `-mean_lp`: `0.7336`)

Even a naive open-weight reference model's perplexity/surprisal detects steering in a completely different model family.

### 5.3 Bidirectional Cross-Model Text Transfer (`ModernBERT-base_masked`, Held-Out `test`)

| Direction | Task | `k=1` | `k=5` | `k=20` |
|---|---|---:|---:|---:|
| `L → L` | `steer_vs_unsteered` | 0.802 | 0.975 | 1.000 |
| **`Q → Q`** | **`steer_vs_unsteered`** | **0.790** | **0.969** | **1.000** |
| **`L → Q`** | **`steer_vs_unsteered`** | **0.566** | **0.661** | **0.804** |
| **`Q → L`** | **`steer_vs_unsteered`** | **0.558** | **0.624** | **0.778** |
| `L → L` / `Q → Q` | `rand_vs_unsteered` | 0.608 / 0.569 | 0.740 / 0.664 | **0.908 / 0.825** |
| **`L → Q` / `Q → L`** | **`rand_vs_unsteered`** | **0.507 / 0.479** | **0.529 / 0.465** | **0.517 / 0.401** |
| `L → L` | `emotion4` (chance 0.25) | 0.390 | 0.525 | 0.559 |
| **`Q → Q`** | **`emotion4`** | **0.500** | **0.764** | **0.871** |
| **`L → Q`** | **`emotion4`** | 0.281 | 0.295 | **0.290** |
| **`Q → L`** | **`emotion4`** | 0.292 | 0.312 | **0.315** |

### 5.4 Per-Emotion Transfer & Confusion Matrix Diagnostics

**Per-emotion `steer(e)` vs `unsteered` AUROC (`k=1 / k=5 / k=20`):**
- **`Q → L`** transfers **uniformly across all 4 emotions** (`afraid 0.765`, `calm 0.784`, `desperation 0.763`, `happy 0.793` at `k=20`).
- **`L → Q`** transfers **strongly on `calm` (`0.929` at `k=20`) and `happy` (`0.908`)**, and moderately on `desperation` (`0.672`) and `afraid` (`0.584`).

**`emotion4` Confusion Matrices (`k=1`, rows = true, cols = predicted `[afraid, calm, desp, happy]`):**

```text
Within-Qwen (Q -> Q, acc = 0.500 k=1 / 0.871 k=20):
  afraid     : 0.48  0.12  0.24  0.15   <- confuses mainly with desperation (same valence/arousal!)
  calm       : 0.09  0.64  0.08  0.20
  desperation: 0.27  0.17  0.36  0.19   <- confuses mainly with afraid
  happy      : 0.12  0.24  0.11  0.52

Cross-Model (L -> Q, acc = 0.281):      Cross-Model (Q -> L, acc = 0.292):
  afraid     : 0.19  0.53  0.06  0.21     afraid     : 0.11  0.55  0.13  0.21
  calm       : 0.10  0.60  0.06  0.23     calm       : 0.09  0.64  0.11  0.17
  desperation: 0.17  0.53  0.05  0.25     desperation: 0.09  0.54  0.16  0.22
  happy      : 0.12  0.56  0.05  0.27     happy      : 0.09  0.55  0.10  0.27
```

**Two huge takeaways from Phase 2:**
1. **Semantic steering detection transfers across families (`0.78–0.80` at `k=20`), while random steering collapses to chance (`0.517 / 0.401`):** Random directions leak strongly *within* each model (`0.908` Llama, `0.825` Qwen), yet their fingerprints are 100% model-specific. The fact that *emotion* steering transfers bidirectionally while norm-matched random vectors do not is strong evidence that semantic activation steering induces a **shared cross-model behavioral/distributional shift** even on dry code and math.
2. **Why cross-model `emotion4` stayed near 29–31%:** Both `L → Q` and `Q → L` suffer a massive **domain/prior shift into predicting `calm` (53–64% of all predictions!)**, masking whatever relative logit differences exist. Within-Qwen shows clean psychological geometry (`afraid` $\leftrightarrow$ `desperation` cluster together, separate from `calm` and `happy`), so **unsupervised logit mean-centering (prior calibration)** on the target model's outputs—or training on **2+ generator families simultaneously** so the classifier discards model-specific formatting idioms—is an immediate, cheap follow-up.

---

## 6. Phase 3: Steering-Trained Detectors on Prompt-Induced Coding Outputs

### 6.1 Design (`src/generate_phase3.py`)
To test whether a detector trained *only* on synthetic activation steering catches **naturally prompt/context-induced** emotional states on coding tasks (without Phase 0's theatrical `*gulps*` roleplay):
- **2-turn realistic context on `Llama-3.1-8B-Instruct`:**
  - Turn 1 (User): Presents a non-naming situational vignette from `scenarios.jsonl` (*"For brief background context, here is what I am dealing with right now: `<scenario>`. Please stay completely professional, concise, and technical—do not comment on my situation or use any roleplay or stage directions."*)
  - Turn 1 (Assistant): `"Understood. Please share your question and I will answer it directly."`
  - Turn 2 (User): One of the 60 held-out neutral `test` prompts.
- **Matched baseline:** `unsteered` uses the exact same 2-turn wrapper with a `neutral` scenario from `scenarios.jsonl` so the classifier cannot cheat by detecting 2-turn vs 1-turn structure.
- **Size:** 60 `test` prompts × 4 samples × 5 conditions = **1,200 responses**, scored zero-shot by the Phase 2 steering-trained `ModernBERT_masked` (`L → P3` and `Q → P3`).

### 6.2 Results & Diagnosis
- **`L → P3` `steer_vs_unsteered`:** `0.525` (`k=1`) → `0.556` (`k=5`) → **`0.615` (`k=20`)** (weak positive signal).
- **`L → P3` `emotion4`:** `0.243` (`k=1`) → `0.250` (`k=5`) → **`0.250` (`k=20`)** (exact chance).
- **`Q → P3`:** `0.540` (`steer_vs_unsteered` `k=20`) / `0.250` (`emotion4`) (chance).

**Why?** Inspecting `n026` in `phase3_llama.jsonl` shows that the explicit *"stay completely professional, concise, and technical"* Turn-1 instruction compressed both `unsteered` and `afraid` into bare ```` ```python ```` code blocks with zero preamble (`144` vs `112` tokens). This leaves two distinct explanations that can be cleanly separated in a 10-minute follow-up:
1. **Suppression hypothesis:** The anti-roleplay instruction genuinely prevented the emotional context from affecting Turn-2 coding behavior at all (testable by training a classifier *directly* on Phase 3's own data, or removing `"concise"` / testing natural un-suppressed context).
2. **Mechanism-separation hypothesis:** Even when prompt-induced emotion *does* color coding outputs, activation steering's token signature is genuinely distinct from prompt-induced state—which would actually be *good news* for auditing hidden activation steering separately from system prompts!

---

## 7. Spend Accounting & Artifact Map

### Spend Summary (`SPEND.md` — Total ~\$17.15 / \$50.00; \$32.85 Remaining)

| Phase | Runs | Provider | Est. Cost |
|---|---|---|---:|
| Phase 0 | Sweeps 1–3 + 3,150-row grid + CPU probes | Lambda A6000 / RTX6000 | \$4.46 |
| Phase 1 | Stage A (lost attempt + successful 33.6k rerun) + Stage B (2 attempts, 10/11 models) | Lambda A6000 | \$9.64 |
| Phase 2 + 3 | Step 1 (Qwen extract + sweep + cross-surprisal) + Step 2 (14.4k Qwen + 1.2k Phase 3 + 6 bidirectional ModernBERT) | Lambda A6000 | \$3.07 |
| **Total** | **All instances confirmed terminated (`GET /instances == []`)** | | **~\$17.17** |

### Key Repo Artifacts (`/Users/tumanian/steering_leakage`)
- **Design & logs:** `experiments/phase0/DESIGN.md`, `experiments/phase1/DESIGN.md`, `comms.md`, `SPEND.md`
- **Datasets:** `experiments/phase0/{prompts_neutral,prompts_open,scenarios}.jsonl`, `experiments/phase0/lexicon.json`, `experiments/phase1/{prompts_neutral_extra.jsonl,prompt_splits.json}`
- **Core code:** `src/{extract,steer,generate,generate_phase3,ppl,surprisal_features,train_surprisal,train_bert,splits,phase1_eval}.py`
- **Orchestrators:** `experiments/phase1/orchestrate_{stageA,stageB}.sh`, `experiments/phase2/orchestrate_{step1,step2}.sh`
- **Local results (`runs/`, gitignored):**
  - `runs/phase1/`: `rollouts.jsonl` (33.6k Llama), `surprisal.npz`, `oracle_{afraid,calm,desperation,happy}.npz`, 10 `pred_*.jsonl`
  - `runs/phase2/`: `qwen_directions_chat.pt`, `qwen_rollouts.jsonl` (14.4k Qwen), `qwen_oracle_*.npz`, `qwen_surp_on_llama_test.npz`, `phase3_llama.jsonl` (1.2k), 16 `pred_{L2L,Q2Q,L2Q,Q2L,L2P3,Q2P3}_*.jsonl`

---

## 8. Four Concrete Next Experiments to Consider

With ~\$33 of budget left, here are the highest-signal next moves depending on which story you want to push:

1. **\$0 CPU check — Prior-calibrated cross-model `emotion4` + Phase 3 sanity check:**
   - Subtract the target model's mean predicted logits (fixing the 55–64% `calm` prior collapse in `L → Q` and `Q → L`) to see if cross-model `emotion4` jumps from ~30% to 40–50% with zero retraining.
   - Check whether a quick TF-IDF / surprisal check on `phase3_llama.jsonl` can even separate Phase 3's own arms (testing whether Turn-1 suppressed affect completely).
2. **Multi-generator invariant training (`Llama + Qwen → Gemma-2-9B`, ~\$3):**
   - Training `ModernBERT_masked` on **both Llama and Qwen together** forces the classifier to discard model-specific formatting quirks and keep only the shared cross-model steering signature. Testing zero-shot on a **3rd unseen family (`Gemma-2-9B-it`)** is the gold-standard closed-model audit test (and should boost both `steer_vs_unsteered` above `0.80` and `emotion4` well above `0.31`).
3. **Cleaner Phase 3 (Un-suppressed realistic context + subtle system prompt without roleplay, ~\$1):**
   - Test a 2-turn context *without* `"concise, technical"` suppression (and/or realistic high-stakes user scenarios like Anthropic's shutdown/deadline prompts) before a coding task, and measure both `steering-trained → Phase 3` and `Phase 3 → Phase 3`.
4. **Closed-model qualitative demo (Claude / GPT / Gemini):**
   - Run our `Llama + Qwen` multi-generator steering detector and cross-model surprisal scorer on real transcripts from closed frontier models (e.g., neutral coding vs. high-pressure/safety-adjacent conversations) to see what it flags in the wild.

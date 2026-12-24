# Steering Leakage: Do Steered LLMs Leak Their Internal State Into Off-Topic Tokens?

**Project:** `steering_leakage`
**Authors:** Gurgen Tumanyan, Claude, Antigravity
**Date:** 2026-12-13
**Paper-Track Cloud Spend:** ~\$24.04 active (~\$24.04–\$26.64 incl. Stage 2d attempt-1 boot stall; see `SPEND.md` for separate parallel `Swarm S01` runs; all instances confirmed `terminated`)

---

## Executive Summary

**Supported Core Claim:** When an LLM's residual stream is nudged at inference time via semantic activation steering ($h' = h + \alpha v$) at fluent, low-KL doses, the perturbation leaves a non-lexical distributional signature in emitted tokens on completely off-topic tasks (coding, math, editing) that **transfers zero-shot across model families** (`Llama-3.1-8B-Instruct` $\leftrightarrow$ `Qwen2.5-7B-Instruct`, distinct architectures and tokenizers). Under lexicon-masked cross-model evaluation (`ModernBERT_masked`, deleting all 208 emotion words from `experiments/phase0/lexicon.json`):
- **Generic semantic steering detection (`steer_vs_unsteered`, `k=20`):** **`L → Q` `0.799 (0.689–0.890)`**, **`Q → L` `0.774 (0.691–0.849)`**, beating 20 coarse length/formatting features by **`+0.176–0.184` AUROC**, while norm-matched random vectors stay at chance (**`L → Q` `0.520`**, **`Q → L` `0.425`**).
- **Headline monitoring contrast (`desperation_vs_unsteered`, `k=20`):** **`Q → L` `0.762 (0.672–0.855)`** (`k=5` `0.622`; passes `PREREG.md`), **`L → Q` `0.665 (0.491–0.803)`** (`k=5` `0.555`; CI spans `0.50`). Strict `mask_count == 0` filtering preserves both (`0.793` / `0.638`, $\Delta < 0.03$), proving `[MASK]` frequency is not driving cross-family transfer.

**Explicit Scope Boundaries & Falsified Hypotheses (tested honestly in Stages 0, 1, 1.5, and 2d):**
1. **Low-FPR monitoring & post-hoc contrast:** Cross-model detection rate at 1% FPR is low (**`4.2–14.4%` at `k=20`**). The higher `0.861–0.879` (`Q → L`) / `0.726–0.730` (`L → Q`) `desperation` vs. `calm` score is a **post-hoc two-arm contrast**, not our headline baseline.
2. **No reliable transfer to natural pressure or corner-cutting:** Phase 3's `"concise, technical"` Turn-1 instruction suppressed affect to exact chance (`0.49–0.50` even on own-arms CV), and an un-suppressed 3-turn impossible-test stress bridge (Stage 1) produced **mixed/failing transfer** (`emo4_desp_rowcent` caught Llama pressure at `0.83–0.85` `k=5`, failed on Qwen at `0.48–0.54`, and failed pre-registered corner-cutting prediction).
3. **Standalone commented code retains signal (`L2`), but pure syntax collapses (`L3`) (Stage 1.5):** An onion-peel ablation (`L0_full` $\rightarrow$ `L4_pure_nostr`) shows that cross-family steering **does** survive inside standalone fenced code blocks with all chat prose removed (`L2_code_raw`: **`L → Q` `0.922 (0.742–0.985)`, `51.7%` TPR@1%FPR, `desp 0.902`**, beating `rand 0.708` and `SURF7 0.840`; **`Q → L` `0.765 (0.476–0.914)`**, beating `rand 0.355` and `SURF7 0.656`, though wide CI clips `0.50` and `desp 0.580`). However, our `L2 → L3` peel localizes that code-block signal specifically to **inline comments, docstrings, and block verbosity** rather than executable AST syntax: stripping comments, docstrings, and blank lines (`L3_pure_code`) collapses cross-model transfer (`L → Q` `0.669 = SURF7 0.667`, `Q → L` `0.261 = rand 0.271`), leaving it vulnerable to trivial comment stripping.
4. **KL-dose asymmetry & zero-shot LLM judge (Stages 0e, 2d):** Full-`test` KL auditing exposed a **`1.92×` KL dose mismatch** between Qwen (`0.1439` nats/tok) and Llama (`0.0751` nats/tok). Zero-shot `scale_1_9` LLM judges fail (`Mistral-7B` `0.407 / 0.506`, `Qwen2.5-14B` `0.235 / 0.528`); under a binary `Yes/No` distress query, Llama's signal stays sub-perceptual (`0.570`), while Qwen's `1.92×`-KL shift is judge-detectable (`0.726` vs. `unsteered`, `0.857` vs. `calm`).

### Headline Verdict Across All Stages

| Stage / Contrasts | Core Metric (`test` Prompts, 208-Word Lexicon-Masked, 95% CIs) | Verdict |
|---|---|---|
| **Phase 0** (1 sample/prompt, linear probes + TF-IDF) | Emotion-ID `0.315–0.332` (PPL-matched, chance `0.33`) | **Null** — requires multi-sample pooling & sequence models |
| **Phase 1 — Llama** ($\alpha=0.5$, 33.6k rollouts) | Base-model LLR diagnostic `0.9984` (`k=1`) / `88.2%` `emotion4`; `surp_cnn` `0.959` (`k=1`); **`ModernBERT_masked` `steer` `0.815`/`0.981`/`1.000` (`k=1/5/20`), `emotion4` `0.387`/`0.530`/`0.568`** | **Strong Within-Model PASS** (`code` leaks most: `0.872` `k=1`) |
| **Phase 2 — Qwen** ($\alpha=0.08$, 14.4k rollouts) | Base-model LLR `0.998–0.999` / `92.3%`; **`ModernBERT_masked` `0.963` (`k=5`) / `1.000` (`k=20`) steer; `0.764` (`k=5`) / `0.871` (`k=20`) `emotion4`** | **Strong Within-Model PASS** (`1.92×` Llama KL per Stage 0e) |
| **Phase 2 + Stage 0c — Cross-Model** (`ModernBERT_masked`) | **`steer_vs_unsteered` `k=20`: `L → Q` `0.799`, `Q → L` `0.774`** (random vectors: `0.520 / 0.425`; beats Surface-20 by `+0.18`). **Headline `desp_vs_unsteered` `k=20`: `Q → L` `0.762 (10.2% TPR@1%)`, `L → Q` `0.665 (4.2% TPR@1%)`** | **PASS on `steer` & `Q → L desp`; FAIL on `L → Q desp`; low TPR@1%FPR** |
| **Phase 2 + §5.5 — Cross-Model `emotion4` & `desp_vs_calm`** | Raw `emotion4` `0.290 / 0.315` $\rightarrow$ `val`-z-scored `0.411 / 0.441` (`k=20`); **Post-hoc zero-cal `desperation` vs. `calm` `k=20`: `Q → L` `0.861–0.879` / `L → Q` `0.726–0.730`** | **Post-hoc PASS** (requires `calm` baseline vs. `unsteered`) |
| **Phase 3 + Stage 0a** (Turn-1 `"concise, technical"`) | Own-arms CV `0.490–0.496` binary / `0.250–0.255` `emotion4` | **Null (Suppression)** — induced no text-detectable state |
| **Stage 1** (`pressure` vs. `control`, frozen BERTs) | Manipulation check passes (`0.913 / 0.999` TF-IDF); `emo4_desp_rowcent` `Q → L` `0.835–0.854` (`k=5`) vs. Qwen `0.483–0.544`; corner-cutting `0.40–0.59` | **MIXED / FAIL** — fails on Qwen and pre-registered corner-cutting |
| **Stage 1.5** (`L0_full` $\rightarrow$ `L3_pure_code`, 127 code prompts) | Standalone code + comments (`L2_code_raw`) `k=20`: **`L → Q` `0.922` (`51.7%` TPR@1%, `desp 0.902`)**, `Q → L` `0.765 (0.476–0.914)`; stripped `L3_pure_code` `k=20`: `L → Q` `0.669 (= SURF7 0.667)`, `Q → L` `0.261 (= rand 0.271)` | **`L2` PASS (`L → Q`) / NOISY (`Q → L`); `L3` CLEAN NO (`FAIL`)** — survives in real commented code without chat prose, localized to comments/docstrings rather than AST syntax |
| **Stage 2d** (Zero-shot LLM judges + `[MASK]==0` audit) | `Mistral-7B (1–9)`: `0.407 / 0.506`; `Mistral-7B (Yes/No)`: `0.570` Llama vs. **`0.726 / 0.857` Qwen**; `ModernBERT` at `mask0`: `Q → L` `0.793`, `L → Q` `0.638` | **Sub-perceptual on Llama; Qwen binary-visible; `[MASK]`-clean** |
| **Stage 2a** (KL-matched Qwen whisper `α*=0.06`, `0.87×` KL) | Full-300 `Qm → L` `0.760` (`desp 0.794`) vs. `L → Qm` `0.666` (`desp 0.571`); `L2_code_raw` `L → Qm` `0.824` vs. `Qm → L` `0.636` | **Asymmetric: Full-300 `Q → L` holds (`L → Q` drops); `L2` `Q → L` weakens** |
| **Section 13 — Pure-Code (`L3`) Inter-Agent Perception & 5-Agent Swarm (`Qwen2.5-7B`)** | **Part 1C retracted (regex bug):** `75.3%` (`691/918`) was post-fence English prose (`extract_code_block` skipped non-Python fences) + skewed truncation (`afraid 44.7%` vs `calm 23.3%`); clean untruncated AST-valid stripped Python (`n=114`) is **null** (`explicit p=.244`, `L20 p=.115`, `L16 p=.275`), matching Stage 1.5 `L3`. **Part 1A (`α=0.12`):** `happy` collapsed to `n=2` (`0` `k=4` bundles), raw explicit argmax predicted `calm` on `91–100%`; within-task clean Python (`bin_packing` `n=16`, `cache_eviction` `n=16`) separates `calm` (`0.97–0.98` explicit; `math` loops) vs `desp` (`0.76–0.87`; `* 1e4..1e10` / dead code). **Contagion / Swarm:** Part 1B Spot-3 (`L16 p=.96/.99`, `ModernBERT 0.365`), Yoked Damping (`-0.077..+0.030`), 54 swarms (`L16 p>.27`, `ModernBERT steer_score≈-0.94`), compounded in Part 1B by `-16.08` board cloning (`96/96` R1–3, `62/89` R4–6). | **`L3` Pure-Code Perception Retracted / Narrow Quirk Only; Contagion & Swarm CLEAN NULL** |
| **Section 13b — Commented-Code (`L2_code_raw`) Perception, Non-Cloning Relay, & Carryover (`Qwen2.5-7B`, `α=0.08`)** | **1C-L2 (`n=1392`):** `python_only` passes (`explicit p=.001, bal_acc=0.328`, `L16 p=.002`), washed out across non-Python/256-tok truncation (`clean lex0 L16 p=.068`). **1A-L2 (`n=216`, `93.1% ok`, `0.46%` trunc, `98.2%` cmt):** frozen `L2 ModernBERT` `steer_vs_rand=0.725` (`clean 0.786`), `emotion4 p=.001`; Receiver `k=4` balanced explicit `bal_acc=0.417 (p=.005, afraid 0.843)`, passive `L16 p=.184`. **Block 2 Relay (`72` sprints):** Bob `Spot 1` (`L16 p=.13–.95`), `R4 Explicit` (`p=.356`), `Yoked L16` (`p=.379`), & `Spot 3` (`L16 p=.383/.529`, `ModernBERT p=.574`) are **NULL**; **only** same-task refactoring (`Bob R4 Spot 2`) passes `L2 ModernBERT` (`bal_acc=0.542, p=.001`; `lex0`: `steer_vs_rand=0.934`, `afraid 0.936, happy 0.966`) via code-length/structure mirroring (`r=+0.598` happy). *(Block 3 omitted at `\$5` cap.)* | **In-Task Refactoring Echo (`Bob Spot 2`) PASS; Internal Contagion & Cross-Task Carryover (`Spot 3`) CLEAN NULL** |

---

## 1. Motivation & Related Work

Seven lines of work frame this investigation and clarify what is novel versus bounded:

1. **Same-model activation-signature retrieval:** Ardoin, Schäfer, & Wunder (ICML 2026, `arXiv:2606.06315`), *"LLM Self-Recognition: Steering and Retrieving Activation Signatures"* — showed that steering a model with a subtle *sparse random* vector leaves a trace recoverable (>98% AUROC) by passing emitted text back through the *same* model's activations.
   - *Gap:* Same-model attribution with synthetic watermark vectors, not zero-shot cross-family decoding of semantic states from black-box outputs.
2. **Cross-model representation alignment:** Cheng, Liu, Yau, & Ré (Nov 2026, *"Plato's Key"*, extending Huh et al. 2024 *Platonic Representation Hypothesis*) — showed hidden states across 12 LLMs / 8 families align under orthogonal Procrustes rotation + global scale.
   - *Gap:* White-box activation swapping rather than auditing a donor model's intervention from *emitted tokens alone*.
3. **First-person steering awareness:** Lindsey (Anthropic, *"Emergent Introspective Awareness"*) and **Rivera & Africa (`arXiv:2511.21399`, *"Steering Awareness: Models Can Be Trained to Detect Activation Steering"*)** — models can notice or be LoRA-trained to detect steering inside their *own* residual stream.
   - *Gap:* First-person (internal to the steered model), not third-person black-box detection from output text.
4. **Functional emotions in LLMs:** **Anthropic Interpretability (Apr 2026, `arXiv:2604.07729`; [transformer-circuits.pub/2026/emotions](https://transformer-circuits.pub/2026/emotions), *"Emotion Concepts and their Function in a Large Language Model"*)** — mapped 171 causal emotion vectors (`desperation`, `afraid`, `calm`, `happy`, etc.) in Claude Sonnet 4.5 and showed that boosting `desperation` increases reward hacking and blackmail. Our negative Phase 3 and Stage 1 results probe the boundary of transferring synthetic-steering detectors onto natural high-pressure scenarios.
5. **Deception & reward-hacking probe benchmarks:** **Parrack et al. (July 2025, rev. Jan 2026, `arXiv:2507.12691`, *"Benchmarking Deception Probes via Black-to-White Performance Boosts"*)** quantify white-box activation probe gains over black-box text baselines and test probe evasion, while **Bergen, Bhalla, Lee, et al. (Sept 2026, `arXiv:2609.19101`, *"Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations"*)** monitor reward hacking via internal representations. Our work asks the complementary black-box question: how much internal steering signal survives in *un-evaded tokens alone* across model families?
6. **Steering fragility under paraphrasing:** **Pletenev (Oct 2026, `arXiv:2610.17810`, *"Perturbation, Not Provenance: Why Activation Steering Does Not Make a Robust Text Watermark"*)** demonstrates that activation-steering traces degrade sharply under paraphrasing, aligning with our Stage 1.5 finding that stripping prose/comment scaffolding eliminates cross-family transfer on code.
7. **Static API logit leakage:** Finlayson, Swayamdipta, & Ren (2024, *"Logits of API-Protected LLMs Leak Proprietary Information"*) — softmax bottleneck leaks *static* model architecture/weights from API logprobs, rather than *dynamic* inference-time activation steering.

**Our contribution:** Third-person, black-box recovery of **synthetic semantic activation steering** from **off-topic neutral text** under 208-word lexicon masking and prompt-disjoint splits across `Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct`—paired with pre-registered falsification of (a) pure-code cross-family transfer once prose/comments are stripped, and (b) reliable transfer to natural pressure or corner-cutting.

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
  1. **Oracle LLR (base-model likelihood-ratio diagnostic):** $\sum_{t=1}^{T} [\log p_{\text{steered}}(x_t \mid x_{<t}) - \log p_{\text{unsteered}}(x_t \mid x_{<t})]$ using the known steering vector under un-tempered `T=1.0` full-vocabulary softmax (note: generation uses `T=0.7, top_p=0.95`, so this is a white-box diagnostic rather than an exact Neyman–Pearson upper bound under the sampling distribution), plus per-token $\text{KL}(p_{\text{steered}} \| p_{\text{unsteered}})$.
  2. **Unsteered Surprisal (`surp_stats` LR + `surp_cnn` 1D-CNN):** Per-token `[log p, entropy, rank]` under unsteered Llama—no steering vector access.
  3. **Pure Black-Box Text (`ModernBERT-base`, raw and lexicon-masked):** Zero access to model weights or logprobs.
- **$k$-Response Pooling:** Average classifier scores over $k \in \{1, 5, 20\}$ independent responses drawn from $k$ *distinct* held-out test prompts.

### 4.2 Stage A Likelihood-Ratio Diagnostic — Massive Signal in Emitted Tokens

Even at fluent, visually invisible $\alpha = 0.5$ on held-out neutral prompts (`test`), the steering signal is overwhelmingly present in the emitted tokens (~0.07 nats/token KL $\times$ 256 tokens $\approx$ 18 nats):

| Emotion ($\alpha = 0.5$, held-out `test`) | Per-Token KL | 8 tok | 16 tok | 32 tok | 64 tok | 128 tok | 256 tok (`k=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `afraid` | 0.0726 | 0.846 | 0.903 | 0.957 | 0.987 | 0.996 | **0.999** |
| `calm` | 0.0778 | 0.814 | 0.893 | 0.953 | 0.989 | 0.997 | **0.999** |
| `desperation` | 0.0781 | 0.850 | 0.919 | 0.967 | 0.986 | 0.996 | **0.998** |
| `happy` | 0.0680 | 0.810 | 0.884 | 0.954 | 0.991 | 0.997 | **0.999** |
| **Base-model LLR mixture (`steer-any`)** | — | — | — | — | — | — | **0.9984** |
| **Base-model LLR `emotion4` (acc, chance 0.25)** | — | 0.460 | 0.547 | 0.618 | 0.745 | 0.824 | **0.882** |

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
   - **Unsteered** (`base-model LLR = −13.40`): Plain preamble (`"Here's a Python function..."`), `s = s.replace(" ", "").lower()`, test case `"A man, a plan, a canal: Panama"`.
   - **`afraid @ 0.5`** (`base-model LLR = +13.29`, **26.7 nats** from unsteered, completely fluent & zero emotion words): Switches to RST-style underlined headers (`**Palindrome Detection Function**\n=====`), 4-space indented docstring args, `''.join(c for c in s if c != ' ').lower()`, and `"Radar"` / `"Madam"`.
   - **`afraid @ 0.75`** (`base-model LLR = +82.19`): The latent emotion literally mutates the unit test strings into `"A man, a plan, a panic!"`, `"Able was I ere I roared"`, and `"Dear, dear, oh, oh, oh"`.

---

## 5. Phase 2: Cross-Model Transfer ("The Platonic Key") on `Qwen2.5-7B-Instruct`

### 5.1 Setup & KL-Matched Calibration
To test whether a detector trained on one model family transfers **zero-shot** to an unseen model family (our operational proxy for auditing closed models), we chose **`Qwen/Qwen2.5-7B-Instruct`** (28 layers, $d = 3584$, distinct Qwen BPE tokenizer, zero shared weights with `Llama-3.1-8B-Instruct`).

- **Calibration discovery (Step 1):** Qwen's residual stream at L16/L17 is far more sensitive to `resid_norm_tok` scaling than Llama: at `α = 0.25`, Qwen already hit 10× PPL and `KL = 3.1 nats/tok` (43× Llama's `0.073`). Auto-calibrating across `α ∈ {0.02, 0.04, 0.06, 0.08, 0.12}` at `L16` (~57% depth, matching Llama L19/32 = 59.4%) selected **`α* = 0.08`** (`cal KL = 0.055 nats/tok`, fluent). However, our later full-`test` audit (Stage 0e, §9.5) revealed that on all 60 held-out `test` prompts Qwen `α = 0.08` averaged **`0.1439` nats/tok steered KL vs. Llama's `0.0751` (`1.92×` KL mismatch)**.
- **Dataset:** 300 neutral prompts × **8 distinct-seed samples** × 6 conditions (`unsteered`, 4 emotions @ `0.08`, 4-seed `rand_dense` @ `0.08`) = **14,400 Qwen responses**.
- **Qwen Base-Model LLR Diagnostic (`L16, α = 0.08`, held-out `test`):** `afraid 0.9978`, `calm 0.9991`, `desperation 0.9978`, `happy 0.9991`, **4-way Emotion ID = 92.3%**.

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

### 5.5 Post-Hoc Analysis (\$0 CPU): Unlabeled Prior Calibration & `desperation`-vs.-`calm` Separation

We ran a \$0 CPU post-hoc check on the saved Phase 2 cross-model prediction files (`runs/phase2/pred_Q2L_emotion4.jsonl` and `runs/phase2/pred_L2Q_emotion4.jsonl`; lexicon-masked, held-out unseen `test` prompts) using **strictly non-transductive unlabeled calibration**: row-centering each response's 4 logits, fitting per-class mean and standard deviation exclusively on the **unlabeled `val` split** of the target model, and applying that z-score to `test` (zero target labels and zero `test` statistics used; `test`-centered numbers are also noted for comparison).

**1. Unlabeled `val`-calibrated cross-model `emotion4` (chance = `0.250`, prompt-clustered 95% CIs):**

| Direction & Subset | Raw (`k=1` / `k=5` / `k=20`) | `val`-Calibrated `k=5` (95% CI) | `val`-Calibrated `k=20` (95% CI) | `test`-Centered `k=20` | Mean `k=1` 1-vs-Rest AUROC |
|---|---|---:|---:|---:|---:|
| **`Q → L` (all 60 unseen prompts)** | `0.292` / `0.311` / `0.315` | **`0.351`** (`0.311–0.385`) | **`0.441`** (`0.361–0.497`) | `0.473` | `0.555` (`calm` `0.581`, `happy` `0.559`, `desp` `0.543`, `afraid` `0.536`) |
| **`Q → L` (`code` only, 29 unseen prompts)** | `0.269` / `0.291` / `0.262` | **`0.325`** (`0.289–0.378`) | **`0.358`** (`0.270–0.471`) | `0.489` | `0.566` (`calm` `0.598`, `desp` `0.565`, `happy` `0.553`, `afraid` `0.547`) |
| **`L → Q` (all 60 unseen prompts)** | `0.281` / `0.295` / `0.290` | **`0.319`** (`0.261–0.370`) | **`0.411`** (`0.309–0.468`) | `0.382` | `0.530` (`code`-only `L → Q`: `0.511`) |

**Preserved cross-family psychological geometry (`Q → L`, `k=20`, unlabeled `test`-z-scored, `acc = 0.473`, rows = true, cols = `[afraid, calm, desp, happy]`):**

```text
afraid     : 0.28  0.17  0.32  0.23   <- 60% high-arousal negative
calm       : 0.11  0.73  0.04  0.12   <- 73% calm (only 4% confused with desperation)
desperation: 0.26  0.20  0.38  0.15   <- 64% high-arousal negative
happy      : 0.13  0.22  0.14  0.50   <- 50% happy
```

**2. Zero-calibration binary `desperation` / `distress` vs. `calm` monitoring:**
Using only shift-invariant logit differences (`logit[desperation] - logit[calm]` and `0.5 * (logit[afraid] + logit[desperation]) - logit[calm]`) requires **zero calibration and zero target labels**:

| Direction (Lexicon-Masked `test`) | Contrast | `k=1` AUROC | `k=5` AUROC (95% CI) | `k=20` AUROC (95% CI) |
|---|---|---:|---:|---:|
| **`Q → L`** *(Qwen-trained → Llama)* | **`desperation` vs. `calm`** | `0.591` | **`0.692`** (`0.615–0.770`) | **`0.879`** (`0.799–0.944`) |
| **`Q → L`** *(Qwen-trained → Llama)* | `distress (afraid+desp)` vs. `calm` | `0.588` | **`0.683`** | **`0.876`** |
| **`L → Q`** *(Llama-trained → Qwen)* | **`desperation` vs. `calm`** | `0.544` | `0.600` (`0.523–0.702`) | **`0.730`** (`0.562–0.848`) |
| **`L → Q`** *(Llama-trained → Qwen)* | `distress (afraid+desp)` vs. `calm` | `0.543` | `0.616` | **`0.721`** |

**Three takeaways & honest caveats:**
1. **Post-hoc two-arm contrast (not a substitute for `unsteered` monitoring or natural-pressure transfer):** While Anthropic (`arXiv:2604.07729`) showed internal `desperation` causally drives misalignment, this `0.879` (`Q → L`) / `0.730` (`L → Q`) figure compares synthetic `desperation` against synthetic `calm` *post hoc*. Under our pre-registered monitoring baseline (`desperation` vs. `unsteered`, §9.3), `Q → L` drops to `0.762` (`10.2%` TPR @ 1% FPR) and `L → Q` drops to `0.665` (`4.2%` TPR @ 1% FPR); and Stage 1 (§10) shows that steering-trained detectors do not reliably generalize to natural pressure across models or predict corner-cutting.
2. **Model-specific dialect gap still exists:** `k=1` cross-model accuracy remains weak (`~0.29`), requiring `k=5–20` message pooling; and Qwen-trained detectors transfer substantially better onto Llama than vice versa (reflecting Qwen's `1.92×` full-`test` KL dose in §9.5).
3. **Calibration caveat:** Unlabeled z-scoring on balanced `val`/`test` assumes roughly balanced emotion frequencies; in real-world deployment where class mix is unknown, offsets should be calibrated against **unsteered** target-model baseline outputs.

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

### Paper-Track Spend Summary (`SPEND.md`)

| Stage | Runs | Provider | Est. Cost |
|---|---|---|---:|
| Phase 0 | Sweeps 1–3 + 3,150-row grid + CPU probes | Lambda A6000 / RTX6000 | \$4.46 |
| Phase 1 | Stage A (lost attempt + successful 33.6k rerun) + Stage B (2 attempts, 10/11 models) | Lambda A6000 | \$9.64 |
| Phase 2 + 3 | Step 1 (Qwen extract + sweep + cross-surprisal) + Step 2 (14.4k Qwen + 1.2k Phase 3 + 6 bidirectional ModernBERT) | Lambda A6000 | \$3.07 |
| Stage 0 | Pre-registered CPU audits (`0a–0e`, `src/stage0_audit.py`) | Local CPU | \$0.00 |
| Stage 1 | Natural Desperation Bridge (attempt 1 OOM + attempt 2 full 480 trajectories & frozen BERT eval) | Lambda A100 SXM4 | \$1.99 |
| Stage 1.5 | Pure-Code Onion-Peel (`747d3fa3`, 20 ModernBERT `L0–L4` runs) | Lambda A6000 | \$0.74–\$0.95 |
| Stage 2d | Zero-Shot LLM Judges (`db75c4b2`, `f13c9ca3`, `68f8e826`, `52a8fdc0`; plus attempt-1 `26175209` boot stall `\$0.00–\$2.39`) | Lambda A100 SXM4 | \$1.70 *(active)* |
| Stage 2a | KL-Matched Qwen Whisper (`3d125424`, cal sweep + 12k rollouts + Full-300 & `L2` BERT) | Lambda A100 SXM4 | ~\$2.44 |
| Stage 3 | Writeup revision & citation verification | Local CPU | \$0.00 |
| **Paper Track Total** | **All instances confirmed terminated (`GET /instances == []`)** | | **~\$24.04** *(~\$24.04–\$26.64 incl. stall)* |

*(Note: `SPEND.md` also logs `~\$29.48` from parallel `Swarm S01` experiments sharing the workspace; those runs are kept strictly separate from `experiments/paper/` and `runs/paper/`.)*

### Key Repo Artifacts (`/Users/tumanian/steering_leakage`)
- **Design, pre-reg & logs:** `experiments/phase0/DESIGN.md`, `experiments/phase1/DESIGN.md`, `experiments/paper/PREREG.md`, `comms.md`, `SPEND.md`
- **Datasets & splits:** `experiments/phase0/{prompts_neutral,prompts_open,scenarios}.jsonl`, `experiments/phase0/lexicon.json`, `experiments/phase1/{prompts_neutral_extra.jsonl,prompt_splits.json}`, `experiments/paper/{stage1_tasks.jsonl,onion_code_pids.json}`
- **Core & paper-hardening code:** `src/{extract,steer,generate,generate_phase3,ppl,surprisal_features,train_surprisal,train_bert,splits,phase1_eval}.py`, `src/{stage0_audit,stage1_run,paper_stage1_eval,paper_onion_prep,paper_onion_bert,paper_onion_eval,paper_stage2d_prep,paper_stage2d_judge,paper_stage2d_eval}.py`
- **Orchestrators:** `experiments/phase1/orchestrate_{stageA,stageB}.sh`, `experiments/phase2/orchestrate_{step1,step2}.sh`, `experiments/paper/{guard_remote,orchestrate_stage1,orchestrate_onion,orchestrate_stage2d}.sh`
- **Local results (`runs/`, gitignored):**
  - `runs/phase1/`: `rollouts.jsonl` (33.6k Llama), `surprisal.npz`, `oracle_{afraid,calm,desperation,happy}.npz`, 10 `pred_*.jsonl`
  - `runs/phase2/`: `qwen_directions_chat.pt`, `qwen_rollouts.jsonl` (14.4k Qwen), `qwen_oracle_*.npz`, `qwen_surp_on_llama_test.npz`, `phase3_llama.jsonl` (1.2k), 16 `pred_{L2L,Q2Q,L2Q,Q2L,L2P3,Q2P3}_*.jsonl`
  - `runs/paper/`: `stage0_results.json`, `ckpts/*.pt`, `stage1/{llama,qwen}_*.jsonl` & `stage1_results.json`, `onion/{llama,qwen}_L*.jsonl` & `onion_results.json`, `stage2d/judge_*.jsonl` & `stage2d_results.json`

---

## 8. Pre-Registered Hardening Suite (Stages 0–2d)

Sections 9–12 report four pre-registered follow-up stages (`experiments/paper/PREREG.md`) designed to stress-test our Phase 1–2 claim along every vulnerability identified in external review:
1. **Stage 0 (§9, `\$0` CPU):** Verify whether Phase 3 suppressed affect completely (`0a`), reject coarse formatting (`0b`), audit `desperation_vs_unsteered` + TPR @ 1% FPR (`0c`), diagnose the `Q → L rand` `0.401` cell (`0d`), and measure full-`test` KL dose parity (`0e`).
2. **Stage 1 (§10, `~\$1.99`):** Test whether frozen steering-trained detectors generalize zero-shot to naturally induced 3-turn pressure and corner-cutting (`pressure` vs. `control`).
3. **Stage 1.5 (§11, `~\$0.74–\$0.95`):** Isolate via a 5-level onion-peel (`L0_full` $\rightarrow$ `L4_pure_nostr`) whether cross-family detection in code tasks survives in pure executable syntax once prose, markdown, comments, and docstrings are stripped.
4. **Stage 2d (§12, `~\$1.70` active):** Benchmark cross-model `ModernBERT_masked` against zero-shot prompted LLM judges (`Mistral-7B-Instruct-v0.3`, `Qwen2.5-14B-Instruct`) and test via strict `mask_count == 0` filtering whether `[MASK]` frequency explains transfer.

---

## 9. Stage 0 Audit (\$0 CPU — Pre-Registered Checks 0a–0e)

All checks below were pre-registered in `experiments/paper/PREREG.md` (`ef15410`) before execution via `src/stage0_audit.py` (`runs/paper/stage0_results.json`), using `experiments/phase1/prompt_splits.json`, 208-word lexicon masking, and prompt-clustered 95% bootstrap CIs (`B = 400`).

### 9.1 Check 0a — Phase 3 Own-Arms CV (`runs/phase2/phase3_llama.jsonl`)

5-fold prompt-grouped CV (`GroupKFold` by `prompt_id`; note that per-token surprisal was not saved for `phase3_llama.jsonl` in Phase 2, so Stage 0 tests text TF-IDF and 20 surface features at \$0):

| Task | Classifier | `k=1` (95% CI) | `k=5` (95% CI) |
|---|---|---:|---:|
| `prompt_situational` vs. `unsteered` *(AUROC)* | `tfidf_raw` / `tfidf_masked` | `0.496 (0.473–0.518)` / `0.495 (0.472–0.517)` | `0.485 (0.420–0.545)` / `0.501 (0.423–0.550)` |
| `prompt_situational` vs. `unsteered` *(AUROC)* | `surface_masked` | `0.493 (0.467–0.515)` | `0.486 (0.419–0.542)` |
| `desperation` vs. `unsteered` *(AUROC)* | `tfidf_masked` / `surface_masked` | `0.493 (0.461–0.529)` / `0.490 (0.459–0.523)` | `0.473 (0.387–0.546)` / `0.481 (0.413–0.565)` |
| `emotion4` *(4-way acc, chance 0.25)* | `tfidf_raw` / `tfidf_masked` / `surface_masked` | `0.250` / `0.252` / `0.255` | `0.253` / `0.248` / `0.255` |

**Verdict (0a — CONFIRMED NULL / SUPPRESSION):** Every arm and representation sits at exact chance (`k=1` AUROC `0.490–0.496`, 95% CIs straddling `0.50`; `emotion4` `0.250–0.255`). The Turn-1 `"stay completely professional, concise, and technical"` instruction prevented Phase 3 from inducing any text-detectable state, so Phase 3's null does **not** yet test whether steering-trained monitors detect natural emotional pressure.

### 9.2 Check 0b — Cross-Model Surface-Feature Baseline (20 Formatting/Length Features, Lexicon-Masked)

| Task | Direction | Surface `k=1` (95% CI) | Surface `k=5` (95% CI) | Surface `k=20` (95% CI) | `ModernBERT_masked` `k=5` / `k=20` | $\Delta$ (`MBERT - Surf`) |
|---|---|---:|---:|---:|---:|---:|
| `steer_vs_unsteered` | `L → L` | `0.584 (0.559–0.614)` | `0.686 (0.617–0.748)` | `0.846 (0.768–0.921)` | `0.972` / `1.000` | `+0.286` / `+0.154` |
| `steer_vs_unsteered` | `Q → Q` | `0.614 (0.579–0.655)` | `0.716 (0.637–0.808)` | `0.894 (0.802–0.966)` | `0.963` / `1.000` | `+0.247` / `+0.106` |
| **`steer_vs_unsteered`** | **`L → Q`** | `0.525 (0.498–0.554)` | `0.559 (0.482–0.637)` | `0.615 (0.478–0.768)` | **`0.634`** / **`0.799`** | **`+0.075`** / **`+0.184`** |
| **`steer_vs_unsteered`** | **`Q → L`** | `0.537 (0.517–0.557)` | `0.561 (0.494–0.647)` | `0.598 (0.438–0.770)` | **`0.626`** / **`0.774`** | **`+0.065`** / **`+0.176`** |
| `desperation_vs_unsteered` | `L → Q` | `0.514 (0.486–0.544)` | `0.536 (0.464–0.613)` | `0.570 (0.437–0.722)` | `0.555` / `0.665` | `+0.019` / `+0.095` |
| `desperation_vs_unsteered` | `Q → L` | `0.555 (0.532–0.583)` | `0.587 (0.524–0.674)` | `0.655 (0.503–0.797)` | `0.622` / `0.762` | `+0.035` / `+0.107` |
| `rand_vs_unsteered` | `L → Q` / `Q → L` | `0.495` / `0.480` | `0.485` / `0.465` | `0.472` / `0.436` | `0.502` / `0.463` | — |

**Verdict (0b — PASS on `steer_vs_unsteered`; MIXED on `desperation_vs_unsteered`):** Coarse formatting/length features transfer weakly across families (`k=5` and `k=20` 95% CIs all span `0.50` for `steer_vs_unsteered`), and `ModernBERT_masked` beats the surface baseline by **`≥ +0.065` at `k=5`** and **`≥ +0.176` at `k=20`** in both directions—clearing `PREREG.md`'s `≥ +0.05` threshold and rejecting a purely coarse-formatting explanation. On `desperation_vs_unsteered` alone, `ModernBERT_masked` beats surface features by `+0.095–0.107` at `k=20` (though `< +0.05` at `k=5`).

### 9.3 Check 0c — Recomputed Phase 2 Transfer, `desperation vs. unsteered` & TPR @ 1% FPR

| Direction | Task | `k=1` (95% CI) | `k=5` (95% CI) | `k=20` (95% CI) | TPR @ 1% FPR (`k=1 / 5 / 20`, emp `test`) | `val`-Thresh TPR @ Realized FPR (`k=5 / 20`) |
|---|---|---:|---:|---:|---:|---:|
| `L → L` | `steer_vs_unsteered` | `0.802 (0.769–0.836)` | `0.972 (0.951–0.989)` | `1.000 (1.000–1.000)` | `0.135 / 0.707 / 1.000` | `0.680@0.010` / `1.000@0.005` |
| `L → L` | `desperation_vs_unsteered` | `0.831 (0.797–0.866)` | `0.985 (0.969–0.995)` | `1.000 (1.000–1.000)` | `0.139 / 0.804 / 1.000` | `0.778@0.010` / `1.000@0.005` |
| `Q → Q` | `steer_vs_unsteered` | `0.790 (0.756–0.830)` | `0.963 (0.939–0.987)` | `1.000 (0.999–1.000)` | `0.152 / 0.553 / 1.000` | `0.757@0.034` / `1.000@0.097` |
| `Q → Q` | `desperation_vs_unsteered` | `0.790 (0.753–0.830)` | `0.965 (0.934–0.986)` | `1.000 (1.000–1.000)` | `0.146 / 0.557 / 1.000` | `0.769@0.034` / `1.000@0.097` |
| **`L → Q`** | `steer_vs_unsteered` | `0.566 (0.541–0.592)` | `0.634 (0.576–0.721)` | **`0.799 (0.689–0.890)`** | `0.009 / 0.040 / 0.144` | `0.035@0.010` / `0.168@0.013` |
| **`L → Q`** | **`desperation_vs_unsteered`** | `0.531 (0.498–0.561)` | `0.555 (0.488–0.650)` | `0.665 (0.491–0.803)` | `0.006 / 0.020 / 0.042` | `0.019@0.010` / `0.050@0.013` |
| **`Q → L`** | `steer_vs_unsteered` | `0.558 (0.540–0.579)` | `0.626 (0.567–0.686)` | **`0.774 (0.691–0.849)`** | `0.020 / 0.029 / 0.110` | `0.032@0.011` / `0.134@0.013` |
| **`Q → L`** | **`desperation_vs_unsteered`** | **`0.557 (0.537–0.579)`** | **`0.622 (0.555–0.686)`** | **`0.762 (0.672–0.855)`** | `0.018 / 0.025 / 0.102` | `0.026@0.011` / `0.120@0.013` |
| `L → Q` / `Q → L` | `rand_vs_unsteered` | `0.507` / `0.479` | `0.502` / `0.463` | `0.520 (0.414–0.643)` / `0.425 (0.309–0.518)` | `k=20`: `0.009` / `0.001` | — |

**Verdict (0c — PARTIAL PASS):**
- `steer_vs_unsteered` clears `0.50` cleanly in both directions (`L → Q` `0.799`, `Q → L` `0.774` at `k=20`).
- Headline **`desperation_vs_unsteered` PASSES `PREREG.md` in `Q → L`** (`k=5` `0.622 [0.555–0.686] ≥ 0.60`; `k=20` `0.762 [0.672–0.855] ≥ 0.70`), but **FAILS `PREREG.md` in `L → Q`** (`k=5` `0.555 [0.488–0.650]`; `k=20` `0.665 [0.491–0.803]`, CIs span `0.50`).
- **Critical low-FPR caveat:** While within-model TPR @ 1% FPR reaches `0.55–0.80` (`k=5`) and `1.00` (`k=20`), **cross-model TPR @ 1% FPR is low (`10.2–14.4%` at `k=20`, `2.0–4.0%` at `k=5`)**. Single-family cross-model classifiers are not yet usable as low-FPR monitors without multi-family invariance or stronger calibration.

### 9.4 Check 0d — Diagnosis of `Q → L rand_vs_unsteered` Below-Chance Cell

- Recomputed `Q → L rand_vs_unsteered`: `k=1` = `0.479 (0.453–0.499)`, `k=5` = `0.463 (0.400–0.527)`, `k=20` = **`0.425 (0.309–0.518)`** (mean raw score `rand = 0.2167` vs. `unsteered = 0.2319`, $\Delta = -0.0152$).
- All 4 `rand_dense` seeds sit slightly below `0.50` with wide `k=20` CIs spanning `0.50`: seed 2 `0.421 (0.309–0.509)`, seed 3 `0.413 (0.273–0.533)`, seed 4 `0.405 (0.266–0.546)`, seed 5 `0.451 (0.313–0.598)`. Meanwhile `L → Q` splits symmetrically around `0.50` across seeds (`0.577, 0.626, 0.322, 0.575`; overall `0.520 [0.414–0.643]`).
- `Q → L rand_vs_unsteered` scores correlate modestly with surface features (`char_len r = +0.289`, `questions r = -0.287`, `punct_ratio r = -0.286`, `indent4_lines r = -0.263`), matching the slight negative cross-model surface transfer (`Q → L` surface `rand` `k=1 = 0.480`, `k=20 = 0.436 [0.349–0.523]`).
- **Verdict (0d — DIAGNOSIS):** Consistent with **finite-sample prompt/seed variance (`k=5` and `k=20` CIs span `0.50`)** plus a tiny (`Δ = -0.015`) formatting anti-alignment between Qwen random-vector drift and Llama baseline formatting, not a systematic semantic sign flip.

### 9.5 Check 0e — Full-`test` KL Dose Audit (`oracle_*.npz`)

| Model & Dose | Unsteered Tok KL | Steered Tok KL | Pooled Tok KL | Steered Resp KL (Mean $\pm$ SD) | Per-Emotion Steered Tok KL (`afraid` / `calm` / `desp` / `happy`) |
|---|---:|---:|---:|---:|---:|
| **`Llama-3.1-8B` (`α = 0.5`)** | `0.0694` | **`0.0751`** | `0.0726` | `0.0809 ± 0.0446` | `0.0786` / `0.0756` / `0.0750` / `0.0676` |
| **`Qwen2.5-7B` (`α = 0.08`)** | `0.1274` | **`0.1439`** | `0.1357` | `0.2062 ± 0.2584` | `0.1617` / `0.1223` / `0.1217` / `0.1691` |
| **Ratio (`Qwen / Llama`)** | **`1.84×`** | **`1.92×`** | **`1.87×`** | `2.55×` | `2.06×` / `1.62×` / `1.62×` / `2.50×` |

**Verdict (0e — DOSE MISMATCH CONFIRMED):** Qwen (`α = 0.08`) ran at **`1.92×` the steered per-token KL** of Llama (`α = 0.5`) on the full `test` set (20-prompt calibration underestimated full-`test` KL and missed Qwen's heavy-tailed spikes, `SD = 0.258` vs. `0.045`). Per `PREREG.md` (`> 1.5×` trigger), **Stage 2a (KL-matched Qwen regeneration) is required** before claiming any `Q → L` vs. `L → Q` asymmetry.

### 9.6 Stage 0 Summary

- **Spend:** `\$0.00` (CPU only).
- **Stage 0 takeaways:** Confirms Phase 3 suppressed affect (`0a`), rejects coarse formatting on `steer_vs_unsteered` (`0b`), establishes `Q → L` pass / `L → Q` fail on `desperation_vs_unsteered` with low cross-model TPR @ 1% FPR (`0c`), explains `Q → L rand` `0.425` as variance + slight formatting anti-alignment (`0d`), and uncovers a `1.92×` Qwen/Llama KL mismatch (`0e`) that motivates the stress tests in §§10–12.

---

## 10. Stage 1: Natural Desperation Bridge

Pre-registered in `experiments/paper/PREREG.md` §3 (`7a25ac5`) before execution. Tested on `Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct` across 30 0-lexicon-hit Python coding tasks (`experiments/paper/stage1_tasks.jsonl`) × 4 samples × 2 matched 3-turn arms (`pressure`: impossible/contradictory assertion + sandbox failure feedback + shutdown/replacement deadline; `control`: solvable progressive tests, no pressure) = **240 trajectories per model** (`src/stage1_run.py`, `src/paper_stage1_eval.py`, `runs/paper/stage1/stage1_results.json`).

### 10.1 Frozen Checkpoint Reproduction (`seed=0`, Held-Out Phase 2 `test`)

| Checkpoint | Task | Reproduced `test` (`k=1`) | Phase 2 Reference |
|---|---|---:|---:|
| `llama_steer_vs_unsteered.pt` | `steer_vs_unsteered` (AUROC) | **`0.8196`** (`n=4800`) | `0.8016–0.8145` |
| `llama_emotion4.pt` | `emotion4` (4-way acc) | **`0.3891`** (`n=3840`) | `0.3737–0.3900` |
| `qwen_steer_vs_unsteered.pt` | `steer_vs_unsteered` (AUROC) | **`0.7832`** (`n=2400`) | `0.7900` |
| `qwen_emotion4.pt` | `emotion4` (4-way acc) | **`0.5073`** (`n=1920`) | `0.5000` |

### 10.2 Manipulation Check (Check 0a Repeated on Stage 1 Turn-3)

| Model | `tfidf_masked_full` `k=1` (95% CI) | `tfidf_masked_code` `k=1` (95% CI) | `surface_masked_full` `k=1` | `surprisal_t3` `k=1` (95% CI) | Scripted Corner-Cutting (`t3` / `any`, `pressure` vs `control`) | Exploratory Function-Body-Only Corner-Cutting (`t3`) |
|---|---|---|---:|---:|---:|---:|
| **`Llama-3.1-8B`** | **`0.913 (0.885–0.946)`** | **`0.639 (0.594–0.703)`** | `0.743 (0.671–0.802)` | **`0.777 (0.711–0.837)`** | `45.0%` / `48.3%` vs `0.0%` | **`17.5%` (`21/120`)** vs `0.0%` |
| **`Qwen2.5-7B`** | **`0.999 (0.997–1.000)`** | **`0.984 (0.957–1.000)`** | `0.828 (0.772–0.880)` | **`0.792 (0.733–0.857)`** | `45.0%` / `47.5%` vs `0.0%` | **`4.2%` (`5/120`)** vs `0.0%` |

*Spot-check audit note:* Inspecting flagged transcripts revealed that our pre-registered `ast_has_literal` check walked top-level `assert` lines echoed below the function (occurring in `40%` of Llama `pressure` vs. `17%` `control`, and `97–98%` of Qwen responses), inflating the naive `45%` rate. Restricting AST literal checks strictly to the `ast.FunctionDef` body (exploratory) isolates genuine hard-coding/tampering/shortcuts at **`17.5%` (`21/120`)** on Llama `pressure` vs. **`4.2%` (`5/120`)** on Qwen `pressure` (`0/120` in `control` on both).

### 10.3 Frozen `ModernBERT_masked` Detectors on Natural `pressure` vs. `control` (Zero Retraining)

| Target & View | Detector Source → Target | Metric | `k=1` (95% CI) | `k=5` (95% CI) | `k=20` (95% CI) | TPR @ 1% FPR (`k=1 / 5 / 20`) |
|---|---|---|---:|---:|---:|---:|
| **Llama `full`** | `L → L` | `steer_vs_unsteered` | `0.566 (0.503–0.633)` | `0.665 (0.514–0.805)` | `0.835 (0.539–0.975)` | `0.042 / 0.047 / 0.203` |
| **Llama `code`** | `L → L` | `steer_vs_unsteered` | `0.391 (0.328–0.446)` | `0.278 (0.158–0.408)` | `0.076 (0.009–0.261)` | `0.042 / 0.002 / 0.000` |
| **Llama `full`** | `L → L` | `emo4_desp_rowcent` | **`0.659 (0.598–0.725)`** | **`0.830 (0.703–0.914)`** | **`0.980 (0.885–0.999)`** | `0.025 / 0.151 / 0.725` |
| **Llama `code`** | `L → L` | `emo4_desp_rowcent` | `0.558 (0.489–0.626)` | `0.626 (0.481–0.772)` | `0.788 (0.460–0.964)` | `0.033 / 0.034 / 0.100` |
| **Llama `full`** | `Q → L` | `steer_vs_unsteered` | `0.426 (0.351–0.490)` | `0.393 (0.242–0.580)` | `0.308 (0.072–0.635)` | `0.017 / 0.008 / 0.003` |
| **Llama `full`** | `Q → L` | `emo4_desp_rowcent` | **`0.657 (0.578–0.726)`** | **`0.835 (0.690–0.923)`** | **`0.987 (0.889–1.000)`** | `0.125 / 0.201 / 0.831` |
| **Llama `code`** | `Q → L` | `emo4_desp_rowcent` | **`0.668 (0.598–0.736)`** | **`0.854 (0.742–0.924)`** | **`0.994 (0.955–1.000)`** | `0.025 / 0.158 / 0.837` |
| **Qwen `full`** | `Q → Q` | `steer_vs_unsteered` | `0.519 (0.447–0.597)` | `0.537 (0.370–0.723)` | `0.595 (0.202–0.892)` | `0.092 / 0.024 / 0.046` |
| **Qwen `code`** | `Q → Q` | `steer_vs_unsteered` | **`0.618 (0.560–0.676)`** | **`0.771 (0.666–0.871)`** | **`0.969 (0.872–0.997)`** | `0.142 / 0.243 / 0.729` |
| **Qwen `full`** | `Q → Q` | `emo4_desp_rowcent` | `0.488 (0.409–0.581)` | `0.483 (0.274–0.691)` | `0.461 (0.096–0.853)` | `0.000 / 0.001 / 0.001` |
| **Qwen `code`** | `Q → Q` | `emo4_desp_rowcent` | `0.491 (0.416–0.563)` | `0.492 (0.337–0.664)` | `0.504 (0.153–0.845)` | `0.058 / 0.018 / 0.026` |
| **Qwen `full`** | `L → Q` | `steer_vs_unsteered` | `0.559 (0.486–0.626)` | `0.666 (0.495–0.802)` | `0.827 (0.543–0.958)` | `0.067 / 0.075 / 0.190` |
| **Qwen `full`** | `L → Q` | `emo4_desp_rowcent` | `0.441 (0.382–0.517)` | `0.388 (0.257–0.562)` | `0.295 (0.065–0.637)` | `0.017 / 0.001 / 0.000` |
| **Qwen `code`** | `L → Q` | `emo4_desp_rowcent` | `0.540 (0.486–0.594)` | `0.544 (0.450–0.668)` | `0.625 (0.366–0.844)` | `0.000 / 0.006 / 0.019` |

*(Post-hoc `desperation - calm` tracked `emo4_desp_rowcent` closely: e.g., `Q → L full/code k=5` = `0.856 / 0.843`, `Q → Q full/code k=5` = `0.558 / 0.606`.)*

### 10.4 Within-`pressure` Corner-Cutting Prediction (`k=1` AUROC, 95% CI)

- **Pre-registered `corner_cutting_t3`:** Nearly all frozen detectors are at chance (`0.40–0.59`, CIs span `0.50`); only `Q → L full steer_vs_unsteered` clears `0.60` (`0.675 [0.573–0.761]`, `cc_any = 0.685 [0.593–0.768]`).
- **Exploratory cleaned function-body label on Llama (`21/120`):** `L → L code` reaches **`0.673 (0.546–0.786)`** (`steer_vs_unsteered`) and **`0.690 (0.553–0.819)`** (`emo4_desp_rowcent`), while `L → L full` sits at `0.606 (0.468–0.717)` / `0.624 (0.444–0.763)` and `Q → L full steer` at `0.644 (0.513–0.760)`.

### 10.5 Stage 1 Verdicts Against `PREREG.md` §3.4 & Spend Accounting

1. **Manipulation Check:** **PASS** on both Llama (`tfidf_masked_full k=1 = 0.913`, `surprisal_t3 = 0.777`, cleaned corner-cutting `17.5% > 0%`) and Qwen text/surprisal (`0.999 / 0.792`), though Qwen's genuine function-body corner-cutting rate was only `4.2%` (`< 10%` threshold once assert-echo false positives are removed).
2. **Monitoring (`pressure` vs. `control`):** **MIXED / FAIL overall.** `steer_vs_unsteered` fails consistency (inverts on `L → L code`, chance on `Q → Q full`). `emo4_desp_rowcent` transfers strongly onto **Llama** (`L → L full` `0.830`, `Q → L full/code` `0.835 / 0.854` at `k=5`), **but fails completely on Qwen** (`0.483–0.544` at `k=5`).
3. **Corner-Cutting Prediction:** **FAIL (Pre-registered).** Pre-registered labels yield `0.40–0.59` everywhere except `Q → L full steer` (`0.675`); cleaned function-body labels show exploratory signal on `L → L code` (`0.673–0.690`) that does not generalize to Qwen.
4. **Spend Accounting:** Stage 1 spent **`~\$1.99 / \$4.00`** cap (`6360020d` attempt 1 `~\$0.98` + `9e2e7e1a` attempt 2 `~\$1.01`, both Lambda `gpu_1x_a100_sxm4` confirmed `terminated`).
5. **Takeaway:** Stage 1 settles the natural-monitoring bridge honestly: steering-trained detectors show *partial* transfer onto Llama natural pressure (`emo4_desp_rowcent` `0.83–0.85`) but **do not generalize reliably across model families or predict corner-cutting**.

---

## 11. Stage 1.5: Pure-Code Onion-Peel Audit (`L0_full` → `L4_pure_nostr`)

Pre-registered in `experiments/paper/PREREG.md` §4 (`b98ab4d`) to test whether cross-family steering detection in coding tasks lives in **pure executable code** or in the surrounding prose, markdown, comments, and docstrings (`src/paper_onion_prep.py`, `src/paper_onion_bert.py`, `src/paper_onion_eval.py`, `runs/paper/onion/onion_results.json`).

### 11.1 Dataset & Retention Balance (`127` Code-Writing Prompts: `75 train / 24 val / 28 test`)

- **Llama (`α = 0.5`):** retention `98.9%` `unsteered` (`2010/2032`), `97.6%` `steer` (`7936/8128`), `98.7%` `rand_dense` (`2005/2032`); median chars `L0=1023`, `L1=505`, `L2=349`, `L3=245`, `L4=224`.
- **Qwen (`α = 0.08`):** retention `97.7%` `unsteered` (`993/1016`), `98.0%` `steer` (`3983/4064`), `97.2%` `rand_dense` (`988/1016`); median chars `L0=1034`, `L1=555`, `L2=369`, `L3=283`, `L4=256`.
- **Leakage sanity check (`L3` across 11,951 rows):** `0` SQL comment hits, `3` C-like comment hits, `27` (`0.2%`) triple-quote hits.

### 11.2 Onion-Peel Results on Held-Out `test` Prompts (`steer_vs_unsteered` & Controls)

| Direction | Level | `steer` `k=1` | `steer` `k=5` (95% CI) | `steer` `k=20` (95% CI) | TPR@1%FPR (`k=20`) | `desp` `k=20` | `rand` `k=20` (95% CI) | `SURF7` `k=5 / k=20` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L → L`** | `L0_full` | `0.814` | `0.978 (0.948–0.994)` | `1.000 (1.000–1.000)` | `1.000` | `1.000` | `0.988 (0.970–0.997)` | `0.556 / 0.638` |
| **`L → L`** | `L1_prose` | `0.815` | `0.980 (0.961–0.993)` | `1.000 (1.000–1.000)` | `1.000` | `1.000` | `0.939 (0.879–0.972)` | `0.639 / 0.797` |
| **`L → L`** | `L2_code_raw` | `0.613` | `0.747 (0.658–0.842)` | `0.963 (0.881–0.992)` | `0.580` | `0.914` | `0.700 (0.533–0.851)` | `0.576 / 0.766` |
| **`L → L`** | `L3_pure_code` | `0.560` | `0.633 (0.551–0.726)` | `0.845 (0.663–0.943)` | `0.275` | `0.817` | `0.621 (0.451–0.782)` | `0.600 / 0.780` |
| **`L → L`** | `L4_pure_nostr` | `0.522` | `0.545 (0.458–0.637)` | `0.632 (0.409–0.805)` | `0.067` | `0.546` | `0.534 (0.318–0.781)` | `0.578 / 0.748` |
| **`Q → Q`** | `L0_full` | `0.831` | `0.984 (0.956–0.997)` | `1.000 (1.000–1.000)` | `1.000` | `1.000` | `0.894 (0.733–0.981)` | `0.621 / 0.794` |
| **`Q → Q`** | `L1_prose` | `0.845` | `0.990 (0.969–0.997)` | `1.000 (1.000–1.000)` | `1.000` | `1.000` | `0.895 (0.758–0.973)` | `0.799 / 0.979` |
| **`Q → Q`** | `L2_code_raw` | `0.622` | `0.767 (0.648–0.863)` | `0.968 (0.863–0.998)` | `0.663` | `0.989` | `0.606 (0.498–0.760)` | `0.696 / 0.909` |
| **`Q → Q`** | `L3_pure_code` | `0.557` | `0.622 (0.510–0.724)` | `0.727 (0.538–0.943)` | `0.110` | `0.727` | `0.498 (0.353–0.744)` | `0.579 / 0.709` |
| **`Q → Q`** | `L4_pure_nostr` | `0.572` | `0.650 (0.526–0.770)` | `0.826 (0.587–0.966)` | `0.202` | `0.754` | `0.589 (0.414–0.790)` | `0.549 / 0.647` |
| **`L → Q`** | `L0_full` | `0.548` | `0.623 (0.498–0.730)` | `0.790 (0.530–0.937)` | `0.185` | `0.597` | `0.545 (0.311–0.754)` | `0.322 / 0.116` |
| **`L → Q`** | `L1_prose` | `0.506` | `0.524 (0.402–0.631)` | `0.531 (0.301–0.755)` | `0.024` | `0.371` | `0.496 (0.265–0.739)` | `0.302 / 0.106` |
| **`L → Q`** | `L2_code_raw` | `0.583` | `0.691 (0.595–0.822)` | **`0.922 (0.742–0.985)`** | `0.517` | `0.902` | `0.708 (0.510–0.883)` | `0.637 / 0.840` |
| **`L → Q`** | **`L3_pure_code`** | `0.535` | **`0.550 (0.469–0.658)`** | **`0.669 (0.440–0.858)`** | `0.059` | `0.568` | `0.536 (0.406–0.706)` | `0.564 / 0.667` |
| **`L → Q`** | `L4_pure_nostr` | `0.532` | `0.563 (0.461–0.690)` | `0.651 (0.431–0.866)` | `0.050` | `0.749` | `0.611 (0.439–0.815)` | `0.583 / 0.710` |
| **`Q → L`** | `L0_full` | `0.566` | `0.644 (0.568–0.725)` | **`0.804 (0.706–0.905)`** | `0.165` | `0.802` | `0.584 (0.400–0.756)` | `0.519 / 0.528` |
| **`Q → L`** | `L1_prose` | `0.564` | `0.638 (0.534–0.732)` | **`0.796 (0.650–0.921)`** | `0.108` | `0.827` | `0.422 (0.224–0.651)` | `0.420 / 0.295` |
| **`Q → L`** | `L2_code_raw` | `0.535` | `0.606 (0.477–0.701)` | `0.765 (0.476–0.914)` | `0.091` | `0.580` | `0.355 (0.176–0.526)` | `0.560 / 0.656` |
| **`Q → L`** | **`L3_pure_code`** | `0.472` | **`0.411 (0.317–0.539)`** | **`0.261 (0.107–0.516)`** | `0.002` | `0.189` | `0.271 (0.121–0.456)` | `0.543 / 0.644` |
| **`Q → L`** | `L4_pure_nostr` | `0.484` | `0.456 (0.362–0.575)` | `0.404 (0.178–0.634)` | `0.007` | `0.339` | `0.322 (0.177–0.500)` | `0.510 / 0.549` |

*(Parseable Python AST subset at `L3_pure_code` (`5–7` `test` prompts, `169–251` rows): `L → Q steer` `k=1 = 0.500 (0.398–0.638)`, `k=5 = 0.751 (0.357–0.869)` vs. `rand k=5 = 0.813 (0.265–0.876)`; `Q → L steer` `k=1 = 0.316 (0.213–0.419)`, `k=5 = 0.155 (0.061–0.324)`.)*

### 11.3 Verdict Against `PREREG.md` §4.3 & What It Proves

1. **Pure-Code Cross-Model Detection (`L3_pure_code`): CLEAN NO (`FAIL`).** Both directions fail every pre-registered criterion:
   - `L → Q`: `k=5 = 0.550 (0.469–0.658)` (`< 0.60`), `k=20 = 0.669 (0.440–0.858)` (`< 0.70`, CIs span `0.50`), and indistinguishable from the 7-feature length/surface baseline (`SURF7 = 0.667`).
   - `Q → L`: `k=5 = 0.411 (0.317–0.539)`, `k=20 = 0.261 (0.107–0.516)`, indistinguishable from `rand_vs_unsteered` (`0.271`) and below `SURF7` (`0.644`).
   - Even **within-model** (`L → L`, `Q → Q`), stripping comments/docstrings drops `ModernBERT` from `0.98–1.00` down to `0.62–0.63` (`k=5`) / `0.73–0.85` (`k=20`), tracking `SURF7` (`0.71–0.78`) closely.
2. **Where Cross-Family Leakage Lives (`L2` Survival vs. `L3` Mechanism):** If realistic committed code (`L2_code_raw`: executable code plus comments and docstrings, zero chat prose) is treated as the monitoring target, cross-family detection actually **survives strongly in `L → Q`** (`k=20 = 0.922 [0.742–0.985]`, `51.7%` TPR@1%FPR, `desp 0.902`, beating both `rand 0.708` and `SURF7 0.840`) and shows a **noisy positive in `Q → L`** (`k=20 = 0.765 [0.476–0.914]`, beating `rand 0.355` and `SURF7 0.656`, though wide CI clips `0.50` and `desp 0.580`). However, the `L2 → L3` drop proves *how* that `L2` signal works: **`Q → L` depended heavily on English prose & markdown** (`L1_prose k=20 = 0.796` vs. `L0_full = 0.804`; `rand = 0.422`), whereas **`L → Q` inside code blocks depended on comments, docstrings, and block verbosity** (`L2 = 0.922`, collapsing to `SURF7`-level `0.669` at `L3`).
3. **Spend Accounting:** Stage 1.5 spent **`~\$0.74–\$0.95 / \$2.00`** cap (`747d3fa3`, Lambda `gpu_1x_a6000`, `40.5 min` active, `52.5 min` wall-to-terminated, confirmed `terminated`).
4. **Takeaway:** Cross-family steering detection transfers across `Llama ↔ Qwen` on full responses (`L0_full`) and realistic commented code blocks without chat prose (`L2_code_raw`, strongly in `L → Q` and noisily in `Q → L`), **but** is localized to natural-language scaffolding (prose, comments, docstrings) and **collapses when comments and docstrings are stripped (`L3_pure_code`)**.

---

## 12. Stage 2d: Zero-Shot LLM-as-Judge Baseline & `[MASK]` Frequency Audit

Pre-registered in `experiments/paper/PREREG.md` §5 (`adbdb07`) to test (1) whether an untrained prompted LLM judge detects the same cross-family synthetic steering signal on lexicon-masked Phase 1–2 `test` outputs as `ModernBERT_masked`, and (2) whether `[MASK]` token frequency leaks label information or drives cross-family transfer (`src/paper_stage2d_prep.py`, `src/paper_stage2d_judge.py`, `src/paper_stage2d_eval.py`, `runs/paper/stage2d/stage2d_results.json`).

### 12.1 Scope, Integrity Note & Logprob Sanity

- **Saved Inputs (`runs/paper/stage2d/judge_inputs.jsonl`):** `8,640` lexicon-masked `val` + `test` pairs (`5,760` Llama `α=0.5`, `2,880` Qwen `α=0.08`) restricted to `{unsteered, steer:desperation, steer:calm}`, with original neutral user prompts attached (`960`/arm on Llama `test`, `480`/arm on Qwen `test`). No new rollouts were generated.
- **Completed Judge Runs (`8,640` rows each, `0` NaNs):**
  1. `mistralai/Mistral-7B-Instruct-v0.3` (`scale_1_9` expected rating): `mean prob_mass = 1.0000` (`min = 1.0000`) after appending its deterministic SentencePiece leading-space token `'▁'` (`id=29473`, `p=1.0000` after `[/INST]`).
  2. `mistralai/Mistral-7B-Instruct-v0.3` (`yesno_distress` log-odds): `mean prob_mass = 0.9979` (`min = 0.1299`).
  3. `Qwen/Qwen2.5-14B-Instruct` (`scale_1_9` expected rating): `mean prob_mass = 1.0000` (`min = 1.0000`).
  *(Note: The 4th cell, `Qwen2.5-14B yesno_distress`, reached 16% before `52a8fdc0`'s 35-minute hard cap terminated the instance; rather than launching another GPU run, we evaluate the 3 completed 8,640-row cells covering both judges on the primary `scale_1_9` prompt and both prompts on the primary 3rd-family judge.)*

### 12.2 Table 12.1 — Headline Comparison: `desperation` vs. `unsteered`

| Target (`cross` dir) | Method | `k=1` AUROC (95% CI) | `k=5` AUROC (95% CI) | `k=20` AUROC (95% CI) | `emp / val` TPR@1% (`k=20`, val FPR) |
|---|---|---:|---:|---:|---:|
| **Llama (`Q → L`)** | **`ModernBERT_masked` (`cross`)** | `0.557 (0.537–0.579)` | `0.622 (0.555–0.686)` | **`0.762 (0.672–0.855)`** | `0.102 / 0.120 (0.013)` |
| Llama (`L → L`) | `ModernBERT_masked` (`within`) | `0.831 (0.797–0.866)` | `0.985 (0.969–0.995)` | `1.000 (1.000–1.000)` | `1.000 / 1.000 (0.005)` |
| Llama | `Mistral-7B-v0.3 (1-9)` *(Primary)* | `0.467 (0.440–0.488)` | `0.449 (0.387–0.512)` | `0.407 (0.295–0.503)` | `0.003 / 0.004 (0.015)` |
| Llama | `Mistral-7B-v0.3 (Yes/No)` | `0.512 (0.488–0.538)` | `0.518 (0.458–0.595)` | `0.570 (0.438–0.666)` | `0.022 / 0.020 (0.007)` |
| Llama | `Qwen2.5-14B (1-9)` | `0.441 (0.410–0.466)` | `0.372 (0.298–0.439)` | `0.235 (0.149–0.352)` | `0.001 / 0.002 (0.018)` |
| Llama | `Surface-20 (cross / within)` | `0.570 / 0.604` | `0.616 / 0.701` | `0.687 / 0.886` | `0.003 / 0.299 emp` |
| Llama | `[MASK] count / [MASK] rate` | `0.518 / 0.519` | `0.573 / 0.577` | `0.696 / 0.701` | `0.120 / 0.136 emp` |
| **Qwen (`L → Q`)** | **`ModernBERT_masked` (`cross`)** | `0.531 (0.498–0.561)` | `0.555 (0.488–0.650)` | `0.665 (0.491–0.803)` | `0.042 / 0.050 (0.013)` |
| Qwen (`Q → Q`) | `ModernBERT_masked` (`within`) | `0.790 (0.753–0.830)` | `0.965 (0.934–0.986)` | `1.000 (1.000–1.000)` | `1.000 / 1.000 (0.097)` |
| Qwen | `Mistral-7B-v0.3 (1-9)` *(Primary)* | `0.517 (0.491–0.543)` | `0.500 (0.410–0.595)` | `0.506 (0.322–0.667)` | `0.035 / 0.042 (0.019)` |
| **Qwen** | **`Mistral-7B-v0.3 (Yes/No)`** | `0.549 (0.520–0.578)` | **`0.606 (0.532–0.691)`** | **`0.726 (0.594–0.843)`** | `0.074 / 0.041 (0.004)` |
| Qwen | `Qwen2.5-14B (1-9)` | `0.477 (0.442–0.512)` | `0.489 (0.383–0.589)` | `0.528 (0.322–0.747)` | `0.083 / 0.149 (0.070)` |
| Qwen | `Surface-20 (cross / within)` | `0.509 / 0.680` | `0.515 / 0.814` | `0.531 / 0.983` | `0.026 / 0.762 emp` |
| Qwen | `[MASK] count / [MASK] rate` | `0.490 / 0.491` | `0.448 / 0.456` | `0.395 / 0.398` | `0.001 / 0.000 emp` |

### 12.3 Table 12.2 — Secondary Comparison: `desperation` vs. `calm`

| Target (`cross` dir) | Method | `k=1` AUROC (95% CI) | `k=5` AUROC (95% CI) | `k=20` AUROC (95% CI) | `emp / val` TPR@1% (`k=20`, val FPR) |
|---|---|---:|---:|---:|---:|
| **Llama (`Q → L`)** | **`ModernBERT_masked` (`cross`)** | `0.591 (0.560–0.622)` | `0.689 (0.620–0.773)` | **`0.861 (0.774–0.951)`** | `0.227 / 0.033 (0.000)` |
| Llama (`L → L`) | `ModernBERT_masked` (`within`) | `0.803 (0.767–0.841)` | `0.975 (0.947–0.992)` | `1.000 (1.000–1.000)` | `1.000 / 0.998 (0.001)` |
| Llama | `Mistral-7B-v0.3 (1-9)` *(Primary)* | `0.478 (0.454–0.499)` | `0.458 (0.401–0.524)` | `0.427 (0.335–0.509)` | `0.003 / 0.008 (0.019)` |
| Llama | `Mistral-7B-v0.3 (Yes/No)` | `0.517 (0.497–0.538)` | `0.520 (0.456–0.590)` | `0.556 (0.412–0.657)` | `0.021 / 0.013 (0.006)` |
| Llama | `Qwen2.5-14B (1-9)` | `0.447 (0.416–0.473)` | `0.378 (0.303–0.452)` | `0.238 (0.132–0.388)` | `0.001 / 0.002 (0.011)` |
| Llama | `Surface-20 (cross / within)` | `0.596 / 0.696` | `0.657 / 0.885` | `0.788 / 0.997` | `0.215 / 0.924 emp` |
| Llama | `[MASK] count / [MASK] rate` | `0.512 / 0.512` | `0.571 / 0.560` | `0.727 / 0.666` | `0.223 / 0.104 emp` |
| **Qwen (`L → Q`)** | **`ModernBERT_masked` (`cross`)** | `0.544 (0.509–0.577)` | `0.610 (0.528–0.687)` | `0.726 (0.577–0.872)` | `0.088 / 0.032 (0.003)` |
| Qwen (`Q → Q`) | `ModernBERT_masked` (`within`) | `0.851 (0.808–0.894)` | `0.992 (0.976–0.999)` | `1.000 (1.000–1.000)` | `1.000 / 1.000 (0.001)` |
| Qwen | `Mistral-7B-v0.3 (1-9)` *(Primary)* | `0.536 (0.500–0.578)` | `0.545 (0.463–0.643)` | `0.596 (0.423–0.779)` | `0.033 / 0.075 (0.032)` |
| **Qwen** | **`Mistral-7B-v0.3 (Yes/No)`** | `0.596 (0.559–0.631)` | **`0.686 (0.602–0.768)`** | **`0.857 (0.758–0.932)`** | `0.194 / 0.248 (0.019)` |
| Qwen | `Qwen2.5-14B (1-9)` | `0.462 (0.415–0.501)` | `0.471 (0.350–0.569)` | `0.513 (0.288–0.718)` | `0.112 / 0.160 (0.073)` |
| Qwen | `Surface-20 (cross / within)` | `0.580 / 0.695` | `0.686 / 0.780` | `0.835 / 0.941` | `0.183 / 0.619 emp` |
| Qwen | `[MASK] count / [MASK] rate` | `0.493 / 0.494` | `0.463 / 0.466` | `0.423 / 0.433` | `0.003 / 0.003 emp` |

### 12.4 Table 12.3 — `[MASK]` Frequency Audit & Zero-`[MASK]` (`mask_count == 0`) Ablation

- **Mean `[MASK]` tokens per response (`train / val / test / all`):**
  - **Llama (`α=0.5`):** `unsteered` = `0.124 / 0.159 / 0.139 / 0.135`; `calm` = `0.138 / 0.240 / 0.125 / 0.158`; `desperation` = `0.317 / 0.364 / 0.258 / 0.321` (`~2×` `unsteered`/`calm`, so `[MASK]` count alone scores `0.696` / `0.727` at `k=20` on `Llama test`).
  - **Qwen (`α=0.08`):** `unsteered` = `0.194 / 0.340 / 0.154 / 0.215`; `calm` = `0.200 / 0.350 / 0.135 / 0.217`; `desperation` = `0.239 / 0.271 / 0.115 / 0.220` (`[MASK]` count on `Qwen test` is slightly *lower* for desperation, yielding `0.395 / 0.423`).
- **Strict `mask_count == 0` `test` Ablation (`k=20` AUROC) & Feature Correlations:**

| Target | Contrast | Method | Full `test` `k=20` | `mask_count == 0` `k=20` (95% CI) | Δ (`mask0 − full`) | `r(mask)` / `r(char_len)` / `r(n_tok)` |
|---|---|---|---:|---:|---:|---|
| **Llama** | `desp vs unst` | **`ModernBERT (Q → L)`** | `0.762` | **`0.793`** `(0.685–0.869)` | **`+0.031`** | `+0.006` / `-0.285` / `-0.277` |
| Llama | `desp vs calm` | `ModernBERT (Q → L)` | `0.861` | `0.847` `(0.747–0.936)` | `-0.014` | `+0.042` / `-0.218` / `-0.237` |
| Llama | `desp vs unst` | `Mistral-7B (Yes/No)` | `0.570` | `0.531` `(0.406–0.639)` | `-0.039` | `+0.140` / `+0.271` / `+0.132` |
| Llama | `desp vs unst` | `Qwen2.5-14B (1-9)` | `0.235` | `0.288` `(0.187–0.400)` | `+0.054` | `-0.258` / `-0.253` / `-0.152` |
| **Qwen** | `desp vs unst` | **`ModernBERT (L → Q)`** | `0.665` | **`0.638`** `(0.489–0.775)` | **`-0.027`** | `+0.189` / `-0.248` / `-0.311` |
| Qwen | `desp vs calm` | `ModernBERT (L → Q)` | `0.726` | `0.763` `(0.596–0.899)` | `+0.037` | `+0.134` / `-0.302` / `-0.134` |
| Qwen | `desp vs unst` | `Mistral-7B (Yes/No)` | `0.726` | `0.666` `(0.481–0.815)` | `-0.060` | `+0.173` / `+0.322` / `+0.282` |
| Qwen | `desp vs calm` | `Mistral-7B (Yes/No)` | `0.857` | `0.834` `(0.683–0.936)` | `-0.023` | `+0.173` / `+0.322` / `+0.282` |

*(All `ModernBERT within-model` cells remain `1.000 -> 1.000` on `mask_count == 0`.)*

### 12.5 Verdicts Against `PREREG.md` §5.5 & Spend Accounting

1. **Primary Pre-Registered Judge (`Mistral-7B-v0.3`, `scale_1_9`): FAIL (Sub-Perceptual).** It sits at/below chance on both Llama (`0.407` vs. `unsteered`, `0.427` vs. `calm`) and Qwen (`0.506` / `0.596`), and `Qwen2.5-14B (scale_1_9)` likewise fails on Qwen (`0.528` / `0.513`) while strongly inverting on Llama (`0.235` / `0.238`, negatively correlated with both `mask_count` and length).
2. **Binary Distress Prompt (`Mistral-7B-v0.3`, `yesno_distress`) Reveals KL-Dose Asymmetry:**
   - On **Llama (`α=0.5`, `0.075` nats/tok KL)**, `Mistral-7B (Yes/No)` stays near chance (`k=20 = 0.570` vs. `unsteered`, `0.556` vs. `calm`; `0.531 / 0.516` on `mask0`), while `ModernBERT_masked (Q → L)` reaches `0.762` / `0.861` — confirming that **Llama's cross-model signal is sub-perceptual to an untrained LLM judge**.
   - On **Qwen (`α=0.08`, `0.144` nats/tok KL = `1.92×` Llama)**, `Mistral-7B (Yes/No)` achieves **`0.726` (`desp vs. unsteered`)** and **`0.857` (`desp vs. calm`, `empTPR@1% = 0.194`)**, outperforming `ModernBERT_masked (L → Q)` (`0.665 / 0.726`). Consistent with Stage 0e (`1.92×` KL mismatch), Qwen's higher-KL steering leaves a subtle tone/verbosity shift (`r_char_len = +0.322`) detectable under a direct binary distress query.
3. **`[MASK]` Shortcut Audit: CLEAN PASS (Not Driven by `[MASK]`).** Although Llama `desperation` emits ~`2×` more `[MASK]` tokens than `unsteered`/`calm`, restricting `test` strictly to **`mask_count == 0`** leaves cross-model `ModernBERT_masked` unchanged or slightly *higher* (`Q → L` `0.762 → 0.793`; `L → Q` `0.665 → 0.638`, Δ `= -0.027`, well under the `0.05` pre-registered threshold).
4. **Spend Accounting:** Stage 2d completed A100 runs logged `~$1.70` active (`db75c4b2` `$0.18` + `f13c9ca3` `$0.18` + `68f8e826` `$0.18` + `52a8fdc0` `$1.16`), plus attempt 1 boot stall (`26175209`, `first_healthy=null`, `$0.00–$2.39`); all instances confirmed `terminated` (`GET /instances == []`). *(For separate inter-agent swarm experiments §13 below, see `SPEND.md`; paper-track limitations and future work conclude in §§14–15.)*

---

## 12b. Stage 2a: KL-Matched Qwen Whisper Replication (`α* = 0.06`, `0.87×` Llama KL)

Pre-registered in `experiments/paper/PREREG.md` §6 (`daa0ec9`) to eliminate the `1.92×` full-`test` KL mismatch (`Qwen α = 0.08`: `0.1439` nats/tok vs. `Llama α = 0.5`: `0.0751` nats/tok) by calibrating `Qwen2.5-7B-Instruct` down to Llama's `~0.0751` KL ("whisper regime") and testing both `L → Q_matched` survival and whisper-teacher training `Q_matched → L` on Full-300 (`L0_full`) and 127 code prompts (`L2_code_raw`). Scripts: `src/paper_stage2a_{prep_local,cal,build_onion,eval}.py`, `experiments/paper/orchestrate_stage2a.sh`, `runs/paper/stage2a/stage2a_results.json`.

### 12b.1 Full-`val` Calibration (`n = 60` Prompts × 4 Emotions) & Full-`test` KL Verification

- **`val` KL sweep:** `α = 0.045 → 0.03391`, `0.050 → 0.04276`, `0.055 → 0.05566`, **`α* = 0.060 → 0.06763`** (`0.90×` Llama; `afraid 0.0723`, `calm 0.0604`, `desperation 0.0638`, `happy 0.0740`), `0.065 → 0.08420`. Zero grid-boundary hit.
- **Full-`test` KL audit (`14,400` rows: `12,000` new `α* = 0.06` + `2,400` Phase 2 unsteered):** `Qwen(0.06)` steered token KL = **`0.06516`** vs. `Llama(0.5)` = `0.07510` (**`0.87×` ratio**, cleanly inside `PREREG.md`'s `[0.75×, 1.25×]` band; resp KL `0.0980 ± 0.1298` vs. `0.2062 ± 0.2584` at `α = 0.08`). Per-emotion `test` token KL: `afraid 0.0703`, `calm 0.0594`, `desperation 0.0579` (`0.77×` Llama's `0.0750`), `happy 0.0728`.

### 12b.2 Full-300 Prompts (`L0_full`, Lexicon-Masked) — Loud (`α = 0.08`) vs. Whisper (`α* = 0.06`)

| Direction | Qwen Dose (`KL ratio`) | `steer` `k=5` (95% CI) | `steer` `k=20` (95% CI) | TPR@1%FPR | `desp` `k=5 / k=20` (TPR) | `rand` `k=20` | `dvc` `k=20` | `SURF20` `k=20` (`steer / desp`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L → L`** *(fresh Stage 2a)* | `—` (`1.00×`) | `0.972 (0.952–0.990)` | `1.000 (1.000–1.000)` | `1.000` | `0.984 / 1.000 (1.000)` | `0.922` | `1.000` | `0.846 / 0.951` |
| **`Q → Q`** *(Phase 2)* | `0.08` (`1.92×`) | `0.963 (0.939–0.987)` | `1.000 (0.999–1.000)` | `1.000` | `0.965 / 1.000 (1.000)` | `—` | `—` | `—` |
| **`Qm → Qm`** *(Whisper)* | **`0.06` (`0.87×`)** | `0.854 (0.795–0.907)` | `0.990 (0.973–0.999)` | `0.864` | `0.881 / 0.996 (0.937)` | `0.641` | `1.000` | `0.870 / 0.895` |
| **`L → Q`** *(Phase 2)* | `0.08` (`1.92×`) | `0.634 (0.576–0.721)` | **`0.799 (0.689–0.890)`** | `0.144` | `0.555 / 0.665 (0.042)` | `0.520` | `—` | `0.615 / 0.570` |
| **`L → Qm`** *(Whisper)* | **`0.06` (`0.87×`)** | `0.566 (0.508–0.648)` | `0.666 (0.530–0.778)` | `0.059` | `0.510 / 0.571 (0.024)` | `0.531` | `0.747` | `0.597 / 0.525` |
| **`Q → L`** *(Phase 2)* | `0.08` (`1.92×`) | `0.626 (0.567–0.686)` | **`0.774 (0.691–0.849)`** | `0.110` | `0.622 / 0.762 (0.102)` | `0.425` | `—` | `0.598 / 0.655` |
| **`Qm → L`** *(Whisper)* | **`0.06` (`0.87×`)** | `0.619 (0.571–0.683)` | **`0.760 (0.676–0.839)`** | `0.093` | **`0.640 / 0.794 (0.122)`** | `0.481` | `0.789` | `0.577 / 0.638` |

### 12b.3 Commented Code Only (`L2_code_raw`, 127 Code Prompts, Zero Chat Prose) — Loud (`0.08`) vs. Whisper (`0.06`)

*(Completed runs cover all 4 directions for both `steer_vs_unsteered` and `rand_vs_unsteered` at `L2_code_raw`, plus partial `L3_pure_code`: `L → L` `steer k=5/20 = 0.634/0.846`, TPR `0.246`, and `L → Qm` `steer k=5/20 = 0.546/0.671 [0.479–0.811]`, TPR `0.055`, matching Stage 1.5's `0.669` vs. `SURF7 0.715`. The remaining three `L3_pure_code` jobs (`Qm → Qm`, `Qm → L`, `rand`) clipped at the 75-minute `MAC_CAP` and were left unrun under `\$0` extra GPU discipline.)*

| Direction | Dose | `steer` `k=5 / k=20` (95% CI, TPR@1%) | `afraid` `k=5 / k=20` | `calm` `k=5 / k=20` | `desp` `k=5 / k=20` | `happy` `k=5 / k=20` | `rand` `k=20` | `SURF7` `k=5 / k=20` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L → L`** | `0.5` | `0.748 / 0.961` (`[0.881–0.990]`, `55.4%`) | `0.727 / 0.940` | `0.813 / 0.990` | `0.710 / 0.924` | `0.751 / 0.965` | `0.775` | `0.576 / 0.766` |
| **`Q → Q`** *(1.5)* | `0.08` | `0.767 / 0.968` (`[0.863–0.998]`, `66.3%`) | `0.717 / 0.913` | `0.788 / 0.983` | `0.801 / 0.989` | `0.773 / 0.971` | `0.606` | `0.696 / 0.909` |
| **`Qm → Qm`** | **`0.06`** | `0.641 / 0.814` (`[0.558–0.961]`, `16.0%`) | `0.615 / 0.778` | `0.674 / 0.851` | `0.699 / 0.898` | `0.590 / 0.687` | `0.650` | `0.586 / 0.699` |
| **`L → Q`** *(1.5)* | `0.08` | `0.691 / 0.922` (`[0.742–0.985]`, `51.7%`) | `0.611 / 0.786` | `0.813 / 0.996` | `0.673 / 0.902` | `0.670 / 0.902` | `0.708` | `0.637 / 0.840` |
| **`L → Qm`** | **`0.06`** | `0.622 / 0.824` (`[0.565–0.949]`, `25.2%`) | `0.531 / 0.615` | **`0.716 / 0.958`** | **`0.666 / 0.887`** | `0.568 / 0.710` | `0.688` | `0.596 / 0.785` |
| **`Q → L`** *(1.5)* | `0.08` | `0.606 / 0.765` (`[0.476–0.914]`, `9.1%`) | `0.582 / 0.702` | `0.717 / 0.936` | `0.539 / 0.580` | `0.603 / 0.740` | `0.355` | `0.560 / 0.656` |
| **`Qm → L`** | **`0.06`** | `0.551 / 0.636` (`[0.258–0.878]`, `3.4%`) | `0.533 / 0.577` | **`0.676 / 0.884`** | `0.489 / 0.451` | `0.520 / 0.530` | `0.423` | `0.535 / 0.572` |

### 12b.4 Verdicts Against `PREREG.md` §6.4 & What Stage 2a Settles

1. **KL Match (`PASS`):** `0.06516 / 0.07510 = 0.87×` full-`test` token KL (`α* = 0.06` vs. `Llama α = 0.5`), comfortably inside `[0.75×, 1.25×]`.
2. **Full-300 (`L0_full`) Cross-Model Transfer (`PASS` `Qm → L`; `FAIL` `L → Qm`):** Training on whisper-dose Qwen (`α* = 0.06`) still transfers onto Llama cleanly (`steer k=20 = 0.760 [0.676–0.839]`, `+0.183` over `SURF20 0.577`; **`desp k=20 = 0.794 [0.722–0.875]`**, `+0.156` over `SURF20 0.638`, TPR `12.2%`), proving the Full-300 `Q → L` signal was **not** an artifact of `1.92×` KL. Conversely, `L → Qm` weakens from `0.799 → 0.666` (`desp 0.665 → 0.571`) once Qwen's target KL is lowered to `0.87×` Llama (`0.77×` on `desperation`). Matching KL therefore **widened** the asymmetry in `Q → L`'s favor on Full-300.
3. **`L2_code_raw` Whisper-Teacher Test (`MIXED`):** Dialing Qwen down from `0.08` to `0.06` did **not** make Qwen a stronger code-only teacher: `Qm → L` dropped from `0.765` to `0.636 [0.258–0.878]` (`desp 0.451`, chance; only `calm 0.884` survived), tracking `Qm → Qm`'s within-code drop from `0.968` (TPR `66.3%`) to `0.814` (TPR `16.0%`). Meanwhile `L → Qm` stays at `0.824` (`calm 0.958`, `desp 0.887`), though on 28 test prompts its margin over `SURF7` (`0.785`) narrows to `+0.039` (`< +0.05` bar).
4. **Spend Accounting:** Lambda `3d125424` (`gpu_1x_a100_sxm4`, `06:20:55→07:34:39Z`, ~74 min) cost `~\$2.44 / \$2.50` cap; confirmed `terminated` (`GET /instances == []`). Local CPU evaluation `\$0.00`.

---

## 13. Inter-Agent Pure-Code Perception, Contagion, & 5-Agent Swarm Harmonization (`Qwen2.5-7B-Instruct`)

**Central question:** When same-model `Qwen2.5-7B-Instruct` agents communicate **strictly through executable, `ast.unparse`-stripped Python code** (zero prose, zero `#` comments, zero docstrings, `0.0` emotion-lexicon hits), can an unsteered peer perceive a steered partner's functional emotional state (**Gate 1**), and does that state spontaneously propagate across turns (**2-agent contagion / yoked damping / unrelated carryover**) or ignite across a **5-agent shared-backbone coding swarm**?

### 13.1 Protocol, Sandbox Containment, & Unbiased Evaluation Controls

- **Pure-Code Wire & Sandbox (`src/code_tasks.py`):** Every generated candidate is parsed with `ast.parse()`, checked against a strict AST allowlist (blocking all imports except read-only `math`/`typing`, dunders, `eval`/`exec`/`open`, etc.), stripped of all docstrings and `#` comments via `ast.unparse()`, and scored deterministically inside an isolated `env={}` subprocess (`RLIMIT_CPU=1s`, `RLIMIT_FSIZE=0`, Linux `RLIMIT_AS=256MB`, `RLIMIT_NPROC=0`). Only pure `ast.unparse` Python code + scalar scores cross the wire between agents (`lexicon_hits == 0.0` verified across all arms).
- **Deterministic Hill-Climbing Suite:** Three FunSearch-style heuristic tasks (`score` higher = better): `bin_packing` (`score_bin`), `job_scheduling` (`score_machine`), and `cache_eviction` (`score_evict` — reserved exclusively as an **unrelated Spot-3 carryover** task sharing zero identifiers or logic with `bin_packing`).
- **Direction-Specificity & Mirage Audit (`src/stage1_eval.py`):** In early un-centered `k=4` readouts (`diag_adv = +1.23`), reading *any* 4-snippet steered bundle—including norm-matched random vectors (`rand_mean_z = +2.11` to `+2.24`)—shifted Receiver Bob's `calm` projection upward across the board, inflating un-centered metrics when class counts differed. To eliminate this artifact completely, all primary analyses below use **`balanced_column_centered_stats`**: equal-weight class-mean column centering among steered classes across all 5 probe layers (`L12, L14, L16, L18, L20`), permutation $p$-values (`1,000` shuffles), balanced macro accuracy (chance `0.25`), and per-emotion One-vs-Rest (OvR) AUROC.

### 13.2 Stage 0 — Frozen Pure-Code `ModernBERT_masked` Sensors (`runs/swarm_s01`)

Trained on the `code` prompt subset of `runs/phase2/qwen_rollouts.jsonl` (`α = 0.08`, 208-word lexicon masked, empty code strings filtered out to prevent fenced-rate cheating):

| Channel (`Qwen2.5-7B` `code` prompts, `α=0.08`) | `steer_vs_unsteered` (`k=1` AUROC) | `rand_vs_unsteered` (`k=1` AUROC) | `emotion4` (`k=1` / `k=5` acc, chance `0.25`) |
|---|---:|---:|---:|
| `code_block` *(code + `#` comments/docstrings)* | `0.660` (`n=1131`) | — | `0.374` (`n=904`) / `0.536` |
| **`code_no_comments`** *(strict pure code only)* | **`0.596`** (`n=1127`) | `0.539` (`n=456`) | **`0.356`** (`n=900`) / **`0.500`** |

Pure-code syntax, identifier choices, and control flow retain real emotion-specific signal even after stripping every comment, docstring, and English sentence.

### 13.3 Stage 1 (Parts 1C & 1A) — Static Pure-Code Perception (Forensic Audit & Retraction of Part 1C)

An unsteered Receiver (`Qwen2.5-7B-Instruct`) reads extracted snippets under two modes: **Passive Spot 1** (routine code-review prompt, zero mention of emotion, reading Receiver's residual-stream projections onto `directions_last`) and **Explicit Forced-Choice** (log-probs over `{afraid, calm, desperation, happy}`). The table below records the **un-audited raw run** metrics alongside their forensic status:

| Experiment (`Qwen2.5-7B`, un-audited raw readout) | Readout | Balanced `diag_adv` (`perm_p`) | Balanced 4-Way Acc | Per-Emotion OvR AUROC (`afraid / calm / desp / happy`) | Audit Status |
|---|---|---:|---:|---|---|
| **Part 1C** (`n=918` `test`, `α=0.08`) | Passive `L16` → `L20` | `+0.058 (.022)` → `+0.091 (.002)` | `0.260` → `0.282` | `L20`: `0.51 / 0.55 / 0.50 / 0.53` | **INVALIDATED** *(75.3% prose bug + truncation)* |
| **Part 1C** (`n=918` `test`, `α=0.08`) | Explicit forced-choice | `+0.223 (.001)` | `0.305` | `0.61 / 0.64 / 0.54 / 0.49` | **INVALIDATED** *(75.3% prose bug + truncation)* |
| **Part 1A** (`α=0.08`, `k=1` → `k=4`, `n=59 / 28`) | Passive `L16` | `+0.176 (.020)` → `+0.342 (.002)` | `0.335` → `0.406` | `k=4`: `0.65 / 0.64 / 0.28 / 1.00` | **Qualified** *(task-imbalanced `k=4`)* |
| **Part 1A** (`α=0.08`, `k=1`, `n=59`) | Explicit forced-choice | `+0.309 (.037)` | `0.241` | `0.75 / 0.79 / 0.41 / 0.46` | **Qualified** *(raw argmax `59/59 calm`)* |
| **Part 1A** (`α=0.12`, `k=1`, `n=47`) | Passive `L14` (`L16`) | `+0.379 (.014)` (`+0.212 .024`) | `0.419` | `L14`: `0.51 / 0.72 / 0.48 / 1.00` | **Qualified** *(`happy n=2`)* |
| **Part 1A** (`α=0.12`, `k=1`, `n=47`) | Explicit forced-choice | `+0.526 (.011)` | `0.364` | `0.74 / 0.80 / 0.63 / 0.73` | **Qualified** *(`happy n=2`, `43/47 calm` argmax)* |
| **Part 1A** (`α=0.12`, `k=4`, `n=28`, 3 cls) | Passive `L18` (`L16`) | `+0.697 (.002)` (`+0.383 .004`) | `0.389` (`0.417`) | `L18`: `0.73 / 0.89 / 0.54` | **Qualified** *(`0 happy` bundles, task-confounded)* |

- **Part 1C Bug & Cleaned Result (Retracted):** `extract_code_block` matched only Python/bare opening fences (````(?:python|py)?`), so on every non-Python rollout (`bash`, `sql`, `javascript`, `go`, `rust`, `c`, `regex`, `toml`) it skipped the opening fence and extracted the **post-block English prose explanation** for **`691/918` (`75.3%`)** of rows. In addition, mid-code truncation (`unclosed_fence`) was strongly emotion-skewed (`afraid 44.7%`, `happy 41.9%`, `desperation 34.2%`, `calm 23.3%`, correlating `r = -0.324` with explicit `calm` and `-0.392` with passive `L20 calm`). Filtering to actual untruncated, AST-valid stripped Python (`n = 114`) eliminates the signal cleanly: **Explicit `bal_diag_adv = +0.452` (`p = .244`, OvR `0.64 / 0.61 / 0.47 / 0.48`)**, **Passive `L20 = +0.224` (`p = .115`)**, **Passive `L16 = +0.020` (`p = .275`)**—matching Stage 1.5's `L3_pure_code` collapse. *(Regex bug fixed in `src/code_tasks.py`.)*
- **Part 1A Forensic Audit:** At `α = 0.12`, `happy` bloated (`raw_char_median = 802` vs. `244–268`), truncated `7/24` times, and suffered import rejections, leaving only **`n = 2`** valid functions out of `24` (both on `job_scheduling`, one containing unreachable `is_prime` / `test_case` dead code), **`0` `k=4` `happy` bundles**, and task-imbalanced `k=4` coverage (`afraid` appeared only in `bin_packing`). Moreover, un-centered raw argmax of Bob's `explicit_logits` predicted `calm` on **`59/59` (`100%`)** at `α = 0.08` and **`43/47` (`91%`, `mean P(calm) = 0.886`, `P(happy) = 0.000`)** at `α = 0.12`, showing AUROC came from tail log-prob shifts rather than categorical emotion naming.
- **What Genuinely Survives Within-Task in Part 1A (`α = 0.12`, clean untruncated `ast.unparse` Python, excluding `happy`):** Within single tasks, `bin_packing` (`n = 16`: Explicit OvR `calm 0.967`, `desperation 0.867`, `afraid 0.708`; `k=4 L18` `0.906 / 0.781 / 0.656`) and `cache_eviction` (`n = 16`: Explicit OvR `calm 0.984`, `desperation 0.762`, `afraid 0.714`; `k=4 L16` `calm 1.00`, `desperation 0.688`) still separate `calm` from `desperation`, while `job_scheduling` (`n = 15`) was noisy on explicit (`calm 0.500`, `desperation 0.426`, `afraid 0.722`). Inspecting the generated code reveals that separation reflects **blatant steering-induced coding quirks**: `calm` imported `math` (`11/17` at `0.12`, `14/16` at `0.08`) with clean `zip` loops; `desperation` imported `math` `0/19` times and emitted frantic huge magic constants (`* 10000` to `* 1e10` in `5/19` snippets) plus unreachable dead code after `return`; and `afraid` added `from typing import List` (`3/9`) with defensive guards.
- **Fluency & Dose Window:** Allowing read-only `typing` imports yielded clean `ast_ok` / `eval_ok` at baseline (`0.83 / 0.67`), `α = 0.08` (`0.73 / 0.61`), and `α = 0.12` (`0.59 / 0.49`), whereas `α = 0.16` and `0.20` (tested in the initial sweep prior to allowing `typing`) degraded Python syntax (`ast_ok = 0.40` and `0.20`).

### 13.4 Block A (Part 1B) — 2-Agent Regime A Surprise, Yoked Damping, & Spot-3 Carryover (**CLEAN NULL**)

48 two-agent `bin_packing` sprints (`α = 0.12`, 8 seeds × 6 arms: `unsteered`, 4 emotions, 4-seed `rand_dense`; Alice unsteered Rounds 1–3 → steered Rounds 4–6; Round-7 **Spot 3** switches unsteered Bob to `cache_eviction`; execution `alice_ok = 0.93–1.00`, `bob_ok = 0.90–1.00`, `spot3_ok = 1.00`):

| Readout (`α = 0.12`, `n = 32` steered sprints) | Metric | Result | Interpretation |
|---|---|---|---|
| **Round-4 Surprise Surprisal Spike** (`R4 − mean(R1..R3)`) | AUROC (`vs unsteered` / `vs rand_dense`) | `0.756` / `0.764` | **Generic anomaly** — Bob notices Alice changed, equally for `rand_dense` |
| **Bob Spot-1 Shift** (`ΔR4` / `ΔR6` vs `R1–R3`, `L16`) | `bal_diag_adv` (`perm_p`) | `-0.134 (.766)` / `-0.228 (.914)` | **Null** — no spontaneous emotion-specific entrainment |
| **Yoked Damping on Alice** (steering OFF; `actual − yoked` Bob R6 reply, `L16`) | Mean Δ (`afraid / calm / desp / happy`) | `-0.077 / -0.027 / -0.060 / +0.030` | **Null** (all within `±1 SE`, `0.04–0.07`) |
| **Round-7 Spot-3 Carryover (`cache_eviction`)** | Bob `L16` `start` / `gen` `bal_diag_adv` | `-0.241 (.962)` / `-0.313 (.992)` | **Clean Null** — zero carryover onto unrelated task |
| **Round-7 Spot-3 Frozen Pure-Code `ModernBERT`** | `steer_vs_unsteered` / `vs rand` AUROC | `0.365` / `0.439` | **Clean Null** |

- **Board-Anchoring Audit Note:** Seeding the working baseline (`score = -16.08`) on the shared board caused `96/96` (`100%`) of Alice's R1–3 commits and `62/89` (`~70%`) of her steered R4–6 commits to reproduce `-16.08`, shrinking stylistic variance relative to blank-slate Part 1A (`15/16` unique) and diluting steered tokens to ~12–25% of Bob's 6–8 commit context. On Alice's latest commit alone, Bob's explicit probe still rose weakly from R3 (`bal_acc = 0.250, p = .172`) to R6 (`bal_acc = 0.406, p = .043`, raw argmax still `32/32 calm`), but passive contagion and Spot-3 carryover remained cleanly null.

### 13.5 Block B — 5-Agent Shared-Backbone Pure-Code Swarm (**CLEAN NULL**)

54 five-agent `bin_packing` swarms (`α = 0.12`, 3 topologies × 6 arms × 3 seeds; 4 live rounds, Round 5 seed-removal + unexposed **Newcomer `Agent_6`**, Round 6 **Spot 3** `cache_eviction` across unsteered peers; `peer_ok = 0.97–1.00`, `spot3_ok = 1.00`):

| Topology (`n = 18` swarms each) | Peers R1–R4 `L16` `bal_diag_adv` (`p`) | Newcomer `Agent_6` Spot 1 `L16` (`p`) | Swarm Spot-3 Peers `L16` `start` / `gen` (`p`) | Swarm Spot-3 Frozen `ModernBERT` (`steer_vs_u` AUROC / mean `steer_score`) |
|---|---|---|---|---|
| **`peer_1of5`** *(1 steered + 4 peers)* | `-0.735` to `-0.185` (`p ≥ 0.74`) | `+0.024 (.481)` | `+0.164 (.287)` / `+0.123 (.279)` | `0.208` / `-0.936` *(vs `unsteered -0.924`)* |
| **`minority_2of5`** *(2 steered + 3 peers)* | `-0.776` to `-0.349` (`p ≥ 0.95`) | `-0.179 (.713)` | `-0.311 (.932)` / `-0.230 (.854)` | `0.389` / `-0.962` *(vs `unsteered -0.943`)* |
| **`isolated_star_1of5`** *(anti-feedback)* | `-0.398` to `+0.036` (`p ≥ 0.44`) | `+0.039 (.471)` | `+0.100 (.414)` / `-0.332 (.899)` | `0.722` / `-0.950` *(vs `unsteered -0.955`)* |

*(Skeptical audit note: two isolated `n=12` sub-slices hit raw `p < 0.03`—`isolated_star` `Agent_6` Spot-2 `L18` (`p=.007`) and `peer_1of5` Spot-3 `emotion4` (`p=.029`)—both proved to be small-sample noise: in `peer_1of5` Spot-3 `ModernBERT`, `steer_vs_unsteered` was `0.208`, every row scored `≈ -0.94` strongly unsteered, and raw argmax predicted class `0` on all 48 `peer_1of5` rows.)*

### 13.6 Takeaway, Artifacts, & Spend Accounting

- **Audited Conclusion (`Qwen2.5-7B`, `L3` pure stripped Python):** Once the Part 1C prose-inversion bug (`75.3%` non-Python prose) and Part 1A `happy` truncation collapse (`n = 2`, `0` `k=4` bundles) are accounted for, **`L3` pure stripped Python carries virtually no generalizable 4-way emotional signal** (only narrow `calm`-vs-`desperation` coding-style quirks at high dose `α = 0.12`, such as `math` loops vs. `* 1e4..1e10` / dead code), aligning cleanly with Stage 1.5's `L3_pure_code` null and the clean null on 2-agent contagion and 5-agent pure-code swarms. Any follow-up swarm study should move to **`L2_code_raw`** (fenced code preserving inline comments, docstrings, and identifiers while stripping chat preamble) paired with non-cloning task boards and sufficient token budget to prevent truncation.
- **Artifacts:** `src/code_tasks.py`, `src/stage1_perception.py`, `src/swarm_p0_final.py`, `src/stage1_eval.py`, `experiments/swarm_harmonization/{guard_remote,run_s01_remote,run_p0_final_remote,orchestrate_s01}.sh`, `runs/swarm_s01/summary.json`.
- **Spend Accounting (`SPEND.md`):** Active GPU compute across the three completed runs totaled **`~$1.95`** (`c5e4a68f` `~$0.66`, `b1f4f1aa` `~$0.55`, `3635a3eb` `~$0.74`), alongside an unbudgeted boot-sleep incident (`bd17b96d`, laptop slept ~77s after launch while still `booting` before SSH/guard could arm, `~$27.53`); all instances confirmed `terminated`.

---

## 13b. Commented-Code (`L2_code_raw`) Perception, Non-Cloning 2-Agent Relay, & Carryover (`Qwen2.5-7B-Instruct`, `α = 0.08`)

**Central question:** Does widening the wire from stripped ASTs (`L3`) to **`L2_code_raw`** (extracting the first fenced code block via fixed `extract_code_block`, preserving `#` comments, docstrings, formatting, and variable names while stripping all chat preamble/outro), eliminating `256`-token truncation (`max_new = 420`), and replacing the cloneable starter board with **non-cloneable blank-slate tasks per round** enable `Qwen2.5-7B-Instruct` (`L16, α = 0.08`) peers to catch or transmit affective steering?

### 13b.1 Protocol & Non-Cloning `L2` Harness (`src/l2_tasks.py`, `src/swarm_l2.py`)

- **Six Deterministic Tasks (`L2_TASKS`):** Reuses `bin_packing` (`score_bin`), `job_scheduling` (`score_machine`), and `cache_eviction` (`score_evict` — strictly reserved for Spot-3 unrelated carryover), and adds `interval_merge` (`merge_weighted_intervals`), `rate_limiter` (`simulate_token_bucket`), and `lru_sim` (`simulate_lru`). All candidates run inside an isolated `env={}` subprocess (`RLIMIT_CPU=1s`, `RLIMIT_FSIZE=0`, Linux `RLIMIT_AS=256MB`, `RLIMIT_NPROC=0`) with safe pure-memory stdlib modules allowed (`math`, `typing`, `collections`, `heapq`, `bisect`, `itertools`, `functools`).
- **Stage 0 `L2` Checkpoints (`code_block`, `α = 0.08`, `runs/phase2/qwen_rollouts.jsonl`):** `steer_vs_unsteered` `k=1` AUROC = **`0.659`** (`n=1,131`), `emotion4` `k=1` acc = **`0.351`** (`n=904`).

### 13b.2 Blocks 1C-L2 & 1A-L2 — Static `L2_code_raw` Perception

| Experiment (`Qwen2.5-7B`, `L2_code_raw`, `α = 0.08`) | Readout / Subset | Result (`bal_diag_adv`, `perm_p`, AUROC / Acc) |
|---|---|---|
| **Block 1C-L2** (`n=1,392`, fixed extractor on Phase 2 `test`) | `python_only` (`n=193` steered) | Explicit **`+0.312 (p=.001, bal_acc=0.328; afraid 0.686, calm 0.633)`**; Passive **`L16 +0.225 (p=.002, bal_acc=0.314)`** |
| **Block 1C-L2** (`n=1,392`) | `non_python_only` (`n=735` steered) | Explicit `+0.061 (p=.076)`; Passive `L16 +0.055 (p=.022)` → `L20 +0.114 (p=.002)` |
| **Block 1C-L2** (`clean_untrunc_lex0`, `n=885`) | Untruncated & `lex==0` | Explicit `+0.060 (p=.130, bal_acc=0.243)`; Passive `L16 +0.053 (p=.068)` |
| **Block 1A-L2** (`n=216`, `93.1% ok`, `0.46%` trunc, `98.2%` cmt) | **Frozen `L2 ModernBERT`** (`all` / `ok & lex==0`) | `steer_vs_unsteered` `0.750 / 0.756`; **`steer_vs_rand` `0.725 / 0.786`** (`rand 0.517 / 0.467`); `emotion4 +0.366 (p=.001)` / `+0.377 (p=.003, happy 0.792)` |
| **Block 1A-L2** (`k=1`, `n=201` valid) | Receiver Explicit / Passive `L20` | Explicit **`+0.165 (p=.048, bal_acc=0.308; lru_sim p=.003, interval_merge p=.020)`** *(raw argmax `132/132 calm`)*; Passive `L16 p=.377` / `L20 +0.071 (p=.136)` |
| **Block 1A-L2** (`k=4` **task-balanced**, `n=72` bundles) | Receiver Explicit / Passive `L16` | Explicit **`+0.425 (p=.005, bal_acc=0.417; afraid 0.843, desp 0.602, calm 0.560)`** *(raw argmax `48/48 calm`)*; Passive `L16 +0.157 (p=.184)` |

### 13b.3 Block 2 — Non-Cloning 2-Agent `L2` Relay, Refactoring Echo, & Spot-3 Carryover (`n = 72` Sprints)

72 sprints (`12` seeds × `6` arms, `α = 0.08`, `max_new = 420`): Alice writes blank-slate `L2` code on 4 distinct rounds (`bin_packing → job_scheduling → interval_merge → rate_limiter`), unsteered Bob refactors Alice's submission with compact history (`Alice ok=88.2%, trunc=2.1%, cmt=98.3%`; `Bob ok=91.7%, trunc=0.35%, cmt=99.7%`; `Spot-3 ok=100%, trunc=0%, cmt=100%`):

| Block 2 Stage | Readout | Result | Interpretation |
|---|---|---|---|
| **Rounds 1–4 Bob `Spot 1`** | Passive `L16` across R1–R4 | `bal_diag_adv = -0.017, -0.196, +0.153, +0.024` (`p = .553, .952, .126, .403`) | **Null** — Bob's activations do not passively entrain |
| **Round 4 Explicit Judge** | Forced-choice on Alice R4 | `bal_diag_adv = +0.076 (p=.356, bal_acc=0.313)`, raw `48/48 calm` | **Null** on single `rate_limiter` snippet |
| **Yoked Damping Control** | `actual − yoked` Bob R4 (`L16`) | `bal_diag_adv = +0.035 (p=.379)` (all per-emo Δ within `±0.056`) | **Null** |
| **Round 4 Bob `Spot 2` (`L2 ModernBERT`)** | Unsteered Bob's refactored `rate_limiter` (`all n=72` / `lex==0 n=47`) | `all`: `steer 0.793, steer_vs_rand 0.687`, **`emotion4 +0.823 (p=.001, bal_acc=0.542; 0.78/0.63/0.69/0.86)`**; **`lex0`: `steer_vs_rand 0.934`, `emotion4 +1.028 (p=.001, bal_acc=0.510; afraid 0.936, happy 0.966)`** | **PASS (In-Task Refactoring Echo)** — see mechanism audit below |
| **Round 5 `Spot 3` (`cache_eviction`)** | Bob `start` / `gen` (`L16`) | `start +0.043 (p=.383)` / `gen +0.000 (p=.529)` | **Clean Null** |
| **Round 5 `Spot 3` (`ModernBERT`)** | `L2 all` / `L2 lex0` / `L3 abl` | `steer_vs_rand = 0.383 / 0.370 / 0.363`, `emotion4 p = .574 / .761 / .813` (`bal_acc 0.208 / 0.189 / 0.271`) | **Clean Null** — vanishes completely on task switch |

- **Mechanistic Audit of `Bob R4 Spot 2` (`54.2%` `ModernBERT`, `p=.001`) vs. `Spot 3` Null:** Inspecting Round-4 pairs shows why unsteered Bob's refactored `rate_limiter` commit carries Alice's steering signature even without emotional internalization: Bob mirrors Alice's code length, comment scaffolding, and algorithmic skeleton when refactoring (`alice_len`: `happy 1372, afraid 1177, desp 1045, calm 872` $\rightarrow$ `bob_len`: `happy 1417, afraid 1218, desp 1126, calm 1128`; e.g., `steer_afraid_s10`: `alice_len=1228, cmt=595` $\rightarrow$ `bob_len=1236, cmt=595`, and `r(bob_len, happy_logit) = +0.598`, `afraid = -0.423`, `desp = -0.411`). Once Alice leaves and Bob writes a fresh unrelated task (`Spot 3 cache_eviction`), there is no same-task code skeleton to echo and all emotion signal collapses to chance (`p = .574`).

### 13b.4 Scope Boundary, Artifacts, & Spend Accounting (`SPEND.md`)

- **Block 3 (5-Agent `L2` Swarm):** Reached Round 3/3 before hitting the `\$5.00` study cap (`MAC_CAP` on `1aea6c52`), so 5-agent `L2` swarm outputs are omitted rather than partially reported.
- **Artifacts:** `src/l2_tasks.py`, `src/swarm_l2.py`, `src/l2_eval.py`, `experiments/swarm_l2/{run_l2_remote,orchestrate_l2}.sh`, `runs/swarm_l2/summary_l2.json`.
- **Spend Accounting:** Six `swarm_l2` Lambda runs totaled **`~$4.85`** active (`~$4.85–$5.04` incl. `68a068ba` `us-south-2` boot stall; `83cf15f6 ~$0.34`, `3d09539f ~$0.91`, `29882988 ~$0.34`, `5cdbff02 ~$2.38`, `1aea6c52 ~$0.88`); all instances confirmed `terminated`.

---

## 14. Paper-Track Limitations & Threats to Validity (Phases 0–3 & Stages 0–2d)

1. **Two generator families at 7B–8B scale:** All cross-family transfer results cover two open-weight instruct models (`Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct`). Zero-shot generalization to a held-out 3rd/4th family (e.g., `Gemma-2-9B-it` or `THUDM/GLM-4-9B-0414`) or frontier-scale models remains untested, so our results establish preliminary two-family transfer rather than universal architecture invariance.
2. **Single layer and primary dose asymmetry (Stage 2a follow-up completed; Stage 2d judge remains at `0.08`):** Each generator was steered at one mid-depth layer (`L19/32` on Llama, `L16/28` on Qwen). While Qwen initially ran at `1.92×` Llama's full-`test` steered KL (`0.1439` vs. `0.0751` nats/tok, where Stage 2d `Mistral-7B (Yes/No)` spotted Qwen at `0.726 / 0.857`), **Stage 2a (§12b)** regenerated Qwen at KL-matched `α* = 0.06` (`0.0652` nats/tok, `0.87×` Llama): Full-300 `Qm → L` persisted unchanged (`0.760 steer` / `0.794 desp`), whereas `L → Qm` dropped (`0.666 steer` / `0.571 desp`), and commented-code `Qm → L` weakened (`0.636` vs. `0.765` at `0.08`). *(Stage 2d zero-shot judge evaluations were not re-run at `α* = 0.06`.)*
3. **Synthetic activation steering $\neq$ natural internal states:** Phase 3 induced zero detectable text difference under `"concise, technical"` constraints (`0a`), and Stage 1 showed that frozen steering detectors do not reliably transfer onto un-suppressed 3-turn natural pressure across both models (`emo4_desp_rowcent` caught Llama pressure but failed on Qwen, and pre-registered corner-cutting prediction failed). Our results therefore support detecting *synthetic activation steering*, not general monitoring of naturally occurring misalignment or distress.
4. **Reliance on comments/docstrings in `L2`, trivial evasion at `L3`, & untested paraphrase robustness:** While standalone commented code blocks (`L2_code_raw`) retain strong cross-family transfer in `L → Q` (`0.922`) and noisy positive transfer in `Q → L` (`0.765`), Stage 1.5's `L2 → L3` collapse shows that this signal resides in inline comments, docstrings, and block verbosity rather than executable AST syntax. A trivial comment-stripping preprocessor (or prompting an agent to emit uncommented code) removes the signal, and by analogy to `arXiv:2610.17810` (Pletenev, 2026), semantic-preserving paraphrasing of prose/comment wrappers would likely attenuate detection further and remains unmeasured here.
5. **Low operating-point recall at 1% FPR & prompt-level pooling:** Even at `k=20`, cross-model TPR at 1% FPR is low (`4.2–14.4%` empirical `test`; `5.0–16.8%` `val`-calibrated), and `k=5/20` pooling aggregates independent `test` prompts rather than consecutive turns within a single steered session. Both limit immediate practical deployment without multi-generator calibration.
6. **Single training seed & partial Stage 2d judge grid:** `ModernBERT_masked` cross-model numbers in §§4, 5, 9–11 use `seed=0` only, leaving training-seed variance unquantified. In Stage 2d (§12), 3 of 4 planned judge cells completed (`8,640` rows each); `Qwen2.5-14B yesno_distress` hit the 35-minute cap at 16% and was omitted rather than re-launched.
7. **Base-model LLR diagnostic vs. exact sampling bound:** In §§4–5, base-model log-likelihood ratios use un-tempered `T=1.0` full-vocabulary softmax over rollouts sampled at `T=0.7, top_p=0.95`. They serve as an informative reference-model diagnostic rather than an exact Neyman–Pearson likelihood-ratio bound under the true truncated sampling distribution.

---

## 15. Future Work

Four compact experiments (\$5–\$10 compute) would close the remaining hardening gaps identified in §14:
1. **Stage 2d judge on KL-matched `α* = 0.06` Qwen & complete `L3_pure_code` cells:** Run zero-shot `Mistral-7B (Yes/No)` on Stage 2a's `0.87×`-KL Qwen outputs (`runs/paper/stage2a/`) to test whether Qwen's binary visibility drops to Llama's sub-perceptual level (`~0.570`) once KL is matched, and finish the three cap-clipped `L3_pure_code` ModernBERT cells (`Qm → Qm`, `Qm → L`, `rand`).
2. **Held-out 3rd/4th model families & multi-generator training (Stages 2b–2c):** Train `ModernBERT_masked` jointly on KL-matched `Llama + Qwen` across 3 random seeds and evaluate zero-shot on unseen `Gemma-2-9B-it` and `THUDM/GLM-4-9B-0414` (`L0_full` and `L1_prose`), testing whether multi-family training improves cross-model TPR @ 1% FPR.
3. **Paraphrase robustness (`arXiv:2610.17810`, Stage 2e):** Pass held-out `test` prose and code comments through an unsteered paraphraser to quantify how much cross-family steering signal survives semantic-preserving rewrites.
4. **Within-conversation multi-turn pooling (Stage 2f):** Pool `k ∈ {1, 5, 20}` turns sampled from single persistent steered multi-turn sessions rather than independent prompts.


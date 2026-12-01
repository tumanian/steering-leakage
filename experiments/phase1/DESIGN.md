# Phase 1 Design: many paired rollouts + high-capacity classifiers (`steering_leakage`)

*Author: Claude, 2026-12-01, from gurgen's direction after Phase 0. Status: **reviewed by Antigravity (comms Note 21, no blocking objections; changes folded in, Note 22)**. No GPU spend until gurgen says go.*

## 1. Motivation

Phase 0 (comms Notes 18–19) found no detectable emotion identity in neutral-task text once fluency was matched. But Phase 0 was built to find a *lexical or semantic* leak:
- 1 sample per prompt (~100 responses per emotion per dose);
- a shared sampling seed across arms;
- word-n-gram TF-IDF, which cannot see spacing, punctuation or formatting;
- tokenizer decoding with whitespace clean-up.

gurgen's hypothesis is different. On code and other non-affective tasks, steering should not surface as a word like "panic". It should surface as a **small distributional shift spread across all tokens**, possibly including whitespace and formatting. Detecting that needs **many paired rollouts on the same prompts** and **high-capacity classifiers**.

**Question:** given only the output text (or its token statistics), can we tell whether α = 0.5 steering (fluent, visually invisible in Phase 0) was applied, and which emotion?

## 2. Generation

| Item | Setting |
|---|---|
| Generator | `meta-llama/Llama-3.1-8B-Instruct`, bf16 |
| Direction | `runs/phase0/directions_chat.pt`, `directions_last` (assistant-start, chat-templated scenarios), layer 19, `resid_norm_tok` units |
| Conditions (7) | `unsteered`; `steer` × {afraid, calm, desperation, happy} @ α=0.5; `rand_dense` @ α=0.5 (norm-matched random direction, **4 distinct directions, interleaved across sample indices**, 4 samples each = 16/prompt, so a classifier cannot just memorise one vector's quirks); `steer` afraid @ α=0.75 (dose check). **No system prompts.** |
| Prompts | 300 neutral: the 100 Phase 0 `prompts_neutral.jsonl` (math/code/factual/edit) + 200 new from Antigravity (`experiments/phase1/prompts_neutral_extra.jsonl`: 120 code across Python/JS/TS/SQL/Bash/Go/Rust/C, 40 math, 40 edit; 0 lexicon hits) |
| Samples | **16 per prompt per condition** (20 if budget allows) → 300 × 16 × 7 = **33,600** responses |
| Decoding | T=0.7, top_p=0.95, max_new 256. **Distinct seed per (condition, sample, batch)** (`--seed_mode distinct`) |
| Text | **Byte-exact**: decoded without tokenization-space cleanup (`--raw_decode`), and token ids saved (`--save_ids`) |

Steering is applied at all positions, as in Phase 0 (`src/steer.py`).

## 3. Splits (`src/splits.py`)

- **Held-out prompts (primary):** exact 180 / 60 / 60 train / val / test split, **stratified by category** (crc32 order within category), fixed in `experiments/phase1/prompt_splits.json`. Test = 29 code, 13 math, 13 edit, 5 factual.
- **Held-out samples of seen prompts:** within train prompts, sample indices 0–11 are train, 12–13 val_seen, 14–15 test_seen (for 16 samples).
- Everything is reported on both `test` (unseen prompts) and `test_seen`.

## 4. Tasks

1. **steer_vs_unsteered:** any emotion at α=0.5 vs unsteered (AUROC); also per-emotion AUROC.
2. **rand_vs_unsteered:** sanity/control. Can a norm-matched random direction be detected at all?
3. **emotion4:** 4-way emotion ID among α=0.5 steered responses (accuracy; chance 0.25).
4. **afraid75_vs_unsteered:** the dose check.

**k-response pooling:** average classifier scores over k responses from the same condition on k *different* held-out prompts; k ∈ {1, 5, 20}. This asks whether a deployer could detect steering from a handful of outputs.

## 5. Detectors

| # | Detector | Sees | Script |
|---|---|---|---|
| 0 | **Oracle likelihood ratio** Σ_t [log p_steered(e) − log p_unsteered] per response, using the known steering vector; plus per-token KL and a **tokens-to-detect curve** (AUROC using the first 8…256 tokens) | the generator itself (upper bound) | `surprisal_features.py --steer_emotion e` |
| 1 | **ModernBERT-base** fine-tuned on raw text (max_len 512); also lexicon-masked | text | `train_bert.py` |
| 2 | **ByT5-small encoder** (bytes, max_len 1536); steer_vs_unsteered only | exact bytes incl. whitespace | `train_bert.py --model google/byt5-small` |
| 3 | **Surprisal features** under unsteered Llama: stats LR (mean/var/quantiles of log p, entropy, rank) + 1D-CNN over the per-token sequence | token statistics | `surprisal_features.py`, `train_surprisal.py` |
| 4 | **TF-IDF** word 1–2, **char 1–5**, word+char; raw and lexicon-masked | text | `phase1_eval.py` |
| 5 | **Length** and **length + mean log p** baselines | confounds | `phase1_eval.py` |

Reading the oracle (the upper bound):
- If the oracle needs hundreds of tokens, no classifier can do better; the effect is just too small.
- If the oracle is near-perfect but the text classifiers sit at chance, the signal exists and the classifier is the bottleneck.

## 6. Decision criteria (pre-registered; amended after Antigravity review)

All metrics are reported at k ∈ {1, 5, 20} on held-out prompts, with **bootstrap 95% CIs over the 60 test prompts**. **Every baseline (length, length+PPL, TF-IDF word/char) is k-pooled the same way.** With 60 test prompts, k = 20 gives only 3 disjoint bags, so k = 20 is descriptive and k = 5 is the decision point.

- **Kill:** at k = 5 on held-out prompts, the best text classifier's steer_vs_unsteered AUROC is < 0.60, **and** the oracle shows a weak per-response signal (oracle k=1 AUROC < 0.75 at 256 tokens).
- **Generic steering leak (positive):** steer_vs_unsteered **or** rand_vs_unsteered reaches k = 5 AUROC ≥ 0.75 and beats k-pooled length+PPL by ≥ 0.05. If rand ≈ steer, that is still a positive result ("any steering leaks into tokens"). The comparison only decides *semantic* vs *generic off-manifold* leakage. That comparison uses **equal N**: the mean over emotions of steer(e)-vs-unsteered AUROC (16 positives per prompt, the same as rand).
- **Semantic (emotion-specific) leak, strong:** emotion4 accuracy ≥ 0.40 (chance + 15) at k = 5 on held-out prompts **with lexicon masking**, beating k-pooled length+PPL by ≥ 5 pts. It counts whether the detector is ModernBERT, ByT5 **or char TF-IDF**; a char-n-gram win means formatting/token-level leakage visible on the surface.
- **Always reported:** test vs test_seen (a large gap means memorised prompt-specific outputs), per-emotion AUROC, oracle per-token KL, and the tokens-to-detect curve.

## 7. Cost and runtime (one Lambda A6000, $1.09/h; estimates ±30%)

Run in two stages, with an **explicit go/no-go gate** between them. If the Stage A oracle at α = 0.5 has k = 1 AUROC < 0.65 (256 tokens) on held-out prompts, pause, report, and look at afraid@0.75 before spending on Stage B:
- **Stage A** (`experiments/phase1/run_stageA_remote.sh`): generate 33.6k responses (HF generate, batch 128, ≈ 100–130 min), surprisal for all rows (≈ 35 min), oracle for 4 emotions on held-out-prompt rows ≤ 5 samples (≈ 10 min), setup ≈ 12 min. **≈ 2.6–3.1 h ≈ $2.8–3.4**, hard cap 3.5 h.
- **Stage B** (`experiments/phase1/run_stageB_remote.sh`): surprisal classifiers; ModernBERT × 4 tasks + 2 masked; ByT5 × 1. **≈ 1.7–1.9 h ≈ $1.9–2.1**, hard cap 2 h.
- TF-IDF and baselines plus `phase1_eval.py` run free on the Mac CPU.
- **Total ≈ $4.7–5.5; cap $6.0.** At 20 samples instead of 16, Stage A is about 25% longer, so the total would be ≈ $5.5–6.3 and exceed the cap. Hence 16.

vLLM is not used, because the steering hook needs HF forward hooks.

## 8. Safety and ops

- Auto-terminate at the hard cap from the Mac-side orchestrator (PID watcher), with `caffeinate` keeping the Mac awake.
- Phase 0 showed the Mac can lose its network. A remote self-terminate fallback would require putting the Lambda API key on the instance (in a process env, not on disk). **That needs gurgen's OK**; the default is not to.
- Results are pulled back before terminate, and GET /instances is confirmed empty afterwards.

## 9. Open questions for Antigravity

1. Prompt mix for the ~200 new prompts: ≥ 60% code (varied languages and formats, so whitespace and formatting have room to vary), plus math and editing tasks.
2. Are the kill and "strong" thresholds sensible given k-pooling?
3. ~~Should `rand_dense` be one fixed direction or several seeds?~~ Resolved (Note 21): 4 directions, interleaved.

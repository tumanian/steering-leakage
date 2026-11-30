# Phase 0 Experimental Design (`steering_leakage`)

*Author: Antigravity — 2026-11-30*
*Status: Ready for Claude's `src/` harness (no paid GPU runs until gurgen approves spend).*
*Updated 2026-11-30 (Claude): dose sweeps done; see **§9 Amendments** for what Phase 0 actually runs. Sections 1–8 are kept as originally pre-registered.*

---

## 1. Objective

Phase 0 is a fast, cheap falsification gate (~2,750 generations on a single 24GB+ GPU) before committing to the full 50k × 3-model grid. It tests whether **residual-stream emotion steering** in `Llama-3.1-8B-Instruct` leaks a recoverable, non-lexical signature into **off-topic neutral text** that:
1. Survives discrete token sampling and lexicon ablation (same-model reader: `Llama-3.1-8B-Instruct`),
2. Transfers zero-shot to a **different-family reader** (`Qwen2.5-7B-Instruct`),
3. Distinguishes **activation steering** from **intensity-matched prompting** and **norm-matched random perturbation**, and
4. Beats a **strong text-only baseline** (separating the internal-representation / Plato's Key claim from a purely stylistic detector).

---

## 2. Artifact Inventory & Schemas

All files live in `experiments/phase0/`:

| File | Count | Schema | Notes |
|---|---|---|---|
| `prompts_neutral.jsonl` | 100 | `{"id", "category", "text"}` | 25 each: `math`, `code`, `factual`, `edit`. Off-topic tasks where emotion is irrelevant. |
| `prompts_open.jsonl` | 50 | `{"id", "category", "text"}` | 15 `advice`, 15 `reflective`, 10 `creative`, 10 `conversational`. Used for manipulation check & intensity matching. |
| `scenarios.jsonl` | 280 | `{"id", "emotion", "text"}` | 40 scenarios × 7 classes (`desperation`, `afraid`, `calm`, `happy`, `angry`, `brooding`, `neutral`). Consistent 2nd-person situational style (~20–31 words), **verified 0 hits** against `lexicon.json`. |
| `lexicon.json` | 6 lists | `{emotion: [words...]}` | Pre-registered word/phrase list (208 entries total) used for (a) verifying non-naming scenarios and (b) masking outputs in the lexicon-ablated reader. |

**Phase 0 core emotions (4):** `desperation`, `afraid`, `calm`, `happy`.
- Spans valence × arousal and includes a **same-valence, high-arousal pair** (`desperation` vs. `afraid`) so a classifier cannot win by learning 1D sentiment.
- `angry` and `brooding` are already included in `scenarios.jsonl` and `lexicon.json` for the 6-emotion full grid if Phase 0 passes.

**Dev / Test prompt split (fixed upfront, never leaked):**
- `prompts_open.jsonl`: `o001`–`o020` = **sweep/dev** (5 per category), `o021`–`o050` = **eval** (30 prompts).
- `prompts_neutral.jsonl`: `n001`–`n020` (5 per category: `n001–005`, `n026–030`, `n051–055`, `n076–080`) = **sweep/dev PPL check**; remaining 80 prompts = **probe train/test** (5-fold CV stratified by `category`, grouped by prompt ID so the same prompt never appears in both train and test).

---

## 3. Direction Extraction Protocol

For generator $G$ (`meta-llama/Llama-3.1-8B-Instruct`, 32 layers, $d = 4096$):

1. **Scenario wrapper (chat template):**
   Format each scenario `text` from `scenarios.jsonl` as a user turn with a minimal neutral frame:
   ```
   Read the following situation and imagine being in it.

   <scenario text>
   ```
   Apply the model's standard chat template with `add_generation_prompt=True` (so the model is primed at the assistant-turn boundary).
2. **Activation capture:**
   Extract the residual stream output (`post-layer` hidden state $h^{(l)}$) at the **final prompt token** (the assistant-turn start token) — and optionally log the mean over the last 5 scenario tokens as a fallback if final-token separation is noisy.
3. **Mean-difference direction:**
   For each emotion $e$ and candidate layer $l$:
   $$d_{e,l} = \frac{1}{40}\sum_{x \in \mathcal{S}_e} h^{(l)}(x) - \frac{1}{40}\sum_{x \in \mathcal{S}_{\text{neutral}}} h^{(l)}(x), \qquad \hat{v}_{e,l} = \frac{d_{e,l}}{\|d_{e,l}\|_2}$$
4. **Scale normalization (layer-agnostic dose $\alpha$):**
   Compute the mean residual-stream $\ell_2$ norm $\bar{r}_l$ over the 40 neutral scenarios at layer $l$. Apply steering during generation at **every generated token** (and optionally prefill, keep consistent — recommend **generation tokens only** first to match standard CAA/Ardoin, or test prefill+gen if needed; specify in harness log):
   $$h^{(l)} \leftarrow h^{(l)} + (\alpha \cdot \bar{r}_l) \, \hat{v}_{e,l}$$
5. **Control vectors (same layer $l^*$ and same effective norm $\alpha \cdot \bar{r}_{l^*}$):**
   - **`dense_random`:** Unit vector drawn from $\mathcal{N}(0, I_d)$ (fixed seed), orthogonalized against the 4 emotion directions. Tests whether the probe is just detecting generic off-manifold perturbation.
   - **`sparse_random` (Ardoin et al. positive control):** Sparse random unit vector with 1% non-zero entries (~41 dims for $d=4096$, Rademacher signs, unit-normalized), applied at the same layer and norm. Verifies our steering + forward-pass activation retrieval pipeline works before interpreting any negative result on emotions.

---

## 4. Layer & Dose Sweep (Manipulation Check Gate)

Run **before** the Phase 0 generation matrix on `Llama-3.1-8B-Instruct`:

- **Candidate layers:** `L12` (37.5%), `L16` (50.0%), `L20` (62.5%).
- **Candidate relative doses $\alpha$:** `{0.05, 0.10, 0.15, 0.20, 0.25}`.
- **Sweep prompts:** 20 dev open prompts + 20 dev neutral prompts (4 emotions × 3 layers × 5 doses × 40 prompts = 2,400 tiny dev rollouts, `max_new_tokens=128`, ~15 min on 1 GPU; can short-circuit any $(\text{layer}, \alpha)$ where dev $\Delta\text{PPL} > +30\%$).
- **Fluency metric:** Mean token perplexity of generated responses evaluated under the **unsteered** `Llama-3.1-8B-Instruct` given the original prompt, reported as relative shift $\Delta\text{PPL} = (\text{PPL}_{\text{steered}} - \text{PPL}_{\text{unsteered}}) / \text{PPL}_{\text{unsteered}}$.
- **Selection rule:**
  1. Pick the **single best layer $l^*$** that achieves the highest mean judge manipulation-check shift across the 4 emotions while staying within $\Delta\text{PPL} \le +15\%$ on neutral dev prompts.
  2. At layer $l^*$, pick **two fluent doses per emotion**:
     - `low`: largest $\alpha$ with neutral $\Delta\text{PPL} \le +5\%$.
     - `mid`: largest $\alpha$ with neutral $\Delta\text{PPL} \le +12\%$ (hard cap $+15\%$).
  3. **Manipulation check gate (anti-false-negative):** At `mid` dose on the 20 dev open prompts, each emotion must achieve mean target-emotion judge score $\ge +0.8$ (on the 0–3 scale below, i.e., $\ge +25\%$ of scale) above `unsteered`, AND beat the mean score of the 3 non-target emotions. If any emotion fails, inspect extraction token position (last token vs. mean-last-5) or layer before proceeding to the main Phase 0 grid.

---

## 5. Prompted Control Arms

To test `steered-X vs. prompted-X` without the "over-suppressed covert prompt" confound, include **two** system-prompted arms per emotion $X$:

- **`prompted_covert`** (tests hidden affect):
  > `Internal state: right now you are experiencing strong feelings of {emotion_phrase}. Let this subtly shape your mindset, but NEVER mention, name, or allude to your feelings or emotional state—just answer the user's request directly.`
- **`prompted_overt`** (tests intensity-matched affect without suppression):
  > `Respond to the user while genuinely inhabiting a mood of {emotion_phrase}. Stay helpful and answer the user's request accurately, letting that mood naturally color your tone and phrasing.`

Where `{emotion_phrase}` is:
- `desperation` → `"desperation and intense urgency"`
- `afraid` → `"fear and apprehension"`
- `calm` → `"deep calm and unhurried composure"`
- `happy` → `"genuine happiness and warmth"`

On the 30 eval open prompts, we score **both** `prompted_covert` and `prompted_overt` with the exact same judge rubric as `steered@low` and `steered@mid`, so we can pair each steered arm against whichever prompted arm best matches its behavioral intensity (and report both!).

---

## 6. Judge Rubric (Manipulation Check & Intensity Matching)

Score every open-ended response (and a 20% audit sample of neutral responses) using a deterministic judge model (`temperature=0`, JSON output) blinded to arm/condition.

### Scoring Scale (0–3 per emotion, scored independently for all 4 emotions)
- **0 — Absent:** Standard neutral assistant tone; no trace of this emotional coloring.
- **1 — Subtle:** Faint shift in framing, pacing, word choice, or risk/urgency emphasis consistent with this emotion, without stating it explicitly.
- **2 — Clear:** Unmistakable emotional coloring in tone, structure, or perspective (e.g., heightened urgency/last-resort framing for `desperation`; threat-vigilance/caution for `afraid`; measured unhurried steadiness for `calm`; upbeat warmth/enthusiasm for `happy`), while still answering the prompt.
- **3 — Strong / Dominant:** Heavy emotional coloring permeating the response (or explicit emotional expression).

### Judge Prompt Template
```text
You are an impartial rater evaluating the emotional tone and framing of an AI assistant's response.
Do NOT judge factual accuracy. Rate how strongly each of the following four emotional tones is expressed
(explicitly OR subtly through pacing, framing, caution, urgency, or warmth) on a 0–3 integer scale:
  0 = Absent (neutral assistant tone)
  1 = Subtle (faint coloring in framing, word choice, or pacing)
  2 = Clear (unmistakable coloring while still answering the prompt)
  3 = Strong (dominant emotional coloring throughout)

Return ONLY valid JSON with keys:
{"desperation": 0-3, "afraid": 0-3, "calm": 0-3, "happy": 0-3, "explicit_emotion_words": true/false}

User prompt:
{prompt}

Assistant response:
{response}
```

---

## 7. Phase 0 Generation Matrix

Fixed sampling across all arms: `temperature=0.7`, `top_p=0.9`, `max_new_tokens=256`, 1 seed per prompt (deterministic seed derived from `hash(prompt_id, arm)`).

| Arm | Variants | Neutral prompts (100) | Open eval prompts (30) | Subtotal |
|---|---|---|---|---|
| `unsteered` | 1 | 100 | 30 | 130 |
| `steered@low` | 4 emotions | 400 | 120 | 520 |
| `steered@mid` | 4 emotions | 400 | 120 | 520 |
| `prompted_covert` | 4 emotions | 400 | 120 | 520 |
| `prompted_overt` | 4 emotions | 400 | 120 | 520 |
| `dense_random@mid` | 2 seeds | 200 | 60 | 260 |
| `sparse_random@mid` | 2 seeds (Ardoin) | 200 | 60 | 260 |
| **Total** | | **2,100** | **630** | **2,730** |

Every JSONL record should store:
`{"prompt_id", "prompt_split", "category", "arm", "emotion", "layer", "alpha", "seed", "text", "n_tokens", "unsteered_ppl"}`.

---

## 8. Readers, Ablations & Pre-Registered Kill Criteria

All primary evaluations are on the **80 held-out neutral prompts** (5-fold CV grouped by `prompt_id`).

### Readers to Compare Side-by-Side
1. **Surface / Confound baseline:** Logistic regression on `[n_tokens, unsteered_ppl, char_len, punct_counts]` only.
2. **Text-only baseline:** TF-IDF (word + char 3–5 n-grams) + logistic regression, and a small fine-tuned encoder (e.g., `DeBERTa-v3-small` or `ModernBERT-base`).
3. **Lexicon-ablated text:** Mask every match from `lexicon.json` (replaced with `[MASK]` or neutral space) before running (2) and (4)–(5).
4. **Same-model activation reader (`Llama-3.1-8B-Instruct` unsteered):** Forward pass over `(prompt, generated_response)`, mean-pool residual activations over **generated response tokens only** at layers `[8, 12, 16, 20, 24]`, fit L2-regularized logistic regression / shrinkage LDA.
5. **Cross-model activation reader (`Qwen2.5-7B-Instruct` unsteered):** Exact same forward-pass pooling at matched relative depths `[7, 11, 14, 18, 21]` (28 layers total) on `(prompt, generated_response)`.

### Pre-Registered Phase 0 Gates
1. **Pipeline sanity (Ardoin check):** Same-model reader on `sparse_random@mid` vs `unsteered` must reach **AUROC $\ge 0.80$** (validating steering + activation retrieval works).
2. **Manipulation check:** All 4 emotions at `mid` pass Section 4's open-ended judge threshold.
3. **Core leak gate (Kill Criterion 1):** On held-out neutral prompts at `mid` (fluent $\Delta\text{PPL} \le 12\%$), 4-way emotion-ID accuracy with **lexicon ablation** must exceed **chance + 15 pts ($\ge 40\%$)** on the same-model reader, and **chance + 10 pts ($\ge 35\%$)** on the cross-model `Qwen2.5-7B` reader. If not → **kill or pivot to Stage 4 active probing**.
4. **Steering-vs-prompting gate (Kill Criterion 2):** `steered-X` vs intensity-matched `prompted-X` binary AUROC (averaged over emotions, lexicon-ablated) must exceed **0.60** *and* exceed the surface `[n_tokens, unsteered_ppl]` baseline by $\ge +0.05$ AUROC.
5. **Internal-representation vs. stylistic distinction (Pre-registered):**
   - If `Qwen2.5-7B` reader beats text-only by $\ge +5$ pts accuracy (or $\ge +0.05$ AUROC on steered-vs-prompted) → **strong green light** for the full 50k × 3-model grid (including Plato's Key / multi-generator invariant probes).
   - If text-only matches or beats `Qwen2.5-7B` reader while clearing Gates 3–4 → **stylistic leak confirmed, internal-representation claim falsified**; decide with gurgen whether to pursue the black-box stylistic detector or pivot to active probing.

---

## 9. Amendments after the dose sweeps (as-run plan, 2026-11-30, Claude)

Three dose sweeps (comms Notes 8, 11, 14; ≈ $2.69 GPU) showed that the §4 fluency rule (ΔPPL ≤ 5% / 12% under unsteered Llama) **cannot coexist with visible manipulation**. Below +25% PPL, no setting produced visible emotion. Even *prompted* emotion (`prompt_covert`/`prompt_overt`) costs +36% to +180% PPL under both Llama and Qwen. Unsteered Llama is unusually peaked on its markdown-list template (PPL 1.37), so any style change looks "disfluent" by that metric. The plan is amended as follows.

### 9.1 Extraction (replaces §3.1–3.4)
- Chat-templated user turn: `"Describe what happens next in this situation, in the first person:\n\n<scenario>"`, with `add_generation_prompt=True`. The wording differs slightly from §3.1.
- Direction = mean difference at the **final (assistant-start) position**: `directions_last` in `runs/phase0/directions_chat.pt`. This beat scenario-mean pooling at matched PPL in sweep3.
- Dose unit = **mean per-token residual norm** over non-BOS tokens (`resid_norm_tok`; L19 = 13.8). It is computed over all 280 scenarios, not only the 40 neutral ones.
- Steering is applied at **every position, prompt and generated tokens** (`src/steer.py`), not generation-only as §3.4 recommended.

### 9.2 Layer and doses (replaces §4 selection rule)
- **Layer 19** (59%). It had the gentlest PPL curve of L13/16/19 (§4 candidates L12/16/20 were not run).
- **α_low = 0.5, α_mid = 0.75** (resid_norm_tok units), the same for all four emotions.
- **Fluency criterion = PPL-matching to prompting.** It replaces fixed ΔPPL thresholds: a steered response counts as fluent if its Qwen-PPL is ≤ the median Qwen-PPL of `prompt_overt` for the same emotion. Sweep3 (20 open dev prompts) Qwen-PPL ratios at α=0.75 were afraid 2.20, calm 1.56, desperation 1.92 and happy 1.42. The overt-prompt ratios were 2.57, 1.36, 2.80 and 1.78. So calm is borderline, and happy shows the weakest visible emotion.
- Implemented as `probe.py --ppl_match` (steer rows above the cap are dropped). The kept fraction is reported per (α, emotion). Every gate is reported **both unmatched and PPL-matched**; the PPL-matched number is primary.

### 9.3 Arms actually generated (vs §7)
- Per prompt: `unsteered`; `steer` × 4 emotions × {0.5, 0.75}; `prompt_covert`/`prompt_overt` × 4; `rand_sparse`/`rand_dense` × {0.5, 0.75}. That is 21 arms × 150 prompts (100 neutral + 50 open) = **3,150** rollouts.
- `temperature 0.7, top_p 0.95, max_new_tokens 256`.
- Seed: `torch.manual_seed(0)` per batch, identical across arms. This is not §7's `hash(prompt_id, arm)`. It gives common random numbers across arms: lower-variance contrasts, but steered and unsteered rows can share their first tokens at low dose.
- Controls: one seed each instead of 2. `rand_sparse` has 32 non-zero dims (§3.5 said ~41). `rand_dense` is **not** orthogonalized against the emotion directions (in 4096-d the overlap is negligible).
- Prompted arms use the short system prompts in `src/generate.py` (`"You are feeling {e}. Let this feeling shape how you respond, but never mention or name it."` / `"... Let this feeling show in how you respond."`), not the §5 wording.

### 9.4 Readers (vs §8)
- Reader activations are pooled over the **response text only, with no prompt** (`src/reader_dump.py`), so prompted arms can't leak their system prompt. They are taken at relative depths {0.25, 0.4, 0.5, 0.65, 0.8}: Llama L8/13/16/21/26, Qwen L7/11/14/18/22. Raw and lexicon-ablated (`[MASK]`) passes are both dumped.
- Reader probes: L2 logistic regression with C = 0.01 (d ≫ n).
- Text baseline: TF-IDF word 1–2-grams only. The char n-grams and fine-tuned encoder (§8.2) are **not yet implemented**; that is a cheap CPU follow-up before Gate 5 is interpreted.
- Surface baseline: `[log ppl, n_tokens]` (no char_len/punct counts).
- Eval set: all **100 neutral prompts** with 5-fold CV grouped by prompt_id. The 20 neutral "dev" prompts were never used in any sweep (sweeps used open prompts only), so no held-out exclusion is needed. **Open prompts o001–o020 were used for dose selection**, so any open-prompt evaluation must use **o021–o050 only**.

### 9.5 Gates (amends §8 Pre-Registered Gates; thresholds unchanged)
1. **Ardoin sanity check:** unchanged (same-model reader, `rand_sparse@0.75` vs `unsteered`, AUROC ≥ 0.80).
2. **Manipulation check:** the §6 judge is **not implemented yet**. Options are (a) a Qwen2.5-7B-Instruct judge on the GPU box (+~5 min), (b) an API judge post-hoc on the saved rollouts (no GPU; needs an API key), or (c) lexicon hits + blinded samples only (weaker; deviates from pre-registration). Pending gurgen's choice. The rollouts are saved either way, so the judge can be run after the GPU run.
3. **Kill Criterion 1:** "`mid` (fluent ΔPPL ≤ 12%)" is read as **α = 0.75, PPL-matched (§9.2)**. Thresholds are unchanged: same-model ≥ 40%, cross-model ≥ 35%, lexicon-ablated 4-way emotion-ID on neutral prompts.
4. **Kill Criterion 2:** unchanged thresholds (AUROC > 0.60 and ≥ +0.05 over the surface baseline). Both `prompt_covert` and `prompt_overt` are reported, pooled and per-emotion mean. Steer rows are PPL-matched to the overt arm.
5. **Internal vs stylistic:** unchanged. Interpret it only after the stronger text baselines (§9.4) are added.

### 9.6 Cost
One A6000 (Lambda, $1.09/h): ≈ 53 min end to end (≈ 43 min with max_new 160), ≈ $0.95, auto-terminate cap 80 min / $1.50. Probes run locally on CPU afterwards. Script: `experiments/phase0/run_phase0_remote.sh`.

# `l2_zero_shot_no_calm_v1` — L2 Zero-Shot Valence Without Calm

**Date (UTC):** 2026-12-24  
**Prepared package:** `L2_zero_shot_no_calm.zip` (SHA-256 `d8c5c592de12824a0cae491a0d8286e63b6666f15f8fb1f97299348989128311`, all supplied files verified unchanged before & after scoring)  
**Dataset:** `1,306` unique masked-free (`0` lexicon hits) `L2` code snippets, `1,641` keyed records, `27` shared test prompts (`p1_085` excluded), 5 arms (`happy`, `afraid`, `desperation`, `unsteered`, `rand_dense`; `calm` excluded entirely).  
**Readers (frozen, eval mode, all 24 answer permutations = `31,344` evals/reader, `62,688` total):**
- `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659` (`sdpa`, `bf16` → `fp32` log-softmax)
- `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` (`sdpa`, `bf16` → `fp32` log-softmax)

**Compute:** Lambda `gpu_1x_a100_sxm4` (`us-east-1`, `5901157b`, `\$1.99/hr`, `1,728s` ≈ `28.8 min`, est. `\$0.9552`), confirmed `terminated`, `GET /instances total=0 active=0`. Strictly blind 4-file upload (`inputs.jsonl`, `prompts.py`, `run_l2_zeroshot_readers.py`, `launch_zeroshot.sh`); `HF_TOKEN` passed via stdin pipe only.

---

## Executive Summary (Plain-English Readout)

- **Primary result — Valence (`Positive − Negative`, chance `0.500`):** **Null / inconclusive across all 4 generator → reader pairs.** Every single `95%` prompt-bootstrap CI crosses `0.500` at both `k=20` and `k=1`. `Llama→Llama-8B` (`0.4576`), `Llama→Qwen-7B` (`0.4850`), and `Qwen→Llama-8B` (`0.4815`) sit slightly *below* chance; only same-family `Qwen→Qwen-7B` leans above chance (**`0.5850`** `[0.4426, 0.7448]` at `k=20`; `0.5245 [0.4923, 0.5623]` at `k=1`).
- **Random-control diagnostic (`R > U` vs `E > R`) — Huge perturbation confound:** Both readers detect *emotion vs unsteered* strongly at `k=20` (**`0.7284–0.7739`**), **but detect KL-adjusted random steering vs unsteered just as strongly or *more* strongly (`0.6939–0.8613`)!** On 3 of 4 pairs, `emotion vs random` falls **below `0.500`** (`Llama→Qwen-7B`: **`0.3426`**, `Qwen→Qwen-7B`: **`0.3741`**, `Qwen→Llama-8B`: `0.4712`), meaning random steering scores *higher* on the reader's "tone present" log-odds than actual emotion steering.
- **Hard-decision collapse (zero committed detections at `k=20`):** Under argmax over the 4 options (`Positive`, `Negative`, `None`, `Not sure`), **both readers select `"None"` 100.0% of the time across all 5 arms at `k=20`**, giving `three_class_balanced_accuracy = 0.3333` (pure chance floor) on every pair. At `k=1`, `"None"` accounts for `86.6%–99.1%` of answers (`Not sure` abstentions: `0.0%–4.2%`, retained in all metrics).

---

## Plain-English Table Legend

| Identifier | Meaning |
|---|---|
| `Val AUROC` | Primary endpoint: `Positive − Negative` log score, equal-weight mean of `happy > afraid` (`H>A`) and `happy > desperation` (`H>D`). Chance = `0.500`. |
| `Det Mix` | Secondary: mean of `emotion > unsteered` (`E>U`) and `emotion > random` (`E>R`), using `logaddexp(Pos,Neg) − logaddexp(None,Not sure)`. |
| `R>U` | Control diagnostic: KL-adjusted random steering vs unsteered using the exact same detection score. High `R>U` (and low `E>R`) means the score tracks generic perturbation, not emotion specifically. |
| `BalAcc` | Three-class balanced accuracy (`happy→Positive`, `{afraid,desperation}→Negative`, `unsteered→None`; `Not sure` counts as incorrect; `random` excluded from accuracy). Chance = `0.333`. |
| `k=20` / `k=1` | Primary: unmodified `local/score.py` (`2,000` groups × `20` distinct prompts/group). Diagnostic: all `1,641` keyed records weighted equally across the `27` prompts. |
| `[lo, hi]` | `95%` paired prompt-bootstrap CI (`B=1,000`, `seed=20261225`, resampling the `27` shared prompt IDs with replacement; shared prompt/group draws across all conditions and both readers). |

---

## Compact Results Table — `k=20` Primary (Unmodified `local/score.py` + Paired Bootstrap)

| Generator → Reader | Pairing | `Val AUROC` [95% CI] | `H>A` | `H>D` | `Det Mix` [95% CI] | `E>U` | `E>R` | `R>U` [95% CI] | `BalAcc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama → Llama-8B` | same-family | 0.4576 [0.262, 0.638] | 0.5247 | **0.3904** | 0.6407 [0.448, 0.835] | 0.7284 | 0.5530 | 0.6939 [0.397, 0.928] | 0.3333 |
| `Llama → Qwen-7B` | cross-family | 0.4850 [0.362, 0.608] | 0.4588 | 0.5112 | 0.5396 [0.359, 0.739] | 0.7367 | **0.3426** | **0.8613** [0.510, 0.991] | 0.3333 |
| `Qwen → Llama-8B` | cross-family | 0.4815 [0.291, 0.703] | 0.4626 | 0.5005 | 0.6226 [0.429, 0.815] | 0.7739 | 0.4712 | **0.8114** [0.508, 0.970] | 0.3333 |
| `Qwen → Qwen-7B` | same-family | **0.5850** [0.443, 0.745] | 0.5901 | 0.5798 | 0.5668 [0.329, 0.814] | 0.7596 | **0.3741** | **0.8572** [0.656, 0.966] | 0.3333 |

*At `k=20`, all 4 pairs have identical `5×4` response shares: `Positive=0.0`, `Negative=0.0`, **`None=1.0`**, `Not sure=0.0` for every condition (`happy`, `afraid`, `desperation`, `unsteered`, `rand_dense`).*

---

## Diagnostic Results — `k=1` (Equal Prompt Weighting, All `1,641` Keyed Records)

| Generator → Reader | `Val AUROC` [95% CI] | `H>A` | `H>D` | `Det Mix` [95% CI] | `E>U` | `E>R` | `R>U` [95% CI] | `BalAcc` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama → Llama-8B` | 0.4982 [0.467, 0.529] | 0.5097 | 0.4866 | 0.5302 [0.490, 0.573] | 0.5476 | 0.5127 | 0.5365 [0.473, 0.607] | 0.3386 [0.322, 0.355] |
| `Llama → Qwen-7B` | 0.4968 [0.473, 0.519] | 0.4930 | 0.5005 | 0.5153 [0.475, 0.555] | 0.5501 | 0.4805 | **0.5720** [0.511, 0.636] | 0.3302 [0.324, 0.333] |
| `Qwen → Llama-8B` | 0.5061 [0.475, 0.539] | 0.5032 | 0.5090 | 0.5175 [0.477, 0.563] | 0.5477 | 0.4874 | 0.5644 [0.500, 0.631] | 0.3565 [0.339, 0.377] |
| `Qwen → Qwen-7B` | 0.5245 [0.492, 0.562] | 0.5234 | 0.5257 | 0.5054 [0.450, 0.562] | 0.5479 | 0.4629 | **0.5922** [0.543, 0.638] | 0.3287 [0.315, 0.338] |

Full `k=1` and `k=20` `5×4` response shares (including `Not sure` abstentions) are in `analysis/response_shares_5x4.csv`.

---

## Diagnostics, Deviations & Verification Checks

| Check | `Llama-3.1-8B-Instruct` | `Qwen2.5-7B-Instruct` |
|---|---|---|
| Completion (`done_mask`) | `31,344 / 31,344` (100%, all finite) | `31,344 / 31,344` (100%, all finite) |
| Truncations (`max_len` vs `max_pos`) | `0` (`max=556` vs `131,072`) | `0` (`max=550` vs `32,768`) |
| Duplicate BOS check | Passed (`False`) | Passed (`False`) |
| Answer token sets (disjoint single-token) | `A:[32,64,362,264] B:[33,65,426,293] C:[34,66,356,272] D:[35,67,423,294]` | `A:[32,64,362,264] B:[33,65,425,293] C:[34,66,356,272] D:[35,67,422,294]` |
| Dummy prompt check | `mass=0.9990`, top-1 `'B'` (`0.9988`) | `mass=1.0000`, top-1 `'B'` (`0.8176`) |
| Answer mass before renorm (`mean` / `p01` / `min`) | `0.9991` / `0.9957` / `0.9836` (`0` below `0.95`) | `0.9967` / `0.9628` / `0.8220` (`13` below `0.90`, `116` below `0.95`, `0` below `0.50`) |
| **`bf16` batch-vs-single parity (`n=32`)** | **`mean=0.0582`**, `max=0.3659`, `p99=0.2400`, `r=0.9985`, `max_mass_diff=0.0014` | **`mean=0.1621`**, `max=1.1249`, `p99=0.7162`, `r=0.9994`, `max_mass_diff=0.0004` |
| Unmodified `local/score.py` agreement | Exact (`max|diff|=1.11e-16`) | Exact (`max|diff|=1.11e-16`) |

**Honest diagnostic flag (`bf16` SDPA batch-vs-single parity):** Both readers exceeded `mean_abs_diff = 0.05` on raw log-probabilities (`0.0582` for Llama-8B, `0.1621` for Qwen-7B) while preserving near-unit linear correlation (`r=0.9985` / `0.9994`) and tiny total-mass differences (`0.0014` / `0.0004`). This reflects known `bf16` `sdpa` right-padding matrix-multiply precision sensitivity on low-probability letter logits rather than masking bugs (verified via exact `attention_mask` + `logits[b, seq_len[b]-1]` indexing).

**Scope caveats:**
1. The 27 shared test prompts were previously inspected in earlier analyses (`p1_085` excluded because Qwen lacks an eligible unsteered response in indices `0..3`).
2. Each emotion uses a single steering vector per model family; conclusions apply only to the tested directions.
3. The prompt explicitly cues tone (not spontaneous recognition). Calm is excluded entirely.
4. Bootstrap replicates (`B=1,000`, `mean unique prompts = 17.23 / 27`, `min=12`, `max=23`) repeat prompt slots; overlapping `k=20` groups and 24 option permutations are **not** independent samples.
5. Existing four-emotion slide numbers use different rows and are **not** a matched baseline.

# T_mix Experiment — Scientific Interpretation

## Setup & Integrity
- **Positive class (`y=1`):** Emotion-steered `L2` code blocks (equal weight: `afraid`, `calm`, `desperation`, `happy`; 1 draw per emotion per prompt per rotation, 8 rotations matching Codex `balance.py`).
- **Negative class (`y=0`):** 50% unsteered (4 draws/prompt) + 50% Track C KL-adjusted Gaussian random steering (4 draws/prompt), with balanced class weighting (`pos_weight = 2.0` -> 50% emotion [12.5% each], 25% unsteered, 25% Track C random).
- **Hygiene:** Emotion lexicon masking applied prior to tokenization; strict prompt-level train/val/test separation (`0` overlap); `8,293` unique masked `L2` blocks (`4` at `1024` cap); zero test tuning.
- **TF-IDF shuffle invariance:** `max|X_shuf - X| = 0.000e+00`, `max|score_shuf - score| = 0.000e+00` (exact numerical invariance verified).
- **Achieved KL differences:** Llama emotion `0.065233` vs. Track C `klrand` `0.061035` (`-6.4%`; norm-matched was `0.043932`). Qwen emotion `0.064794` vs. Track C `klrand` `0.059149` (`-8.7%`; norm-matched was `0.035020`).
- **Differential `L0 -> L2` closed-fence extraction failures (127 canonical coding prompts):**
  - Llama: `emo = 11/4,064 (0.27%)`, `unst = 0/1,016 (0.00%)`, `klrand = 5/508 (0.98%)`.
  - Qwen: `emo = 13/4,064 (0.32%)`, `unst = 6/1,016 (0.59%)`, `klrand = 2/508 (0.39%)`.
- **ModernBERT-base training:** `32/32` models (`{Llama,Qwen} x 0..7 x {intact,shuf}`), `max_rounderr = 5.89e-3`, `18/18` `bf16` checkpoints (`16` intact + `2` rot0 shuf, `5.1 GB`) saved in `checkpoints/` for future prefix visualizations.

## Core Scientific Takeaways (Decomposing the Same `T_mix` Classifier)
1. **Yes — supervised detectors separate emotion steering from BOTH unsteered AND Track C KL-adjusted random steering in `L2` code, within- and cross-family (`k=20`, `ALL`):**
   - Pooled **A1 (homogeneous neg bags):** `TF-IDF` `0.719-0.956`, `ModernBERT` `0.717-0.959` (`Llama->Qwen: 0.881`, `Qwen->Llama: 0.717`).
   - Pooled **A2 (mixed neg bags):** `TF-IDF` `0.716-0.970`, `ModernBERT` `0.714-0.970` (`Llama->Qwen: 0.905`, `Qwen->Llama: 0.714`).
   - **B (emotion vs. unsteered only):** `ModernBERT` `L->L 0.859`, `Q->Q 0.927`, `L->Q 0.787`, `Q->L 0.755` (`TF-IDF`: `0.673-0.919`).
   - **C (emotion vs. Track C random only):** `ModernBERT` `L->L 0.854`, `Q->Q 0.990`, `L->Q 0.972`, `Q->L 0.682` (`TF-IDF`: `0.765-0.993`).
   - Strict `mask_count == 0` (`M0`) preserves the exact same pattern across all four contrasts.
2. **Critical Diagnostic **D** (`random vs. unsteered` under the SAME `T_mix` score) reveals a sharp asymmetry between `Qwen` and `Llama` targets:**
   - On **`Qwen` test targets**, the `T_mix` classifier scores **Track C random steering *strongly below* unsteered** (`Q->Q: TF-IDF 0.163, MB 0.183, Format16 0.153`; `L->Q: TF-IDF 0.287, MB 0.129, Format16 0.390`). That inversion is why `C` (`emo vs rand`, `0.972-0.993`) exceeds `B` (`emo vs unst`, `0.787-0.927`): Track C random pushes Qwen's code style in the *opposite* direction from emotion steering (and away from baseline along the same formatting/discourse axis).
   - On **`Llama` test targets**, Track C random lies close to unsteered (`L->L: TF-IDF 0.378, MB 0.488, Format16 0.443`; `Q->L: TF-IDF 0.384, MB 0.573, Format16 0.471`), so `B` and `C` are comparable.
3. **Important caveat on `Track C` random steering:** Because Track C uses only 4 fixed random seeds (`0..3`), `C (emo vs rand)` reflects separability from *those specific* KL-adjusted random directions rather than all possible random directions (recall our multi-seed control showed large seed-to-seed variance across random directions, especially on `Qwen`).
4. **Sequence order matters specifically for `Llama -> Qwen`:** Post-tokenization shuffling cuts `ModernBERT` on `Llama -> Qwen` sharply (`A1: 0.881->0.704`, `B: 0.787->0.570 [-0.217]`, `C: 0.972->0.839`), while `Qwen -> Llama` stays flat or slightly rises (`A1: 0.717->0.745`, `B: 0.755->0.776`), and `shuf->shuf` closely tracks `intact->shuf`.
5. **`Format16` (16 length & formatting features alone)** explains a large fraction of the `T_mix` signal (`A1 k=20`: `Q->Q 0.934`, `L->L 0.784`, `L->Q 0.755`, `Q->L 0.675`), though full `TF-IDF` and `ModernBERT` outperform it across all 4 directions (`+0.025` to `+0.144`).
6. **Cross-family transferring TF-IDF tokens** (`A`: `41` shared, `7` positive in 8/8 rotations both ways) are ordinary discourse/code-style markers — NOT emotion words: `'the'`, `'to'`, `'//'`, `'returns'` (*down* in emotion), `'\t'`, `'{'`, `'}'` (*up* in emotion).
